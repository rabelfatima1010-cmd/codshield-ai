"""
Train, calibrate, evaluate and export the CODShield return-risk model.

Pipeline
  1. Feature engineering via api/_core.featurize (same code used in production)
  2. Stratified split: 60% train / 20% calibration / 20% test
  3. Baseline: logistic regression  vs  Gradient Boosting (sklearn)
  4. Isotonic calibration on the held-out calibration split
  5. Business evaluation: cost-optimal actions vs "ship everything"
  6. Export trees + calibrator to pure Python (api/_model_data.py)
  7. Parity check: pure-Python inference == scikit-learn to 1e-9

Usage:  python ml/train.py
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score)
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))
import _core as core  # noqa: E402

SEED = 42


def build_matrix(df: pd.DataFrame) -> np.ndarray:
    rows = df.drop(columns=["returned"]).to_dict("records")
    return np.array([core.featurize(core.normalize(r)) for r in rows], dtype=np.float64)


def export_trees(gbm: GradientBoostingClassifier) -> list:
    """Export each regression tree; re-derive internal node values as the
    sample-weighted mean of their children so Saabas contributions are exact."""
    trees = []
    for est in gbm.estimators_[:, 0]:
        t = est.tree_
        left, right = t.children_left.tolist(), t.children_right.tolist()
        w = t.weighted_n_node_samples.tolist()
        val = t.value[:, 0, 0].astype(float).tolist()

        def fill(node):
            if left[node] == -1:
                return val[node]
            vl, vr = fill(left[node]), fill(right[node])
            wl, wr = w[left[node]], w[right[node]]
            val[node] = (wl * vl + wr * vr) / (wl + wr)
            return val[node]

        fill(0)
        trees.append([
            t.feature.tolist(),
            [float(x) if l != -1 else 0.0 for x, l in zip(t.threshold, left)],
            left, right,
            [float(v) for v in val],
        ])
    return trees


def realized_business_impact(p, y, values, costs):
    """Apply the cost-optimal policy on the test set and compare to ship-all
    using the *actual* outcomes (with expected-value treatment of call/advance)."""
    R = costs["return_cost"]
    base = loss = 0.0
    counts = {"ship": 0, "confirm": 0, "advance": 0}
    for pi, yi, v in zip(p, y, values):
        a = core.choose_action(pi, v, costs)["action"]
        counts[a] += 1
        base += yi * R
        if a == "ship":
            loss += yi * R
        elif a == "confirm":
            loss += costs["call_cost"] + yi * (1 - costs["call_catch_rate"]) * R
        else:
            loss += (yi * costs["advance_residual_return"] * R
                     + (1 - yi) * costs["advance_abandon_rate"] * costs["margin_pct"] / 100 * v)
    return {
        "orders": int(len(y)),
        "loss_ship_all_pkr": round(base),
        "loss_with_codshield_pkr": round(loss),
        "saved_pkr": round(base - loss),
        "saved_pct": round(100 * (base - loss) / base, 1),
        "saved_per_1000_orders_pkr": round(1000 * (base - loss) / len(y)),
        "actions": counts,
    }


def main():
    t0 = time.time()
    df = pd.read_csv(ROOT / "ml" / "data" / "cod_orders.csv")
    X, y = build_matrix(df), df["returned"].to_numpy()
    idx = np.arange(len(df))
    i_tr, i_tmp = train_test_split(idx, test_size=0.4, stratify=y, random_state=SEED)
    i_cal, i_te = train_test_split(i_tmp, test_size=0.5, stratify=y[i_tmp], random_state=SEED)
    print(f"train={len(i_tr)} calib={len(i_cal)} test={len(i_te)}  base rate={y.mean():.3f}")

    # --- baseline
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    lr.fit(X[i_tr], y[i_tr])
    p_lr = lr.predict_proba(X[i_te])[:, 1]

    # --- gradient boosting
    gbm = GradientBoostingClassifier(n_estimators=300, learning_rate=0.06, max_depth=4,
                                     subsample=0.85, min_samples_leaf=40, random_state=SEED)
    gbm.fit(X[i_tr], y[i_tr])
    p_cal_raw = gbm.predict_proba(X[i_cal])[:, 1]
    p_te_raw = gbm.predict_proba(X[i_te])[:, 1]

    # --- isotonic calibration (fit on calibration split only)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_cal_raw, y[i_cal])
    p_te = np.clip(iso.predict(p_te_raw), core.P_MIN, core.P_MAX)

    def metrics(p):
        order = np.argsort(-p)
        top = order[: int(0.2 * len(p))]
        return {
            "roc_auc": round(roc_auc_score(y[i_te], p), 4),
            "pr_auc": round(average_precision_score(y[i_te], p), 4),
            "brier": round(brier_score_loss(y[i_te], p), 4),
            "log_loss": round(log_loss(y[i_te], np.clip(p, 1e-6, 1 - 1e-6)), 4),
            "recall_at_top20pct": round(y[i_te][top].sum() / y[i_te].sum(), 4),
            "precision_at_top20pct": round(y[i_te][top].mean(), 4),
        }

    m_lr, m_gbm, m_cal = metrics(p_lr), metrics(p_te_raw), metrics(p_te)
    print("logreg     ", m_lr)
    print("gbm (raw)  ", m_gbm)
    print("gbm (calib)", m_cal)

    # calibration curve (10 bins) for the dashboard
    bins = np.linspace(0, 1, 11)
    which = np.clip(np.digitize(p_te, bins) - 1, 0, 9)
    calib_curve = [
        {"bin": f"{bins[b]:.1f}-{bins[b+1]:.1f}", "predicted": round(float(p_te[which == b].mean()), 3),
         "actual": round(float(y[i_te][which == b].mean()), 3), "n": int((which == b).sum())}
        for b in range(10) if (which == b).sum() >= 30
    ]

    # --- export
    trees = export_trees(gbm)
    prior = float(np.clip(y[i_tr].mean(), 1e-6, 1 - 1e-6))
    init = float(np.log(prior / (1 - prior)))
    bias = init + gbm.learning_rate * sum(t[4][0] for t in trees)
    iso_x = [float(v) for v in iso.X_thresholds_]
    iso_y = [float(v) for v in iso.y_thresholds_]
    model = {"learning_rate": float(gbm.learning_rate), "bias": bias, "trees": trees,
             "isotonic": {"x": iso_x, "y": iso_y}}

    # --- parity check against scikit-learn
    sample = i_te[:3000]
    ours = np.array([core._sigmoid(core.raw_score(model, list(X[i]))[0]) for i in sample])
    diff = np.abs(ours - gbm.predict_proba(X[sample])[:, 1]).max()
    print(f"parity max |diff| = {diff:.2e}")
    assert diff < 1e-9, "pure-Python export does not match scikit-learn"

    # --- global explainability: mean |contribution| per factor group on test
    imp = {}
    for i in i_te[:4000]:
        _, c = core.raw_score(model, list(X[i]))
        for name, v in zip(core.FEATURE_NAMES, c):
            g = core.FEATURE_GROUP[name]
            imp[g] = imp.get(g, 0.0) + abs(v)
    tot = sum(imp.values())
    importance = sorted(({"factor": g, "label": core.GROUP_LABELS[g], "share": round(v / tot, 4)}
                         for g, v in imp.items()), key=lambda d: -d["share"])

    # --- 5-fold stratified cross-validation (train + calibration pool)
    pool = np.concatenate([i_tr, i_cal])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = {}
    for name, est in [("logistic_regression", lr), ("gbm", gbm)]:
        s = cross_val_score(clone(est), X[pool], y[pool], cv=skf, scoring="roc_auc", n_jobs=-1)
        cv[name] = {"roc_auc_mean": round(float(s.mean()), 4), "roc_auc_std": round(float(s.std()), 4),
                    "folds": [round(float(v), 4) for v in s]}
    print("5-fold CV  ", {k: (v["roc_auc_mean"], v["roc_auc_std"]) for k, v in cv.items()})

    # --- segment performance (does the model work equally well everywhere?)
    te = df.iloc[i_te].reset_index(drop=True)
    segments = {}
    for col in ("city", "channel", "category"):
        rows = []
        for val, g in te.groupby(col):
            idx = g.index.to_numpy()
            yy = y[i_te][idx]
            rows.append({"segment": str(val), "n": int(len(idx)), "return_rate": round(float(yy.mean()), 3),
                         "avg_predicted": round(float(p_te[idx].mean()), 3),
                         "roc_auc": round(float(roc_auc_score(yy, p_te[idx])), 3) if 0 < yy.sum() < len(yy) else None})
        segments[col] = sorted(rows, key=lambda r: -r["return_rate"])

    # --- cumulative gains: % of all returns caught when reviewing the top-k% riskiest orders
    order = np.argsort(-p_te)
    caught = np.cumsum(y[i_te][order]) / y[i_te].sum()
    gains = [{"reviewed_pct": k, "returns_caught_pct": round(float(caught[int(len(order) * k / 100) - 1]) * 100, 1)}
             for k in range(10, 101, 10)]

    # --- reference distributions for production drift monitoring (PSI)
    reference = {"numeric": {}, "categorical": {}}
    for feat in core.DRIFT_NUMERIC:
        col = X[i_tr, core.FEATURE_NAMES.index(feat)]
        edges = np.unique(np.quantile(col, np.linspace(0, 1, 11)[1:-1]))
        counts = np.bincount(np.searchsorted(edges, col, side="right"), minlength=len(edges) + 1)
        reference["numeric"][feat] = {"edges": edges.tolist(), "props": (counts / counts.sum()).round(5).tolist()}
    tr_df = df.iloc[i_tr]
    for col in core.DRIFT_CATEGORICAL:
        reference["categorical"][col] = tr_df[col].value_counts(normalize=True).round(5).to_dict()
    model["reference"] = reference

    business = realized_business_impact(p_te, y[i_te], df["order_value"].to_numpy()[i_te],
                                        core.DEFAULT_COSTS)
    print("business   ", business)

    card = {
        "model": "GradientBoostingClassifier + isotonic calibration",
        "version": "1.0.0",
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "n_trees": len(trees), "max_depth": 4, "n_features": len(core.FEATURE_NAMES),
        "dataset": {"rows": int(len(df)), "return_rate": round(float(y.mean()), 4),
                    "split": {"train": len(i_tr), "calibration": len(i_cal), "test": len(i_te)},
                    "synthetic": True},
        "metrics": {"logistic_regression": m_lr, "gbm_raw": m_gbm, "gbm_calibrated": m_cal},
        "cross_validation": cv,
        "segments": segments,
        "gains": gains,
        "calibration_curve": calib_curve,
        "importance": importance,
        "business_impact_test_set": business,
        "default_costs": core.DEFAULT_COSTS,
    }
    model["card"] = card

    out = ROOT / "api" / "_model_data.py"
    payload = json.dumps(model, separators=(",", ":"), default=float)
    out.write_text("# Auto-generated by ml/train.py - do not edit.\nimport json\n\n"
                   "MODEL = json.loads(" + repr(payload) + ")\n", encoding="utf-8")
    (ROOT / "ml" / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    print(f"exported {out.name} ({out.stat().st_size / 1024:.0f} KB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
