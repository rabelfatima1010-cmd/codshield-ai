"""
CODShield AI - inference core (pure Python, zero dependencies).

The same `featurize` function is used at training time (ml/train.py) and at
serving time (Vercel serverless function), so there is no train/serve skew.

The gradient-boosted model is exported from scikit-learn into plain Python
data (api/_model_data.py). Inference walks the trees directly, which keeps the
Vercel bundle tiny (no numpy / scikit-learn at runtime) and gives us exact
per-feature contributions (Saabas path attribution) for every prediction.
"""
from __future__ import annotations

import math
import re
import struct

# --------------------------------------------------------------------------
# Domain vocabulary
# --------------------------------------------------------------------------
CITIES = [
    "Karachi", "Lahore", "Islamabad", "Rawalpindi", "Faisalabad", "Multan",
    "Peshawar", "Quetta", "Hyderabad", "Sialkot", "Gujranwala", "Other",
]
CATEGORIES = ["fashion", "electronics", "beauty", "home", "accessories"]
CHANNELS = ["website", "social", "whatsapp", "marketplace"]

LANDMARK_WORDS = ("near", "opp", "opposite", "behind", "nazd", "front of", "beside")

# Human-readable group for every engineered feature (used for explanations)
FEATURE_SPEC = (
    [("city_" + c.lower(), "city") for c in CITIES]
    + [
        ("order_value_log", "order_value"),
        ("items_count", "items_count"),
        ("value_per_item_log", "order_value"),
    ]
    + [("cat_" + c, "category") for c in CATEGORIES]
    + [("chan_" + c, "channel") for c in CHANNELS]
    + [
        ("prior_orders", "customer_history"),
        ("prior_returns", "customer_history"),
        ("prior_return_rate", "customer_history"),
        ("is_new_customer", "customer_history"),
        ("account_age_days_log", "account_age"),
        ("order_hour", "order_time"),
        ("is_night", "order_time"),
        ("is_weekend", "order_time"),
        ("discount_pct", "discount"),
        ("address_len", "address"),
        ("address_has_number", "address"),
        ("address_has_landmark", "address"),
        ("address_words", "address"),
        ("phone_verified", "phone_verified"),
        ("partial_advance", "payment"),
    ]
)
FEATURE_NAMES = [f for f, _ in FEATURE_SPEC]
FEATURE_GROUP = {f: g for f, g in FEATURE_SPEC}

GROUP_LABELS = {
    "city": "Delivery city",
    "order_value": "Order value",
    "items_count": "Number of items",
    "category": "Product category",
    "channel": "Order channel",
    "customer_history": "Customer history",
    "account_age": "Account age",
    "order_time": "Order time",
    "discount": "Discount",
    "address": "Address quality",
    "phone_verified": "Phone verification",
    "payment": "Payment type",
}

# Business defaults (PKR). Every one can be overridden per request.
DEFAULT_COSTS = {
    "return_cost": 600.0,         # forward + reverse shipping + packaging/handling
    "margin_pct": 30.0,           # gross margin on the order value
    "call_cost": 60.0,            # agent time + dispatch delay per confirmation call
    "call_catch_rate": 0.40,      # share of would-be returns cancelled after a call
    "advance_abandon_rate": 0.25, # genuine buyers who walk away if asked to pay advance
    "advance_residual_return": 0.10,  # returns that still happen after advance
}

ACTIONS = {
    "ship": "Ship normally",
    "confirm": "Call / WhatsApp to confirm",
    "advance": "Ask for advance payment",
}


# --------------------------------------------------------------------------
# Input validation + feature engineering
# --------------------------------------------------------------------------
class ValidationError(ValueError):
    pass


def _num(order: dict, key: str, default=None, lo=None, hi=None) -> float:
    v = order.get(key, default)
    if v is None or v == "":
        if default is None:
            raise ValidationError(f"'{key}' is required")
        v = default
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValidationError(f"'{key}' must be a number, got {v!r}")
    if math.isnan(v) or math.isinf(v):
        raise ValidationError(f"'{key}' must be a finite number")
    if lo is not None and v < lo:
        raise ValidationError(f"'{key}' must be >= {lo}")
    if hi is not None and v > hi:
        raise ValidationError(f"'{key}' must be <= {hi}")
    return v


def _flag(order: dict, key: str) -> float:
    v = order.get(key, False)
    if isinstance(v, str):
        return 1.0 if v.strip().lower() in ("1", "true", "yes", "y", "verified") else 0.0
    return 1.0 if v else 0.0


def _choice(order: dict, key: str, options: list, fallback: str) -> str:
    raw = str(order.get(key, "") or "").strip().lower()
    for o in options:
        if o.lower() == raw:
            return o
    return fallback


def normalize(order: dict) -> dict:
    """Validate and normalise a raw order into canonical values."""
    if not isinstance(order, dict):
        raise ValidationError("each order must be a JSON object")
    prior_orders = _num(order, "customer_prior_orders", 0, 0, 10000)
    prior_returns = _num(order, "customer_prior_returns", 0, 0, 10000)
    if prior_returns > prior_orders:
        raise ValidationError("'customer_prior_returns' cannot exceed 'customer_prior_orders'")
    return {
        "order_id": str(order.get("order_id", "") or "")[:64],
        "city": _choice(order, "city", CITIES, "Other"),
        "order_value": _num(order, "order_value", None, 1, 5_000_000),
        "items_count": _num(order, "items_count", 1, 1, 500),
        "category": _choice(order, "category", CATEGORIES, "accessories"),
        "channel": _choice(order, "channel", CHANNELS, "website"),
        "customer_prior_orders": prior_orders,
        "customer_prior_returns": prior_returns,
        "account_age_days": _num(order, "account_age_days", 0, 0, 36500),
        "order_hour": _num(order, "order_hour", 14, 0, 23),
        "is_weekend": _flag(order, "is_weekend"),
        "discount_pct": _num(order, "discount_pct", 0, 0, 100),
        "address": str(order.get("address", "") or "")[:300],
        "phone_verified": _flag(order, "phone_verified"),
        "partial_advance": _flag(order, "partial_advance"),
    }


def featurize(o: dict) -> list:
    """Turn a *normalised* order into the model's feature vector."""
    addr = o["address"].strip()
    addr_l = addr.lower()
    po, pr = o["customer_prior_orders"], o["customer_prior_returns"]
    hour = int(o["order_hour"])
    f = {}
    for c in CITIES:
        f["city_" + c.lower()] = 1.0 if o["city"] == c else 0.0
    f["order_value_log"] = math.log1p(o["order_value"])
    f["items_count"] = o["items_count"]
    f["value_per_item_log"] = math.log1p(o["order_value"] / max(o["items_count"], 1))
    for c in CATEGORIES:
        f["cat_" + c] = 1.0 if o["category"] == c else 0.0
    for c in CHANNELS:
        f["chan_" + c] = 1.0 if o["channel"] == c else 0.0
    f["prior_orders"] = po
    f["prior_returns"] = pr
    f["prior_return_rate"] = (pr + 0.5) / (po + 2.0)  # Bayesian-smoothed
    f["is_new_customer"] = 1.0 if po == 0 else 0.0
    f["account_age_days_log"] = math.log1p(o["account_age_days"])
    f["order_hour"] = float(hour)
    f["is_night"] = 1.0 if (hour < 6 or hour >= 23) else 0.0
    f["is_weekend"] = o["is_weekend"]
    f["discount_pct"] = o["discount_pct"]
    f["address_len"] = float(len(addr))
    f["address_has_number"] = 1.0 if re.search(r"\d", addr) else 0.0
    f["address_has_landmark"] = 1.0 if any(w in addr_l for w in LANDMARK_WORDS) else 0.0
    f["address_words"] = float(len(addr.split()))
    f["phone_verified"] = o["phone_verified"]
    f["partial_advance"] = o["partial_advance"]
    return [f[name] for name in FEATURE_NAMES]


# --------------------------------------------------------------------------
# Model execution
# --------------------------------------------------------------------------
def _f32(v: float) -> float:
    # scikit-learn trees compare features as float32; mirror that exactly.
    return struct.unpack("f", struct.pack("f", v))[0]


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _interp(x: float, xs: list, ys: list) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    if xs[hi] == xs[lo]:
        return ys[hi]
    t = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + t * (ys[hi] - ys[lo])


def raw_score(model: dict, x: list):
    """Return (log-odds, per-feature contributions)."""
    lr = model["learning_rate"]
    contrib = [0.0] * len(x)
    xs = [_f32(v) for v in x]
    score = model["bias"]
    for feat, thr, left, right, val in model["trees"]:
        node = 0
        while left[node] != -1:
            fi = feat[node]
            nxt = left[node] if xs[fi] <= thr[node] else right[node]
            contrib[fi] += lr * (val[nxt] - val[node])
            node = nxt
    score += sum(contrib)
    return score, contrib


P_MIN, P_MAX = 0.02, 0.95  # sparse tail bins must never claim certainty


def calibrate(model: dict, p: float) -> float:
    iso = model["isotonic"]
    return min(max(_interp(p, iso["x"], iso["y"]), P_MIN), P_MAX)


def choose_action(p: float, value: float, costs: dict) -> dict:
    """Decision-theoretic action: pick the action with the lowest expected cost."""
    R = costs["return_cost"]
    margin = costs["margin_pct"] / 100.0 * value
    exp = {
        "ship": p * R,
        "confirm": costs["call_cost"] + p * (1 - costs["call_catch_rate"]) * R,
        "advance": p * costs["advance_residual_return"] * R
        + (1 - p) * costs["advance_abandon_rate"] * margin,
    }
    action = min(exp, key=exp.get)
    return {
        "action": action,
        "action_label": ACTIONS[action],
        "expected_cost": {k: round(v, 2) for k, v in exp.items()},
        "expected_saving": round(exp["ship"] - exp[action], 2),
    }


def _reasons(norm: dict, contrib: list, top: int = 4) -> list:
    groups: dict = {}
    for name, c in zip(FEATURE_NAMES, contrib):
        g = FEATURE_GROUP[name]
        groups[g] = groups.get(g, 0.0) + c
    out = []
    for g, c in sorted(groups.items(), key=lambda kv: -abs(kv[1]))[:top]:
        out.append({
            "factor": g,
            "label": GROUP_LABELS[g],
            "impact": round(c, 4),
            "direction": "increases risk" if c > 0 else "reduces risk",
            "detail": _detail(g, norm),
        })
    return out


def _detail(g: str, o: dict) -> str:
    if g == "city":
        return o["city"]
    if g == "order_value":
        return f"PKR {o['order_value']:,.0f} for {int(o['items_count'])} item(s)"
    if g == "items_count":
        return f"{int(o['items_count'])} item(s)"
    if g == "category":
        return o["category"].title()
    if g == "channel":
        return o["channel"].title()
    if g == "customer_history":
        if o["customer_prior_orders"] == 0:
            return "First order from this customer"
        return f"{int(o['customer_prior_returns'])} returns in {int(o['customer_prior_orders'])} past orders"
    if g == "account_age":
        return f"{int(o['account_age_days'])} days old"
    if g == "order_time":
        return f"Placed at {int(o['order_hour']):02d}:00" + (" (weekend)" if o["is_weekend"] else "")
    if g == "discount":
        return f"{o['discount_pct']:.0f}% discount"
    if g == "address":
        a = o["address"].strip()
        return f'"{a[:40]}"' if a else "No address given"
    if g == "phone_verified":
        return "Verified" if o["phone_verified"] else "Not verified"
    if g == "payment":
        return "Partial advance paid" if o["partial_advance"] else "Full COD"
    return ""


def risk_band(p: float) -> str:
    if p < 0.2:
        return "low"
    if p < 0.45:
        return "medium"
    return "high"


def predict_one(model: dict, order: dict, costs: dict, _collect: list | None = None) -> dict:
    norm = normalize(order)
    x = featurize(norm)
    if _collect is not None:
        _collect.append((norm, x))
    z, contrib = raw_score(model, x)
    p_raw = _sigmoid(z)
    p = calibrate(model, p_raw)
    decision = choose_action(p, norm["order_value"], costs)
    return {
        "order_id": norm["order_id"],
        "return_probability": round(p, 4),
        "risk_band": risk_band(p),
        **decision,
        "reasons": _reasons(norm, contrib),
    }


def merge_costs(user: dict | None) -> dict:
    costs = dict(DEFAULT_COSTS)
    for k, v in (user or {}).items():
        if k in costs:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                raise ValidationError(f"cost '{k}' must be a number")
            if fv < 0:
                raise ValidationError(f"cost '{k}' must be >= 0")
            costs[k] = fv
    for k in ("call_catch_rate", "advance_abandon_rate", "advance_residual_return"):
        if costs[k] > 1:
            raise ValidationError(f"'{k}' must be between 0 and 1")
    return costs


# --------------------------------------------------------------------------
# Production monitoring: Population Stability Index vs. the training data
# --------------------------------------------------------------------------
DRIFT_NUMERIC = ["order_value_log", "discount_pct", "order_hour", "prior_orders",
                 "account_age_days_log", "address_len"]
DRIFT_CATEGORICAL = ["city", "channel", "category"]
DRIFT_LABELS = {
    "order_value_log": "Order value", "discount_pct": "Discount", "order_hour": "Order hour",
    "prior_orders": "Customer past orders", "account_age_days_log": "Account age",
    "address_len": "Address length", "city": "City mix", "channel": "Channel mix",
    "category": "Category mix",
}
DRIFT_MIN_ORDERS = 50


def _psi(expected: list, actual: list) -> float:
    eps = 1e-4
    return sum((a - e) * math.log((a + eps) / (e + eps)) for e, a in zip(expected, actual))


def _drift_status(psi: float) -> str:
    return "stable" if psi < 0.1 else ("moderate" if psi < 0.25 else "significant")


def drift_report(model: dict, rows: list) -> dict:
    """Compare a batch against training distributions using PSI.
    PSI < 0.1 stable · 0.1-0.25 moderate shift · > 0.25 significant (retrain)."""
    ref = model.get("reference")
    n = len(rows)
    if not ref or n < DRIFT_MIN_ORDERS:
        return {"available": False, "reason": f"needs at least {DRIFT_MIN_ORDERS} valid orders", "n": n}
    feats = []
    for name in DRIFT_NUMERIC:
        r = ref["numeric"][name]
        fi = FEATURE_NAMES.index(name)
        counts = [0] * (len(r["edges"]) + 1)
        for _, x in rows:
            v, b = x[fi], 0
            while b < len(r["edges"]) and v >= r["edges"][b]:
                b += 1
            counts[b] += 1
        psi = _psi(r["props"], [c / n for c in counts])
        feats.append({"feature": name, "label": DRIFT_LABELS[name], "psi": round(psi, 4), "status": _drift_status(psi)})
    for name in DRIFT_CATEGORICAL:
        r = ref["categorical"][name]
        cats = sorted(set(r) | {norm[name] for norm, _ in rows})
        actual = {c: 0 for c in cats}
        for norm, _ in rows:
            actual[norm[name]] += 1
        psi = _psi([r.get(c, 0.0) for c in cats], [actual[c] / n for c in cats])
        feats.append({"feature": name, "label": DRIFT_LABELS[name], "psi": round(psi, 4), "status": _drift_status(psi)})
    feats.sort(key=lambda f: -f["psi"])
    worst = feats[0]["status"]
    return {
        "available": True, "n": n, "features": feats, "overall": worst,
        "advice": {
            "stable": "Incoming orders look like the training data. Predictions are reliable.",
            "moderate": "Some inputs have shifted. Predictions are usable; monitor the flagged features.",
            "significant": "Order mix differs strongly from the training data. Retrain on recent orders.",
        }[worst],
    }


def predict_batch(model: dict, orders: list, costs_in: dict | None = None) -> dict:
    costs = merge_costs(costs_in)
    results, errors, seen = [], [], []
    for i, o in enumerate(orders):
        try:
            r = predict_one(model, o, costs, seen)
            r["row"] = i
            results.append(r)
        except ValidationError as e:
            errors.append({"row": i, "error": str(e)})
    n = len(results)
    summary = {
        "orders_scored": n,
        "orders_rejected": len(errors),
        "expected_returns": round(sum(r["return_probability"] for r in results), 1),
        "by_action": {a: sum(1 for r in results if r["action"] == a) for a in ACTIONS},
        "by_band": {b: sum(1 for r in results if r["risk_band"] == b) for b in ("low", "medium", "high")},
        "expected_loss_ship_all": round(sum(r["expected_cost"]["ship"] for r in results), 0),
        "expected_saving": round(sum(r["expected_saving"] for r in results), 0),
    }
    return {"summary": summary, "results": results, "errors": errors, "costs": costs,
            "drift": drift_report(model, seen)}
