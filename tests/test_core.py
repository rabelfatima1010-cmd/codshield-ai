import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "api"))
import _core as core  # noqa: E402
from _http import handle_predict  # noqa: E402
from _model_data import MODEL  # noqa: E402

SAFE = {"order_id": "A", "city": "Islamabad", "order_value": 2500, "items_count": 1,
        "category": "home", "channel": "website", "customer_prior_orders": 12,
        "customer_prior_returns": 0, "account_age_days": 900, "order_hour": 14,
        "discount_pct": 0, "address": "House 21, Street 7, G-11/2, Islamabad",
        "phone_verified": True}
RISKY = {"order_id": "B", "city": "Other", "order_value": 18000, "items_count": 4,
         "category": "electronics", "channel": "social", "customer_prior_orders": 0,
         "customer_prior_returns": 0, "account_age_days": 0, "order_hour": 2,
         "discount_pct": 50, "address": "near masjid", "phone_verified": False}


def test_risk_ordering_and_actions():
    out = core.predict_batch(MODEL, [SAFE, RISKY])
    safe, risky = out["results"]
    assert safe["return_probability"] < 0.15 < 0.5 < risky["return_probability"]
    assert safe["action"] == "ship"
    assert risky["action"] in ("confirm", "advance")
    assert risky["reasons"] and risky["reasons"][0]["impact"] > 0


def test_contributions_sum_to_score():
    x = core.featurize(core.normalize(RISKY))
    z, contrib = core.raw_score(MODEL, x)
    assert abs(MODEL["bias"] + sum(contrib) - z) < 1e-9


def test_validation_errors_are_reported_per_row():
    out = core.predict_batch(MODEL, [SAFE, {"city": "Lahore"}, {**SAFE, "customer_prior_returns": 99}])
    assert out["summary"]["orders_scored"] == 1
    assert [e["row"] for e in out["errors"]] == [1, 2]


def test_http_layer():
    assert handle_predict(b"not json")[0] == 400
    assert handle_predict(json.dumps({"orders": []}).encode())[0] == 400
    assert handle_predict(json.dumps({"order": SAFE, "costs": {"return_cost": -1}}).encode())[0] == 400
    status, body = handle_predict(json.dumps({"order": RISKY, "costs": {"return_cost": 900}}).encode())
    assert status == 200 and body["costs"]["return_cost"] == 900


def test_drift_needs_minimum_batch():
    out = core.predict_batch(MODEL, [SAFE] * 10)
    assert out["drift"]["available"] is False


def test_drift_flags_shifted_batch_but_not_representative_one():
    import csv
    path = os.path.join(os.path.dirname(__file__), "..", "public", "sample_orders.csv")
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    normal = core.predict_batch(MODEL, rows)["drift"]
    assert normal["available"] and normal["overall"] in ("stable", "moderate")
    shifted = core.predict_batch(MODEL, [RISKY] * 100)["drift"]
    assert shifted["overall"] == "significant"
    assert shifted["features"][0]["psi"] > 0.25


def test_card_has_validation_artifacts():
    card = MODEL["card"]
    assert card["cross_validation"]["gbm"]["roc_auc_mean"] > 0.7
    assert card["gains"][-1]["returns_caught_pct"] == 100.0
    assert {"city", "channel", "category"} <= set(card["segments"])


def test_higher_return_cost_never_relaxes_action():
    rank = {"ship": 0, "confirm": 1, "advance": 2}
    lo = core.predict_batch(MODEL, [RISKY], {"return_cost": 300})["results"][0]["action"]
    hi = core.predict_batch(MODEL, [RISKY], {"return_cost": 1500})["results"][0]["action"]
    assert rank[hi] >= rank[lo]
