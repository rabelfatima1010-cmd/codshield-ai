"""Shared request handling for the Vercel functions and the local dev server."""
import json

from _core import ValidationError, predict_batch
from _model_data import MODEL

MAX_ORDERS = 2000
MAX_BODY = 2_000_000  # bytes


def handle_predict(body: bytes):
    """Return (status, payload)."""
    if len(body) > MAX_BODY:
        return 413, {"error": "request body too large"}
    try:
        data = json.loads(body or b"{}")
    except json.JSONDecodeError:
        return 400, {"error": "body must be valid JSON"}
    if not isinstance(data, dict):
        return 400, {"error": "body must be a JSON object"}
    if "orders" in data:
        orders = data["orders"]
    elif "order" in data:
        orders = [data["order"]]
    else:
        return 400, {"error": "send {'order': {...}} or {'orders': [...]}"}
    if not isinstance(orders, list) or not orders:
        return 400, {"error": "'orders' must be a non-empty list"}
    if len(orders) > MAX_ORDERS:
        return 413, {"error": f"max {MAX_ORDERS} orders per request"}
    costs = data.get("costs") or {}
    if not isinstance(costs, dict):
        return 400, {"error": "'costs' must be an object"}
    try:
        out = predict_batch(MODEL, orders, costs)
    except ValidationError as e:
        return 400, {"error": str(e)}
    out["model_version"] = MODEL["card"]["version"]
    return 200, out


def handle_model():
    return 200, MODEL["card"]


def send(handler, status: int, payload: dict):
    raw = json.dumps(payload).encode()
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type")
    handler.end_headers()
    handler.wfile.write(raw)
