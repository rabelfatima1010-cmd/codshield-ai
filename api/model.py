"""GET /api/model - model card: metrics, calibration, importance, business impact."""
import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(__file__))
from _http import handle_model, send  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        status, payload = handle_model()
        send(self, status, payload)
