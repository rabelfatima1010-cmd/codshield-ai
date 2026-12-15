"""POST /api/predict - score one or many COD orders (Vercel Python function)."""
import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(__file__))
from _http import handle_predict, send  # noqa: E402


class handler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        send(self, 204, {})

    def do_GET(self):
        send(self, 405, {"error": "use POST with {'order': {...}} or {'orders': [...]}"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        status, payload = handle_predict(self.rfile.read(length))
        send(self, status, payload)
