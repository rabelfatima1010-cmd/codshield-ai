"""Local dev server that mirrors the Vercel layout: static files from /public,
Python functions under /api. Run:  python dev_server.py  ->  http://localhost:8000"""
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "api"))
from _http import handle_model, handle_predict, send  # noqa: E402


class Dev(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=os.path.join(ROOT, "public"), **kw)

    def do_GET(self):
        if self.path.startswith("/api/model"):
            return send(self, *handle_model())
        return super().do_GET()

    def do_POST(self):
        if self.path.startswith("/api/predict"):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            return send(self, *handle_predict(body))
        send(self, 404, {"error": "not found"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"CODShield AI dev server -> http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Dev).serve_forever()
