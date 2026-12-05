"""Receives pictures from the drive page and saves them as files, so views can be captured at full size without a
screen grab. In the page: __drive.shots('http://127.0.0.1:8897', [[name, {at, to, fov, aspect}], ...]).

  python3 drive/tools/recv.py <folder> [port=8897]
"""
import base64, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

OUT = sys.argv[1]; PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8897
os.makedirs(OUT, exist_ok=True)


class H(BaseHTTPRequestHandler):
    def _ok(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*"); self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def do_OPTIONS(self):
        self._ok()

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
        name = os.path.basename(self.path)                 # /save/<name>.png: only the file name is used
        if self.path.startswith("/save/") and name.endswith(".png") and "," in body:
            open(os.path.join(OUT, name), "wb").write(base64.b64decode(body.split(",", 1)[1]))
        self._ok()

    def log_message(self, *a):
        pass


HTTPServer(("127.0.0.1", PORT), H).serve_forever()
