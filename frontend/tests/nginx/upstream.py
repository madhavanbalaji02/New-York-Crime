"""Stand-in for the backend and chat containers in frontend/tests/nginx-image.sh.

The production frontend image proxies /api/ to nyc_crime_backend:8000 and /rag-api/ to
nyc_crime_rag:8000. The test starts this script under both names on a private Docker network,
so nginx can start and every proxied request stays on the test machine. It never contacts
production.

/rag-api/chat answers like the chat service: a text/event-stream whose events are sent with
pauses, so the test can check that nginx passes a stream through to the end. ?hold=N first
keeps the stream open N seconds, to fill nginx's limit on simultaneous streams.
"""

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # keep the test output to its own assertions
        pass

    def _json(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/api/") or self.path.startswith("/rag-api/"):
            # Answers with the path only: request headers (the origin secret) are never echoed.
            self._json(200, {"path": self.path, "stub": True})
        else:
            self._json(404, {"detail": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        url = urlsplit(self.path)
        if url.path != "/rag-api/chat":
            self._json(404, {"detail": "not found"})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        # ?hold=N keeps the stream open N seconds (up to 30): the test fills nginx's limit on
        # simultaneous answer streams with these to reach its 503.
        hold = min(float((parse_qs(url.query).get("hold") or ["0"])[0]), 30.0)
        if hold > 0:
            self.wfile.write(b": held\n\n")
            self.wfile.flush()
            time.sleep(hold)
        for i in range(3):
            self.wfile.write(f"event: token\ndata: {json.dumps({'i': i})}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.3)
        self.wfile.write(b'event: done\ndata: {"complete": true}\n\n')
        self.wfile.flush()
        self.close_connection = True


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
