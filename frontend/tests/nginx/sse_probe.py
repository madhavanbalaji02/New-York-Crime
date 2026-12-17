"""Reads a chat answer through nginx and reports when each event arrived.

Used by tests/nginx-image.sh: python3 tests/nginx/sse_probe.py <url>. The origin secret, if
any, comes from the environment (PROBE_ORIGIN_SECRET), never argv, and is never printed.
Prints: <status> <content-type> <tokens> <done 0|1> <first-event-seconds> <done-seconds>
"""

import os
import sys
import time
import urllib.request

url = sys.argv[1]
req = urllib.request.Request(
    url, data=b"{}", method="POST", headers={"Content-Type": "application/json"}
)
if os.environ.get("PROBE_ORIGIN_SECRET"):
    req.add_header("X-Origin-Secret", os.environ["PROBE_ORIGIN_SECRET"])
start = time.monotonic()
first = last = None
tokens = done = 0
with urllib.request.urlopen(req, timeout=30) as resp:
    ctype = resp.headers.get("Content-Type", "").split(";")[0]
    for raw in resp:  # yields each line as it arrives
        line = raw.decode().rstrip("\n")
        now = time.monotonic() - start
        if line.startswith("event: "):
            first = now if first is None else first
            last = now
            tokens += line == "event: token"
            done |= line == "event: done"
    print(
        resp.status, ctype, tokens, int(done), f"{first or 0:.3f}", f"{last or 0:.3f}"
    )
