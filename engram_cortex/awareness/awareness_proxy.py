#!/usr/bin/env python3
"""Awareness proxy — drop-in retrieval-augmented endpoint in front of a local model.

Listens on --port (default 8085), forwards to --upstream (default
http://127.0.0.1:8080), and injects the awareness context (registry digest +
per-question document retrieval) into the system message of chat/completions
requests. Clients opt in by pointing their base URL at the proxy. All other
endpoints pass through unchanged. Streaming (SSE) responses pass through
untouched — injection is on the request, not the response.

Run: python -m engram_cortex.awareness.awareness_proxy [--port 8085] [--upstream URL]
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .awareness import build_context

UPSTREAM = os.environ.get("AWARENESS_UPSTREAM", "http://127.0.0.1:8080")


def inject(body_bytes):
    """Add awareness context to the system message of a chat request body."""
    try:
        req = json.loads(body_bytes)
    except Exception:
        return body_bytes
    msgs = req.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return body_bytes
    query = ""
    for m in reversed(msgs):
        if m.get("role") == "user":
            c = m.get("content")
            query = c if isinstance(c, str) else json.dumps(c)
            break
    ctx = build_context(query or "platform structure")
    if msgs[0].get("role") == "system":
        msgs[0]["content"] = (msgs[0].get("content") or "") + "\n\n" + ctx
    else:
        msgs.insert(0, {"role": "system", "content": ctx})
    req["messages"] = msgs
    return json.dumps(req).encode()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _forward(self, method):
        length = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(length) if length else b""
        if method == "POST" and "chat/completions" in self.path:
            body = inject(body)
        req = urllib.request.Request(UPSTREAM + self.path,
                                     data=body if method == "POST" else None, method=method)
        for h in ("Content-Type", "Accept", "Authorization"):
            if self.headers.get(h):
                req.add_header(h, self.headers[h])
        try:
            resp = urllib.request.urlopen(req, timeout=180)
        except urllib.error.HTTPError as e:
            resp = e
        except Exception as e:
            self.send_response(502)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(f"upstream error: {e}".encode())
            return
        self.send_response(resp.status if hasattr(resp, "status") else resp.code)
        self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            while True:
                chunk = resp.read(8192)
                if not chunk:
                    break
                self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except Exception:
            pass
        finally:
            resp.close()

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")


def main():
    global UPSTREAM
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8085)
    ap.add_argument("--upstream", default=UPSTREAM)
    args = ap.parse_args()
    UPSTREAM = args.upstream
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"awareness proxy :{args.port} -> {UPSTREAM} (registry + doc retrieval injection)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()