#!/usr/bin/env python3
"""Static file server for the GPU-vs-CPU bench pages plus a /result sink.

Usage:
    python3 bench/gpu-vs-cpu/server.py [repo-root]   # default: cwd
    PORT=8000 python3 bench/gpu-vs-cpu/server.py

On the phone (over USB/TCP adb):
    adb reverse tcp:8000 tcp:8000
    # open http://localhost:8000/bench/gpu-vs-cpu/matching.html

`localhost` counts as a secure context, so WebGPU and getUserMedia work
without HTTPS. Benchmark pages POST JSON to /result; every request is
appended as one line to bench/gpu-vs-cpu/results/<timestamp>.jsonl.
"""
import json
import os
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.getcwd())
OUT = os.path.join(ROOT, "bench", "gpu-vs-cpu", "results")
os.makedirs(OUT, exist_ok=True)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def translate_path(self, path):
        resolved = super().translate_path(path)
        # The SDK dist is built for bundlers: its ESM imports are
        # extensionless ("./events") or point at emitted JS for a .ts source
        # ("./matcher.wgsl"). Browsers need the real file name, so fall back
        # to <path>.js when the requested path does not exist.
        if not os.path.exists(resolved) and os.path.exists(resolved + ".js"):
            return resolved + ".js"
        return resolved

    def do_POST(self):
        if self.path != "/result":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("content-length", 0))
            body = self.rfile.read(length)
            json.loads(body)  # validate
        except Exception:
            self.send_error(400, "invalid json")
            return
        path = os.path.join(OUT, time.strftime("%Y%m%d-%H%M%S") + ".jsonl")
        with open(path, "ab") as f:
            f.write(body + b"\n")
        self.send_response(204)
        self.end_headers()
        print(f"[result] {len(body)} bytes -> {path}", flush=True)

    def log_message(self, fmt, *args):
        print("%s - %s" % (self.address_string(), fmt % args), flush=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"serving {ROOT} on http://0.0.0.0:{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
