#!/usr/bin/env python3
"""Serve the review dashboard for one analysed recording, on this computer only.

    .venv/bin/python server.py out/<name> [--port 8765]
"""
import argparse
import json
import mimetypes
import re
import subprocess
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
DASH = ROOT / "dashboard"
DATA_FILES = {"analysis.json", "peaks.bin", "spec.bin", "audio.m4a", "review.json"}
lock = threading.Lock()


def make_handler(out: Path):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def send_bytes(self, body, ctype, status=200, extra=None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def send_file(self, path: Path):
            if not path.is_file():
                return self.send_bytes(b"not found", "text/plain", 404)
            size = path.stat().st_size
            ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            if path.suffix == ".m4a":
                ctype = "audio/mp4"
            rng = self.headers.get("Range")
            m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
            if m:
                a = int(m.group(1)) if m.group(1) else size - int(m.group(2))
                b = int(m.group(2)) if m.group(1) and m.group(2) else size - 1
                b = min(b, size - 1)
                if a > b or a >= size:
                    return self.send_bytes(b"", ctype, 416, {"Content-Range": f"bytes */{size}"})
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
                length = b - a + 1
            else:
                self.send_response(200)
                a, length = 0, size
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command == "HEAD":
                return
            with open(path, "rb") as f:
                f.seek(a)
                left = length
                try:
                    while left > 0:
                        chunk = f.read(min(1 << 16, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            u = urlparse(self.path)
            p = u.path
            if p == "/":
                return self.send_file(DASH / "index.html")
            if p.startswith("/data/"):
                name = p[len("/data/"):]
                if name not in DATA_FILES:
                    return self.send_bytes(b"not found", "text/plain", 404)
                if name == "review.json" and not (out / name).exists():
                    return self.send_bytes(b"{}", "application/json")
                return self.send_file(out / name)
            if p == "/clip":
                return self.clip(parse_qs(u.query))
            f = (DASH / p.lstrip("/")).resolve()
            if DASH in f.parents and f.is_file():
                return self.send_file(f)
            self.send_bytes(b"not found", "text/plain", 404)

        def do_POST(self):
            if urlparse(self.path).path != "/review":
                return self.send_bytes(b"not found", "text/plain", 404)
            n = int(self.headers.get("Content-Length", 0))
            try:
                data = json.loads(self.rfile.read(n))
                assert isinstance(data, dict)
            except Exception:
                return self.send_bytes(b"bad json", "text/plain", 400)
            with lock:
                tmp = out / "review.json.tmp"
                tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
                tmp.replace(out / "review.json")
            self.send_bytes(b'{"ok":true}', "application/json")

        def clip(self, q):
            """Cut [start, end] seconds as WAV — from the original file when it is still there."""
            try:
                start = max(0.0, float(q["start"][0]))
                end = float(q["end"][0])
                assert 0 < end - start <= 1800
            except Exception:
                return self.send_bytes(b"bad range", "text/plain", 400)
            meta = json.loads((out / "analysis.json").read_text())["meta"]
            src = Path(meta["path"])
            if src.exists():  # original file: shift by where the analysed range starts
                off = meta.get("source_offset", 0)
                start, end = start + off, end + off
            else:
                src = out / "audio.m4a"
            name = re.sub(r"[^\w\-.]", "_", q.get("name", ["clip"])[0])[:80] + ".wav"
            r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.2f}", "-to", f"{end:.2f}",
                                "-i", str(src), "-vn", "-c:a", "pcm_s16le", "-f", "wav", "-"],
                               capture_output=True)
            if r.returncode:
                return self.send_bytes(r.stderr or b"ffmpeg failed", "text/plain", 500)
            self.send_bytes(r.stdout, "audio/wav", extra={"Content-Disposition": f'attachment; filename="{name}"'})

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path, help="folder written by analyze.py")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    out = args.out.expanduser().resolve()
    if not (out / "analysis.json").exists():
        raise SystemExit(f"No analysis.json in {out} — run analyze.py first.")
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(out))
    url = f"http://localhost:{args.port}/"
    print(f"Dashboard: {url}   (Ctrl+C to stop; only reachable from this computer)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
