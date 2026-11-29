#!/usr/bin/env python3
"""Assisted cleanup editor for the printable heightfield.

Serves web/clean/ and the grid images of work/<chunk>/08_print. You paint:
  red   = delete these cells (floaters, the street lights' glare blobs, ...)
  blue  = flatten to the local ground (parked cars, ghost walls)
  green = keep as-is
"Save & rebuild" writes edits.png and re-runs printable.build with it.
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web" / "clean"


def make_handler(chunk_dir: Path, build_kwargs: dict):
    out_dir = chunk_dir / "08_print"

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(WEB), **kw)

        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlparse(self.path).path
            if path.startswith("/grid/"):
                name = Path(path).name
                f = out_dir / name
                if name in {"grid_color.png", "grid_height.png", "edits.png", "preview_top.png"} and f.exists():
                    return self._send(200, f.read_bytes(), "image/png")
                if name in {"grid_meta.json", "print_info.json"} and f.exists():
                    return self._send(200, f.read_bytes(), "application/json")
                return self._send(404, b"{}", "application/json")
            return super().do_GET()

        def do_POST(self):
            path = urlparse(self.path).path
            if path != "/api/edits":
                return self._send(404, b"{}", "application/json")
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            png = data.get("png", "")
            if png.startswith("data:image/png;base64,"):
                (out_dir / "edits.png").write_bytes(base64.b64decode(png.split(",", 1)[1]))
            try:
                import printable
                kw = dict(build_kwargs)
                pf = out_dir / "print_params.json"
                if pf.exists():  # rebuild with the same settings the grid was made with
                    saved = json.loads(pf.read_text(encoding="utf-8"))
                    if saved.get("cloud"):
                        saved["cloud"] = Path(saved["cloud"])
                    else:
                        saved.pop("cloud", None)
                    kw = {**saved, **kw}
                info = printable.build(chunk_dir, edits=out_dir / "edits.png", **kw)
                return self._send(200, json.dumps(info).encode(), "application/json")
            except Exception as exc:  # noqa: BLE001
                return self._send(500, json.dumps({"error": str(exc)}).encode(), "application/json")

    return Handler


def serve(chunk_dir: Path, port: int = 8767, open_browser: bool = True, **build_kwargs) -> None:
    if not (chunk_dir / "08_print" / "grid_meta.json").exists():
        import printable
        printable.build(chunk_dir, **build_kwargs)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(chunk_dir, build_kwargs))
    url = f"http://127.0.0.1:{port}/"
    print(f"Cleanup editor: {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", nargs="?", default="work/chunk_01", type=Path)
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    serve(args.chunk, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
