#!/usr/bin/env python3
"""Local visual sync + range editor for TeslaCam clips.

Serves web/sync/ over HTTP (so video proxies are not blocked by file:// CORS),
saves work/00_ingest/sync.json, and can estimate inter-camera offsets by
cross-correlating motion-energy signals (there is no audio on TeslaCam).
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent


def _ffmpeg() -> str:
    from pipeline import ffmpeg_bin
    return str(ffmpeg_bin())


def make_proxies(clips: dict[str, Path], dest: Path, width: int = 640, fps: int = 8) -> dict[str, Path]:
    """Build small H.264 proxies so Chrome can play HEVC TeslaCam files."""
    import subprocess
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    for cam, src in clips.items():
        proxy = dest / f"{cam}.mp4"
        if proxy.exists() and proxy.stat().st_size > 1000:
            out[cam] = proxy
            continue
        cmd = [
            _ffmpeg(), "-y", "-i", str(src),
            "-vf", f"fps={fps},scale={width}:-2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "28",
            "-an", str(proxy),
        ]
        subprocess.run(cmd, check=True)
        out[cam] = proxy
    return out


def motion_energy(proxy: Path, fps: int = 8) -> list[float]:
    """Mean absolute frame difference — a 1-D motion signal."""
    import subprocess
    import struct
    w, h = 160, 90
    cmd = [
        _ffmpeg(), "-v", "error", "-i", str(proxy),
        "-vf", f"fps={fps},scale={w}:{h},format=gray",
        "-f", "rawvideo", "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    frame = w * h
    n = len(raw) // frame
    energy = []
    prev = None
    for i in range(n):
        buf = raw[i * frame:(i + 1) * frame]
        if prev is None:
            energy.append(0.0)
        else:
            s = 0
            for a, b in zip(prev, buf):
                s += abs(a - b)
            energy.append(s / frame)
        prev = buf
    return energy


def cross_correlate(master: list[float], other: list[float], max_lag: int) -> int:
    """Return lag (other shifted later when positive) that best matches master."""
    best_lag, best_score = 0, float("-inf")
    for lag in range(-max_lag, max_lag + 1):
        acc, n = 0.0, 0
        for i, m in enumerate(master):
            j = i + lag
            if 0 <= j < len(other):
                acc += m * other[j]
                n += 1
        if n:
            score = acc / n
            if score > best_score:
                best_score, best_lag = score, lag
    return best_lag


def auto_offsets(proxies: dict[str, Path], master: str = "front", fps: int = 8, window_s: float = 0.5) -> dict:
    if master not in proxies:
        master = next(iter(proxies))
    signals = {cam: motion_energy(path, fps=fps) for cam, path in proxies.items()}
    max_lag = max(1, int(window_s * fps))
    offsets = {}
    confidence = {}
    for cam, sig in signals.items():
        if cam == master:
            offsets[cam] = 0
            confidence[cam] = "master"
            continue
        lag, best, at_zero = _correlate_with_scores(signals[master], sig, max_lag)
        ratio = (best / at_zero) if at_zero else 0.0
        # Night footage and side cameras often have a flat score curve.
        # If the peak is barely better than lag 0, or it sits on the window
        # edge, keep 0 and tell the user to nudge by eye.
        at_edge = abs(lag) >= max_lag
        if at_edge or ratio < 1.15:
            offsets[cam] = 0
            confidence[cam] = f"low (ratio={ratio:.3f}{' edge' if at_edge else ''}); kept 0, verify visually"
        else:
            offsets[cam] = int(round(lag * (1000.0 / fps)))
            confidence[cam] = f"ok (ratio={ratio:.3f}, {offsets[cam]:+d} ms)"
    return {
        "offsets": offsets,
        "confidence": confidence,
        "master": master,
        "note": (
            "Auto-assist used motion-energy cross-correlation (no audio on TeslaCam). "
            "Published HW4 measurements are typically under one frame (~8.7 ms). "
            "Please verify visually — dropped frames and variable frame rate can look like bigger offsets. "
            "Low-confidence peaks (flat scores or window-edge hits) are left at 0."
        ),
    }


def _correlate_with_scores(master: list[float], other: list[float], max_lag: int) -> tuple[int, float, float]:
    """Return (best_lag, best_score, score_at_zero)."""
    best_lag, best_score = 0, float("-inf")
    at_zero = 0.0
    for lag in range(-max_lag, max_lag + 1):
        acc, n = 0.0, 0
        for i, m in enumerate(master):
            j = i + lag
            if 0 <= j < len(other):
                acc += m * other[j]
                n += 1
        if n:
            score = acc / n
            if lag == 0:
                at_zero = score
            if score > best_score:
                best_score, best_lag = score, lag
    return best_lag, best_score, at_zero


class SyncHandler(SimpleHTTPRequestHandler):
    # Set on the class before serving.
    context: dict = {}

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            self._json(200, self.context["state"])
            return
        if parsed.path.startswith("/proxies/"):
            name = Path(parsed.path).name
            path = Path(self.context["proxy_dir"]) / name
            if path.is_file():
                return self._file(path, "video/mp4")
            self.send_error(404)
            return
        return super().do_GET()

    def _file(self, path: Path, content_type: str) -> None:
        data = path.read_bytes()
        # Support Range so the <video> element can seek.
        rng = self.headers.get("Range")
        start, end = 0, len(data) - 1
        code = 200
        if rng and rng.startswith("bytes="):
            spec = rng.split("=", 1)[1]
            lo, _, hi = spec.partition("-")
            start = int(lo) if lo else 0
            end = int(hi) if hi else end
            code = 206
        chunk = data[start:end + 1]
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(chunk)))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.end_headers()
        self.wfile.write(chunk)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b"{}"
        parsed = urlparse(self.path)
        if parsed.path == "/api/sync":
            data = json.loads(body.decode("utf-8") or "{}")
            path: Path = self.context["sync_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            existing = {}
            if path.exists():
                existing = json.loads(path.read_text(encoding="utf-8"))
            existing.update(data)
            existing["saved"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
            self.context["state"]["in_ms"] = data.get("in_ms", 0)
            self.context["state"]["out_ms"] = data.get("out_ms")
            for cam, info in (data.get("cameras") or {}).items():
                if cam in self.context["state"]["cameras"]:
                    self.context["state"]["cameras"][cam]["offset_ms"] = info.get("offset_ms", 0)
            self._json(200, {"ok": True, "path": str(path)})
            return
        if parsed.path == "/api/auto":
            try:
                result = auto_offsets(self.context["proxies"])
                self._json(200, result)
            except Exception as exc:  # noqa: BLE001
                self._json(500, {"error": str(exc)})
            return
        self._json(404, {"error": "unknown endpoint"})

    def _json(self, code: int, payload: dict) -> None:
        blob = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        self.end_headers()
        self.wfile.write(blob)


def serve_sync(state: dict, proxies: dict, sync_path: Path, port: int = 8765) -> None:
    web_dir = ROOT / "web" / "sync"
    proxy_dir = next(iter(proxies.values())).parent if proxies else Path(".")
    SyncHandler.context = {"state": state, "proxies": proxies, "sync_path": sync_path, "proxy_dir": proxy_dir}
    handler = lambda *a, **k: SyncHandler(*a, directory=str(web_dir), **k)  # noqa: E731
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Sync editor at {url}")
    print("Save offsets and the in/out range in the page, then close this window or press Ctrl+C.")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def serve_folder(directory: Path, port: int = 8766, page: str = "index.html") -> None:
    handler = lambda *a, **k: SimpleHTTPRequestHandler(*a, directory=str(directory), **k)  # noqa: E731
    httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
    url = f"http://127.0.0.1:{port}/{page}"
    print(f"Serving {directory} at {url}")
    print("Press Ctrl+C to stop.")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Tesla-splat sync editor")
    parser.add_argument("--state", type=Path, required=True, help="JSON state written by the pipeline")
    parser.add_argument("--sync-path", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    state = json.loads(args.state.read_text(encoding="utf-8"))
    proxies = {cam: Path(info["proxy_path"]) for cam, info in state["cameras"].items() if info.get("proxy_path")}
    serve_sync(state, proxies, args.sync_path, port=args.port)


if __name__ == "__main__":
    main()
