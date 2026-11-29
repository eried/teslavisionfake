#!/usr/bin/env python3
"""Sync Tesla viewer exports using the burned-in HUD indicator strip.

App / viewer exports carry the same telemetry bar at the bottom of every
camera (gear, blinker arrows, speed, autopilot and other icons). Each change in that bar
(speed digit change, blinker on/off, icon on/off) is the same vehicle event, so
it gives a hard timing constraint between two cameras:

    master_time = camera_time + offset_ms

An event seen between frames [a0, a1] on the master and [b0, b1] on a camera
constrains offset to [a0 - b1, a1 - b0]. We find a rough offset by brute-force
signal matching, pair up events, fit a robust (Huber) constant offset, and clip
it to the range where every paired interval is satisfied.

USB TeslaCam originals have no HUD; this module then reports "no HUD" and the
pipeline falls back to the manual editor / motion-energy assist.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger("hud_sync")

# HUD regions as fractions of (frame width, HUD bar height), measured on a
# 736x528 export with a ~60 px bar. Scale-free so other export sizes work.
# (x0, x1, y0, y1) with y measured from the top of the bar.
REGIONS = {
    "speed": (0.430, 0.575, 0.15, 0.80),
    "blink_left": (0.380, 0.430, 0.15, 0.80),
    "blink_right": (0.585, 0.635, 0.15, 0.80),
    "icon_l1": (0.025, 0.090, 0.10, 0.85),
    "icon_l2": (0.100, 0.170, 0.10, 0.85),
    "icon_r1": (0.815, 0.885, 0.10, 0.85),
    "icon_r2": (0.890, 0.960, 0.10, 0.85),
}
TOGGLES = ["blink_left", "blink_right", "icon_l1", "icon_l2", "icon_r1", "icon_r2"]
SPEED_SIZE = (96, 24)  # downsampled speed patch (w, h)


def _ffmpeg() -> str:
    try:
        from pipeline import ffmpeg_bin
        return str(ffmpeg_bin())
    except Exception:
        return "ffmpeg"


def _ffprobe() -> str:
    try:
        from pipeline import ffprobe_bin
        return str(ffprobe_bin())
    except Exception:
        return "ffprobe"


def detect_hud_height(video: Path) -> int:
    """Height in px of a dark full-width bar at the bottom, or 0."""
    cmd = [_ffmpeg(), "-v", "error", "-ss", "1", "-i", str(video), "-frames:v", "1",
           "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
    w, h = probe_size(video)
    raw = subprocess.check_output(cmd)
    img = np.frombuffer(raw[: w * h], np.uint8).reshape(h, w).astype(np.float32)
    rows = img.mean(axis=1)
    # Walk up from the bottom while rows are dark (HUD background ~0-10).
    # Icons/text make some rows brighter, so use the row's 30th percentile.
    p30 = np.percentile(img, 30, axis=1)
    height = 0
    for y in range(h - 1, h // 2, -1):
        if p30[y] < 14 and rows[y] < 60:
            height += 1
        else:
            break
    return height if height >= 24 else 0


def probe_size(video: Path) -> tuple[int, int]:
    out = subprocess.check_output([
        _ffprobe(), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video)])
    w, h = out.decode().strip().split(",")[:2]
    return int(w), int(h)


def frame_times(video: Path) -> np.ndarray:
    """Presentation timestamps (ms) of every decoded frame, in display order."""
    out = subprocess.check_output([
        _ffprobe(), "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(video)])
    ts = [float(x) for x in out.decode().split() if x.strip() not in ("", "N/A")]
    return np.array(sorted(ts)) * 1000.0


@dataclass
class HudTrack:
    cam: str
    t_ms: np.ndarray            # (N,)
    speed: np.ndarray           # (N, D) float32 in 0..1
    toggles: np.ndarray         # (N, K) float32 brightness
    toggle_on: np.ndarray       # (N, K) bool


def read_track(cam: str, video: Path, hud_px: int) -> HudTrack:
    import re
    import cv2
    w, h = probe_size(video)
    hud_px -= hud_px % 2          # yuv420: crops snap to even rows
    bar_y = h - hud_px
    # showinfo prints each output frame's PTS in the same pass, so frames and
    # timestamps cannot drift apart (ffprobe and the decoder disagree on VFR files).
    cmd = [_ffmpeg(), "-v", "info", "-nostats", "-i", str(video), "-fps_mode", "passthrough",
           "-vf", f"crop={w}:{hud_px}:0:{bar_y},showinfo", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw = proc.stdout
    times = np.array([float(x) for x in re.findall(rb"pts_time:\s*([-0-9.]+)", proc.stderr)]) * 1000.0
    fsz = w * hud_px * 3
    n = len(raw) // fsz
    frames = np.frombuffer(raw[: n * fsz], np.uint8).reshape(n, hud_px, w, 3)
    if len(times) != n:
        LOGGER.warning("%s: %d frames but %d timestamps; trimming", cam, n, len(times))
        m = min(len(times), n)
        times, frames = times[:m], frames[:m]

    def box(name):
        x0, x1, y0, y1 = REGIONS[name]
        return (slice(int(y0 * hud_px), int(y1 * hud_px)), slice(int(x0 * w), int(x1 * w)))

    sy, sx = box("speed")
    speed = np.stack([
        cv2.resize(f[sy, sx].min(axis=2), SPEED_SIZE, interpolation=cv2.INTER_AREA).ravel()
        for f in frames]).astype(np.float32) / 255.0
    # Indicator "on" = coloured (green blinker, blue autopilot, red brake...):
    # chroma = max channel - min channel, averaged over the icon box.
    tog = np.stack([
        (lambda c: (c.max(axis=3).astype(np.int16) - c.min(axis=3)).reshape(len(frames), -1).mean(axis=1))(
            frames[:, box(k)[0], box(k)[1]])
        for k in TOGGLES], axis=1).astype(np.float32)
    on = np.zeros_like(tog, dtype=bool)
    for k in range(tog.shape[1]):
        lo, hi = np.percentile(tog[:, k], 2), np.percentile(tog[:, k], 98)
        if hi - lo > 8:  # this indicator actually changes in the clip
            on[:, k] = tog[:, k] > (lo + hi) / 2
    return HudTrack(cam, times, speed, tog, on)


# ---------------------------------------------------------------------------
# Speed read-out (km/h) from the HUD digits


DIGITS_NPZ = Path(__file__).resolve().parent / "masks" / "hud_digits.npz"


def read_speed(video: Path, hud_px: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (t_ms, km/h) from the speed text. NaN where it cannot be read.

    Digits are matched against templates in masks/hud_digits.npz (Tesla app
    font, 8x14 normalised glyphs). Glyphs are the connected components left of
    the gap before "KM/H".
    """
    import re
    import cv2
    data = np.load(DIGITS_NPZ)
    tmpl, labels = data["templates"], data["labels"]
    gw, gh = (int(v) for v in data["size"])
    w, h = probe_size(video)
    hp = hud_px - hud_px % 2
    proc = subprocess.run([_ffmpeg(), "-v", "info", "-nostats", "-i", str(video), "-fps_mode", "passthrough",
                           "-vf", f"crop={w}:{hp}:0:{h - hp},showinfo", "-f", "rawvideo", "-pix_fmt", "gray",
                           "pipe:1"], capture_output=True, check=True)
    times = np.array([float(x) for x in re.findall(rb"pts_time:\s*([-0-9.]+)", proc.stderr)]) * 1000.0
    n = min(len(proc.stdout) // (w * hp), len(times))
    frames = np.frombuffer(proc.stdout[: n * w * hp], np.uint8).reshape(n, hp, w)
    x0, x1 = int(REGIONS["speed"][0] * w), int(REGIONS["speed"][1] * w)
    y0, y1 = int(0.13 * hp), int(0.87 * hp)
    min_h = max(6, int(0.22 * hp))
    out = np.full(n, np.nan)
    for i in range(n):
        p = frames[i, y0:y1, x0:x1]
        _, _, st, _ = cv2.connectedComponentsWithStats((p > 140).astype(np.uint8))
        comps = sorted([s for s in st[1:] if s[3] >= min_h], key=lambda s: s[0])
        if not comps:
            continue
        digs = [comps[0]]
        gap = max(3, int(0.09 * hp))
        for s in comps[1:]:
            if s[0] - (digs[-1][0] + digs[-1][2]) > gap:
                break
            digs.append(s)
        if not 1 <= len(digs) <= 3:
            continue
        val, ok = 0, True
        for x, y, ww, hh, _a in digs:
            g = cv2.resize(p[y:y + hh, x:x + ww], (gw, gh)).ravel().astype(np.float32) / 255
            d = ((tmpl - g) ** 2).mean(axis=1)
            j = int(np.argmin(d))
            if d[j] > 0.05:
                ok = False
                break
            val = val * 10 + int(labels[j])
        if ok:
            out[i] = val
    return times[:n], out


# ---------------------------------------------------------------------------
# Events


@dataclass
class Event:
    kind: str            # "speed" or a toggle name
    t0: float            # last PTS of the old state
    t1: float            # first PTS of the new state
    before: np.ndarray   # signature of the old state
    after: np.ndarray    # signature of the new state


def _runs(keys: list) -> list[tuple[int, int]]:
    runs, s = [], 0
    for i in range(1, len(keys) + 1):
        if i == len(keys) or keys[i] != keys[s]:
            runs.append((s, i - 1))
            s = i
    return runs


def speed_events(tr: HudTrack, min_run: int = 2) -> list[Event]:
    """Stable speed-text runs; transient (blended) frames are skipped."""
    sp = tr.speed
    # Label each frame by clustering consecutive near-identical patches.
    # Share of pixels that changed clearly: robust to compression noise.
    diff = (np.abs(np.diff(sp, axis=0)) > 0.3).mean(axis=1)
    thr = max(0.01, float(np.percentile(diff, 50)) * 4)
    labels = [0]
    for d in diff:
        labels.append(labels[-1] + (1 if d > thr else 0))
    runs = [r for r in _runs(labels) if r[1] - r[0] + 1 >= min_run]
    out = []
    for (a0, a1), (b0, b1) in zip(runs, runs[1:]):
        before = sp[a0:a1 + 1].mean(axis=0)
        after = sp[b0:b1 + 1].mean(axis=0)
        if (np.abs(before - after) > 0.3).mean() < thr:  # same text, flicker
            continue
        out.append(Event("speed", tr.t_ms[a1], tr.t_ms[b0], before, after))
    return out


def toggle_events(tr: HudTrack, min_run: int = 2) -> list[Event]:
    out = []
    for k, name in enumerate(TOGGLES):
        col = tr.toggle_on[:, k]
        if col.all() or not col.any():
            continue
        runs = [r for r in _runs(list(col)) if r[1] - r[0] + 1 >= min_run]
        for (a0, a1), (b0, b1) in zip(runs, runs[1:]):
            if col[a0] == col[b0]:
                continue
            out.append(Event(name, tr.t_ms[a1], tr.t_ms[b0],
                             np.array([float(col[a0])]), np.array([float(col[b0])])))
    return out


def all_events(tr: HudTrack) -> list[Event]:
    return speed_events(tr) + toggle_events(tr)


# ---------------------------------------------------------------------------
# Offset estimation


def _resample(tr: HudTrack, grid: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(tr.t_ms, grid, side="right") - 1
    idx = np.clip(idx, 0, len(tr.t_ms) - 1)
    feats = np.concatenate([tr.speed, tr.toggle_on.astype(np.float32) * 0.5], axis=1)
    return feats[idx]


def rough_offset(master: HudTrack, cam: HudTrack, max_ms: float = 2000, step: float = 5) -> float:
    """Brute force: offset minimising mean HUD difference over the overlap."""
    grid = np.arange(master.t_ms[0], master.t_ms[-1], 20.0)
    fm = _resample(master, grid)
    best, best_o = np.inf, 0.0
    for o in np.arange(-max_ms, max_ms + step, step):
        t = grid - o
        ok = (t >= cam.t_ms[0]) & (t <= cam.t_ms[-1])
        if ok.sum() < len(grid) * 0.5:
            continue
        fc = _resample(cam, t[ok])
        cost = np.abs(fm[ok] - fc).mean()
        if cost < best:
            best, best_o = cost, o
    return float(best_o)


def pair_events(em: list[Event], ec: list[Event], rough: float, tol: float = 150) -> list[tuple[Event, Event]]:
    pairs = []
    used = set()
    for a in em:
        cands = []
        for j, b in enumerate(ec):
            if j in used or b.kind != a.kind:
                continue
            dt = abs((a.t0 + a.t1) / 2 - ((b.t0 + b.t1) / 2 + rough))
            if dt > tol:
                continue
            sig = (np.abs(a.after - b.after) > 0.3).mean() + (np.abs(a.before - b.before) > 0.3).mean()
            if a.kind == "speed" and sig > 0.08:
                continue
            if a.kind != "speed" and sig > 0:
                continue
            cands.append((dt, sig, j))
        if cands:
            _, _, j = min(cands)
            used.add(j)
            pairs.append((a, ec[j]))
    return pairs


def fit_offset(pairs: list[tuple[Event, Event]], k: float = 20.0) -> dict:
    lo = np.array([a.t0 - b.t1 for a, b in pairs])
    hi = np.array([a.t1 - b.t0 for a, b in pairs])
    mid = (lo + hi) / 2
    # Huber M-estimate of a constant on interval midpoints.
    o = float(np.median(mid))
    for _ in range(50):
        r = mid - o
        wts = np.where(np.abs(r) <= k, 1.0, k / np.maximum(np.abs(r), 1e-9))
        o_new = float((wts * mid).sum() / wts.sum())
        if abs(o_new - o) < 1e-3:
            break
        o = o_new
    feas_lo, feas_hi = float(lo.max()), float(hi.min())
    satisfied = int(((o >= lo) & (o <= hi)).sum())
    if feas_lo <= feas_hi:
        o_final = min(max(o, feas_lo), feas_hi)
        feasible = [round(feas_lo, 1), round(feas_hi, 1)]
    else:
        # Some events conflict (a mis-pair or a dropped frame). Keep the
        # Huber estimate; report the most-satisfied window instead.
        o_final = o
        feasible = None
    r = mid - o_final
    # Drift check: does a scale term help?
    tc = np.array([(b.t0 + b.t1) / 2 for _, b in pairs])
    drift = None
    if len(pairs) >= 6 and np.ptp(tc) > 0:
        A = np.stack([np.ones_like(tc), tc - tc.mean()], axis=1)
        coef, *_ = np.linalg.lstsq(A, mid, rcond=None)
        resid = mid - A @ coef
        se = np.sqrt((resid ** 2).sum() / max(1, len(tc) - 2) / ((tc - tc.mean()) ** 2).sum())
        drift = {"ms_over_clip": round(float(coef[1] * np.ptp(tc)), 1),
                 "sigma": round(float(abs(coef[1]) / se), 1) if se > 0 else None}
    return {
        "offset_ms": round(o_final, 1),
        "offset_huber_ms": round(o, 2),
        "n": len(pairs),
        "n_speed": sum(1 for a, _ in pairs if a.kind == "speed"),
        "n_toggle": sum(1 for a, _ in pairs if a.kind != "speed"),
        "intervals_satisfied": f"{satisfied}/{len(pairs)}",
        "feasible_range_ms": feasible,
        "resid_rms_ms": round(float(np.sqrt((r ** 2).mean())), 1),
        "resid_max_ms": round(float(np.abs(r).max()), 1),
        "drift": drift,
    }


def estimate(clips: dict[str, Path], master: str = "front") -> dict:
    """Return {"hud_px", "offsets": {cam: ms}, "fit": {...}} or {"hud_px": 0}."""
    if master not in clips:
        master = next(iter(clips))
    heights = {cam: detect_hud_height(p) for cam, p in clips.items()}
    LOGGER.info("HUD bar heights: %s", heights)
    if min(heights.values()) == 0:
        return {"hud_px": 0, "heights": heights}
    # Use the smallest bar height so every crop stays inside the bar.
    hud = min(heights.values())
    tracks = {cam: read_track(cam, p, hud) for cam, p in clips.items()}
    events = {cam: all_events(tr) for cam, tr in tracks.items()}
    for cam, ev in events.items():
        kinds = {}
        for e in ev:
            kinds[e.kind] = kinds.get(e.kind, 0) + 1
        LOGGER.info("  %-15s %4d frames, events %s", cam, len(tracks[cam].t_ms), kinds)
    offsets, fits = {master: 0.0}, {}
    for cam in clips:
        if cam == master:
            continue
        rough = rough_offset(tracks[master], tracks[cam])
        pairs = pair_events(events[master], events[cam], rough)
        if len(pairs) < 3:
            LOGGER.warning("%s: only %d HUD events paired; using rough offset %.0f ms", cam, len(pairs), rough)
            offsets[cam] = rough
            fits[cam] = {"rough_ms": rough, "n": len(pairs), "offset_ms": rough}
            continue
        fit = fit_offset(pairs)
        fit["rough_ms"] = rough
        offsets[cam] = fit["offset_ms"]
        fits[cam] = fit
        LOGGER.info("  %-15s offset %+7.1f ms  (rough %+.0f, %d events, %s satisfied, rms %.1f ms)",
                    cam, fit["offset_ms"], rough, fit["n"], fit["intervals_satisfied"], fit["resid_rms_ms"])
    return {"hud_px": hud, "master": master, "offsets": offsets, "fit": fits}


def write_sync(result: dict, sync_path: Path, duration_ms: float | None = None) -> dict:
    old = json.loads(sync_path.read_text(encoding="utf-8")) if sync_path.exists() else {}
    data = dict(old)
    if old.get("cameras"):
        data["previous_method"] = old.get("method")
        data["previous_offsets_ms"] = {c: (v or {}).get("offset_ms", 0) for c, v in old["cameras"].items()}
    data["cameras"] = {c: {"offset_ms": o} for c, o in result["offsets"].items()}
    data["master"] = result["master"]
    data["method"] = "hud_events"
    data["convention"] = "t_cam = t_master - offset_ms (master_time = camera_time + offset_ms)"
    data["fit"] = result["fit"]
    data.setdefault("in_ms", 0)
    if duration_ms is not None:
        data.setdefault("out_ms", duration_ms)
        data.setdefault("duration_ms", duration_ms)
    sync_path.parent.mkdir(parents=True, exist_ok=True)
    sync_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def verify_sheet(clips: dict[str, Path], offsets: dict[str, float], hud_px: int, times_ms: list[float],
                 dest: Path) -> Path:
    """Stack each camera's HUD bar at the same master times, for eyeballing."""
    import cv2
    rows = []
    hp = hud_px - hud_px % 2
    for t in times_ms:
        tiles = []
        for cam, path in clips.items():
            ct = (t - offsets.get(cam, 0.0)) / 1000.0
            w, h = probe_size(path)
            raw = subprocess.run([_ffmpeg(), "-v", "error", "-ss", f"{max(ct, 0):.3f}", "-i", str(path),
                                  "-frames:v", "1", "-vf", f"crop={w}:{hp}:0:{h - hp}",
                                  "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
                                 capture_output=True).stdout
            img = np.frombuffer(raw[: w * (hud_px - hud_px % 2) * 3], np.uint8).reshape(hud_px, w, 3).copy() \
                if len(raw) >= w * hud_px * 3 else np.zeros((hud_px, w, 3), np.uint8)
            img = img[:, int(0.36 * w):int(0.66 * w)]
            cv2.putText(img, cam[:6], (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 255), 1)
            tiles.append(img)
        row = np.hstack(tiles)
        label = np.zeros((14, row.shape[1], 3), np.uint8)
        cv2.putText(label, f"master t = {t / 1000:.3f} s", (4, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        rows.append(np.vstack([label, row]))
    sheet = np.vstack(rows)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), sheet)
    return dest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("videos", nargs="*", type=Path, help="camera videos (default: first chunk in the manifest)")
    ap.add_argument("--master", default="front")
    ap.add_argument("--write", type=Path, help="write offsets into this sync.json")
    ap.add_argument("--sheet", type=Path, help="write a verification sheet (PNG)")
    args = ap.parse_args()
    if args.videos:
        import pipeline
        cams_cfg = pipeline.load_yaml(pipeline.ROOT / "cameras.yaml")
        clips = {pipeline.detect_camera(p.name, cams_cfg) or p.stem: p for p in args.videos}
    else:
        import pipeline
        cfg = pipeline.load_yaml(pipeline.ROOT / "config.yaml")
        first = pipeline.load_manifest(cfg)["chunks"][0]["cameras"]
        clips = {c: Path(i["path"]) for c, i in first.items()}
    res = estimate(clips, master=args.master)
    if not res["hud_px"]:
        print("No HUD bar found; nothing to sync from.")
        return
    print(json.dumps({c: round(o, 1) for c, o in res["offsets"].items()}, indent=2))
    if args.write:
        write_sync(res, args.write)
        print(f"Wrote {args.write}")
    if args.sheet:
        # Pick moments right after master speed changes / toggles.
        import random
        tr = read_track(res["master"], clips[res["master"]], res["hud_px"])
        ev = all_events(tr)
        toggles = [e for e in ev if e.kind != "speed"]
        speeds = [e for e in ev if e.kind == "speed"]
        random.seed(0)
        picks = toggles[:4] + random.sample(speeds, min(4, len(speeds)))
        times = sorted(e.t1 + 10 for e in picks)
        verify_sheet(clips, res["offsets"], res["hud_px"], times, args.sheet)
        print(f"Wrote {args.sheet}")


if __name__ == "__main__":
    main()
