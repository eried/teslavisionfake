#!/usr/bin/env python3
"""Repair scale breaks in a forward-driving reconstruction using HUD speed.

Global SfM on near-straight forward motion can get every rotation and step
direction right but lose the scale between segments (one step suddenly 10x
longer, then a different step size). The HUD tells us the true speed, so the
true metric length of every step between rig frames is known:

    step_k [m] = mean(speed over frames k..k+1) [km/h] / 3.6 / fps

This module
  1. reads the speed (hud_sync.read_speed) at each extracted frame's time,
  2. finds steps whose model length disagrees with speed by > `tol` x,
  3. splits the path there into segments, rescales each segment to one common
     model-units-per-metre factor, and re-links segments with speed-based steps,
  4. moves every camera of a rig frame rigidly with its frame,
  5. writes the corrected model (points are re-triangulated afterwards), plus
     metric.json with the model-units-per-metre factor.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

import envmap
import hud_sync

LOGGER = logging.getLogger("metric_fix")


def frame_speeds(chunk_dir: Path, master_video: Path, frame_names: list[str]) -> np.ndarray:
    timing = json.loads((chunk_dir / "frames_timing.json").read_text(encoding="utf-8"))
    k = np.array([int(Path(n).stem) for n in frame_names])
    ft = timing["start_ms"] + (k - 1) * 1000.0 / timing["fps"]
    # Decrypted TeslaCam originals: per-frame vehicle speed from the SEI telemetry
    # (tesla_sei.py writes <clip>.telemetry.json next to the video).
    tele = master_video.with_suffix(".telemetry.json")
    if tele.is_file():
        fr = json.loads(tele.read_text(encoding="utf-8"))["frames"]
        tt = np.array([f["t"] for f in fr]) * 1000.0
        vv = np.array([f.get("speed_mps", 0.0) for f in fr]) * 3.6
        return np.interp(ft, tt, vv)
    hud = hud_sync.detect_hud_height(master_video)
    if not hud:
        raise RuntimeError("No HUD strip: speed is unavailable for metric repair.")
    t, v = hud_sync.read_speed(master_video, hud)
    ok = np.isfinite(v)
    k = np.array([int(Path(n).stem) for n in frame_names])
    ft = timing["start_ms"] + (k - 1) * 1000.0 / timing["fps"]
    # Speed shown at time ft = value of the last frame at or before ft.
    idx = np.clip(np.searchsorted(t[ok], ft, side="right") - 1, 0, ok.sum() - 1)
    return v[ok][idx]


def write_images_txt(path: Path, images: list[dict]) -> None:
    from scipy.spatial.transform import Rotation
    lines = ["# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME", "# POINTS2D[] as (X, Y, POINT3D_ID)"]
    for i, im in enumerate(images, 1):
        q = Rotation.from_matrix(im["R_cw"]).as_quat()  # x y z w
        t = -im["R_cw"] @ im["C"]
        lines.append(f"{im.get('image_id', i)} {q[3]:.12f} {q[0]:.12f} {q[1]:.12f} {q[2]:.12f} "
                     f"{t[0]:.12f} {t[1]:.12f} {t[2]:.12f} {im['camera_id']} {im['name']}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_image_ids(path: Path) -> dict[str, int]:
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    return {l.split()[9].replace("\\", "/"): int(l.split()[0]) for l in lines[::2]}


def repair(model_dir: Path, chunk_dir: Path, master_video: Path, out_dir: Path, ref: str = "front",
           tol: float = 1.8) -> dict:
    images = envmap.read_images_txt(model_dir / "images.txt")
    ids = read_image_ids(model_dir / "images.txt")
    for im in images:
        im["image_id"] = ids[im["name"]]
    frames: dict[str, dict[str, dict]] = {}
    for im in images:
        cam, fname = im["name"].split("/", 1)
        frames.setdefault(fname, {})[cam] = im
    names = sorted(f for f in frames if ref in frames[f])
    C = np.array([frames[f][ref]["C"] for f in names])
    timing = json.loads((chunk_dir / "frames_timing.json").read_text(encoding="utf-8"))
    dt = 1.0 / timing["fps"]
    kmh = frame_speeds(chunk_dir, master_video, names)
    gaps = np.diff([int(Path(n).stem) for n in names])
    metric = (kmh[:-1] + kmh[1:]) / 2 / 3.6 * dt * gaps
    step = np.linalg.norm(np.diff(C, axis=0), axis=1)
    ratio = step / np.maximum(metric, 1e-6)
    # Break detection relative to a running median (scale may drift slowly).
    from scipy.ndimage import median_filter
    local = median_filter(ratio, size=9, mode="nearest")
    bad = (ratio > local * tol) | (ratio < local / tol)
    # Segments are runs of good steps; each gets its own units-per-metre.
    seg_id = np.zeros(len(names), int)
    for k in range(len(bad)):
        seg_id[k + 1] = seg_id[k] + (1 if bad[k] else 0)
    seg_scale = {}
    for s in np.unique(seg_id):
        steps = [k for k in range(len(bad)) if not bad[k] and seg_id[k] == s and seg_id[k + 1] == s]
        seg_scale[s] = float(np.median(ratio[steps])) if steps else np.nan
    sizes = {s: int((seg_id == s).sum()) for s in seg_scale}
    big = max(sizes, key=sizes.get)
    u = seg_scale[big]  # model units per metre, from the largest segment
    for s, v in seg_scale.items():
        if not np.isfinite(v):
            seg_scale[s] = u
    # Rebuild the reference path: inside a segment keep the model's shape,
    # rescaled to u; across a bad step use the speed-based length and the mean
    # direction of the neighbouring good steps.
    dirs = np.diff(C, axis=0) / np.maximum(step[:, None], 1e-12)
    newC = np.zeros_like(C)
    newC[0] = C[0]
    for k in range(len(step)):
        if bad[k]:
            nb = [j for j in (k - 2, k - 1, k + 1, k + 2) if 0 <= j < len(step) and not bad[j]]
            d = dirs[nb].mean(axis=0) if nb else dirs[k]
            d /= np.linalg.norm(d)
            newC[k + 1] = newC[k] + d * metric[k] * u
        else:
            newC[k + 1] = newC[k] + (C[k + 1] - C[k]) * (u / seg_scale[seg_id[k]])
    # Move every camera of a frame rigidly with the reference camera.
    moved = []
    for f, nc in zip(names, newC):
        delta = nc - frames[f][ref]["C"]
        for im in frames[f].values():
            im2 = dict(im)
            im2["C"] = im["C"] + delta
            moved.append(im2)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_images_txt(out_dir / "images.txt", moved)
    (out_dir / "cameras.txt").write_text((model_dir / "cameras.txt").read_text(encoding="utf-8"), encoding="utf-8")
    (out_dir / "points3D.txt").write_text("# empty: re-triangulate\n", encoding="utf-8")
    if (model_dir / "rigs.txt").exists():
        (out_dir / "rigs.txt").write_text((model_dir / "rigs.txt").read_text(encoding="utf-8"), encoding="utf-8")
    if (model_dir / "frames.txt").exists():
        _write_frames_txt(model_dir / "frames.txt", out_dir / "frames.txt", frames, names, newC, ref)
    info = {
        "model_units_per_metre": u,
        "metres_per_model_unit": 1.0 / u,
        "bad_steps": [int(k) for k in np.flatnonzero(bad)],
        "segments": {int(s): {"frames": sizes[s], "units_per_metre": seg_scale[s]} for s in seg_scale},
        "path_length_m": float(metric.sum()),
        "speed_kmh_range": [float(np.nanmin(kmh)), float(np.nanmax(kmh))],
    }
    (out_dir / "metric.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    LOGGER.info("Scale repair: %d bad step(s) %s, %d segment(s); %.4f model units per metre; path %.1f m",
                len(info["bad_steps"]), info["bad_steps"], len(seg_scale), u, info["path_length_m"])
    return info


def _write_frames_txt(src: Path, dst: Path, frames, names, newC, ref) -> None:
    """COLMAP 4 frames.txt holds rig_from_world per frame; shift those too."""
    from scipy.spatial.transform import Rotation
    delta_by_img = {}
    for f, nc in zip(names, newC):
        delta = nc - frames[f][ref]["C"]
        for im in frames[f].values():
            delta_by_img[im["image_id"]] = delta
    out = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            out.append(line)
            continue
        p = line.split()
        # FRAME_ID RIG_ID QW QX QY QZ TX TY TZ NUM_DATA_IDS [SENSOR_TYPE SENSOR_ID DATA_ID]...
        q = np.array(list(map(float, p[2:6])))
        t = np.array(list(map(float, p[6:9])))
        data_ids = [int(p[10 + 3 * i + 2]) for i in range(int(p[9]))]
        delta = next((delta_by_img[d] for d in data_ids if d in delta_by_img), np.zeros(3))
        R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        Cr = -R.T @ t + delta
        t2 = -R @ Cr
        p[6:9] = [f"{x:.12f}" for x in t2]
        out.append(" ".join(p))
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", type=Path, help="COLMAP TXT model dir")
    ap.add_argument("chunk", type=Path)
    ap.add_argument("master_video", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    repair(args.model, args.chunk, args.master_video, args.out)


if __name__ == "__main__":
    main()
