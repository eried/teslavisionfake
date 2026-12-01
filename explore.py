#!/usr/bin/env python3
"""Interactive 3D viewer for a reconstructed chunk (local only, nothing uploaded).

Writes work/<chunk>/11_explore/ with
  cloud.ply   dense (or sparse) cloud in the ground frame (x fwd, y left, z up, metres), decimated
  path.json   driven path (front-camera positions + headings)
  car.glb     the car model from config anim.car_model, if present (scale reference)
  index.html  three.js viewer (orbit / fly, point size, path, car along the path)
and serves it on http://127.0.0.1:8768/.

  python explore.py [work/chunk_01] [--max-points 600000] [--no-serve]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import printable

ROOT = Path(__file__).resolve().parent


def _write_cloud(path: Path, p: np.ndarray, rgb: np.ndarray) -> None:
    with path.open("wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(p)}\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.zeros(len(p), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        rec["p"], rec["c"] = p, rgb
        fh.write(rec.tobytes())


def _write_telemetry(chunk: Path, out: Path, hz: float = 12.0) -> None:
    """Dashboard data (telemetry.json) from decrypted TeslaCam SEI, sampled by distance.

    Location stays private: no latitude / longitude, only speed, pedal, steering,
    blinkers, brake, Autopilot, accelerations and compass heading. `f` is the
    fraction of distance driven (0..1), which is what the viewer's car slider uses.
    """
    tele_out = out / "telemetry.json"
    try:
        manifest = json.loads((chunk.parent / "00_ingest" / "manifest.json").read_text(encoding="utf-8"))
        c = next(c for c in manifest["chunks"] if c["id"] == chunk.name)
        src = Path(c["cameras"]["front"]["path"]).with_suffix(".telemetry.json")
        timing = json.loads((chunk / "frames_timing.json").read_text(encoding="utf-8"))
    except (OSError, KeyError, StopIteration, ValueError):
        src = None
    if not src or not src.is_file():
        tele_out.unlink(missing_ok=True)
        return
    t0, t1 = timing["start_ms"] / 1000, timing["end_ms"] / 1000
    fr = [f for f in json.loads(src.read_text(encoding="utf-8"))["frames"] if t0 <= f["t"] <= t1]
    t = np.array([f["t"] for f in fr])
    v = np.array([f.get("speed_mps", 0.0) for f in fr])
    dist = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(t))]
    step = max(1, int(round(len(fr) / ((t1 - t0) * hz))))
    rows = []
    for i in range(0, len(fr), step):
        f = fr[i]
        rows.append([round(dist[i] / max(dist[-1], 1e-6), 5), round(f["t"] - t0, 3), round(v[i] * 3.6, 1),
                     round(f.get("accel_pedal", 0.0), 1), round(f.get("steering_deg", 0.0), 1),
                     int(bool(f.get("brake"))), int(bool(f.get("blinker_left"))), int(bool(f.get("blinker_right"))),
                     int(f.get("autopilot", 0)), round(f.get("ax", 0.0), 2), round(f.get("ay", 0.0), 2),
                     round(f.get("heading_deg", 0.0), 1)])
    tele_out.write_text(json.dumps({
        "cols": ["f", "t", "kmh", "pedal", "steer", "brake", "blink_l", "blink_r", "autopilot", "ax", "ay", "heading"],
        "length_m": round(float(dist[-1]), 1), "rows": rows}), encoding="utf-8")


def _write_envmaps(chunk: Path, out: Path, every: int = 8) -> None:
    """Car reflections: every Nth equirect map from 09_env as env/NNN.jpg plus
    env/index.json ([fraction of path, file, heading_rad]); maps are in the
    vehicle frame at that point (centre = forward, left half = left)."""
    import cv2
    env_dir = out / "env"
    shutil.rmtree(env_dir, ignore_errors=True)
    cp = chunk / "09_env" / "car_path.json"
    if not cp.exists():
        return
    frames = json.loads(cp.read_text(encoding="utf-8"))["frames"]
    key = "smooth_position_m" if all("smooth_position_m" in f for f in frames) else "camera_position_m"
    P = np.array([f[key] for f in frames])
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    env_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(0, len(frames), every):
        src = chunk / "09_env" / frames[i].get("env", "")
        img = cv2.imread(str(src)) if src.is_file() else None
        if img is None:
            continue
        name = f"{len(rows):03d}.jpg"
        cv2.imwrite(str(env_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append([round(float(cum[i] / max(cum[-1], 1e-6)), 5), name, round(float(frames[i]["heading_rad"]), 5)])
    (env_dir / "index.json").write_text(json.dumps(rows), encoding="utf-8")


def build(chunk: Path, max_points: int = 3_000_000, out: Path | None = None, extras: bool = False,
          lite_points: int = 600_000) -> Path:
    out = out or (chunk / "11_explore")
    out.mkdir(parents=True, exist_ok=True)
    model = chunk / "03_sparse" / "0"
    cloud = next((p for p in (chunk / "04_dense" / "dense.ply", model / "sparse.ply") if p.exists()), None)
    if cloud is None:
        raise SystemExit("No point cloud yet (run align / dense).")
    xyz, rgb = printable.read_ply_points(cloud)
    gf = json.loads((chunk / "08_print" / "ground_frame.json").read_text(encoding="utf-8"))
    frame = {"R": np.array(gf["R"]), "origin": np.array(gf["origin"]), "scale": gf["scale"], "road_z": gf["road_z"]}
    p = printable.to_ground(xyz, frame)
    keep = (p[:, 2] > -3) & (p[:, 2] < 25)
    p, rgb = p[keep], rgb[keep]
    if len(p) > max_points:
        idx = np.random.default_rng(0).choice(len(p), max_points, replace=False)
        p, rgb = p[idx], rgb[idx]
    _write_cloud(out / "cloud.ply", p, rgb)
    lite = min(len(p), lite_points)
    sel = np.random.default_rng(1).choice(len(p), lite, replace=False) if lite < len(p) else np.arange(len(p))
    _write_cloud(out / "cloud_lite.ply", p[sel], rgb[sel])
    path = json.loads((chunk / "09_env" / "car_path.json").read_text(encoding="utf-8"))["frames"] \
        if (chunk / "09_env" / "car_path.json").exists() else []
    smooth = bool(path) and all("smooth_position_m" in f for f in path)
    (out / "path.json").write_text(json.dumps({
        # Smoothed, speed-timed ego path (raw SfM keyframes zig-zag; one is an outlier).
        "positions": [f["smooth_position_m" if smooth else "camera_position_m"] for f in path],
        "headings": [f["smooth_heading_rad" if smooth else "heading_rad"] for f in path],
        "smoothed": smooth,
        "cloud_source": cloud.name, "points": int(len(p))}), encoding="utf-8")
    _write_telemetry(chunk, out)
    _write_envmaps(chunk, out)
    try:  # real Moon / Sun direction (no location or time is written)
        import sky
        if not sky.build(chunk, out):
            (out / "sky.json").unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001
        print(f"sky skipped: {exc}")
    import pipeline
    cfg = pipeline.load_yaml(ROOT / "config.yaml")
    ac = cfg.get("anim") or {}
    rigged = ac.get("viewer_car_model")
    rigged = (ROOT / rigged) if rigged and not Path(rigged).is_absolute() else (Path(rigged) if rigged else None)
    car = str(rigged) if rigged and rigged.exists() else ac.get("car_model")
    car_path = (ROOT / car) if car and not Path(car).is_absolute() else (Path(car) if car else None)
    if car_path and car_path.exists() and car_path.suffix.lower() == ".glb":
        dst = out / "car.glb"
        if not (dst.exists() and dst.stat().st_size == car_path.stat().st_size):
            shutil.copy2(car_path, dst)
        (out / "car.json").write_text(json.dumps({
            # the rigged export is already normalised (front = +X, metres, on the ground)
            "yaw_deg": 0.0 if (rigged and rigged.exists()) else float(ac.get("car_yaw_deg") or 0),
            "rigged": bool(rigged and rigged.exists()),
            "credit": (cfg.get("anim") or {}).get("credit") or ""}), encoding="utf-8")
    try:
        import ground_texture
        ground_texture.build(chunk, out / "ground.glb")                       # desktop / HD
        ground_texture.build(chunk, out / "ground_lite.glb", max_texture=4096)  # phones
    except Exception as exc:  # noqa: BLE001
        print(f"ground texture skipped: {exc}")
    shutil.copy2(ROOT / "web" / "explore" / "index.html", out / "index.html")
    if extras:  # static site: also ship the video and the printable model
        for src, name in ((chunk / "10_anim" / "animation.mp4", "animation.mp4"),
                          (chunk / "08_print" / "print.3mf", "print.3mf"),
                          (chunk / "08_print" / "print_preview.png", "print_preview.png")):
            if src.exists():
                shutil.copy2(src, out / name)
        (out / ".nojekyll").write_text("", encoding="utf-8")
    print(f"{len(p)} points from {cloud.name} -> {out}")
    return out


def build_v2(chunk: Path, site: Path) -> Path:
    """Second viewer (site/v2): Gaussian splats (12_splat, SPZ). Shares path / car /
    telemetry / env with site/."""
    out = site / "v2"
    out.mkdir(parents=True, exist_ok=True)
    for old in ("scene.splat", "scene_lite.splat", "objects.json"):
        (out / old).unlink(missing_ok=True)
    for src, name in ((chunk / "12_splat" / "scene.spz", "scene.spz"),
                      (chunk / "12_splat" / "scene_lite.spz", "scene_lite.spz")):
        if src.exists():
            shutil.copy2(src, out / name)
    shutil.copy2(ROOT / "web" / "v2" / "index.html", out / "index.html")
    preset = ROOT / "web" / "v2" / "preset.json"
    if preset.exists():
        shutil.copy2(preset, out / "preset.json")
    print(f"v2 viewer -> {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", nargs="?", default="work/chunk_01", type=Path)
    ap.add_argument("--max-points", type=int, default=600_000)
    ap.add_argument("--no-serve", action="store_true")
    ap.add_argument("--site", type=Path, help="write a static site here (e.g. docs) incl. video + 3MF")
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--v2", action="store_true", help="only (re)build the splat + vision viewer in <site>/v2")
    a = ap.parse_args()
    import pipeline
    mp = ((pipeline.load_yaml(ROOT / "config.yaml").get("anim") or {}).get("viewer_max_points")) or a.max_points
    if a.v2:
        out = build_v2(a.chunk, a.site or Path("docs"))
    else:
        out = build(a.chunk, int(mp), out=a.site, extras=bool(a.site))
    if not a.no_serve:
        from sync_editor import serve_folder
        serve_folder(out, port=a.port)


if __name__ == "__main__":
    main()
