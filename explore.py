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
    import pipeline
    cfg = pipeline.load_yaml(ROOT / "config.yaml")
    ac = cfg.get("anim") or {}
    rigged = ac.get("viewer_car_model")
    rigged = (ROOT / rigged) if rigged and not Path(rigged).is_absolute() else (Path(rigged) if rigged else None)
    car = str(rigged) if rigged and rigged.exists() else ac.get("car_model")
    car_path = (ROOT / car) if car and not Path(car).is_absolute() else (Path(car) if car else None)
    if car_path and car_path.exists() and car_path.suffix.lower() == ".glb":
        shutil.copy2(car_path, out / "car.glb")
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", nargs="?", default="work/chunk_01", type=Path)
    ap.add_argument("--max-points", type=int, default=600_000)
    ap.add_argument("--no-serve", action="store_true")
    ap.add_argument("--site", type=Path, help="write a static site here (e.g. docs) incl. video + 3MF")
    ap.add_argument("--port", type=int, default=8768)
    a = ap.parse_args()
    import pipeline
    mp = ((pipeline.load_yaml(ROOT / "config.yaml").get("anim") or {}).get("viewer_max_points")) or a.max_points
    out = build(a.chunk, int(mp), out=a.site, extras=bool(a.site))
    if not a.no_serve:
        from sync_editor import serve_folder
        serve_folder(out, port=a.port)


if __name__ == "__main__":
    main()
