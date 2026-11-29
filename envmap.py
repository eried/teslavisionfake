#!/usr/bin/env python3
"""Per-frame 360 degree environment maps + car path, for rendering a car with real reflections.

At every rig frame the six synced cameras see almost all around the car. With
the solved poses and intrinsics (COLMAP OPENCV model) we re-project them into
one equirectangular map in the ground frame (x forward, y left, z up). Used as
the world/environment texture of an animated car, the paint and glass reflect
the real street at that moment ("baked reflections"), and the car follows the
solved trajectory exactly.

Outputs (work/<chunk>/09_env/):
  env_000001.png ...    equirectangular maps (lon 0 = vehicle forward at that frame)
  car_path.json         per frame: time, position (m), heading (rad), env map name
  env_contact.jpg       a few maps stacked, for a quick check
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

import printable

LOGGER = logging.getLogger("envmap")
ROOT = Path(__file__).resolve().parent


def read_cameras_txt(path: Path) -> dict:
    cams = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        p = line.split()
        cams[int(p[0])] = {"model": p[1], "w": int(p[2]), "h": int(p[3]), "params": list(map(float, p[4:]))}
    return cams


def read_images_txt(path: Path) -> list[dict]:
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    out = []
    for line in lines[::2]:
        p = line.split()
        R = printable._qvec_to_R(np.array(list(map(float, p[1:5]))))
        t = np.array(list(map(float, p[5:8])))
        out.append({"name": p[9].replace("\\", "/"), "camera_id": int(p[8]), "R_cw": R, "t": t, "C": -R.T @ t})
    return out


def _radial(cam: dict):
    """(f_x, f_y, cx, cy, k1, k2, fisheye) for the supported models."""
    pr, m = cam["params"], cam["model"]
    if m == "SIMPLE_PINHOLE":
        return pr[0], pr[0], pr[1], pr[2], 0.0, 0.0, False
    if m == "PINHOLE":
        return pr[0], pr[1], pr[2], pr[3], 0.0, 0.0, False
    if m in ("SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        k2 = pr[4] if m in ("RADIAL", "RADIAL_FISHEYE") else 0.0
        return pr[0], pr[0], pr[1], pr[2], pr[3], k2, "FISHEYE" in m
    # OPENCV / FULL_OPENCV (tangential terms handled in project())
    return pr[0], pr[1], pr[2], pr[3], pr[4], pr[5], False


def _valid_r2(cam: dict) -> float:
    """Largest r^2 (undistorted, normalised) whose ray lands inside the image
    with a monotonic distortion mapping."""
    if "_r2max" in cam:
        return cam["_r2max"]
    fx, fy, cx, cy, k1, k2, fisheye = _radial(cam)
    r = np.linspace(0, 60 if fisheye else 6, 60001)
    if fisheye:
        th = np.arctan(r)
        rd = th * (1 + k1 * th ** 2 + k2 * th ** 4)
    else:
        rd = r * (1 + k1 * r ** 2 + k2 * r ** 4)
    mono = np.flatnonzero(np.diff(rd) <= 0)
    r_mono = r[mono[0]] if len(mono) else r[-1]
    corner = np.hypot(max(cx, cam["w"] - cx) / fx, max(cy, cam["h"] - cy) / fy)
    inside = np.flatnonzero(rd > corner * 1.02)
    r_corner = r[inside[0]] if len(inside) else r[-1]
    cam["_r2max"] = float(min(r_mono, r_corner) ** 2)
    return cam["_r2max"]


def project(cam: dict, Xc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Camera-frame points (N,3) -> pixel (N,2), ok (N,)."""
    z = Xc[:, 2]
    fx, fy, cx, cy, k1, k2, fisheye = _radial(cam)
    if fisheye:
        # Fisheye can see past 90 deg: use the angle from the optical axis.
        rn = np.linalg.norm(Xc[:, :2], axis=1)
        th = np.arctan2(rn, z)
        ok = th < np.arctan(np.sqrt(_valid_r2(cam)))
        thd = th * (1 + k1 * th ** 2 + k2 * th ** 4)
        s = np.where(rn > 1e-9, thd / np.maximum(rn, 1e-9), 0.0)
        xd, yd = Xc[:, 0] * s, Xc[:, 1] * s
    else:
        ok = z > 1e-3
        x = Xc[:, 0] / np.where(ok, z, 1)
        y = Xc[:, 1] / np.where(ok, z, 1)
        r2 = x * x + y * y
        f = 1 + k1 * r2 + k2 * r2 * r2
        xd, yd = x * f, y * f
        if cam["model"] in ("OPENCV", "FULL_OPENCV"):
            p1, p2 = cam["params"][6:8]
            xd = xd + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            yd = yd + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        ok &= r2 < _valid_r2(cam)
    u = fx * xd + cx
    v = fy * yd + cy
    ok &= (u >= 0) & (u < cam["w"] - 1) & (v >= 0) & (v < cam["h"] - 1)
    return np.c_[u, v], ok


def _bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    u = np.clip(u, 0, w - 1.001); v = np.clip(v, 0, h - 1.001)
    x0 = u.astype(int); y0 = v.astype(int)
    fx = (u - x0)[:, None]; fy = (v - y0)[:, None]
    f = img.astype(np.float32)
    return ((f[y0, x0] * (1 - fx) + f[y0, x0 + 1] * fx) * (1 - fy)
            + (f[y0 + 1, x0] * (1 - fx) + f[y0 + 1, x0 + 1] * fx) * fy)


def _fill_unseen(env: np.ndarray, hole: np.ndarray, LAT: np.ndarray) -> np.ndarray:
    """Small gaps are inpainted; big unseen areas get a plausible night sky
    (above the horizon) or road (below), blended softly into the seen parts."""
    import cv2
    if not hole.any():
        return env
    small = hole & ~cv2.erode(hole.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    out = cv2.inpaint(env, small.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
    seen = ~hole
    sky_px = env[seen & (LAT > np.radians(8))]
    road_px = env[seen & (LAT < np.radians(-15))]
    sky = np.percentile(sky_px, 30, axis=0) if len(sky_px) else np.array([12, 8, 6], float)
    road = np.median(road_px, axis=0) if len(road_px) else np.array([35, 35, 38], float)
    # Night sky: darker towards the zenith.
    t = np.clip(LAT / (np.pi / 2), 0, 1)[..., None]
    sky_img = sky[None, None, :] * (1 - 0.7 * t)
    fill = np.where((LAT > 0)[..., None], sky_img, road[None, None, :]).astype(np.float32)
    big = hole & ~small
    w = cv2.GaussianBlur(big.astype(np.float32), (0, 0), 6)[..., None]
    res = out.astype(np.float32) * (1 - w) + fill * w
    res[big] = fill[big]
    return np.clip(res, 0, 255).astype(np.uint8)


def build(chunk_dir: Path, width: int = 1024, every: int = 1, ref: str = "front",
          white_balance: tuple = ("back",)) -> Path:
    import cv2
    import pipeline
    gains = {c: np.array(pipeline.color_gains(chunk_dir / "01_frames", c)[::-1], np.float32)  # BGR
             for c in white_balance}
    model = chunk_dir / "03_sparse" / "0"
    if not (model / "images.txt").exists():
        raise FileNotFoundError(f"{model}/images.txt missing (run align)")
    gf_path = chunk_dir / "08_print" / "ground_frame.json"
    if not gf_path.exists():
        printable.build(chunk_dir)
    gf = json.loads(gf_path.read_text(encoding="utf-8"))
    Rg = np.array(gf["R"])  # rows: ground axes in world coords
    origin, scale, road_z = np.array(gf["origin"]), gf["scale"], gf["road_z"]
    cams = read_cameras_txt(model / "cameras.txt")
    images = read_images_txt(model / "images.txt")
    by_frame: dict[str, dict[str, dict]] = {}
    for im in images:
        cam_name, fname = im["name"].split("/", 1)
        by_frame.setdefault(fname, {})[cam_name] = im
    frames_dir = chunk_dir / "01_frames"
    masks_dir = chunk_dir / "02_masks"
    out = chunk_dir / "09_env"
    out.mkdir(parents=True, exist_ok=True)
    H = width // 2
    lon = (0.5 - (np.arange(width) + 0.5) / width) * 2 * np.pi  # +pi .. -pi: left of image = +y (left)
    lat = (0.5 - (np.arange(H) + 0.5) / H) * np.pi
    LON, LAT = np.meshgrid(lon, lat)
    path = []
    contact = []
    names = sorted(by_frame)
    for k, fname in enumerate(names[::every]):
        group = by_frame[fname]
        refim = group.get(ref) or next(iter(group.values()))
        # Vehicle heading at this frame from the reference camera's optical axis.
        z_w = refim["R_cw"].T @ np.array([0, 0, 1.0])
        z_g = Rg @ z_w
        heading = float(np.arctan2(z_g[1], z_g[0]))
        ch, sh = np.cos(heading), np.sin(heading)
        # Directions in a vehicle-aligned ground frame -> ground -> world.
        dv = np.stack([np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)], -1).reshape(-1, 3)
        Rz = np.array([[ch, -sh, 0], [sh, ch, 0], [0, 0, 1]])
        dw = (dv @ Rz.T) @ Rg  # ground -> world (Rg orthonormal: world = Rg.T @ g)
        acc = np.zeros((dw.shape[0], 3), np.float32)
        wsum = np.zeros(dw.shape[0], np.float32)
        for cam_name, im in group.items():
            img = cv2.imread(str(frames_dir / cam_name / fname))
            if img is None:
                continue
            if cam_name in gains:
                # Lit by our own red tail lights: use the green channel as neutral grey
                # (white balancing turned the tail-lit road pink in reflections).
                g = img[:, :, 1].astype(np.float32) * float(np.mean(gains[cam_name]))
                img = np.clip(np.dstack([g, g, g]), 0, 255).astype(np.uint8)
            msk = cv2.imread(str(masks_dir / cam_name / f"{fname}.png"), cv2.IMREAD_GRAYSCALE)
            cam = cams[im["camera_id"]]
            sx, sy = img.shape[1] / cam["w"], img.shape[0] / cam["h"]
            Xc = dw @ im["R_cw"].T
            uv, ok = project(cam, Xc)
            if not ok.any():
                continue
            u = (uv[ok, 0] * sx).astype(np.float32)
            v = (uv[ok, 1] * sy).astype(np.float32)
            col = _bilinear(img, u, v)
            w = np.ones(len(u), np.float32)
            if msk is not None:
                w *= msk[np.clip(np.rint(v).astype(int), 0, msk.shape[0] - 1),
                         np.clip(np.rint(u).astype(int), 0, msk.shape[1] - 1)] > 127
            # Feather: weight by distance from the image border.
            du = np.minimum(u, img.shape[1] - 1 - u) / img.shape[1]
            dv_ = np.minimum(v, img.shape[0] - 1 - v) / img.shape[0]
            w *= np.clip(np.minimum(du, dv_) * 8, 0, 1)
            acc[ok] += col * w[:, None]
            wsum[ok] += w
        env = np.zeros_like(acc)
        hit = wsum > 1e-3
        env[hit] = acc[hit] / wsum[hit, None]
        env = env.reshape(H, width, 3).astype(np.uint8)
        hole = (~hit).reshape(H, width)
        env = _fill_unseen(env, hole, LAT)
        name = f"env_{k + 1:06d}.png"
        cv2.imwrite(str(out / name), env)
        C = refim["C"]
        g = Rg @ (C - origin) * scale
        g[2] -= road_z
        R_cam_ground = Rg @ refim["R_cw"].T   # columns: camera x(right), y(down), z(fwd) in ground frame
        path.append({"frame": fname, "env": name, "camera_position_m": g.round(4).tolist(),
                     "camera_axes_ground": R_cam_ground.round(6).tolist(),
                     "heading_rad": round(heading, 5), "coverage": round(float(hit.mean()), 3)})
        if k % max(1, len(names) // (5 * every)) == 0 and len(contact) < 5:
            contact.append(cv2.resize(env, (768, 384)))
    (out / "car_path.json").write_text(json.dumps({
        "frame_order": "rig frames at the extraction fps",
        "ref_camera": ref,
        "note": "Positions are of the reference camera in the ground frame (x fwd, y left, z up, metres). "
                "Subtract the camera's mounting offset (cameras.yaml approximate_rig) to place the car body.",
        "frames": path}, indent=2), encoding="utf-8")
    if contact:
        cv2.imwrite(str(out / "env_contact.jpg"), np.vstack(contact))
    smooth_car_path(chunk_dir)
    LOGGER.info("Wrote %d environment maps to %s (mean coverage %.0f%%)", len(path), out,
                100 * np.mean([p["coverage"] for p in path]) if path else 0)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", nargs="?", default="work/chunk_01", type=Path)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--every", type=int, default=1)
    args = ap.parse_args()
    build(args.chunk, width=args.width, every=args.every)



def smooth_car_path(chunk_dir: Path, sigma_frames: float = 2.0, outlier_m: float = 0.8) -> dict:
    """Add a smoothed ego trajectory to 09_env/car_path.json.

    Per-keyframe SfM poses jitter (step length +-0.5 m, direction +-3 deg) and
    the odd bad keyframe; rendering a car relative to that makes it shake
    against the real video. Real cameras are bolted to the car, so we use a
    smooth ego path (outliers replaced, Gaussian-smoothed x/y/z), its tangent
    as heading, its slope as road pitch, and one constant camera mount pitch.
    """
    path_file = chunk_dir / "09_env" / "car_path.json"
    data = json.loads(path_file.read_text(encoding="utf-8"))
    frames = data["frames"]
    P = np.array([f["camera_position_m"] for f in frames], float)
    n = len(P)
    # Outliers: far from the median of their neighbours.
    Q = P.copy()
    for i in range(n):
        lo, hi = max(0, i - 2), min(n, i + 3)
        med = np.median(P[lo:hi], axis=0)
        nb = np.r_[P[lo:i], P[i + 1:hi]]
        pred = nb.mean(axis=0) if len(nb) else med
        if np.linalg.norm(P[i, :2] - pred[:2]) > outlier_m + np.linalg.norm(np.diff(P[lo:hi, :2], axis=0), axis=1).mean() * 0.5:
            Q[i] = med
    # Gaussian smoothing with edge padding (reflect the trend, not the values).
    r = int(3 * sigma_frames)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma_frames) ** 2)
    k /= k.sum()
    pad_lo = 2 * Q[0] - Q[1:r + 1][::-1]
    pad_hi = 2 * Q[-1] - Q[-r - 1:-1][::-1]
    Qp = np.r_[pad_lo, Q, pad_hi]
    S = np.stack([np.convolve(Qp[:, d], k, mode="valid") for d in range(3)], axis=1)
    # Re-time along the smoothed curve with HUD speed (true progress per frame).
    try:
        import metric_fix
        import pipeline
        cfg = pipeline.load_yaml(pipeline.ROOT / "config.yaml")
        cams = pipeline.load_yaml(pipeline.ROOT / "cameras.yaml")
        ref = next((c for c, sp in (cams.get("cameras") or {}).items() if sp and sp.get("ref_sensor")), "front")
        chunk = next(c for c in pipeline.load_manifest(cfg)["chunks"] if c["id"] == chunk_dir.name)
        kmh = metric_fix.frame_speeds(chunk_dir, Path(chunk["cameras"][ref]["path"]), [f["frame"] for f in frames])
        prog = np.r_[0, np.cumsum((kmh[:-1] + kmh[1:]) / 2)]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]
        target = prog / prog[-1] * arc[-1]
        S = np.stack([np.interp(target, arc, S[:, dd]) for dd in range(3)], axis=1)
        data["retimed_with_hud_speed"] = True
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("HUD re-timing skipped: %s", exc)
    d = np.gradient(S, axis=0)
    heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    slope = np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1]))
    # Constant camera mount pitch relative to the road.
    cam_pitch = np.array([np.arcsin(np.clip(np.array(f["camera_axes_ground"])[2, 2], -1, 1)) for f in frames])
    mount_pitch = float(np.median(cam_pitch - slope))
    for f, s, h, sl in zip(frames, S, heading, slope):
        f["smooth_position_m"] = s.round(4).tolist()
        f["smooth_heading_rad"] = round(float(h), 5)
        f["road_pitch_rad"] = round(float(sl), 5)
    data["mount_pitch_rad"] = mount_pitch
    data["smoothing"] = {"sigma_frames": sigma_frames, "outliers_replaced": int((Q != P).any(axis=1).sum())}
    path_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    LOGGER.info("Smoothed ego path: %d outlier keyframe(s) replaced, mount pitch %.2f deg",
                data["smoothing"]["outliers_replaced"], np.degrees(mount_pitch))
    return data


if __name__ == "__main__":
    main()
