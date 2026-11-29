#!/usr/bin/env python3
"""Turn every camera (including the ~180 deg rear fisheye) into pinhole views for OpenMVS.

COLMAP's image_undistorter maps each image to ONE pinhole image. That works for
the front (46 deg) and side cameras (83 deg) but not for the rear fisheye
(~180 deg): a pinhole image of 180 deg would be infinitely large, and the
undistorter crashes. Here each source camera gets one or more *virtual pinhole
views* (a yaw/pitch, a field of view and a size). The rear fisheye is split into
three ~75 deg views (back-left, back, back-right). Every view is rendered
exactly from the solved lens model, gets the solved pose rotated by its
yaw/pitch, and inherits the sparse 3D points it sees, which OpenMVS uses to
choose neighbouring views.

Output: a COLMAP TXT model + images in the layout InterfaceCOLMAP expects:
  <out>/images/<cam>[_vK]/<frame>.jpg
  <out>/sparse/{cameras,images,points3D}.txt
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np

import envmap

LOGGER = logging.getLogger("dense_prep")

# Per camera: list of (suffix, yaw_deg, pitch_deg, hfov_deg). Yaw is about the
# camera's own vertical axis (+ = to the image right), pitch + = up.
DEFAULT_VIEWS = {
    "back": [("_vl", -62.0, -8.0, 75.0), ("_vc", 0.0, -8.0, 75.0), ("_vr", 62.0, -8.0, 75.0)],
}


def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _source_hfov(cam: dict) -> float:
    fx, fy, cx, cy, k1, k2, fisheye = envmap._radial(cam)
    half_w = max(cx, cam["w"] - cx) / fx
    if fisheye:
        return 2 * half_w  # equidistant: angle = r_d (k ~ 0)
    return 2 * math.atan(half_w)


def read_points3d(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray, float]]:
    pts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        p = line.split()
        pts[int(p[0])] = (np.array(list(map(float, p[1:4]))), np.array(list(map(int, p[4:7]))), float(p[7]))
    return pts


def read_observations(path: Path) -> dict[str, list[int]]:
    """image name -> list of observed point3D ids."""
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    out = {}
    for head, obs in zip(lines[0::2], lines[1::2]):
        name = head.split()[9].replace("\\", "/")
        v = obs.split()
        out[name] = [int(v[i]) for i in range(2, len(v), 3) if int(v[i]) >= 0]
    return out


def build(model_dir: Path, frames_dir: Path, out: Path, views: dict | None = None,
          max_size: int = 1600, exclude: set[str] | None = None) -> dict:
    import cv2
    views = {**DEFAULT_VIEWS, **(views or {})}
    exclude = exclude or set()
    cams = envmap.read_cameras_txt(model_dir / "cameras.txt")
    images = envmap.read_images_txt(model_dir / "images.txt")
    points = read_points3d(model_dir / "points3D.txt")
    observed = read_observations(model_dir / "images.txt")
    (out / "sparse").mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(parents=True, exist_ok=True)

    # One virtual camera per (source camera, view).
    vcams = {}   # (cam_id, suffix) -> dict(id, f, w, h, R_src_v, map)
    next_cam = 1
    cam_lines = []
    by_cam_name = {}
    for im in images:
        by_cam_name.setdefault(im["camera_id"], im["name"].split("/")[0])
    for cid, cname in sorted(by_cam_name.items()):
        if cname in exclude:
            continue
        cam = cams[cid]
        if cname in views:
            spec = views[cname]
        else:
            hfov = min(math.degrees(_source_hfov(cam)) * 0.96, 100.0)
            spec = [("", 0.0, 0.0, hfov)]
        for suffix, yaw, pitch, hfov in spec:
            # Keep the source's angular resolution: px per radian at the centre.
            fx = envmap._radial(cam)[0]
            w = int(min(max_size, round(2 * fx * math.tan(math.radians(hfov) / 2))))
            w -= w % 2
            vfov = 2 * math.atan(math.tan(math.radians(hfov) / 2) * cam["h"] / cam["w"])
            f = (w / 2) / math.tan(math.radians(hfov) / 2)
            h = int(round(2 * f * math.tan(vfov / 2)))
            h -= h % 2
            R_src_v = _rot_y(math.radians(yaw)) @ _rot_x(-math.radians(pitch))
            # Precompute the remap for this view.
            uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
            rays = np.stack([(uu - w / 2) / f, (vv - h / 2) / f, np.ones_like(uu)], -1).reshape(-1, 3)
            Xs = rays @ R_src_v.T
            uv, ok = envmap.project(cam, Xs)
            mx = np.where(ok, uv[:, 0], -1).astype(np.float32).reshape(h, w)
            my = np.where(ok, uv[:, 1], -1).astype(np.float32).reshape(h, w)
            vcams[(cid, suffix)] = {"id": next_cam, "f": f, "w": w, "h": h, "R_src_v": R_src_v,
                                    "mx": mx, "my": my, "valid": ok.reshape(h, w), "name": cname + suffix}
            cam_lines.append(f"{next_cam} PINHOLE {w} {h} {f:.6f} {f:.6f} {w / 2:.6f} {h / 2:.6f}")
            next_cam += 1

    img_lines = []
    tracks: dict[int, list[tuple[int, int]]] = {}
    next_img = 1
    n_written = 0
    for im in images:
        cname, fname = im["name"].split("/", 1)
        if cname in exclude:
            continue
        src = cv2.imread(str(frames_dir / cname / fname))
        if src is None:
            continue
        for (cid, suffix), vc in vcams.items():
            if cid != im["camera_id"]:
                continue
            img = cv2.remap(src, vc["mx"], vc["my"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            rel = f"{vc['name']}/{fname}"
            (out / "images" / vc["name"]).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "images" / rel), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            R = vc["R_src_v"].T @ im["R_cw"]
            t = vc["R_src_v"].T @ im["t"]
            # Observations: the source image's 3D points that land in this view.
            obs = []
            for pid in observed.get(im["name"], []):
                X = points[pid][0]
                Xc = R @ X + t
                if Xc[2] <= 1e-6:
                    continue
                u = vc["f"] * Xc[0] / Xc[2] + vc["w"] / 2
                v = vc["f"] * Xc[1] / Xc[2] + vc["h"] / 2
                if 0 <= u < vc["w"] and 0 <= v < vc["h"] and vc["valid"][int(v), int(u)]:
                    tracks.setdefault(pid, []).append((next_img, len(obs)))
                    obs.append(f"{u:.3f} {v:.3f} {pid}")
            from scipy.spatial.transform import Rotation
            q = Rotation.from_matrix(R).as_quat()
            img_lines.append(f"{next_img} {q[3]:.12f} {q[0]:.12f} {q[1]:.12f} {q[2]:.12f} "
                             f"{t[0]:.12f} {t[1]:.12f} {t[2]:.12f} {vc['id']} {rel}")
            img_lines.append(" ".join(obs))
            next_img += 1
            n_written += 1
    pt_lines = []
    for pid, tr in tracks.items():
        X, rgb, err = points[pid]
        pt_lines.append(f"{pid} {X[0]:.9f} {X[1]:.9f} {X[2]:.9f} {rgb[0]} {rgb[1]} {rgb[2]} {err:.6f} "
                        + " ".join(f"{i} {j}" for i, j in tr))
    sp = out / "sparse"
    (sp / "cameras.txt").write_text("# Camera list\n" + "\n".join(cam_lines) + "\n", encoding="utf-8")
    (sp / "images.txt").write_text("# Image list\n" + "\n".join(img_lines) + "\n", encoding="utf-8")
    (sp / "points3D.txt").write_text("# 3D point list\n" + "\n".join(pt_lines) + "\n", encoding="utf-8")
    info = {"views": {vc["name"]: {"w": vc["w"], "h": vc["h"], "f": round(vc["f"], 2)} for vc in vcams.values()},
            "images": n_written, "points": len(pt_lines)}
    (out / "dense_prep.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    LOGGER.info("dense_prep: %d pinhole images from %d virtual cameras, %d points with tracks",
                n_written, len(vcams), len(pt_lines))
    return info


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", type=Path)
    ap.add_argument("frames", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    build(args.model, args.frames, args.out)


if __name__ == "__main__":
    main()
