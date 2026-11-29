#!/usr/bin/env python3
"""Turn a reconstructed street corridor into a 3D-printable colored solid.

Input : a colored point cloud (OpenMVS dense.ply, or COLMAP sparse.ply as a
        fallback) plus the COLMAP model (camera poses).
Output: work/<chunk>/08_print/
          heightfield.npz      editable grid (height + color + valid mask)
          preview_top.png      top view (color) and height map side by side
          print.obj/.mtl       watertight solid, per-vertex colors (OBJ "v x y z r g b")
          print.3mf            same solid, 3MF core + materials colorgroup (per-triangle color)
          print_info.json      scale, size, cleanup stats

Street scenes are 2.5D, so a heightfield over the ground plane is the most
robust printable form. It is closed by construction, needs no repair, and
artifacts become simple 2D edits (see web/clean, the assisted cleanup editor).

Steps
  1. Ground frame: up = mean "image up" of the reference cameras; forward =
     principal direction of the trajectory; road plane fitted to the points
     under the trajectory; metric scale from the reference camera height
     above the road (cameras.yaml approximate_rig).
  2. Corridor crop around the driven path + statistical outlier removal.
  3. Rasterise: per cell a robust top height (high percentile) + median color.
  4. Clean: drop isolated spikes, clamp floaters, fill small holes, then apply
     user edits (edits.png from the cleanup editor).
  5. Solid: top surface + walls + flat base, scaled to the print size.
"""

from __future__ import annotations

import argparse
import json
import logging
import struct
import zipfile
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger("printable")
ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Readers


def read_ply_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """xyz (N,3) float64 and rgb (N,3) uint8 from an ASCII/binary PLY point cloud."""
    with path.open("rb") as fh:
        header = []
        while True:
            line = fh.readline().decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break
        body = fh.read()
    fmt = next(h.split()[1] for h in header if h.startswith("format"))
    n = 0
    props: list[tuple[str, str]] = []
    in_vertex = False
    for h in header:
        if h.startswith("element"):
            in_vertex = h.split()[1] == "vertex"
            if in_vertex:
                n = int(h.split()[2])
        elif h.startswith("property") and in_vertex:
            parts = h.split()
            if parts[1] == "list":  # e.g. OpenMVS view_indices: (count type, item type)
                props.append((parts[4], ("list", parts[2], parts[3])))
            else:
                props.append((parts[2], parts[1]))
    tmap = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1",
            "char": "i1", "int8": "i1", "ushort": "u2", "uint16": "u2", "short": "i2", "int16": "i2",
            "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4"}
    if any(isinstance(t, tuple) for _, t in props) and fmt != "ascii":
        return _read_ply_with_lists(body, n, props, "<" if "little" in fmt else ">", tmap)
    if fmt == "ascii":
        arr = np.loadtxt(body.decode().splitlines()[:n])
        cols = {name: arr[:, i] for i, (name, _) in enumerate(props)}
    else:
        endian = "<" if "little" in fmt else ">"
        dt = np.dtype([(name, endian + tmap[t]) for name, t in props])
        rec = np.frombuffer(body[: n * dt.itemsize], dtype=dt, count=n)
        cols = {name: rec[name] for name, _ in props}
    xyz = np.stack([cols["x"], cols["y"], cols["z"]], axis=1).astype(np.float64)
    if "red" in cols:
        rgb = np.stack([cols["red"], cols["green"], cols["blue"]], axis=1).astype(np.uint8)
    else:
        rgb = np.full((n, 3), 180, np.uint8)
    return xyz, rgb


def _read_ply_with_lists(body: bytes, n: int, props, endian: str, tmap) -> tuple[np.ndarray, np.ndarray]:
    """Binary PLY vertices with variable-length list properties (walks records)."""
    fixed = [(name, t) for name, t in props if not isinstance(t, tuple)]
    first_list = next(i for i, (_, t) in enumerate(props) if isinstance(t, tuple))
    if any(isinstance(t, tuple) for _, t in props[:first_list]) or len(fixed) != first_list:
        raise ValueError("list properties must come after the fixed ones")
    dt = np.dtype([(name, endian + tmap[t]) for name, t in fixed])
    lists = [(np.dtype(endian + tmap[t[1]]).itemsize, np.dtype(endian + tmap[t[2]]).itemsize, tmap[t[1]])
             for _, t in props[first_list:]]
    buf = np.frombuffer(body, np.uint8)
    starts = np.empty(n, np.int64)
    off = 0
    for i in range(n):
        starts[i] = off
        off += dt.itemsize
        for csize, isize, ctype in lists:
            cnt = int(buf[off]) if csize == 1 else int(np.frombuffer(body, endian + ctype, 1, off)[0])
            off += csize + cnt * isize
    idx = starts[:, None] + np.arange(dt.itemsize)[None, :]
    rec = buf[idx].copy().view(dt).reshape(n)
    xyz = np.stack([rec["x"], rec["y"], rec["z"]], axis=1).astype(np.float64)
    names = rec.dtype.names
    rgb = (np.stack([rec["red"], rec["green"], rec["blue"]], axis=1).astype(np.uint8)
           if "red" in names else np.full((n, 3), 180, np.uint8))
    return xyz, rgb


def _qvec_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def read_colmap_images(model_dir: Path) -> list[dict]:
    """Camera centers and cam-to-world rotations from images.bin (or images.txt)."""
    out = []
    txt = model_dir / "images.txt"
    if txt.exists():
        lines = [l for l in txt.read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
        for line in lines[::2]:
            p = line.split()
            q = np.array(list(map(float, p[1:5])))
            t = np.array(list(map(float, p[5:8])))
            R = _qvec_to_R(q)
            out.append({"name": p[9].replace("\\", "/"), "R_wc": R.T, "C": -R.T @ t})
        return out
    data = (model_dir / "images.bin").read_bytes()
    n = struct.unpack_from("<Q", data, 0)[0]
    off = 8
    for _ in range(n):
        _iid, = struct.unpack_from("<I", data, off)
        q = np.array(struct.unpack_from("<4d", data, off + 4))
        t = np.array(struct.unpack_from("<3d", data, off + 36))
        off += 4 + 32 + 24 + 4
        end = data.index(b"\x00", off)
        name = data[off:end].decode("utf-8", "replace").replace("\\", "/")
        off = end + 1
        npts = struct.unpack_from("<Q", data, off)[0]
        off += 8 + npts * 24
        R = _qvec_to_R(q)
        out.append({"name": name, "R_wc": R.T, "C": -R.T @ t})
    return out


# ---------------------------------------------------------------------------
# Ground frame


def ground_frame(images: list[dict], xyz: np.ndarray, ref: str = "front", cam_height_m: float = 1.30,
                 metres_per_unit: float | None = None):
    """Return (T, scale, traj) mapping world -> ground frame (x fwd, y left, z up, metres)."""
    refs = [im for im in images if im["name"].split("/")[0] == ref] or images
    refs.sort(key=lambda im: im["name"])
    C = np.array([im["C"] for im in refs])
    up = -np.mean([im["R_wc"][:, 1] for im in refs], axis=0)  # camera +Y is image-down
    up /= np.linalg.norm(up)
    # Forward: trajectory principal direction, projected off "up".
    d = C - C.mean(axis=0)
    _, _, vt = np.linalg.svd(d, full_matrices=False)
    fwd = vt[0] - up * (vt[0] @ up)
    if len(C) > 1 and fwd @ (C[-1] - C[0]) < 0:
        fwd = -fwd
    fwd /= np.linalg.norm(fwd)
    left = np.cross(up, fwd)
    R = np.stack([fwd, left, up])  # rows: new axes
    p = (xyz - C.mean(axis=0)) @ R.T
    traj = (C - C.mean(axis=0)) @ R.T
    # Road plane: points within a few traj-widths laterally, below the cameras.
    from scipy.spatial import cKDTree
    tree = cKDTree(traj[:, :2])
    dist, idx = tree.query(p[:, :2])
    lateral_scale = np.median(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1)) * 4 + 1e-9
    near = dist < lateral_scale
    below = p[:, 2] < traj[idx, 2]
    cand = near & below
    if cand.sum() < 50:
        cand = below
    # Height of the road under each camera = a high percentile of the "below" points
    # (the road surface is the upper envelope of what lies under the car).
    rel = traj[idx[cand], 2] - p[cand, 2]
    cam_h = float(np.percentile(rel, 35))
    scale = metres_per_unit if metres_per_unit else cam_height_m / max(cam_h, 1e-9)
    # Refine tilt: fit plane z = a x + b y + c to road candidates near the median.
    road = cand.copy()
    road[cand] = np.abs(rel - cam_h) < cam_h * 0.25
    if road.sum() > 100 and not metres_per_unit:
        A = np.c_[p[road, 0], p[road, 1], np.ones(road.sum())]
        coef, *_ = np.linalg.lstsq(A, p[road, 2], rcond=None)
        n = np.array([-coef[0], -coef[1], 1.0])
        n /= np.linalg.norm(n)
        # Rotate so that n -> +z (small correction).
        v = np.cross(n, [0, 0, 1.0])
        s, c = np.linalg.norm(v), n[2]
        if s > 1e-9:
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            Rt = np.eye(3) + vx + vx @ vx * ((1 - c) / s ** 2)
            R = Rt @ R
    origin = C.mean(axis=0)
    traj = (C - origin) @ R.T * scale
    # Road height: from the camera height when the scale came from it, else
    # measured (camera height above the fitted road, in metres).
    # The mount height is the most reliable road reference: night road surfaces have
    # few features, so the point-based estimate (cam_h) is only used for the scale
    # fallback when there is no metric scale.
    road_z = float(np.median(traj[:, 2])) - cam_height_m
    return {"R": R, "origin": origin, "scale": scale, "road_z": road_z}, traj


def to_ground(xyz: np.ndarray, frame: dict) -> np.ndarray:
    p = (xyz - frame["origin"]) @ frame["R"].T * frame["scale"]
    p[:, 2] -= frame["road_z"]
    return p


# ---------------------------------------------------------------------------
# Heightfield


def rasterise(p: np.ndarray, rgb: np.ndarray, traj: np.ndarray, cell: float, corridor: float,
              z_min: float = -2.0, z_max: float = 12.0, top_pct: float = 90.0) -> dict:
    from scipy.spatial import cKDTree
    keep = (p[:, 2] > z_min) & (p[:, 2] < z_max)
    tree = cKDTree(traj[:, :2])
    dist, _ = tree.query(p[:, :2])
    keep &= dist < corridor
    p, rgb = p[keep], rgb[keep]
    # Statistical outlier removal (mean distance to 8 neighbours).
    if len(p) > 50:
        t3 = cKDTree(p)
        dd, _ = t3.query(p, k=min(9, len(p)))
        md = dd[:, 1:].mean(axis=1)
        ok = md < np.median(md) + 2.5 * md.std()
        p, rgb = p[ok], rgb[ok]
    x0, y0 = p[:, 0].min() - cell, p[:, 1].min() - cell
    nx = int(np.ceil((p[:, 0].max() - x0) / cell)) + 2
    ny = int(np.ceil((p[:, 1].max() - y0) / cell)) + 2
    ix = ((p[:, 0] - x0) / cell).astype(int)
    iy = ((p[:, 1] - y0) / cell).astype(int)
    flat = iy * nx + ix
    order = np.argsort(flat, kind="stable")
    flat_s, z_s, c_s = flat[order], p[order, 2], rgb[order]
    starts = np.r_[0, np.flatnonzero(np.diff(flat_s)) + 1]
    ends = np.r_[starts[1:], len(flat_s)]
    H = np.full(nx * ny, np.nan, np.float32)
    COL = np.zeros((nx * ny, 3), np.uint8)
    CNT = np.zeros(nx * ny, np.int32)
    for s, e in zip(starts, ends):
        k = flat_s[s]
        H[k] = np.percentile(z_s[s:e], top_pct)
        COL[k] = np.median(c_s[s:e], axis=0)
        CNT[k] = e - s
    # Corridor mask on the grid.
    gx, gy = np.meshgrid(x0 + (np.arange(nx) + 0.5) * cell, y0 + (np.arange(ny) + 0.5) * cell)
    gd, _ = tree.query(np.c_[gx.ravel(), gy.ravel()])
    inside = (gd < corridor).reshape(ny, nx)
    return {"height": H.reshape(ny, nx), "color": COL.reshape(ny, nx, 3), "count": CNT.reshape(ny, nx),
            "inside": inside, "x0": x0, "y0": y0, "cell": cell, "traj": traj}


def clean_heightfield(hf: dict, min_count: int = 2, spike_m: float = 1.5, fill_iters: int = 200,
                      fill_max_m: float = 1.5, min_patch_m2: float = 3.0, keep_groups=None,
                      remove_spikes: bool = True, remove_floaters: bool = True) -> dict:
    """Remove spikes / sparse cells, fill holes inside the corridor, smooth lightly."""
    from scipy import ndimage
    H = hf["height"].copy()
    C = hf["color"].astype(np.float32).copy()
    valid = np.isfinite(H) & (hf["count"] >= min_count)
    H[~valid] = np.nan
    stats = {"cells": int(hf["inside"].sum()), "observed": int(valid.sum())}
    # Spikes: much higher (or lower) than the median of their neighbourhood.
    filled = np.where(valid, H, np.nanmedian(H) if valid.any() else 0)
    med = ndimage.median_filter(filled, size=5)
    spikes = valid & (np.abs(H - med) > spike_m)
    # Floaters: small isolated patches of measurements (night noise, glare).
    rest = valid & ~spikes
    lab, n = ndimage.label(rest, structure=np.ones((3, 3)))
    small = np.zeros_like(rest)
    if n:
        sizes = ndimage.sum(rest, lab, index=np.arange(1, n + 1))
        min_cells = max(4, int(min_patch_m2 / hf["cell"] ** 2))
        small = np.isin(lab, np.flatnonzero(sizes < min_cells) + 1)
    # Every removal is recorded as a numbered group (S = spike, F = floater) so a
    # person can review it and keep it (cleanup_overrides.json -> keep_groups).
    groups = []
    keep = set(keep_groups or [])
    restore = np.zeros_like(valid)
    for kind, mask in (("S", spikes), ("F", small)):
        gl, gn = ndimage.label(mask, structure=np.ones((3, 3)))
        if not gn:
            continue
        idx = ndimage.find_objects(gl)
        info = []
        for g in range(1, gn + 1):
            sl = idx[g - 1]
            m = gl[sl] == g
            yy, xx = np.nonzero(m)
            hv = H[sl][m]
            info.append((int(m.sum()), g, sl, yy.mean() + sl[0].start, xx.mean() + sl[1].start,
                         float(np.nanmedian(hv)), float(np.nanmax(hv)),
                         float(np.nanmax(np.abs(hv - med[sl][m]))) if kind == "S" else 0.0))
        info.sort(key=lambda r: (-r[0], r[3], r[4]))
        for k, (cells, g, sl, cy, cx, zmed, zmax, dev) in enumerate(info, 1):
            gid = f"{kind}{k}"
            groups.append({"id": gid, "kind": "spike" if kind == "S" else "floater", "cells": cells,
                           "area_m2": round(cells * hf["cell"] ** 2, 2),
                           "x": round(float(hf["x0"] + (cx + 0.5) * hf["cell"]), 2),
                           "y": round(float(hf["y0"] + (cy + 0.5) * hf["cell"]), 2),
                           "z_med": round(zmed, 2), "z_max": round(zmax, 2), "jump_m": round(dev, 2),
                           "bbox": [sl[0].start, sl[0].stop, sl[1].start, sl[1].stop]})
            if gid in keep:
                restore[sl] |= gl[sl] == g
    removed = ((spikes if remove_spikes else False) | (small if remove_floaters else False)) & ~restore
    H[removed] = np.nan
    valid &= ~removed
    stats["spikes_removed"] = int((spikes & ~restore).sum())
    stats["floater_patches_removed"] = sum(1 for g in groups if g["kind"] == "floater" and g["id"] not in keep)
    stats["groups_kept_by_review"] = sorted(keep & {g["id"] for g in groups})
    # Fill holes by iterative neighbour averaging (inside the corridor only).
    target = hf["inside"]
    known = valid.copy()
    Hf = np.where(known, H, 0.0)
    Cf = np.where(known[..., None], C, 0.0)
    k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.float32)
    for _ in range(fill_iters):
        todo = target & ~known
        if not todo.any():
            break
        w = ndimage.convolve(known.astype(np.float32), k, mode="constant")
        sh = ndimage.convolve(Hf, k, mode="constant")
        sc = np.stack([ndimage.convolve(Cf[..., i], k, mode="constant") for i in range(3)], axis=-1)
        new = todo & (w > 0)
        Hf[new] = sh[new] / w[new]
        Cf[new] = sc[new] / w[new][:, None]
        known |= new
    # Only small holes are interpolated. Unseen areas further than fill_max_m from
    # any measurement become flat local ground in neutral grey, so the print does
    # not show invented geometry (night footage only sees what the lights hit).
    dist = ndimage.distance_transform_edt(~valid) * hf["cell"]
    far = target & (dist > fill_max_m)
    if valid.any() and len(hf.get("traj", [])):
        # Unseen ground = the road surface under the driven path (the path IS a
        # road profile: camera height minus mount height, see ground_frame),
        # extended sideways from the nearest path point. Using nearby measured
        # cells instead lifted the "road" to snowbank height.
        from scipy.spatial import cKDTree
        ny, nx = Hf.shape
        gx, gy = np.meshgrid(hf["x0"] + (np.arange(nx) + 0.5) * hf["cell"],
                             hf["y0"] + (np.arange(ny) + 0.5) * hf["cell"])
        tr = hf["traj"]
        _, idx = cKDTree(tr[:, :2]).query(np.c_[gx.ravel(), gy.ravel()])
        road = (tr[idx, 2] - hf.get("cam_height_m", 1.3)).reshape(ny, nx)
        Hf[far] = road[far]
        Cf[far] = (128, 128, 128)
    stats["filled"] = int((known & ~valid & ~far).sum())
    stats["flat_unseen"] = int(far.sum())
    # Light smoothing of the surface (keeps edges of trees/poles reasonably).
    Hs = ndimage.median_filter(Hf, size=3)
    Hf = np.where(known, Hs, np.nan)
    out = dict(hf)
    out["height"] = Hf.astype(np.float32)
    out["color"] = np.clip(Cf, 0, 255).astype(np.uint8)
    out["valid"] = known & target
    out["stats"] = stats
    out["removals"] = groups
    return out


def apply_edits(hf: dict, edits_png: Path) -> dict:
    """edits.png from the cleanup editor, same grid size:
       red   = delete (cell removed from the print)
       blue  = flatten to the local ground level
       green = keep as-is (overrides auto cleanup; informational)"""
    import cv2
    from scipy import ndimage
    e = cv2.imread(str(edits_png), cv2.IMREAD_UNCHANGED)
    if e is None:
        return hf
    e = cv2.resize(e, (hf["height"].shape[1], hf["height"].shape[0]), interpolation=cv2.INTER_NEAREST)
    b, g, r = e[..., 0], e[..., 1], e[..., 2]
    a = e[..., 3] if e.shape[2] == 4 else np.full(b.shape, 255, np.uint8)
    delete = (a > 0) & (r > 150) & (g < 100) & (b < 100)
    flatten = (a > 0) & (b > 150) & (r < 100) & (g < 100)
    H = hf["height"].copy()
    if flatten.any():
        ground = ndimage.percentile_filter(np.nan_to_num(H, nan=0.0), 10, size=15)
        H[flatten] = ground[flatten]
    valid = hf["valid"] & ~delete
    out = dict(hf)
    out["height"], out["valid"] = H, valid
    out.setdefault("stats", {})["edited_delete"] = int(delete.sum())
    out["stats"]["edited_flatten"] = int(flatten.sum())
    return out


# ---------------------------------------------------------------------------
# Solid mesh


def heightfield_solid(hf: dict, base_mm: float, length_mm: float, z_exag: float = 1.0):
    """Closed triangle mesh (V, F, per-vertex colors, per-face colors) in millimetres."""
    H, valid, C = hf["height"], hf["valid"], hf["color"]
    ny, nx = H.shape
    cell = hf["cell"]
    extent = max(nx, ny) * cell
    mm_per_m = length_mm / extent
    zmin = np.nanmin(np.where(valid, H, np.nan))
    top = np.where(valid, (H - zmin) * z_exag * mm_per_m + base_mm, 0.0)
    # Vertices at cell centres; quads between 4 valid neighbouring cells.
    vid = -np.ones((ny, nx), np.int64)
    vid[valid] = np.arange(valid.sum())
    yy, xx = np.nonzero(valid)
    Vt = np.c_[xx * cell * mm_per_m, yy * cell * mm_per_m, top[valid]]
    Vb = Vt.copy()
    Vb[:, 2] = 0.0
    nv = len(Vt)
    V = np.vstack([Vt, Vb])
    col_v = np.vstack([C[valid], np.full((nv, 3), 90, np.uint8)])
    q = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    a = vid[:-1, :-1][q]; b = vid[:-1, 1:][q]; c = vid[1:, 1:][q]; d = vid[1:, :-1][q]
    top_f = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    bot_f = top_f[:, ::-1] + nv
    # Boundary edges of the quad surface -> walls. An edge is on the boundary
    # if it belongs to exactly one triangle-pair quad side.
    edges = np.r_[np.c_[a, b], np.c_[b, c], np.c_[c, d], np.c_[d, a]]
    key = np.sort(edges, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    boundary = edges[cnt[inv.ravel()] == 1]
    # Keep only vertices used by quads (drop isolated valid cells).
    walls = np.r_[np.c_[boundary[:, 1], boundary[:, 0], boundary[:, 0] + nv],
                  np.c_[boundary[:, 1], boundary[:, 0] + nv, boundary[:, 1] + nv]]
    F = np.r_[top_f, bot_f, walls]
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    V, col_v, F = V[used], col_v[used], remap[F]
    face_col = col_v[F].mean(axis=1).astype(np.uint8)
    # Walls/bottom in neutral grey.
    n_top = len(top_f)
    face_col[n_top:] = 90
    return V, F, col_v, face_col, {"mm_per_m": mm_per_m, "size_mm": (V.max(0) - V.min(0)).round(1).tolist()}


def write_env_mesh(hf: dict, path: Path) -> None:
    """Top surface only, in metres in the ground frame (for rendering / animation)."""
    H, valid, C = hf["height"], hf["valid"], hf["color"]
    ny, nx = H.shape
    vid = -np.ones((ny, nx), np.int64)
    vid[valid] = np.arange(valid.sum())
    yy, xx = np.nonzero(valid)
    V = np.c_[hf["x0"] + (xx + 0.5) * hf["cell"], hf["y0"] + (yy + 0.5) * hf["cell"], H[valid]]
    q = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    a = vid[:-1, :-1][q]; b = vid[:-1, 1:][q]; c = vid[1:, 1:][q]; d = vid[1:, :-1][q]
    F = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    write_ply(path, V, F, C[valid])


def write_obj(path: Path, V, F, col_v) -> None:
    with path.open("w", encoding="utf-8") as fh:
        fh.write("# teslavisionfake printable heightfield, units: mm, vertex colors r g b in 0..1\n")
        cv = col_v.astype(np.float32) / 255.0
        for (x, y, z), (r, g, b) in zip(V, cv):
            fh.write(f"v {x:.3f} {y:.3f} {z:.3f} {r:.4f} {g:.4f} {b:.4f}\n")
        for f in F + 1:
            fh.write(f"f {f[0]} {f[1]} {f[2]}\n")


def write_ply(path: Path, V, F, col_v) -> None:
    with path.open("wb") as fh:
        fh.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\n"
                  "property float x\nproperty float y\nproperty float z\n"
                  "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                  f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        vd = np.zeros(len(V), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
        vd["p"], vd["c"] = V, col_v
        fh.write(vd.tobytes())
        fd = np.zeros(len(F), dtype=[("n", "u1"), ("i", "<i4", 3)])
        fd["n"], fd["i"] = 3, F
        fh.write(fd.tobytes())


def write_3mf(path: Path, V, F, face_col, palette_size: int = 0) -> None:
    """3MF with a materials-extension colorgroup (one color per triangle).

    palette_size > 0 quantises colors to that many entries (useful for
    multi-filament printers, e.g. 4 for an AMS); 0 keeps per-triangle colors.
    """
    cols = face_col
    if palette_size and palette_size > 0:
        import cv2
        data = cols.astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        _, lab, centers = cv2.kmeans(data, palette_size, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        palette = centers.clip(0, 255).astype(np.uint8)
        idx = lab.ravel()
    else:
        palette, idx = np.unique(cols, axis=0, return_inverse=True)
        idx = idx.ravel()
    hexes = [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in palette]
    parts = ['<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
             'xmlns:m="http://schemas.microsoft.com/3dmanufacturing/material/2015/02">\n'
             '<metadata name="Title">teslavisionfake street corridor</metadata>\n<resources>\n'
             '<m:colorgroup id="1">\n']
    parts += [f'<m:color color="{h}"/>\n' for h in hexes]
    parts.append('</m:colorgroup>\n<object id="2" type="model" pid="1" pindex="0">\n<mesh>\n<vertices>\n')
    parts += [f'<vertex x="{x:.3f}" y="{y:.3f}" z="{z:.3f}"/>\n' for x, y, z in V]
    parts.append('</vertices>\n<triangles>\n')
    parts += [f'<triangle v1="{a}" v2="{b}" v3="{c}" pid="1" p1="{k}"/>\n' for (a, b, c), k in zip(F, idx)]
    parts.append('</triangles>\n</mesh>\n</object>\n</resources>\n<build>\n<item objectid="2"/>\n</build>\n</model>\n')
    content_types = ('<?xml version="1.0" encoding="UTF-8"?>\n'
                     '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                     '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                     '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
                     '</Types>')
    rels = ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("3D/3dmodel.model", "".join(parts))


def write_grid_images(hf: dict, out_dir: Path) -> None:
    """Grid-resolution images (row = +y) for the cleanup editor, before user edits."""
    import cv2
    valid = hf["valid"]
    col = hf["color"][..., ::-1].copy()
    col[~valid] = 0
    cv2.imwrite(str(out_dir / "grid_color.png"), np.dstack([col, (valid * 255).astype(np.uint8)]))
    z = np.where(valid, hf["height"], np.nan)
    lo, hi = np.nanpercentile(z, 2), np.nanpercentile(z, 98)
    hm = np.clip((np.nan_to_num(z, nan=lo) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    hm = cv2.applyColorMap(hm, cv2.COLORMAP_TURBO)
    cv2.imwrite(str(out_dir / "grid_height.png"), np.dstack([hm, (valid * 255).astype(np.uint8)]))
    tr = [[(x - hf["x0"]) / hf["cell"], (y - hf["y0"]) / hf["cell"]] for x, y in hf["traj"][:, :2]]
    (out_dir / "grid_meta.json").write_text(json.dumps({
        "width": int(valid.shape[1]), "height": int(valid.shape[0]), "cell_m": hf["cell"],
        "z_lo_m": float(lo), "z_hi_m": float(hi), "trajectory_px": tr}), encoding="utf-8")


def preview(hf: dict, dest: Path) -> None:
    import cv2
    H, valid = hf["height"], hf["valid"]
    col = hf["color"][..., ::-1].copy()
    col[~valid] = (40, 40, 40)
    z = np.where(valid, H, np.nan)
    lo, hi = np.nanpercentile(z, 2), np.nanpercentile(z, 98)
    hm = np.clip((np.nan_to_num(z, nan=lo) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    hm = cv2.applyColorMap(hm, cv2.COLORMAP_TURBO)
    hm[~valid] = (40, 40, 40)
    # Draw the trajectory.
    for img in (col, hm):
        for x, y in hf["traj"][:, :2]:
            u = int((x - hf["x0"]) / hf["cell"]); v = int((y - hf["y0"]) / hf["cell"])
            cv2.circle(img, (u, v), 1, (255, 255, 255), -1)
    out = np.hstack([col, hm])
    s = max(1, int(900 / out.shape[1]))
    out = cv2.resize(out, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(dest), np.flipud(out))


# ---------------------------------------------------------------------------


def build(chunk_dir: Path, cloud: Path | None = None, cell: float = 0.25, corridor: float = 20.0,
          length_mm: float = 180.0, base_mm: float = 3.0, z_exag: float = 1.0, palette: int = 0,
          ref: str = "front", cam_height_m: float = 1.30, edits: Path | None = None, z_max_m: float = 12.0,
          remove_spikes: bool = True, remove_floaters: bool = True) -> dict:
    out_dir = chunk_dir / "08_print"
    out_dir.mkdir(parents=True, exist_ok=True)
    params = {"cloud": str(cloud) if cloud else None, "cell": cell, "corridor": corridor, "length_mm": length_mm,
              "base_mm": base_mm, "z_exag": z_exag, "palette": palette, "ref": ref, "cam_height_m": cam_height_m}
    (out_dir / "print_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    model = chunk_dir / "03_sparse" / "0"
    if cloud is None:
        for cand in (chunk_dir / "04_dense" / "dense.ply", chunk_dir / "04_dense" / "scene_dense.ply", model / "sparse.ply"):
            if cand.exists():
                cloud = cand
                break
    if cloud is None:
        raise FileNotFoundError("No point cloud: run align (and ideally dense) first.")
    LOGGER.info("Point cloud: %s", cloud)
    xyz, rgb = read_ply_points(cloud)
    images = read_colmap_images(model)
    metric = model / "metric.json"
    mpu = json.loads(metric.read_text(encoding="utf-8"))["metres_per_model_unit"] if metric.exists() else None
    if mpu:
        LOGGER.info("Metric scale from HUD speed: %.3f m per model unit", mpu)
    frame, traj = ground_frame(images, xyz, ref=ref, cam_height_m=cam_height_m, metres_per_unit=mpu)
    p = to_ground(xyz, frame)
    traj = traj.copy()
    traj[:, 2] -= frame["road_z"]
    LOGGER.info("%d points, %d cameras; scale %.3f m/unit; path length %.1f m", len(p), len(images),
                frame["scale"], float(np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1).sum()))
    (out_dir / "ground_frame.json").write_text(json.dumps({
        "R": frame["R"].tolist(), "origin": frame["origin"].tolist(), "scale": frame["scale"],
        "road_z": frame["road_z"], "ref": ref,
        "note": "ground = (world - origin) @ R.T * scale, then z -= road_z. x forward, y left, z up, metres."},
        indent=2), encoding="utf-8")
    hf = rasterise(p, rgb, traj, cell=cell, corridor=corridor, z_max=z_max_m)
    hf["cam_height_m"] = cam_height_m
    ov = chunk_dir / "08_print" / "cleanup_overrides.json"
    keep_groups = json.loads(ov.read_text(encoding="utf-8")).get("keep_groups", []) if ov.exists() else []
    hf = clean_heightfield(hf, keep_groups=keep_groups, remove_spikes=remove_spikes, remove_floaters=remove_floaters)
    (out_dir / "removals.json").write_text(json.dumps(hf.get("removals", []), indent=1), encoding="utf-8")
    write_grid_images(hf, out_dir)
    edits = edits or (out_dir / "edits.png")
    if edits.exists():
        LOGGER.info("Applying cleanup edits from %s", edits)
        hf = apply_edits(hf, edits)
    np.savez_compressed(out_dir / "heightfield.npz", height=hf["height"], color=hf["color"], valid=hf["valid"],
                        x0=hf["x0"], y0=hf["y0"], cell=hf["cell"], traj=hf["traj"])
    preview(hf, out_dir / "preview_top.png")
    V, F, col_v, face_col, info = heightfield_solid(hf, base_mm=base_mm, length_mm=length_mm, z_exag=z_exag)
    write_env_mesh(hf, out_dir / "environment_m.ply")
    write_obj(out_dir / "print.obj", V, F, col_v)
    write_ply(out_dir / "print.ply", V, F, col_v)
    write_3mf(out_dir / "print.3mf", V, F, face_col, palette_size=palette)
    info.update({"cloud": str(cloud), "cell_m": cell, "corridor_m": corridor, "scale_m_per_unit": frame["scale"],
                 "vertices": int(len(V)), "triangles": int(len(F)), "stats": hf.get("stats", {})})
    try:
        import trimesh
        tm = trimesh.Trimesh(V, F, process=False)
        info["watertight"] = bool(tm.is_watertight)
        info["volume_mm3"] = round(float(tm.volume), 1) if tm.is_watertight else None
    except Exception as exc:  # noqa: BLE001
        info["watertight"] = f"unchecked ({exc})"
    (out_dir / "print_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    LOGGER.info("Print solid: %s mm, %d triangles, watertight=%s -> %s", info["size_mm"], len(F),
                info.get("watertight"), out_dir)
    return info


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="Make a printable colored solid from a reconstructed chunk")
    ap.add_argument("chunk", nargs="?", default="work/chunk_01")
    ap.add_argument("--cloud", type=Path)
    ap.add_argument("--cell", type=float, default=0.25, help="grid cell in metres")
    ap.add_argument("--corridor", type=float, default=20.0, help="half-width around the path, metres")
    ap.add_argument("--length-mm", type=float, default=180.0, help="longest side of the print")
    ap.add_argument("--base-mm", type=float, default=3.0)
    ap.add_argument("--z-exag", type=float, default=1.0, help="vertical exaggeration")
    ap.add_argument("--palette", type=int, default=0, help="quantise 3MF colors (e.g. 4 for AMS); 0 = full color")
    ap.add_argument("--edits", type=Path)
    args = ap.parse_args()
    build(Path(args.chunk), cloud=args.cloud, cell=args.cell, corridor=args.corridor, length_mm=args.length_mm,
          base_mm=args.base_mm, z_exag=args.z_exag, palette=args.palette, edits=args.edits)


if __name__ == "__main__":
    main()
