#!/usr/bin/env python3
"""Textured ground surface for the viewer: project the real camera frames onto
the street's height field.

Night footage gives almost no dense points on dark asphalt, but every camera
pose and lens is known, so the road surface can be *coloured* directly from the
frames: each texel (x, y on the ground, z from the height field) takes its colour
from the frame that saw it closest (front camera first, then pillars/repeaters).

Output: <out>/ground.glb (a mesh in the ground frame, metres, z up, with a texture).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

import envmap

LOGGER = logging.getLogger("ground_texture")


def bare_terrain(chunk: Path, H: np.ndarray, x0: float, y0: float, cell: float,
                 quantile: float = 0.08, min_pts: int = 3, window_m: float = 6.0) -> np.ndarray:
    """Ground under trees: a low quantile of the dense points per cell (winter trees
    are bare, so the snow under them is seen), not the top surface the print uses.

    Cells with too few points fall back to H. A grey opening then removes anything
    narrower than window_m still standing (bushes, posts, clumps seen only from the
    side) and the result never rises above H.
    """
    import printable
    from scipy.ndimage import gaussian_filter, grey_opening, median_filter
    ny, nx = H.shape
    cloud = next((p for p in (chunk / "04_dense" / "dense.ply", chunk / "03_sparse" / "0" / "sparse.ply")
                  if p.exists()), None)
    T = H.copy()
    if cloud is not None:
        xyz, _ = printable.read_ply_points(cloud)
        gf = json.loads((chunk / "08_print" / "ground_frame.json").read_text(encoding="utf-8"))
        p = printable.to_ground(xyz, {"R": np.array(gf["R"]), "origin": np.array(gf["origin"]),
                                      "scale": gf["scale"], "road_z": gf["road_z"]})
        ix = ((p[:, 0] - x0) / cell).astype(np.int64)
        iy = ((p[:, 1] - y0) / cell).astype(np.int64)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (p[:, 2] > -4) & (p[:, 2] < 25)
        key, z = iy[ok] * nx + ix[ok], p[ok, 2]
        order = np.lexsort((z, key))
        key, z = key[order], z[order]
        starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
        counts = np.diff(np.r_[starts, len(key)])
        good = counts >= min_pts
        pick = starts[good] + (counts[good] * quantile).astype(np.int64)
        low = np.full(ny * nx, np.nan, np.float32)
        low[key[pick]] = z[pick]
        low = low.reshape(ny, nx)
        # Isolated low outliers (noise below the road) -> median of the neighbourhood.
        filled = np.where(np.isfinite(low), low, H)
        filled = np.where(np.isfinite(filled), filled, np.nanmedian(H))
        med = median_filter(filled, size=5)
        low = np.where(np.isfinite(low) & (low < med - 0.5), med, low)
        T = np.where(np.isfinite(low), np.minimum(low, np.where(np.isfinite(H), H, low)), H)
    T = np.where(np.isfinite(T), T, np.nanmedian(T))
    k = max(3, int(round(window_m / cell)) | 1)
    T = grey_opening(T, size=(k, k))
    T = gaussian_filter(T, sigma=max(1.0, 0.6 / cell))
    return np.where(np.isfinite(H) | np.isfinite(T), T, np.nan).astype(np.float32)


def build(chunk: Path, out_glb: Path, texel_m: float = 0.05, mesh_step: int = 3, margin_m: float = 40.0,
          cam_height_m: float = 1.30,
          cams=("front", "left_pillar", "right_pillar"),
          max_dist_m: float = 28.0, gain: float = 1.6, max_texture: int = 16384,
          terrain_window_m: float = 6.0) -> Path:
    import cv2
    import trimesh
    from PIL import Image

    hf = np.load(chunk / "08_print" / "heightfield.npz")
    H, cell, x0, y0 = hf["height"], float(hf["cell"]), float(hf["x0"]), float(hf["y0"])
    valid = hf["valid"]
    # The print keeps the top of everything (tree crowns); as a closed ground surface
    # that turned every tree into a solid hill. Use the bare terrain instead; the
    # trees stay visible as points.
    if terrain_window_m > 0:
        H = np.where(valid, bare_terrain(chunk, np.where(valid, H, np.nan), x0, y0, cell,
                                         window_m=terrain_window_m), np.nan)
    gf = json.loads((chunk / "08_print" / "ground_frame.json").read_text(encoding="utf-8"))
    Rg, origin, scale, road_z = np.array(gf["R"]), np.array(gf["origin"]), gf["scale"], gf["road_z"]
    model = chunk / "03_sparse" / "0"
    cameras = envmap.read_cameras_txt(model / "cameras.txt")
    images = [im for im in envmap.read_images_txt(model / "images.txt") if im["name"].split("/")[0] in cams]
    frames_dir, masks_dir = chunk / "01_frames", chunk / "02_masks"

    # Extend the ground well beyond the measured corridor so the scene sits on a
    # continuous surface: unseen ground follows the road's height profile (the
    # driven path minus the camera mount height) and blends into measured banks.
    pad = int(round(margin_m / cell))
    H = np.pad(H, pad, constant_values=np.nan)
    valid = np.pad(valid, pad, constant_values=False)
    x0 -= pad * cell
    y0 -= pad * cell
    ny, nx = H.shape
    from scipy.spatial import cKDTree
    trj = hf["traj"]
    gxc = x0 + (np.arange(nx) + 0.5) * cell
    gyc = y0 + (np.arange(ny) + 0.5) * cell
    CX, CY = np.meshgrid(gxc, gyc)
    _, ti = cKDTree(trj[:, :2]).query(np.c_[CX.ravel(), CY.ravel()])
    road = (trj[ti, 2] - cam_height_m).reshape(ny, nx).astype(np.float32)
    Hin = cv2.inpaint(np.where(valid, H, road).astype(np.float32), (~valid).astype(np.uint8), 5, cv2.INPAINT_NS)
    dist = cv2.distanceTransform((~valid).astype(np.uint8), cv2.DIST_L2, 5) * cell
    blend = np.exp(-dist / 6.0)
    H = np.where(valid, H, road + (Hin - road) * blend).astype(np.float32)
    measured = valid.copy()
    valid = np.ones_like(valid)

    # Texture grid over the (extended) height field (phones: max_texture 4096).
    texel_m = max(texel_m, max(nx, ny) * cell / max_texture)
    W, Ht = int(nx * cell / texel_m), int(ny * cell / texel_m)
    gx = x0 + (np.arange(W) + 0.5) * texel_m
    gy = y0 + (np.arange(Ht) + 0.5) * texel_m
    # Bilinear height lookup.
    Hs = np.where(valid, H, np.nan)
    Hf = cv2.inpaint(np.nan_to_num(Hs, nan=0).astype(np.float32), (~valid).astype(np.uint8), 3, cv2.INPAINT_NS) \
        if (~valid).any() else Hs.astype(np.float32)
    mapx = ((gx - x0) / cell - 0.5).astype(np.float32)
    mapy = ((gy - y0) / cell - 0.5).astype(np.float32)
    MX, MY = np.meshgrid(mapx, mapy)
    Z = cv2.remap(Hf, MX, MY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.remap(valid.astype(np.uint8) * 255, MX, MY, cv2.INTER_NEAREST) > 0
    GX, GY = np.meshgrid(gx, gy)
    tex = np.zeros((Ht, W, 3), np.float32)
    wsum = np.zeros((Ht, W), np.float32)
    cam_w = {"front": 1.0, "left_pillar": 0.6, "right_pillar": 0.6}

    def to_ground(C):
        g = Rg @ (C - origin) * scale
        g[2] -= road_z
        return g

    for n, im in enumerate(images):
        cname, fname = im["name"].split("/", 1)
        C = to_ground(im["C"])
        # Only texels near this camera.
        xs = np.flatnonzero(np.abs(gx - C[0]) < max_dist_m)
        ys = np.flatnonzero(np.abs(gy - C[1]) < max_dist_m)
        if not len(xs) or not len(ys):
            continue
        sl = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))
        P = np.stack([GX[sl], GY[sl], Z[sl]], -1).reshape(-1, 3)
        dist = np.linalg.norm(P - C, axis=1)
        sel = (dist < max_dist_m) & (inside[sl].ravel())
        if not sel.any():
            continue
        # ground -> world (model units) -> camera
        Pw = (P[sel] + [0, 0, road_z]) / scale @ Rg + origin
        Xc = Pw @ im["R_cw"].T + im["t"]
        cam = cameras[im["camera_id"]]
        uv, ok = envmap.project(cam, Xc)
        if not ok.any():
            continue
        img = cv2.imread(str(frames_dir / cname / fname))
        msk = cv2.imread(str(masks_dir / cname / f"{fname}.png"), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        u, v = uv[ok, 0], uv[ok, 1]
        # Feather towards the image border and masked areas (hood, road users):
        # hard cut-offs repeated frame after frame left a saw-tooth on the road.
        okm = (msk > 127) if msk is not None else np.ones(img.shape[:2], bool)
        okm = okm.copy()
        okm[[0, -1], :] = False
        okm[:, [0, -1]] = False
        ramp = 0.06 * max(img.shape[:2])
        feather = np.clip(cv2.distanceTransform(okm.astype(np.uint8), cv2.DIST_L2, 3) / ramp, 0, 1)
        fu = np.clip(u.astype(int), 0, okm.shape[1] - 1)
        fv = np.clip(v.astype(int), 0, okm.shape[0] - 1)
        fw = feather[fv, fu]
        keep = fw > 0
        fw = fw[keep]
        idx_sel = np.flatnonzero(sel)[np.flatnonzero(ok)[keep]]
        d = dist[idx_sel]
        # Grazing angle: height of the camera above the texel vs distance. Very
        # flat views smear (and project trees onto the ground), so weight them down.
        dz = C[2] - P[idx_sel, 2]
        elev = np.clip(dz / np.maximum(d, 1e-3), 0.0, 1.0)
        w = cam_w.get(cname, 0.5) * fw * elev ** 1.5 / np.maximum(d, 3.0) ** 1.2
        col = envmap._bilinear(img, u[keep].astype(np.float32), v[keep].astype(np.float32))
        sub_tex = tex[sl].reshape(-1, 3)
        sub_w = wsum[sl].reshape(-1)
        np.add.at(sub_tex, idx_sel, col * w[:, None])
        np.add.at(sub_w, idx_sel, w)
        tex[sl] = sub_tex.reshape(tex[sl].shape)
        wsum[sl] = sub_w.reshape(wsum[sl].shape)
        if n % 100 == 0:
            LOGGER.info("  %d/%d images", n, len(images))
    seen = wsum > 0
    tex[seen] /= wsum[seen][:, None]
    tex = np.clip(tex * gain, 0, 255).astype(np.uint8)
    # Fill small holes, darken never-seen texels.
    hole = (~seen).astype(np.uint8)
    tex = cv2.inpaint(tex, hole * 255, 4, cv2.INPAINT_TELEA) if hole.any() else tex
    far = cv2.distanceTransform(hole, cv2.DIST_L2, 5) * texel_m > 1.0
    # Holes enclosed by seen ground (behind a tree clump) take the surrounding
    # colour; only the open outer area stays dark night ground.
    n_lab, lab = cv2.connectedComponents(far.astype(np.uint8), connectivity=4)
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    enclosed = far & ~np.isin(lab, border)
    # Unseen patches inside the measured corridor (behind trees, open to the side)
    # are filled too; only ground outside the reconstruction stays dark.
    meas_tex = cv2.remap(measured.astype(np.uint8) * 255, MX, MY, cv2.INTER_NEAREST) > 0
    enclosed |= far & meas_tex
    if enclosed.any():
        small = cv2.resize(tex, (W // 8, Ht // 8), interpolation=cv2.INTER_AREA)
        m = cv2.resize(enclosed.astype(np.uint8) * 255, (W // 8, Ht // 8), interpolation=cv2.INTER_LINEAR)
        small = cv2.inpaint(small, (m > 0).astype(np.uint8) * 255, 6, cv2.INPAINT_TELEA)
        tex[enclosed] = cv2.resize(small, (W, Ht), interpolation=cv2.INTER_LINEAR)[enclosed]
    tex[far & ~enclosed] = (26, 27, 30)   # never seen by a camera: dark night ground
    # Filler layer: texels no camera saw are estimated. Mute them (half saturation,
    # a bit darker) and write <name>_filler.png (white = measured, black = filler)
    # so the viewer can show or hide the estimate.
    filler = far & enclosed
    if filler.any():
        grey = tex[filler].astype(np.float32).mean(axis=1, keepdims=True)
        tex[filler] = np.clip((0.5 * tex[filler] + 0.5 * grey) * 0.8, 0, 255).astype(np.uint8)
    fmask = np.where(far, 0, 255).astype(np.uint8)
    fs = min(1.0, 4096 / max(W, Ht))
    fmask = cv2.resize(fmask, (max(1, int(W * fs)), max(1, int(Ht * fs))), interpolation=cv2.INTER_AREA)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_glb.with_name(out_glb.stem + "_filler.png")), fmask)
    LOGGER.info("Ground texture %dx%d, %.0f%% of texels seen by a camera", W, Ht, 100 * seen.mean())

    # Mesh: height field on a coarser grid, UVs into the texture.
    st = mesh_step
    ix = np.arange(0, nx, st); iy = np.arange(0, ny, st)
    vx = x0 + (ix + 0.5) * cell; vy = y0 + (iy + 0.5) * cell
    VX, VY = np.meshgrid(vx, vy)
    VZ = Hf[np.ix_(iy, ix)]
    V = np.stack([VX, VY, VZ], -1).reshape(-1, 3)
    # trimesh uses OpenGL UVs (v = 0 at the image's BOTTOM row) and flips on glTF
    # export; texture row 0 is y0, so v = 1 - (y - y0) / height.
    U = np.stack([(VX - x0) / (W * texel_m), 1.0 - (VY - y0) / (Ht * texel_m)], -1).reshape(-1, 2)
    m, n_ = len(iy), len(ix)
    keepq = valid[np.ix_(iy, ix)]
    q = keepq[:-1, :-1] & keepq[1:, :-1] & keepq[:-1, 1:] & keepq[1:, 1:]
    a = (np.arange(m - 1)[:, None] * n_ + np.arange(n_ - 1)[None, :])[q]
    F = np.r_[np.c_[a, a + 1, a + n_ + 1], np.c_[a, a + n_ + 1, a + n_]]
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(tex[..., ::-1]),
                                                   roughnessFactor=0.9, metallicFactor=0.0)
    mesh = trimesh.Trimesh(V, F, visual=trimesh.visual.TextureVisuals(uv=U, material=material), process=False)
    mesh.remove_unreferenced_vertices()
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out_glb)
    LOGGER.info("Wrote %s (%d faces)", out_glb, len(mesh.faces))
    return out_glb


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", nargs="?", default="work/chunk_01", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    build(a.chunk, a.out or (a.chunk / "11_explore" / "ground.glb"))
