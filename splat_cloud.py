"""Export trained v2 splats as a colored point cloud in COLMAP world units.

The splats live in the print's ground frame (08_print/ground_frame.json). printable.py
expects COLMAP world points, so this undoes that transform. The splat cloud is much
denser than the MVS cloud on night drives, which makes a fuller print.

    python splat_cloud.py work_car/chunk_02 [--splat 12_splat] [--min-opacity 0.5]
    python printable.py work_car/chunk_02 --cloud work_car/chunk_02/12_splat/cloud_world.ply --cell 0.3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

C0 = 0.28209479177387814


@torch.no_grad()
def topdown(p: dict, L: float, ctr: np.ndarray, res: float, min_alpha: float, tile: int = 1024):
    """Orthographic top-down render in tiles: colour, surface height and coverage per pixel."""
    from gsplat import rasterization
    dev = "cuda"
    means = (p["means"].float() * L + torch.tensor(ctr, dtype=torch.float32)).to(dev)
    scales = torch.exp(p["scales"].float() + np.log(L)).to(dev)
    quats = p["quats"].float().to(dev)
    op = torch.sigmoid(p["opacities"].float()).reshape(-1).to(dev)
    cols = torch.cat([p["sh0"], p["shN"]], 1).float().to(dev)
    sh = int(round(np.sqrt(cols.shape[1]))) - 1
    lo = torch.quantile(means[::50, :2].cpu(), 0.001, dim=0).numpy()
    hi = torch.quantile(means[::50, :2].cpu(), 0.999, dim=0).numpy()
    ztop = float(torch.quantile(means[::50, 2].cpu(), 0.999)) + 5.0
    span = tile * res
    pts, rgbs = [], []
    for x0 in np.arange(lo[0], hi[0], span):
        for y0 in np.arange(lo[1], hi[1], span):
            c = np.array([x0 + span / 2, y0 + span / 2, ztop])
            # looking down: cam x = world x, cam y = -world y, cam z = -world z
            R = np.diag([1.0, -1.0, -1.0])
            V = np.eye(4, dtype=np.float32)
            V[:3, :3], V[:3, 3] = R, -R @ c
            K = np.array([[1 / res, 0, tile / 2], [0, 1 / res, tile / 2], [0, 0, 1]], np.float32)
            img, alpha, _ = rasterization(means, quats, scales, op, cols,
                                          torch.from_numpy(V)[None].to(dev), torch.from_numpy(K)[None].to(dev),
                                          tile, tile, sh_degree=sh, near_plane=0.01, far_plane=1e4,
                                          camera_model="ortho", render_mode="RGB+ED", packed=False)
            img, alpha = img[0].cpu().numpy(), alpha[0, ..., 0].cpu().numpy()
            m = alpha >= min_alpha
            if not m.any():
                continue
            v, u = np.nonzero(m)
            X = x0 + (u + 0.5) * res
            Y = y0 + span - (v + 0.5) * res
            Z = ztop - img[v, u, 3]
            pts.append(np.stack([X, Y, Z], 1))
            rgbs.append(np.clip(img[v, u, :3], 0, 1))
    g, rgb = np.concatenate(pts), np.concatenate(rgbs)
    return g, rgb, len(g)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chunk", type=Path)
    ap.add_argument("--splat", default="12_splat")
    ap.add_argument("--min-opacity", type=float, default=0.5)
    ap.add_argument("--max-size-m", type=float, default=0.5, help="drop splats larger than this (sky, blur)")
    ap.add_argument("--topdown", type=float, default=0.0,
                    help="instead of splat centres, render the splats straight down (orthographic) "
                         "at this many metres per pixel and keep one point per covered pixel")
    a = ap.parse_args()

    p = torch.load(a.chunk / a.splat / "params.pt", map_location="cpu", weights_only=False)
    L, ctr = float(p["L"]), np.asarray(p["ctr"], np.float64)
    g = p["means"].double().numpy() * L + ctr
    op = torch.sigmoid(p["opacities"].float()).numpy().reshape(-1)
    size = np.exp(p["scales"].float().numpy() + np.log(L)).max(1)
    rgb = np.clip(0.5 + C0 * p["sh0"].float().numpy().reshape(len(g), 3), 0, 1)
    if a.topdown:
        g, rgb, n0 = topdown(p, L, ctr, a.topdown, a.min_opacity)
        keep = np.ones(n0, bool)
    else:
        keep = (op >= a.min_opacity) & (size <= a.max_size_m)
        g, rgb = g[keep], rgb[keep]

    fr = json.loads((a.chunk / "08_print" / "ground_frame.json").read_text(encoding="utf-8"))
    R, origin, s = np.asarray(fr["R"]), np.asarray(fr["origin"]), float(fr["scale"])
    g = g.copy()
    g[:, 2] += float(fr.get("road_z", 0.0))
    world = (g / s) @ R + origin

    out = a.chunk / a.splat / "cloud_world.ply"
    v = np.empty(len(world), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                     ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v["x"], v["y"], v["z"] = world.T.astype(np.float32)
    c = (rgb * 255 + 0.5).astype(np.uint8)
    v["red"], v["green"], v["blue"] = c.T
    with open(out, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        f.write(v.tobytes())
    print(f"{keep.sum()} of {len(keep)} splats -> {out}")


if __name__ == "__main__":
    main()
