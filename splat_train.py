#!/usr/bin/env python3
"""Train a 3D Gaussian splat of a chunk with gsplat (CUDA), local only.

Input:  04_dense/undistorted (pinhole views from dense_prep.py, moving road users
        and the ego car already blacked out) + 04_dense/dense.ply as the start.
Output: 12_splat/scene.splat       all splats, sorted by importance
        12_splat/scene_lite.splat  the first --lite splats (phones)
        12_splat/preview/*.jpg     render vs photo for a few views

Everything is trained directly in the viewer's ground frame (x fwd, y left,
z up, metres), so the files drop into the web viewer as they are.

  python splat_train.py work_car/chunk_01 [--steps 30000] [--cap 1500000]

Windows: gsplat compiles its CUDA kernels on first use; run inside a Visual
Studio x64 developer prompt (vcvars64.bat) with TORCH_CUDA_ARCH_LIST set.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import envmap
import printable

C0 = 0.28209479177387814


def load_frame(chunk: Path):
    gf = json.loads((chunk / "08_print" / "ground_frame.json").read_text(encoding="utf-8"))
    return np.array(gf["R"]), np.array(gf["origin"]), float(gf["scale"]), float(gf["road_z"])


def load_views(chunk: Path, max_w: int, cams_keep: list | None = None):
    und = chunk / "04_dense" / "undistorted"
    cams = envmap.read_cameras_txt(und / "sparse" / "cameras.txt")
    ims = envmap.read_images_txt(und / "sparse" / "images.txt")
    Rg, o, s, rz = load_frame(chunk)
    zr = np.array([0, 0, rz])
    views = []
    for im in ims:
        if cams_keep and im["name"].split("/")[0] not in cams_keep:
            continue
        cam = cams[im["camera_id"]]
        img = cv2.imread(str(und / "images" / im["name"]))
        if img is None:
            continue
        if cam["model"] == "PINHOLE":
            fx, fy, cx, cy = cam["params"]
        else:
            fx = fy = cam["params"][0]
            cx, cy = cam["params"][1:3]
        k = min(1.0, max_w / img.shape[1])
        if k < 1:
            img = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        K = np.array([[fx * k, 0, cx * k], [0, fy * k, cy * k], [0, 0, 1]], np.float32)
        # world->cam in ground metres: x_c*s = R_cw Rg^T (g + zr) + s (R_cw o + t)
        R = im["R_cw"] @ Rg.T
        t = R @ zr + s * (im["R_cw"] @ o + im["t"])
        V = np.eye(4, dtype=np.float32)
        V[:3, :3], V[:3, 3] = R, t
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        valid = (rgb.max(axis=2) > 2).astype(np.uint8)          # blacked-out mask / outside lens
        valid = cv2.erode(valid, np.ones((5, 5), np.uint8))
        views.append({"name": im["name"], "cam": im["name"].split("/")[0], "K": K, "V": V,
                      "rgb": torch.from_numpy(rgb), "valid": torch.from_numpy(valid), "w": w, "h": h,
                      "C": -R.T @ t})
    return views


def init_points(chunk: Path, views, n_max: int, corridor: float):
    xyz, rgb = printable.read_ply_points(chunk / "04_dense" / "dense.ply")
    Rg, o, s, rz = load_frame(chunk)
    p = printable.to_ground(xyz, {"R": Rg, "origin": o, "scale": s, "road_z": rz})
    C = np.array([v["C"] for v in views])
    keep = (p[:, 2] > -6) & (p[:, 2] < 30)
    p, rgb = p[keep], rgb[keep]
    # within `corridor` metres (xy) of some camera
    from scipy.spatial import cKDTree
    d, _ = cKDTree(C[:, :2]).query(p[:, :2], k=1)
    p, rgb = p[d < corridor], rgb[d < corridor]
    # voxel thin to n_max
    vox = 0.04
    while True:
        key = np.floor(p / vox).astype(np.int64)
        _, idx = np.unique(key, axis=0, return_index=True)
        if len(idx) <= n_max:
            break
        vox *= 1.25
    print(f"init: {len(idx)} points (voxel {vox:.3f} m) from {len(xyz)}")
    p, rgb = p[idx].astype(np.float32), rgb[idx].astype(np.float32) / 255
    # Night asphalt has almost no dense points: seed the ground surface from the
    # textured ground mesh (11_explore / ground_texture.py), colours from its texture.
    g = ground_seed(chunk, C, corridor=min(corridor, 30.0))
    if g is not None:
        p, rgb = np.r_[p, g[0]], np.r_[rgb, g[1]]
    # nothing inside the car / right at a lens
    dc, _ = cKDTree(C).query(p, k=1)
    keep = dc > 2.0
    return p[keep], rgb[keep]


def ground_seed(chunk: Path, C: np.ndarray, corridor: float, spacing: float = 0.12):
    import trimesh
    glb = next((q for q in (chunk / "11_explore" / "ground.glb", Path("docs/ground.glb")) if q.exists()), None)
    if glb is None:
        return None
    mesh = trimesh.load(glb, force="mesh")
    area = float(mesh.area)
    n = int(min(3_000_000, area / spacing ** 2))
    pts, fidx = trimesh.sample.sample_surface(mesh, n, seed=0)
    tri = mesh.triangles[fidx]
    bary = trimesh.triangles.points_to_barycentric(tri, pts)
    uv = (mesh.visual.uv[mesh.faces[fidx]] * bary[:, :, None]).sum(1)
    tex = np.asarray(mesh.visual.material.baseColorTexture.convert("RGB"))
    th, tw = tex.shape[:2]
    u = np.clip((uv[:, 0] % 1) * (tw - 1), 0, tw - 1).astype(int)
    v = np.clip((1 - uv[:, 1] % 1) * (th - 1), 0, th - 1).astype(int)
    cols = tex[v, u].astype(np.float32) / 255
    pts = np.asarray(pts, np.float32)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(C[:, :2]).query(pts[:, :2], k=1)
    keep = d < corridor
    print(f"ground seed: {keep.sum()} points from {glb}")
    return pts[keep], cols[keep]


def read_dmap(path: Path, header_only: bool = False):
    """OpenMVS .dmap: (image name, depth [h,w] in scene units, confidence or None)."""
    import struct
    f = path.read_bytes() if not header_only else path.open("rb").read(4096)
    _, typ, _ = struct.unpack_from("<HBB", f, 0)
    iw, ih, dw, dh = struct.unpack_from("<IIII", f, 4)
    o = 4 + 16 + 8
    ln, = struct.unpack_from("<H", f, o)
    name = f[o + 2:o + 2 + ln].decode(errors="replace")
    if header_only:
        return name, None, None
    o += 2 + ln
    nid, = struct.unpack_from("<I", f, o)
    o += 4 + 4 * nid + 72 + 72 + 24
    n = dw * dh
    D = np.frombuffer(f, "<f4", n, o).reshape(dh, dw)
    o += 4 * n
    if typ & 2:
        o += 12 * n
    conf = np.frombuffer(f, "<f4", n, o).reshape(dh, dw) if typ & 4 else None
    return name, D, conf


def read_colmap_depth(path: Path) -> np.ndarray:
    """COLMAP depth map (stereo/depth_maps/*.bin): 'w&h&c&' header, column-major float32."""
    with path.open("rb") as fh:
        head = b""
        while head.count(b"&") < 3:
            head += fh.read(1)
        w, h, c = (int(x) for x in head.decode().split("&")[:3])
        D = np.fromfile(fh, np.float32, w * h * c).reshape((w, h, c), order="F")
    return np.ascontiguousarray(np.transpose(D, (1, 0, 2))[:, :, 0])


def mvs_depth_index(chunk: Path) -> dict:
    """{view name: loader() -> (depth in scene units, confidence or None)} from OpenMVS
    .dmap files, else COLMAP geometric depth maps (mesh.dense_backend: colmap)."""
    dense = chunk / "04_dense"
    index = {}
    for fn in sorted(dense.glob("depth*.dmap")):
        name, _, _ = read_dmap(fn, header_only=True)
        index[name.split("images/", 1)[-1]] = (lambda f=fn: read_dmap(f)[1:])
    if not index:
        root = dense / "undistorted" / "stereo" / "depth_maps"
        for fn in sorted(root.glob("*/*.geometric.bin")):
            name = fn.relative_to(root).as_posix()[: -len(".geometric.bin")]
            index[name] = (lambda f=fn: (read_colmap_depth(f), None))
    return index


def mvs_depth_targets(chunk: Path, views, ds: int, scale: float, min_conf: float = 0.35):
    """Merge OpenMVS / COLMAP per-view depth (where confident) into each view's coarse depth target."""
    index = mvs_depth_index(chunk)
    used = 0
    for v in views:
        load = index.get(v["name"])
        if load is None:
            continue
        D, conf = load()
        h, w = v["h"] // ds, v["w"] // ds
        Dm = cv2.resize(D, (w, h), interpolation=cv2.INTER_NEAREST) * scale
        ok = Dm > 0.3
        if conf is not None:
            ok &= cv2.resize(conf, (w, h), interpolation=cv2.INTER_NEAREST) >= min_conf
        g = v.get("gdepth")
        tgt = g.numpy().copy() if g is not None else np.zeros((h, w), np.float32)
        tgt[ok] = Dm[ok]
        v["gdepth"] = torch.from_numpy(tgt.astype(np.float32))
        used += 1
    print(f"mvs depth: {used}/{len(views)} views have OpenMVS depth targets")


def ground_depth_maps(chunk: Path, views, cloud: np.ndarray, ds: int = 8, cell: float = 0.25):
    """Coarse per-view depth of the ground surface (ray-marched heightfield from the
    textured ground mesh), with pixels masked where the dense cloud shows something
    in front of the ground (cars, banks, trees). Metres, camera z. 0 = no target."""
    g = ground_seed(chunk, np.array([v["C"] for v in views]), corridor=60.0, spacing=0.15)
    if g is None:
        return None
    gp = g[0]
    x0, y0 = gp[:, 0].min(), gp[:, 1].min()
    ix = ((gp[:, 0] - x0) / cell).astype(int)
    iy = ((gp[:, 1] - y0) / cell).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    Hs = np.zeros((ny, nx)); Hn = np.zeros((ny, nx))
    np.add.at(Hs, (iy, ix), gp[:, 2]); np.add.at(Hn, (iy, ix), 1)
    H = np.where(Hn > 0, Hs / np.maximum(Hn, 1), np.nan).astype(np.float32)
    hole = np.isnan(H)
    H = cv2.inpaint(np.nan_to_num(H, nan=float(np.nanmedian(H))), hole.astype(np.uint8), 3, cv2.INPAINT_NS)
    T = np.geomspace(0.6, 45.0, 180).astype(np.float32)
    for v in views:
        h, w = v["h"] // ds, v["w"] // ds
        K, R, t = v["K"], v["V"][:3, :3], v["V"][:3, 3]
        C = -R.T @ t
        uu, vv = np.meshgrid((np.arange(w) + 0.5) * ds, (np.arange(h) + 0.5) * ds)
        rc = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1).reshape(-1, 3)
        rw = rc @ R                     # = (R^T rc^T)^T, world direction per unit camera depth
        P = C[None, None] + rw[:, None] * T[None, :, None]      # (M, S, 3), T is camera depth
        gx = np.clip(((P[..., 0] - x0) / cell).astype(int), 0, nx - 1)
        gy = np.clip(((P[..., 1] - y0) / cell).astype(int), 0, ny - 1)
        below = P[..., 2] < H[gy, gx]
        first = np.where(below.any(1), below.argmax(1), -1)
        D = np.where(first > 0, T[np.maximum(first, 0)], 0).astype(np.float32)
        # occluders from the dense cloud (z-buffer at the same coarse grid)
        Xc = cloud @ R.T + t
        ok = Xc[:, 2] > 0.5
        u = (K[0, 0] * Xc[ok, 0] / Xc[ok, 2] + K[0, 2]) / ds
        q = (K[1, 1] * Xc[ok, 1] / Xc[ok, 2] + K[1, 2]) / ds
        z = Xc[ok, 2]
        m = (u >= 0) & (u < w) & (q >= 0) & (q < h)
        zb = np.full(h * w, np.inf, np.float32)
        np.minimum.at(zb, (q[m].astype(int) * w + u[m].astype(int)), z[m])
        D[(zb < D - 0.8) | (D > 40)] = 0
        v["gdepth"] = torch.from_numpy(D.reshape(h, w))
    n_ok = np.mean([float((v["gdepth"] > 0).float().mean()) for v in views])
    print(f"ground depth: {n_ok * 100:.0f}% of coarse pixels have a road / terrain depth target")
    return ds


def ssim(a, b):
    """a, b: [B,3,H,W] in 0..1."""
    w = torch.tensor(cv2.getGaussianKernel(11, 1.5)[:, 0], dtype=a.dtype, device=a.device)
    w = (w[:, None] * w[None, :])[None, None].repeat(3, 1, 1, 1)
    mu_a, mu_b = F.conv2d(a, w, padding=5, groups=3), F.conv2d(b, w, padding=5, groups=3)
    s_a = F.conv2d(a * a, w, padding=5, groups=3) - mu_a ** 2
    s_b = F.conv2d(b * b, w, padding=5, groups=3) - mu_b ** 2
    s_ab = F.conv2d(a * b, w, padding=5, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_a + s_b + c2))
    return m


def write_splat(path: Path, means, scales, quats, rgb, alpha, order):
    n = len(order)
    rec = np.zeros(n, dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)])
    rec["p"] = means[order]
    rec["s"] = scales[order]
    rec["c"][:, :3] = np.clip(rgb[order] * 255, 0, 255)
    rec["c"][:, 3] = np.clip(alpha[order] * 255, 0, 255)
    q = quats[order] / np.linalg.norm(quats[order], axis=1, keepdims=True)
    rec["q"] = np.clip(q * 128 + 128, 0, 255)
    path.write_bytes(rec.tobytes())


def write_spz(path: Path, means, log_scales, quats_wxyz, logit_alpha, sh0, shN, order):
    """Niantic SPZ (legacy v2 layout, gzip): ~10x smaller than .splat and keeps
    the view-dependent colour (SH degree 1). Coordinates are written as they are."""
    import gzip
    import struct
    n = len(order)
    sh_deg = 1 if shN is not None and shN.shape[1] >= 3 else 0
    head = struct.pack("<IIIBBBB", 0x5053474E, 2, n, sh_deg, 12, 0, 0)
    P = np.round(means[order].astype(np.float64) * 4096).astype(np.int64)
    if np.abs(P).max() >= (1 << 23):
        raise ValueError("scene too large for 24-bit SPZ positions")
    P &= 0xFFFFFF
    pos = np.stack([P & 0xFF, (P >> 8) & 0xFF, (P >> 16) & 0xFF], -1).astype(np.uint8).reshape(n, 9)
    a = np.clip(np.round(1 / (1 + np.exp(-logit_alpha[order])) * 255), 0, 255).astype(np.uint8)
    col = np.clip(np.round(sh0[order] * (0.15 * 255) + 127.5), 0, 255).astype(np.uint8)
    sc = np.clip(np.round((log_scales[order] + 10) * 16), 0, 255).astype(np.uint8)
    q = quats_wxyz[order] / np.linalg.norm(quats_wxyz[order], axis=1, keepdims=True)
    q = q * np.where(q[:, :1] < 0, -1, 1)            # w >= 0
    rot = np.clip(np.round(q[:, 1:] * 127.5 + 127.5), 0, 255).astype(np.uint8)   # x, y, z
    blocks = [head, pos.tobytes(), a.tobytes(), col.tobytes(), sc.tobytes(), rot.tobytes()]
    if sh_deg:
        v = shN[order][:, :3, :].reshape(n, 9)       # coefficient-major, channel inner
        qv = np.round(v * 128) + 128
        qv = (qv + 4) // 8 * 8                        # 5-bit buckets like the reference encoder
        blocks.append(np.clip(qv, 0, 255).astype(np.uint8).tobytes())
    path.write_bytes(gzip.compress(b"".join(blocks), compresslevel=9))


def camera_centres(chunk: Path) -> np.ndarray:
    und = chunk / "04_dense" / "undistorted"
    Rg, o, s, rz = load_frame(chunk)
    C = np.array([im["C"] for im in envmap.read_images_txt(und / "sparse" / "images.txt")])
    return ((C - o) @ Rg.T * s - np.array([0, 0, rz])).astype(np.float32)


def export(out: Path, chunk: Path, params: dict, L: float, ctr: np.ndarray, lite: int, cull_m: float = 0.0) -> int:
    """Write scene(.splat/.spz) + lite versions from trained parameters (normalised units)."""
    from scipy.spatial import cKDTree
    means = params["means"].numpy() * L + ctr
    log_scales = params["scales"].numpy() + math.log(L)
    scales = np.exp(log_scales)
    quats = params["quats"].numpy()
    logit = params["opacities"].numpy()
    alpha = 1 / (1 + np.exp(-logit))
    sh0 = params["sh0"][:, 0].numpy()
    shN = params["shN"].numpy() if params["shN"].shape[1] else None
    rgb = (sh0 * C0 + 0.5).clip(0, 1)
    # optional: drop splats within cull_m of a lens (off: it exposed blobs behind them)
    d, _ = cKDTree(camera_centres(chunk)).query(means, k=1)
    keep = (alpha > 0.004) & (scales.max(1) < 8) & (d > cull_m)
    imp = alpha * np.prod(scales, axis=1) ** (1 / 3)
    order = np.argsort(-imp)
    order = order[keep[order]]
    write_splat(out / "scene.splat", means, scales, quats, rgb, alpha, order)
    write_splat(out / "scene_lite.splat", means, scales, quats, rgb, alpha, order[:lite])
    write_spz(out / "scene.spz", means, log_scales, quats, logit, sh0, shN, order)
    write_spz(out / "scene_lite.spz", means, log_scales, quats, logit, sh0, shN, order[:lite])
    return len(order)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", type=Path)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--cap", type=int, default=1_500_000, help="max Gaussians (MCMC budget)")
    ap.add_argument("--init", type=int, default=600_000)
    ap.add_argument("--lite", type=int, default=400_000)
    ap.add_argument("--max-w", type=int, default=1100)
    ap.add_argument("--corridor", type=float, default=45.0)
    ap.add_argument("--sh", type=int, default=1)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--cams", default="", help="comma list of views to train on (default all)")
    ap.add_argument("--init-opacity", type=float, default=0.1)
    ap.add_argument("--depth-weight", type=float, default=0.3, help="ground depth supervision (0 = off)")
    ap.add_argument("--needle-weight", type=float, default=0.05)
    ap.add_argument("--mvs-depth", action="store_true", help="also supervise with OpenMVS per-view depth maps")
    ap.add_argument("--export-only", action="store_true", help="re-export <out>/params.pt, no training")
    ap.add_argument("--norm-max", type=float, default=170.0,
                    help="cap the normalisation scale (m per unit) so long drives keep the tuned step sizes")
    ap.add_argument("--holdout", type=int, default=0, help="score every Nth frame (not trained on)")
    ap.add_argument("--tag", default="", help="name for the results line in 12_splat/results.txt")
    ap.add_argument("--out", default="", help="output folder inside the chunk (default 12_splat)")
    ap.add_argument("--resume", default="", help="start from <chunk>/<this>/params.pt (fine-tune)")
    ap.add_argument("--extra", default="", help="pseudo views from difix_views.py (<chunk>/<this>)")
    ap.add_argument("--lr-scale", type=float, default=1.0,
                    help="scale all learning rates (fine-tuning: ~0.2; MCMC noise scales with the means lr)")
    ap.add_argument("--extra-weight", type=float, default=0.5, help="loss weight of the pseudo views")
    a = ap.parse_args()

    if a.export_only:
        out = a.chunk / (a.out or "12_splat")
        pp = torch.load(out / "params.pt")
        n_out = export(out, a.chunk, pp, float(pp["L"]), pp["ctr"].numpy(), a.lite)
        print(f"re-exported {n_out} splats -> {out}")
        return
    from gsplat import rasterization
    from gsplat.strategy import MCMCStrategy

    torch.manual_seed(0)
    random.seed(0)
    dev = "cuda"
    out = a.chunk / (a.out or "12_splat")
    (out / "preview").mkdir(parents=True, exist_ok=True)
    views = load_views(a.chunk, a.max_w, a.cams.split(",") if a.cams else None)
    test = []
    if a.holdout:
        # every Nth frame (all cameras of that frame) is kept out of training and scored at the end
        fr = lambda v: int(Path(v["name"]).stem)
        test = [v for v in views if fr(v) % a.holdout == 0]
        views = [v for v in views if fr(v) % a.holdout != 0]
        print(f"holdout: {len(test)} test views")
    print(f"{len(views)} views")
    pts, cols = init_points(a.chunk, views, a.init, a.corridor)
    ds = None
    if a.depth_weight > 0:
        xyz_, _ = printable.read_ply_points(a.chunk / "04_dense" / "dense.ply")
        Rg, o_, s_, rz_ = load_frame(a.chunk)
        cl = printable.to_ground(xyz_[::12], {"R": Rg, "origin": o_, "scale": s_, "road_z": rz_}).astype(np.float32)
        ds = ground_depth_maps(a.chunk, views, cl)
        del xyz_, cl
        if a.mvs_depth and ds:
            mvs_depth_targets(a.chunk, views, ds, s_)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts).query(pts, k=4)
    dist = np.sqrt((d[:, 1:] ** 2).mean(1)).clip(0.01, 1.0)
    # Train in normalised units (camera extent ~1, like gsplat's simple_trainer):
    # its learning rates and MCMC regularisers assume that scale. Export in metres.
    Cs = np.array([v["C"] for v in views])
    ctr = Cs.mean(0)
    L = float(np.linalg.norm(Cs - ctr, axis=1).max())
    if a.norm_max and L > a.norm_max:
        # Long drives: lrs / MCMC noise are relative to L, so a 800 m street would move
        # splats ~3x farther per step (in metres) than the tuned 160 m clip, and diverge.
        L = float(a.norm_max)
    resume = None
    if a.resume:
        resume = torch.load(a.chunk / a.resume / "params.pt", map_location="cpu", weights_only=False)
        L, ctr = float(resume["L"]), np.asarray(resume["ctr"], np.float64)
    n_ex = 0
    for ed in [a.chunk / x for x in a.extra.split(",") if x]:
        ej = json.loads((ed / "views.json").read_text(encoding="utf-8"))
        for e in ej["views"]:
            img = cv2.imread(str(ed / "fixed" / f"{e['name']}.jpg"))
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            V = np.asarray(e["V"], np.float32)
            views.append({"name": "extra/" + e["name"], "cam": "extra", "K": np.asarray(e["K"], np.float32), "V": V,
                          "rgb": torch.from_numpy(rgb), "valid": torch.ones(rgb.shape[:2], dtype=torch.uint8),
                          "w": e["w"], "h": e["h"], "C": -V[:3, :3].T @ V[:3, 3], "extra": True})
            n_ex += 1
    if n_ex:
        print(f"extra: {n_ex} pseudo views (weight {a.extra_weight})")
    print(f"normalise: centre {ctr.round(1)}, scale {L:.1f} m per unit")
    for v in views + test:
        V = v["V"].copy()
        V[:3, 3] = (V[:3, 3] + V[:3, :3] @ ctr) / L     # x_c = R (X_n L + ctr) + t  ->  x_c / L
        v["V"] = V.astype(np.float32)
    pts = ((pts - ctr) / L).astype(np.float32)
    for v in views:
        if "gdepth" in v:
            v["gdepth"] = v["gdepth"] / L
    dist = dist / L
    N = len(pts)
    nsh = (a.sh + 1) ** 2
    sh = torch.zeros(N, nsh, 3)
    sh[:, 0] = (torch.from_numpy(cols) - 0.5) / C0
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.from_numpy(pts)),
        "scales": torch.nn.Parameter(torch.log(torch.from_numpy(dist).float())[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]]).repeat(N, 1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), a.init_opacity))),
        "sh0": torch.nn.Parameter(sh[:, :1].contiguous()),
        "shN": torch.nn.Parameter(sh[:, 1:].contiguous()),
    })
    if resume is not None:
        params = torch.nn.ParameterDict({k: torch.nn.Parameter(resume[k].float().contiguous())
                                         for k in ("means", "scales", "quats", "opacities", "sh0", "shN")})
        a.cap = max(a.cap, len(params["means"]))
        print(f"resume: {len(params['means'])} splats from {a.resume}")
    params = params.to(dev)
    scene_scale = 1.1
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    lrs = {k: v * a.lr_scale for k, v in lrs.items()}
    # SelectiveAdam: only Gaussians seen in this view move. On a long street each
    # one is visible in a few % of the frames; plain Adam would let the (tiny,
    # always-on) regularisers shrink everything to nothing in between.
    from gsplat.optimizers import SelectiveAdam
    opt = {k: SelectiveAdam([{"params": [params[k]], "lr": lrs[k], "name": k}], eps=1e-15, betas=(0.9, 0.999))
           for k in params}
    # Per-image colour correction (exposure / white balance differ per camera and frame).
    n_img = len(views)
    cc = torch.nn.Parameter(torch.zeros(n_img, 3, 4, device=dev))
    cc_opt = torch.optim.Adam([cc], lr=3e-4)
    strategy = MCMCStrategy(cap_max=a.cap, refine_start_iter=500, refine_stop_iter=int(a.steps * 0.8),
                            refine_every=100, min_opacity=0.005)
    strategy.check_sanity(params, opt)
    state = strategy.initialize_state()
    sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1.0 / a.steps))

    order = list(range(n_img))
    bad, run_l1 = 0, 0.0
    t0 = time.time()
    for step in range(a.steps):
        if step % n_img == 0:
            random.shuffle(order)
        v = views[order[step % n_img]]
        idx = order[step % n_img]
        gt = v["rgb"].to(dev, non_blocking=True).float()[None] / 255
        valid = v["valid"].to(dev, non_blocking=True).float()[None, ..., None]
        Vm = torch.from_numpy(v["V"]).to(dev)[None]
        Km = torch.from_numpy(v["K"]).to(dev)[None]
        sh_deg = min(a.sh, step // 1000)
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        img, alpha, info = rasterization(params["means"], params["quats"], torch.exp(params["scales"]),
                                         torch.sigmoid(params["opacities"]), colors, Vm, Km, v["w"], v["h"],
                                         sh_degree=sh_deg, near_plane=0.2 / L, far_plane=500.0 / L,
                                         packed=False, absgrad=False, rasterize_mode="antialiased",
                                         render_mode="RGB+ED" if ds else "RGB")
        depth = None
        if ds:
            img, depth = img[..., :3], img[..., 3]
        ci = torch.tanh(cc[idx]) * 0.5          # bounded per-image colour correction
        M = torch.eye(3, device=dev) + ci[:, :3]
        img = (img @ M.T + ci[:, 3] * 0.2).clamp(0, 1)
        strategy.step_pre_backward(params, opt, state, step, info)
        l1 = ((img - gt).abs() * valid).sum() / (valid.sum() * 3 + 1)
        ss = (ssim(img.permute(0, 3, 1, 2), gt.permute(0, 3, 1, 2)) * valid.permute(0, 3, 1, 2)).sum() / (valid.sum() * 3 + 1)
        loss = 0.8 * l1 + 0.2 * (1 - ss)
        if v.get("extra"):
            loss = loss * a.extra_weight
        if depth is not None and "gdepth" in v:
            gd = v["gdepth"].to(dev)
            dr = F.adaptive_avg_pool2d(depth[None], gd.shape)[0, 0]
            m_ = gd > 0
            if m_.any():
                rel = ((dr[m_] - gd[m_]).abs() / gd[m_]).clamp(max=1.0)
                loss = loss + a.depth_weight * rel.mean()
        # MCMC regularisers
        vis = info["radii"] > 0
        vis = (vis.all(-1) if vis.dim() == 3 else vis).any(0)
        nv = vis.sum().clamp(min=1)
        loss = loss + 0.01 * (torch.sigmoid(params["opacities"]) * vis).sum() / nv                     + 0.01 * (torch.exp(params["scales"]).mean(1) * vis).sum() / nv
        loss = loss + 1e-3 * cc.pow(2).mean()
        # anti-needle: one long axis and two short ones (ray-aligned streaks on the road)
        sv = torch.sort(params["scales"], dim=1, descending=True).values
        needle = F.relu(sv[:, 0] - sv[:, 1] - math.log(4.0))
        loss = loss + a.needle_weight * (needle * vis).sum() / nv
        if not torch.isfinite(loss):
            for o_ in opt.values():
                o_.zero_grad(set_to_none=True)
            cc_opt.zero_grad(set_to_none=True)
            bad += 1
            continue
        loss.backward()
        for k_ in params:
            g = params[k_].grad
            if g is not None:
                torch.nan_to_num_(g, 0.0, 0.0, 0.0)
        torch.nn.utils.clip_grad_norm_([cc], 1.0)
        for o_ in opt.values():
            o_.step(vis)
            o_.zero_grad(set_to_none=True)
        cc_opt.step()
        cc_opt.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(params, opt, state, step, info, lr=sched.get_last_lr()[0])
        with torch.no_grad():
            params["scales"].data.clamp_(max=math.log(6.0 / L))
            params["opacities"].data.nan_to_num_(-5.0).clamp_(-12, 12)
            params["means"].data.nan_to_num_(0.0)
        run_l1 = 0.98 * run_l1 + 0.02 * l1.item() if step else l1.item()
        if a.debug and step % 200 == 0:
            with torch.no_grad():
                op = torch.sigmoid(params["opacities"])
                print(f"  dbg {step}: alpha p50 {op.median().item():.3f} p90 {op.quantile(0.9).item() if len(op) < 16_000_000 else 0:.3f} "
                      f"render mean {img.mean().item():.3f} gt mean {gt.mean().item():.3f} cc {cc.abs().max().item():.2f}", flush=True)
                if step % 1000 == 0:
                    both = torch.cat([gt[0], img[0]], 1).clamp(0, 1).cpu().numpy()
                    cv2.imwrite(str(out / "preview" / f"dbg_{step:05d}.jpg"), cv2.cvtColor((both * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        if step % 1000 == 0 or step == a.steps - 1:
            print(f"step {step:6d}  l1(avg) {run_l1:.4f}  skipped {bad}  n {len(params['means'])}  "
                  f"{time.time() - t0:.0f}s", flush=True)

    torch.save({**{k: v.detach().cpu() for k, v in params.items()}, "L": L, "ctr": torch.tensor(ctr)}, out / "params.pt")
    # previews
    with torch.no_grad():
        for v in views[:: max(1, n_img // 8)][:8]:
            colors = torch.cat([params["sh0"], params["shN"]], 1)
            img, _, _ = rasterization(params["means"], params["quats"], torch.exp(params["scales"]),
                                      torch.sigmoid(params["opacities"]), colors,
                                      torch.from_numpy(v["V"]).to(dev)[None], torch.from_numpy(v["K"]).to(dev)[None],
                                      v["w"], v["h"], sh_degree=a.sh, near_plane=0.2 / L, far_plane=500.0 / L)
            r = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            # same view from 1.5 m higher and 1.5 m to the left (like a chase camera)
            Vo = v["V"].copy()
            Vo[:3, 3] += np.array([1.5, 1.5, 0.0], np.float32) / L
            img2, _, _ = rasterization(params["means"], params["quats"], torch.exp(params["scales"]),
                                       torch.sigmoid(params["opacities"]), colors,
                                       torch.from_numpy(Vo).to(dev)[None], torch.from_numpy(v["K"]).to(dev)[None],
                                       v["w"], v["h"], sh_degree=a.sh, near_plane=0.2 / L, far_plane=500.0 / L)
            r2 = (img2[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            both = np.concatenate([v["rgb"].numpy(), r, r2], 1)
            cv2.imwrite(str(out / "preview" / (Path(v["name"]).stem + ".jpg" if v.get("extra") else v["name"].replace("/", "_"))), cv2.cvtColor(both, cv2.COLOR_RGB2BGR))

        psnrs = []
        for v in test:
            colors = torch.cat([params["sh0"], params["shN"]], 1)
            img, _, _ = rasterization(params["means"], params["quats"], torch.exp(params["scales"]),
                                      torch.sigmoid(params["opacities"]), colors,
                                      torch.from_numpy(v["V"]).to(dev)[None], torch.from_numpy(v["K"]).to(dev)[None],
                                      v["w"], v["h"], sh_degree=a.sh, near_plane=0.2 / L, far_plane=500.0 / L)
            gt = v["rgb"].to(dev).float() / 255
            m = v["valid"].to(dev).float()[..., None]
            # exposure differs per frame: fit a per-image gain/offset before scoring (fair to all runs)
            x, y = img[0][m[..., 0] > 0], gt[m[..., 0] > 0]
            A = torch.stack([x, torch.ones_like(x)], -1)
            sol = torch.linalg.lstsq(A.reshape(-1, 2), y.reshape(-1, 1)).solution
            pred = (img[0] * sol[0] + sol[1]).clamp(0, 1)
            mse = (((pred - gt) ** 2) * m).sum() / (m.sum() * 3)
            psnrs.append(float(-10 * torch.log10(mse)))
        if psnrs:
            line = (f"{time.strftime('%Y-%m-%d %H:%M')} {a.tag or '-'} psnr {np.mean(psnrs):.2f} "
                    f"({len(psnrs)} views) steps {a.steps} max_w {a.max_w} cams {a.cams or 'all'} "
                    f"depth {a.depth_weight} needle {a.needle_weight} n {len(params['means'])}")
            print(line)
            with (a.chunk / "12_splat_results.txt").open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    pcpu = {k: v.detach().cpu() for k, v in params.items()}
    n_out = export(out, a.chunk, pcpu, L, ctr, a.lite)
    torch.save({**{k: v.detach().cpu() for k, v in params.items()}, "L": L, "ctr": torch.tensor(ctr)}, out / "params.pt")
    (out / "meta.json").write_text(json.dumps({"n": int(n_out), "lite": int(min(a.lite, n_out)),
                                               "steps": a.steps, "frame": "ground (x fwd, y left, z up, m)"}))
    print(f"wrote {n_out} splats -> {out}")


if __name__ == "__main__":
    main()
