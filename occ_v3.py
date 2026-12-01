#!/usr/bin/env python3
"""v3: Tesla-FSD-style occupancy from per-frame learned metric depth + semantics.

Pipeline (all in the viewer's ground frame: x fwd, y left, z up, metres):
  infer   MoGe-2 metric depth (known focal) + Mask2Former Mapillary semantics per
          view, cached in 14_v3/cache/{depth,seg}/<cam>_<frame>.(npy|png)
  align   robust per-view scale of the predicted depth against metric references
          (OpenMVS dense cloud z-buffer, OpenMVS .dmap, road heightfield depth),
          temporally smoothed per camera -> 14_v3/align.json
  fuse    log-odds occupancy on a dense GPU voxel grid with free-space carving,
          per-view hit/miss updates, colour = median observation, label = vote
  export  occ.bin / occ.json / lanes.json / previews / report, copied to docs/v3

  python occ_v3.py work_car/chunk_01 [--voxel 0.2] [--stage all|infer|align|fuse|export]

GPU is shared with a long training job: fp16, small memory fraction, one model at
a time, retry on OOM.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

import envmap
import printable
import splat_train as st

CLASSES = ["road", "lane_marking", "shoulder", "terrain", "vegetation", "pole", "building", "vehicle", "person", "other"]
DROP = 255
# Mapillary Vistas v1.2 (65 classes) -> our 10 classes; 255 = drop (sky, ego, mount, "tunnel" = night sky)
MAPILLARY = {
    13: 0, 14: 0, 7: 0, 10: 0, 8: 0, 41: 0, 43: 0, 36: 0, 12: 0,
    23: 1, 24: 1,
    2: 2, 9: 2, 15: 2, 11: 2,
    28: 3, 29: 3, 26: 3, 25: 3, 31: 3,
    30: 4,
    44: 5, 45: 5, 46: 5, 47: 5, 48: 5, 49: 5, 50: 5, 32: 5, 35: 5, 37: 5,
    3: 6, 4: 6, 5: 6, 6: 6, 16: 6, 17: 6,
    52: 7, 53: 7, 54: 7, 55: 7, 56: 7, 57: 7, 58: 7, 59: 7, 60: 7, 61: 7, 62: 7,
    19: 8, 20: 8, 21: 8, 22: 8,
    0: 9, 1: 9, 33: 9, 34: 9, 38: 9, 39: 9, 40: 9, 42: 9, 51: 9,
    27: DROP, 18: DROP, 63: DROP, 64: DROP,
}
LUT = np.full(256, 9, np.uint8)
for k, v in MAPILLARY.items():
    LUT[k] = v
CLASS_RGB = np.array([[90, 90, 100], [240, 240, 240], [150, 130, 110], [200, 210, 225], [40, 140, 60],
                      [250, 200, 40], [180, 80, 60], [40, 120, 255], [255, 60, 160], [160, 160, 160]], np.uint8)
INF_W = 1024            # inference width


# ---------------------------------------------------------------------------
# views

def load_meta(chunk: Path, cams_keep: list):
    und = chunk / "04_dense" / "undistorted"
    cams = envmap.read_cameras_txt(und / "sparse" / "cameras.txt")
    ims = envmap.read_images_txt(und / "sparse" / "images.txt")
    Rg, o, s, rz = st.load_frame(chunk)
    zr = np.array([0, 0, rz])
    views = []
    for im in ims:
        cam_name = im["name"].split("/")[0]
        if cam_name not in cams_keep:
            continue
        cam = cams[im["camera_id"]]
        if cam["model"] == "PINHOLE":
            fx, fy, cx, cy = cam["params"]
        else:
            fx = fy = cam["params"][0]
            cx, cy = cam["params"][1:3]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)
        R = im["R_cw"] @ Rg.T                       # same maths as splat_train.load_views
        t = R @ zr + s * (im["R_cw"] @ o + im["t"])
        V = np.eye(4, dtype=np.float32)
        V[:3, :3], V[:3, 3] = R, t
        key = im["name"].replace("/", "_").rsplit(".", 1)[0]
        views.append({"name": im["name"], "cam": cam_name, "key": key, "K": K.astype(np.float32), "V": V,
                      "w": cam["w"], "h": cam["h"], "C": (-R.T @ t).astype(np.float32),
                      "frame": int(Path(im["name"]).stem)})
    views.sort(key=lambda v: (v["cam"], v["frame"]))
    return views


def read_view(chunk: Path, v, width=INF_W):
    # views may carry their own pinhole image ("src", e.g. occ_minute.py); default: the chunk's undistorted set
    src = v["src"] if "src" in v else chunk / "04_dense" / "undistorted" / "images" / v["name"]
    img = cv2.imread(str(src))
    valid = (img.max(axis=2) > 2).astype(np.uint8)
    valid = cv2.erode(valid, np.ones((7, 7), np.uint8))
    h = round(width * img.shape[0] / img.shape[1])
    img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    valid = cv2.resize(valid, (width, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return rgb, valid


def lift(rgb, valid):
    """Night gamma lift for the networks (raw colour is kept for the voxels)."""
    g = rgb.astype(np.float32) / 255
    p = np.percentile(g[valid].max(axis=1), 98) if valid.any() else 1.0
    g = np.clip(g / max(p, 0.05), 0, 1) ** 0.75
    return g


# ---------------------------------------------------------------------------
# 1+2  inference

def gpu_guard(frac):
    import torch
    torch.cuda.set_per_process_memory_fraction(frac)
    return torch


def run_with_retry(fn, *a):
    import torch
    for attempt in range(6):
        try:
            return fn(*a, scale=1.0 if attempt == 0 else 0.75 ** attempt)
        except torch.OutOfMemoryError:
            print("  OOM, waiting 60 s", flush=True)
            torch.cuda.empty_cache()
            time.sleep(60)
    raise RuntimeError("repeated OOM")


DEPTH_DIR = "depth"          # Depth Anything V2 Metric Outdoor Large (MoGe-2 kept as an option: depth_moge)


def infer_depth(chunk: Path, views, cache: Path, frac: float, model: str = "dav2"):
    torch = gpu_guard(frac)
    import torch.nn.functional as F
    ddir = cache / (DEPTH_DIR if model == "dav2" else "depth_moge")
    todo = [v for v in views if not (ddir / f"{v['key']}.npy").exists()]
    print(f"depth ({model}): {len(todo)} views to infer", flush=True)
    if not todo:
        return
    ddir.mkdir(parents=True, exist_ok=True)
    if model == "moge":
        from moge.model.v2 import MoGeModel
        m = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").cuda().eval()
    else:
        from transformers import AutoModelForDepthEstimation
        m = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
                                                        dtype=torch.float16).cuda().eval()
        mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    t0 = time.time()
    for i, v in enumerate(todo):
        rgb, valid = read_view(chunk, v)
        g = lift(rgb, valid)
        H, W = g.shape[:2]
        fov = math.degrees(2 * math.atan(v["w"] / 2 / v["K"][0, 0]))

        def go(scale):
            x = torch.from_numpy(g).permute(2, 0, 1).cuda()
            with torch.no_grad():
                if model == "moge":
                    o = m.infer(x, fov_x=fov, use_fp16=True, resolution_level=int(7 * scale + 0.5))
                    return o["depth"].float().cpu().numpy(), o["mask"].cpu().numpy()
                h = int(518 * scale) // 14 * 14
                w = int(round(W * h / H / 14)) * 14
                xi = F.interpolate(x[None], (h, w), mode="bicubic", align_corners=False).clamp(0, 1)
                d = m(pixel_values=((xi - mean) / std).half()).predicted_depth.float()
                d = F.interpolate(d[:, None], (H, W), mode="bilinear", align_corners=False)[0, 0]
                return d.cpu().numpy(), np.ones((H, W), bool)
        d, mk = run_with_retry(go)
        d = np.nan_to_num(d, nan=0, posinf=0)
        d[~mk | ~valid] = 0
        np.save(ddir / f"{v['key']}.npy", d.astype(np.float16))
        if i % 50 == 0:
            print(f"  depth {i}/{len(todo)} {v['key']} {(time.time() - t0) / (i + 1):.2f}s/view", flush=True)
    del m
    torch.cuda.empty_cache()


def infer_seg(chunk: Path, views, cache: Path, frac: float):
    torch = gpu_guard(frac)
    import torch.nn.functional as F
    from transformers import Mask2FormerForUniversalSegmentation
    todo = [v for v in views if not (cache / "seg" / f"{v['key']}.png").exists()]
    print(f"seg: {len(todo)} views to infer", flush=True)
    if not todo:
        return
    (cache / "seg").mkdir(parents=True, exist_ok=True)
    mid = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
    m = Mask2FormerForUniversalSegmentation.from_pretrained(mid, torch_dtype=torch.float16).cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    t0 = time.time()
    for i, v in enumerate(todo):
        rgb, valid = read_view(chunk, v)
        g = lift(rgb, valid)
        H, W = g.shape[:2]

        def go(scale):
            w = int(W * scale) // 32 * 32
            h = int(round(H * w / W / 32)) * 32
            x = torch.from_numpy(g).permute(2, 0, 1)[None].cuda()
            x = F.interpolate(x, (h, w), mode="bilinear", align_corners=False)
            x = ((x - mean) / std).half()
            with torch.no_grad():
                o = m(pixel_values=x)
            cls = o.class_queries_logits.float().softmax(-1)[..., :-1]
            msk = o.masks_queries_logits.float().sigmoid()
            seg = torch.einsum("bqc,bqhw->bchw", cls, msk)
            seg = F.interpolate(seg, (H, W), mode="bilinear", align_corners=False)
            return seg.argmax(1)[0].byte().cpu().numpy()
        s = run_with_retry(go)
        lab = LUT[s]
        lab[~valid] = DROP
        cv2.imwrite(str(cache / "seg" / f"{v['key']}.png"), lab)
        if i % 50 == 0:
            print(f"  seg {i}/{len(todo)} {v['key']} {(time.time() - t0) / (i + 1):.2f}s/view", flush=True)
    del m
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 3  scale alignment

def load_cloud(chunk: Path, views, cache: Path):
    fn = cache / "cloud.npy"
    if fn.exists():
        return np.load(fn)
    xyz, _ = printable.read_ply_points(chunk / "04_dense" / "dense.ply")
    Rg, o, s, rz = st.load_frame(chunk)
    p = printable.to_ground(xyz, {"R": Rg, "origin": o, "scale": s, "road_z": rz})
    p = p[(p[:, 2] > -6) & (p[:, 2] < 30)]
    from scipy.spatial import cKDTree
    C = np.array([v["C"] for v in views])
    d, _ = cKDTree(C[:, :2]).query(p[:, :2], k=1)
    p = p[d < 50]
    key = np.floor(p / 0.06).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    p = p[idx].astype(np.float32)
    np.save(fn, p)
    print(f"cloud: {len(p)} reference points")
    return p


def zbuffer(cloud, v, ds, w, h):
    R, t, K = v["V"][:3, :3], v["V"][:3, 3], v["K"]
    Xc = cloud @ R.T + t
    ok = Xc[:, 2] > 1.0
    Xc = Xc[ok]
    u = (K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2]) / ds
    q = (K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]) / ds
    m = (u >= 0) & (u < w) & (q >= 0) & (q < h)
    zb = np.full(h * w, np.inf, np.float32)
    np.minimum.at(zb, q[m].astype(int) * w + u[m].astype(int), Xc[m, 2])
    zb = zb.reshape(h, w)
    zb[~np.isfinite(zb)] = 0
    return zb


def robust_log_scale(x, wt):
    """x = log(ref/pred). Huber IRLS around the weighted median."""
    o = np.argsort(x)
    cw = np.cumsum(wt[o])
    mu = x[o][np.searchsorted(cw, cw[-1] / 2)]
    for _ in range(8):
        r = x - mu
        hw = wt * np.minimum(1.0, 0.08 / np.maximum(np.abs(r), 1e-6))
        mu = float((hw * x).sum() / hw.sum())
    r = x - mu
    inl = np.abs(r) < 0.15
    mad = float(np.median(np.abs(r[inl]))) if inl.any() else 1.0
    return mu, inl, mad


SRC_W = {"front": {"ground": 1.0, "dmap": 0.7, "dense": 0.4}, "side": {"dmap": 1.0, "dense": 0.6, "ground": 0.3}}


def align(chunk: Path, views, cache: Path, out: Path):
    cloud = load_cloud(chunk, views, cache)
    dense = chunk / "04_dense"
    dindex = st.mvs_depth_index(chunk)       # OpenMVS .dmap or COLMAP depth maps
    Rg, o, s_g, rz = st.load_frame(chunk)
    res = {}
    allpairs = {}
    for cam in sorted({v["cam"] for v in views}):
        cv = [v for v in views if v["cam"] == cam]
        ds = max(1, cv[0]["w"] // 256)
        gv = [{"K": v["K"], "V": v["V"], "h": v["h"], "w": v["w"], "C": v["C"]} for v in cv]
        st.ground_depth_maps(chunk, gv, cloud, ds=ds)
        for v, g in zip(cv, gv):
            w, h = v["w"] // ds, v["h"] // ds
            pred = np.load(cache / DEPTH_DIR / f"{v['key']}.npy").astype(np.float32)
            pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
            seg = cv2.resize(cv2.imread(str(cache / "seg" / f"{v['key']}.png"), 0), (w, h),
                             interpolation=cv2.INTER_NEAREST)
            refs = {"dense": zbuffer(cloud, v, ds, w, h)}
            gd = g["gdepth"].numpy()
            gd[(seg > 3)] = 0                                   # heightfield only where seg says ground
            refs["ground"] = gd
            if v["name"] in dindex:
                D, conf = dindex[v["name"]]()
                Dm = cv2.resize(D, (w, h), interpolation=cv2.INTER_NEAREST) * s_g
                if conf is not None:
                    Dm[cv2.resize(conf, (w, h), interpolation=cv2.INTER_NEAREST) < 0.35] = 0
                refs["dmap"] = Dm
            xs, ws, ts, ps = [], [], [], []
            ok_pred = (pred > 0.5) & (seg != DROP)
            for ti, (k, r) in enumerate(refs.items()):
                m = ok_pred & (r > 1.5) & (r < 40)
                if m.sum() < 5:
                    continue
                x = np.log(r[m]) - np.log(pred[m])
                # source trust: the road heightfield is the best metric reference for the front camera,
                # OpenMVS depth maps for the pillars (their road is only seen at grazing angles)
                sw = SRC_W["front" if cam == "front" else "side"][k]
                wt = np.full(len(x), sw / math.sqrt(m.sum()))
                xs.append(x); ws.append(wt); ts.append(np.full(len(x), ti)); ps.append(pred[m])
            ent = {"cam": cam, "frame": v["frame"], "n": 0, "inl": 0, "mad": 1.0, "s_raw": None}
            if xs:
                x, wt, ty, pp = np.concatenate(xs), np.concatenate(ws), np.concatenate(ts), np.concatenate(ps)
                mu, inl, mad = robust_log_scale(x, wt)
                ent.update(n=int(len(x)), inl=int(inl.sum()), mad=mad, s_raw=float(math.exp(mu)),
                           srcs={k: int((ty == i).sum()) for i, k in enumerate(refs)})
                allpairs[v["key"]] = (pp[inl], x[inl] - mu)
            res[v["key"]] = ent
        print(f"align {cam}: {len(cv)} views", flush=True)
    # temporal smoothing per camera
    stats = {}
    for cam in sorted({v["cam"] for v in views}):
        keys = [v["key"] for v in views if v["cam"] == cam]
        lr = np.array([math.log(res[k]["s_raw"]) if res[k]["s_raw"] else np.nan for k in keys])
        good = np.array([res[k]["inl"] >= 30 and res[k]["inl"] >= 0.2 * max(res[k]["n"], 1) for k in keys]) & np.isfinite(lr)
        med = float(np.median(lr[good]))
        good &= np.abs(lr - med) < math.log(2.0)                  # sanity: within x2 of camera median
        idx = np.arange(len(keys))
        filled = np.interp(idx, idx[good], lr[good])
        sm = np.array([np.median(filled[max(0, i - 4):i + 5]) for i in idx])
        for k, val, gd in zip(keys, sm, good):
            res[k]["s"] = float(math.exp(val))
            res[k]["good"] = bool(gd)
        # depth-dependent residual (is a power-law term needed?)
        pp = np.concatenate([allpairs[k][0] for k in keys if k in allpairs])
        rr = np.concatenate([allpairs[k][1] for k in keys if k in allpairs])
        bins = [0, 5, 10, 20, 30, 60]
        byd = {f"{a}-{b}m": round(float(np.median(rr[(pp * math.exp(med) >= a) & (pp * math.exp(med) < b)])), 3)
               if ((pp * math.exp(med) >= a) & (pp * math.exp(med) < b)).sum() > 50 else None
               for a, b in zip(bins[:-1], bins[1:])}
        jit = float(np.median(np.abs(np.diff(lr[good])))) if good.sum() > 2 else None
        stats[cam] = {"views": len(keys), "good": int(good.sum()), "scale_median": round(math.exp(med), 3),
                      "scale_p10_p90": [round(float(np.exp(np.percentile(lr[good], 10))), 3),
                                        round(float(np.exp(np.percentile(lr[good], 90))), 3)],
                      "median_mad_log": round(float(np.median([res[k]["mad"] for k in keys if res[k]["s_raw"]])), 3),
                      "median_inliers": int(np.median([res[k]["inl"] for k in keys])),
                      "frame_to_frame_jitter_log": round(jit, 3) if jit else None,
                      "residual_log_by_depth": byd}
        print(cam, stats[cam], flush=True)
    (out / "align.json").write_text(json.dumps({"stats": stats, "views": res}, indent=1))
    return res, stats


# ---------------------------------------------------------------------------
# 4  fusion

def ground_height(chunk: Path, views, cell=0.5):
    g = st.ground_seed(chunk, np.array([v["C"] for v in views]), corridor=50.0, spacing=0.3)
    gp = g[0]
    x0, y0 = gp[:, 0].min(), gp[:, 1].min()
    ix = ((gp[:, 0] - x0) / cell).astype(int)
    iy = ((gp[:, 1] - y0) / cell).astype(int)
    nx, ny = ix.max() + 1, iy.max() + 1
    Hs = np.zeros((ny, nx)); Hn = np.zeros((ny, nx))
    np.add.at(Hs, (iy, ix), gp[:, 2]); np.add.at(Hn, (iy, ix), 1)
    H = np.where(Hn > 0, Hs / np.maximum(Hn, 1), np.nan).astype(np.float32)
    hole = np.isnan(H)
    H = cv2.inpaint(np.nan_to_num(H, nan=float(np.nanmedian(H))), hole.astype(np.uint8), 5, cv2.INPAINT_NS)
    return {"H": H, "x0": float(x0), "y0": float(y0), "cell": cell}


def flying_mask(d):
    """True where the depth is on a discontinuity (flying pixels)."""
    k = np.ones((5, 5), np.uint8)
    dd = np.where(d > 0, d, 1e4).astype(np.float32)
    mx = cv2.dilate(np.where(d > 0, d, 0).astype(np.float32), k)
    mn = cv2.erode(dd, k)
    return (mx / np.maximum(mn, 1e-3)) > 1.12


def fuse(chunk: Path, views, cache: Path, align_res, voxel: float, frac: float, corridor: float = 35.0,
         cap_front: float = 35.0, cap_side: float = 25.0, hit_w: int = 512, obj_cap_front: float = 22.0,
         side_road_cap: float = 9.0, gh: dict | None = None, zlim: tuple = (-4.0, 15.0)):
    """gh: ground height grid (default: from the chunk's ground mesh); zlim: grid z range (world)."""
    import torch
    torch.cuda.set_per_process_memory_fraction(frac)
    dev = "cuda"
    Cs = np.array([v["C"] for v in views])
    lo = np.array([Cs[:, 0].min() - corridor - 1, Cs[:, 1].min() - corridor - 1, zlim[0]])
    hi = np.array([Cs[:, 0].max() + corridor + 1, Cs[:, 1].max() + corridor + 1, zlim[1]])
    origin = np.floor(lo / voxel) * voxel
    dims = np.ceil((hi - origin) / voxel).astype(int)
    N = int(np.prod(dims))
    print(f"fuse: voxel {voxel} grid {dims.tolist()} = {N / 1e6:.0f}M cells", flush=True)
    L = torch.zeros(N, dtype=torch.float32, device=dev)
    NV = torch.zeros(N, dtype=torch.int16, device=dev)
    NF = torch.zeros(N, dtype=torch.int16, device=dev)
    stamp = torch.full((N,), -1, dtype=torch.int16, device=dev)
    if gh is None:
        gh = ground_height(chunk, views)
    Ht = torch.from_numpy(gh["H"]).to(dev)
    o_t = torch.tensor(origin, dtype=torch.float32, device=dev)
    d_t = torch.tensor(dims, device=dev)
    stride = torch.tensor([dims[1] * dims[2], dims[2], 1], device=dev)

    def lin(P):
        I = torch.floor((P - o_t) / voxel).long()
        ok = ((I >= 0) & (I < d_t)).all(1)
        return (I * stride).sum(1), ok

    def hground(P):
        gx = ((P[:, 0] - gh["x0"]) / gh["cell"]).long().clamp(0, Ht.shape[1] - 1)
        gy = ((P[:, 1] - gh["y0"]) / gh["cell"]).long().clamp(0, Ht.shape[0] - 1)
        return Ht[gy, gx]

    def conf(d):
        return 1.0 / (1.0 + (d / 15.0) ** 2)

    from scipy.spatial import cKDTree
    traj = cKDTree(Cs[:, :2])
    l_occ, l_free = 0.85, 0.4
    recs = []
    t0 = time.time()
    used = 0
    for vi, v in enumerate(views):
        a = align_res.get(v["key"])
        if a is None or not a.get("s"):
            continue
        # side cameras: only views whose own scale fit was trustworthy (left pillar in particular
        # has frames where the fit is weak; their road ended up as a parallel ghost road)
        if v["cam"] != "front" and not a.get("good", False):
            continue
        dfull = np.load(cache / DEPTH_DIR / f"{v['key']}.npy").astype(np.float32) * a["s"]
        fly = flying_mask(dfull)
        segfull = cv2.imread(str(cache / "seg" / f"{v['key']}.png"), 0)
        rgb, valid = read_view(chunk, v, width=hit_w)
        H, W = rgb.shape[:2]
        d = cv2.resize(dfull, (W, H), interpolation=cv2.INTER_NEAREST)
        fly = cv2.resize(fly.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        seg = cv2.resize(segfull, (W, H), interpolation=cv2.INTER_NEAREST)
        cap = cap_front if v["cam"] == "front" else cap_side
        k = W / v["w"]
        K = v["K"]
        fx, fy, cx, cy = K[0, 0] * k, K[1, 1] * k, K[0, 2] * k, K[1, 2] * k
        uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        rc = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], -1).astype(np.float32)
        R = torch.from_numpy(v["V"][:3, :3]).to(dev)
        t = torch.from_numpy(v["V"][:3, 3]).to(dev)
        C = -R.T @ t
        dt = torch.from_numpy(d).to(dev)
        rct = torch.from_numpy(rc).to(dev)
        good = torch.from_numpy((d > 0.8) & ~fly & (seg != DROP) & valid).to(dev)
        # objects from far front pixels are where mono depth is least reliable (a car at 30 m lands
        # several metres short); keep them for ground classes only
        obj_cap = obj_cap_front if v["cam"] == "front" else cap
        segt = torch.from_numpy(seg).to(dev)
        hit = good & (dt < cap) & ((segt <= 3) | (dt < obj_cap))
        if v["cam"] != "front":
            # the pillars see the road only at grazing angles: road / lane hits only close by
            hit &= (segt > 1) | (dt < side_road_cap)
        # ---- hits
        Xc = rct[hit] * dt[hit][:, None]
        P = (Xc - t) @ R
        dist = dt[hit]
        idx, ok = lin(P)
        ok &= (P - C).norm(dim=1) > 2.5
        cpu_P = P[:, :2].cpu().numpy()
        near = torch.from_numpy(traj.query(cpu_P, k=1)[0] < corridor).to(dev)
        ok &= near
        idx, dist = idx[ok], dist[ok]
        w = conf(dist)
        ui, inv = torch.unique(idx, return_inverse=True)
        wsum = torch.zeros(len(ui), device=dev).index_add_(0, inv, w)
        cnt = torch.zeros(len(ui), device=dev).index_add_(0, inv, torch.ones_like(w))
        L[ui] += l_occ * (wsum / cnt)
        NV[ui] += 1
        stamp[ui] = vi
        hm = hit.cpu().numpy()
        okc = ok.cpu().numpy()
        recs.append((idx.cpu().numpy().astype(np.int64), rgb[hm][okc], seg[hm][okc], w.cpu().numpy().astype(np.float16)))
        # ---- free space (coarser rays)
        g2 = good.clone()
        g2[1::2, :] = False
        g2[:, 1::2] = False
        dr = dt[g2]
        rr = rct[g2]
        tend = torch.minimum(dr - torch.clamp(0.1 * dr, min=2.5 * voxel), torch.full_like(dr, cap))
        step = 0.75 * voxel
        S = int(math.ceil(cap / step))
        frees = []
        for c0 in range(0, len(dr), 8000):
            ts = 1.0 + step * torch.arange(S, device=dev, dtype=torch.float32)
            te = tend[c0:c0 + 8000]
            m = ts[None, :] < te[:, None]
            Pc = (rr[c0:c0 + 8000, None, :] * ts[None, :, None])[m]
            tt = ts[None, :].expand_as(m)[m]
            Pw = (Pc - t) @ R
            ok2 = Pw[:, 2] > hground(Pw) + 0.4
            fi, okb = lin(Pw)
            ok2 &= okb
            fi, tt = fi[ok2], tt[ok2]
            keep = stamp[fi] != vi
            frees.append((fi[keep], conf(tt[keep])))
        if frees:
            fi = torch.cat([f[0] for f in frees]); fw = torch.cat([f[1] for f in frees])
            uf, inv = torch.unique(fi, return_inverse=True)
            wm = torch.zeros(len(uf), device=dev).scatter_reduce_(0, inv, fw, reduce="amax")
            L[uf] -= l_free * wm
            NF[uf] += 1
        used += 1
        if vi % 100 == 0:
            print(f"  fuse {vi}/{len(views)} {(time.time() - t0) / (vi + 1):.2f}s/view hits {len(idx)}", flush=True)
            torch.cuda.empty_cache()
    out = {"L": L.cpu().numpy(), "NV": NV.cpu().numpy(), "NF": NF.cpu().numpy(), "origin": origin, "dims": dims,
           "voxel": voxel, "gh": gh, "traj": Cs, "views_used": used,
           "path": np.array([v["C"] for v in views if v["cam"] == "front"])}
    del L, NV, NF, stamp
    torch.cuda.empty_cache()
    out["rec_idx"] = np.concatenate([r[0] for r in recs])
    out["rec_rgb"] = np.concatenate([r[1] for r in recs])
    out["rec_cls"] = np.concatenate([r[2] for r in recs])
    out["rec_w"] = np.concatenate([r[3] for r in recs]).astype(np.float32)
    print(f"fuse done: {used} views, {len(out['rec_idx']) / 1e6:.1f}M hit records, {time.time() - t0:.0f}s", flush=True)
    return out


def save_fused(F, d: Path):
    d.mkdir(parents=True, exist_ok=True)
    for k in ("L", "NV", "NF", "rec_idx", "rec_rgb", "rec_cls", "rec_w", "traj", "path"):
        np.save(d / f"{k}.npy", F[k])
    meta = {"origin": F["origin"].tolist(), "dims": F["dims"].tolist(), "voxel": F["voxel"],
            "views_used": F["views_used"], "gh": {k: v for k, v in F["gh"].items() if k != "H"}}
    np.save(d / "H.npy", F["gh"]["H"])
    (d / "meta.json").write_text(json.dumps(meta))


def load_fused(d: Path):
    meta = json.loads((d / "meta.json").read_text())
    F = {k: np.load(d / f"{k}.npy") for k in ("L", "NV", "NF", "rec_idx", "rec_rgb", "rec_cls", "rec_w", "traj", "path")}
    F["origin"], F["dims"], F["voxel"] = np.array(meta["origin"]), np.array(meta["dims"]), meta["voxel"]
    F["views_used"] = meta["views_used"]
    F["gh"] = dict(meta["gh"], H=np.load(d / "H.npy"))
    return F


def group_median_rgb(keys, rgb, wts=None):
    """Per unique key: rgb of the median-luminance observation. Returns (ukeys, rgb, wsum)."""
    lum = rgb.astype(np.int32) @ np.array([3, 6, 1])
    o = np.lexsort((lum, keys))
    ks = keys[o]
    uk, start, cnt = np.unique(ks, return_index=True, return_counts=True)
    mid = o[start + cnt // 2]
    ws = np.bincount(np.searchsorted(uk, keys), weights=wts, minlength=len(uk)) if wts is not None else cnt
    return uk, rgb[mid], ws


BOOST = np.array([1.0, 2.5, 1.0, 1.0, 1.0, 1.6, 1.2, 1.6, 1.6, 1.0])


def vote(keys_u, keys, cls, w):
    j = np.searchsorted(keys_u, keys)
    V = np.zeros((len(keys_u), 10), np.float32)
    np.add.at(V, (j, cls.astype(np.int64)), w * BOOST[cls])
    return V


def extract(F, l_thr=0.9, min_views=3, corridor=35.0):
    """Occupied voxels -> (I [n,3] int, rgb [n,3], cls [n], score [n]). Ground classes collapse into a
    smoothed one-voxel heightfield per column (gaps on slopes filled), objects stay 3D."""
    dims, voxel, origin = F["dims"], F["voxel"], F["origin"]
    occ = np.flatnonzero((F["L"] > l_thr) & (F["NV"] >= min_views))
    ri, rc, rw, rgb = F["rec_idx"], F["rec_cls"], F["rec_w"], F["rec_rgb"]
    srt = np.argsort(ri, kind="stable")
    ri, rc, rw, rgb = ri[srt], rc[srt], rw[srt], rgb[srt]
    inocc = np.isin(ri, occ)
    V = vote(occ, ri[inocc], rc[inocc], rw[inocc])
    lab = V.argmax(1)
    I = np.stack(np.unravel_index(occ, dims), 1)
    P = origin + (I + 0.5) * voxel
    from scipy.spatial import cKDTree
    dtr, _ = cKDTree(F["traj"][:, :2]).query(P[:, :2], k=1)
    inside = dtr < corridor
    # ---- ground heightfield from ground-labelled voxels
    gsel = (lab <= 3) & inside
    nxy = dims[0] * dims[1]
    col = I[gsel, 0] * dims[1] + I[gsel, 1]
    Lw = np.maximum(F["L"][occ[gsel]], 0.05)
    zs = np.bincount(col, weights=Lw * P[gsel, 2], minlength=nxy)
    zw = np.bincount(col, weights=Lw, minlength=nxy)
    Zc = np.where(zw > 0, zs / np.maximum(zw, 1e-9), np.nan).reshape(dims[0], dims[1]).astype(np.float32)
    have = np.isfinite(Zc)
    # fill small holes (continuity) where >=5 of 8 neighbours have ground
    nb = cv2.filter2D(have.astype(np.float32), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
    Z0 = np.nan_to_num(Zc, nan=0)
    zsum = cv2.filter2D(Z0, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
    for _ in range(2):
        fill = ~have & (nb >= 5)
        Z0 = np.where(fill, zsum / np.maximum(nb, 1), Z0)
        have = have | fill
        nb = cv2.filter2D(have.astype(np.float32), -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
        zsum = cv2.filter2D(np.where(have, Z0, 0).astype(np.float32), -1, np.ones((3, 3), np.float32),
                            borderType=cv2.BORDER_CONSTANT)
    # smooth: median of 5x5 neighbourhood (only over valid)
    Zm = np.where(have, Z0, np.nan)
    pad = np.pad(Zm, 2, constant_values=np.nan)
    stack = np.stack([pad[i:i + dims[0], j:j + dims[1]] for i in range(5) for j in range(5)], 0)
    with np.errstate(all="ignore"):
        Zs = np.nanmedian(stack, 0)
    Zs = np.where(have, Zs, np.nan)
    giz = np.floor((Zs - origin[2]) / voxel).astype(np.float32)
    # ground colour/label per column from ground-class hits
    gh_m = rc <= 3
    rI = np.stack(np.unravel_index(ri[gh_m], dims), 1)
    rcol = rI[:, 0] * dims[1] + rI[:, 1]
    rz = origin[2] + (rI[:, 2] + 0.5) * voxel
    hz = giz.ravel()[rcol]
    near = np.isfinite(hz) & (np.abs(rz - (origin[2] + (hz + 0.5) * voxel)) < 1.0)
    ucol, crgb, cws = group_median_rgb(rcol[near], rgb[gh_m][near], rw[gh_m][near])
    CV = vote(ucol, rcol[near], rc[gh_m][near], rw[gh_m][near])
    cls_col = CV[:, :4].argmax(1)
    # columns that have ground but no ground hits nearby (filled): take neighbours later -> use 'terrain'/road guess
    gx, gy = np.nonzero(have)
    gcol = gx * dims[1] + gy
    j = np.searchsorted(ucol, gcol)
    j = np.clip(j, 0, len(ucol) - 1)
    found = ucol[j] == gcol
    g_rgb = np.where(found[:, None], crgb[j], 0).astype(np.uint8)
    g_cls = np.where(found, cls_col[j], 0).astype(np.uint8)
    g_score = np.where(found, cws[j], 0.0)
    # filled columns: copy nearest found column
    if (~found).any() and found.any():
        tr = cKDTree(np.c_[gx[found], gy[found]])
        _, nn = tr.query(np.c_[gx[~found], gy[~found]], k=1)
        g_rgb[~found] = g_rgb[found][nn]; g_cls[~found] = g_cls[found][nn]
        g_score[~found] = 0.3 * g_score[found][nn]
    g_iz = giz[gx, gy].astype(int)
    # gap fill down to the lowest 4-neighbour (watertight slopes), max 6 voxels
    Gz = np.where(have, giz, np.inf)
    padz = np.pad(Gz, 1, constant_values=np.inf)
    nmin = np.minimum.reduce([padz[0:-2, 1:-1], padz[2:, 1:-1], padz[1:-1, 0:-2], padz[1:-1, 2:]])[gx, gy]
    extra = np.clip(np.where(np.isfinite(nmin), g_iz - nmin - 1, 0), 0, 6).astype(int)
    gI = [np.c_[gx, gy, g_iz]]
    gR, gC, gS = [g_rgb], [g_cls], [g_score]
    for e in range(1, 7):
        m = extra >= e
        gI.append(np.c_[gx[m], gy[m], g_iz[m] - e]); gR.append(g_rgb[m]); gC.append(g_cls[m]); gS.append(g_score[m] * 0.5)
    gI, gR, gC, gS = np.concatenate(gI), np.concatenate(gR), np.concatenate(gC), np.concatenate(gS)
    # ---- objects (3D)
    osel = (lab > 3) & inside
    oI = I[osel]
    # drop object voxels below the local ground (sub-surface noise)
    zg = giz[oI[:, 0], oI[:, 1]]
    keep = ~(np.isfinite(zg) & (oI[:, 2] < zg - 1))
    oI = oI[keep]
    okeys = occ[osel][keep]
    sel = np.isin(ri, okeys)
    uk, orgb, ows = group_median_rgb(ri[sel], rgb[sel], rw[sel])
    jj = np.searchsorted(uk, okeys)
    o_rgb, o_score = orgb[jj], ows[jj]
    o_cls = lab[osel][keep].astype(np.uint8)
    I_all = np.concatenate([gI, oI]); R_all = np.concatenate([gR, o_rgb])
    C_all = np.concatenate([gC, o_cls]); S_all = np.concatenate([gS, o_score])
    # unique (objects may coincide with ground layer -> keep object)
    lk = np.ravel_multi_index(I_all.T, dims)
    o = np.argsort(-(C_all > 3).astype(int), kind="stable")
    _, first = np.unique(lk[o], return_index=True)
    k = o[first]
    return {"I": I_all[k], "rgb": R_all[k], "cls": C_all[k], "score": S_all[k].astype(np.float32),
            "n_ground": int(len(gI)), "n_obj": int(len(oI)), "Zs": Zs, "giz": giz}


# ---------------------------------------------------------------------------
# 5  export

def write_occ(E, F, out: Path, lite_max=400_000, max_bytes=25e6):
    o = np.argsort(-E["score"], kind="stable")
    n = min(len(o), int(max_bytes // 10))
    o = o[:n]
    rec = np.zeros(n, dtype=[("i", "<i2", 3), ("c", "u1", 3), ("k", "u1")])
    rec["i"] = E["I"][o]
    rec["c"] = E["rgb"][o]
    rec["k"] = E["cls"][o]
    (out / "occ.bin").write_bytes(rec.tobytes())
    meta = {"voxel": float(F["voxel"]), "origin": [round(float(x), 4) for x in F["origin"]], "count": int(n),
            "lite": int(min(n, lite_max)), "classes": CLASSES}
    (out / "occ.json").write_text(json.dumps(meta))
    return meta, o


def lanes(E, F, step=4.0):
    """Lane markings / road edges as polylines (station along the trajectory, lateral offset)."""
    voxel, origin = F["voxel"], F["origin"]
    P = origin + (E["I"] + 0.5) * voxel
    T = F["path"][:, :2]          # front-camera centres in frame order
    seg = np.diff(T, axis=0)
    keep = np.r_[True, np.linalg.norm(seg, axis=1) > 0.3]
    T = T[keep]
    sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(T, axis=0), axis=1))]
    S = np.arange(0, sl[-1], 1.0)
    Tx, Ty = np.interp(S, sl, T[:, 0]), np.interp(S, sl, T[:, 1])
    from scipy.ndimage import gaussian_filter1d
    Tx, Ty = gaussian_filter1d(Tx, 5), gaussian_filter1d(Ty, 5)
    tang = np.stack([np.gradient(Tx), np.gradient(Ty)], 1)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    nrm = np.stack([-tang[:, 1], tang[:, 0]], 1)            # left
    from scipy.spatial import cKDTree
    _, j = cKDTree(np.c_[Tx, Ty]).query(P[:, :2], k=1)
    rel = P[:, :2] - np.c_[Tx, Ty][j]
    st_ = S[j] + (rel * tang[j]).sum(1)
    lat = (rel * nrm[j]).sum(1)
    lines = []
    # road height along the path (median of road voxels within 4 m of the path); markings / edges must
    # lie on it (drops ghost surfaces)
    sb = np.floor(st_ / 4.0).astype(int)
    near_road = (E["cls"] <= 1) & (np.abs(lat) < 4)
    nb = max(sb.max() + 1, 1)
    zr = np.full(nb, np.nan)
    for b in np.unique(sb[near_road]):
        if b >= 0:
            zr[b] = np.median(P[near_road & (sb == b), 2])
    zr_at = zr[np.clip(sb, 0, nb - 1)]
    on_road = np.isfinite(zr_at) & (np.abs(P[:, 2] - zr_at) < 0.6)

    def to_xyz(s, l, z):
        jj = np.clip(np.searchsorted(S, s), 0, len(S) - 1)
        return [[round(float(Tx[a] + l_ * nrm[a, 0]), 2), round(float(Ty[a] + l_ * nrm[a, 1]), 2), round(float(z_), 2)]
                for a, l_, z_ in zip(jj, l, z)]
    # lane markings: per station bin, peaks in the lateral histogram
    lm = (E["cls"] == 1) & (np.abs(lat) < 12) & on_road
    bins = np.arange(0, S[-1] + step, step)
    tracks = []      # each: list of (s, l, z)
    for b0 in bins:
        m = lm & (st_ >= b0) & (st_ < b0 + step)
        if m.sum() < 4:
            continue
        h, e = np.histogram(lat[m], bins=np.arange(-12, 12.01, 0.4))
        h = np.convolve(h, [1, 2, 1], "same")
        for pk in np.flatnonzero((h >= 4) & (h >= np.r_[0, h[:-1]]) & (h > np.r_[h[1:], 0])):
            lc = 0.5 * (e[pk] + e[pk + 1])
            mm = m & (np.abs(lat - lc) < 0.5)
            pt = (b0 + step / 2, float(np.median(lat[mm])), float(np.median(P[mm, 2])))
            best = None
            for tr in tracks:
                if 0 < pt[0] - tr[-1][0] <= 3 * step and abs(tr[-1][1] - pt[1]) < 0.6:
                    best = tr if best is None or abs(tr[-1][1] - pt[1]) < abs(best[-1][1] - pt[1]) else best
            if best is not None:
                best.append(pt)
            else:
                tracks.append([pt])
    for tr in tracks:
        if len(tr) >= 4:
            a = np.array(tr)
            lines.append({"type": "lane", "pts": to_xyz(a[:, 0], a[:, 1], a[:, 2] + 0.02)})
    # road edges: lateral extent of road/lane voxels per bin (robust percentiles), smoothed
    rm = (E["cls"] <= 1) & (np.abs(lat) < 12) & on_road
    for side, q in (("L", 98), ("R", 2)):
        pts = []
        for b0 in bins:
            m = rm & (st_ >= b0) & (st_ < b0 + step)
            if m.sum() < 30:
                continue
            l = np.percentile(lat[m], q)
            mm = m & (np.abs(lat - l) < 0.6)
            pts.append((b0 + step / 2, l, float(np.median(P[mm, 2]))))
        if len(pts) >= 4:
            a = np.array(pts)
            a[:, 1] = np.convolve(np.pad(a[:, 1], 2, mode="edge"), np.ones(5) / 5, "valid")
            # split where gaps
            cuts = np.flatnonzero(np.diff(a[:, 0]) > 3 * step) + 1
            for part in np.split(a, cuts):
                if len(part) >= 4:
                    lines.append({"type": "edge", "pts": to_xyz(part[:, 0], part[:, 1], part[:, 2] + 0.02)})
    return {"lines": lines}


def previews(E, F, out: Path, views=None):
    pv = out / "preview"
    pv.mkdir(parents=True, exist_ok=True)
    dims, voxel, origin = F["dims"], F["voxel"], F["origin"]
    I = E["I"]
    # top-down class map (highest voxel per column), x to the right
    top = np.full((dims[0], dims[1]), -1, np.int32)
    o = np.argsort(I[:, 2])
    top[I[o, 0], I[o, 1]] = o
    img = np.zeros((dims[0], dims[1], 3), np.uint8) + 20
    m = top >= 0
    img[m] = CLASS_RGB[E["cls"][top[m]]]
    img = img.transpose(1, 0, 2)[::-1]          # rows = y (left up), cols = x
    cv2.imwrite(str(pv / "topdown_class.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    rgbm = np.zeros((dims[0], dims[1], 3), np.uint8)
    rgbm[m] = E["rgb"][top[m]]
    rgbm = np.clip(rgbm.astype(np.float32) * 3, 0, 255).astype(np.uint8).transpose(1, 0, 2)[::-1]
    cv2.imwrite(str(pv / "topdown_colour.png"), cv2.cvtColor(rgbm, cv2.COLOR_RGB2BGR))
    # perspective renders (point splats with z-buffer)
    P = (origin + (I + 0.5) * voxel).astype(np.float32)

    def render(eye, look, fn, colour="class", W=1280, Hh=720, f=700):
        fwd = look - eye; fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        X = P - eye
        xc, yc, zc = X @ right, -(X @ up), X @ fwd
        ok = zc > 0.5
        u = (f * xc[ok] / zc[ok] + W / 2); v = (f * yc[ok] / zc[ok] + Hh / 2)
        z = zc[ok]
        col = CLASS_RGB[E["cls"][ok]] if colour == "class" else np.clip(E["rgb"][ok].astype(np.float32) * 3, 0, 255).astype(np.uint8)
        shade = np.clip(1.15 - z / 120, 0.35, 1.0)[:, None]
        col = (col * shade).astype(np.uint8)
        rad = np.clip(f * voxel / z * 0.6, 1, 60).astype(int)
        zb = np.full((Hh, W), np.inf, np.float32)
        im = np.zeros((Hh, W, 3), np.uint8) + 12
        order = np.argsort(-z)
        for i in order:   # painter's (far to near); fine for previews
            r = rad[i]
            x0, y0 = int(u[i]), int(v[i])
            if x0 + r < 0 or y0 + r < 0 or x0 - r >= W or y0 - r >= Hh:
                continue
            im[max(0, y0 - r):y0 + r + 1, max(0, x0 - r):x0 + r + 1] = col[i]
        cv2.imwrite(str(fn), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    # ditch-car close-up and a driver-ish view, limit to nearby voxels to keep it quick
    def sub(center, rad):
        return np.linalg.norm(global_P[:, :2] - center[:2], axis=1) < rad
    global_P, global_E = P, dict(E)
    for name, eye, look, r in (("persp_ditch_cars.png", np.array([66.0, 6.0, 7.0]), np.array([83.0, -4.0, 0.5]), 40),
                               ("persp_ditch_cars_side.png", np.array([83.0, 14.0, 6.0]), np.array([83.0, -4.0, 0.5]), 30),
                               ("persp_overview.png", np.array([20.0, 25.0, 30.0]), np.array([70.0, -2.0, 0.0]), 90)):
        m = sub((eye + look) / 2, r)
        P = global_P[m]
        E = {k: (vv[m] if isinstance(vv, np.ndarray) and len(vv) == len(m) else vv) for k, vv in global_E.items()}
        render(eye, look, pv / name)
        render(eye, look, pv / name.replace(".png", "_rgb.png"), colour="rgb")
    P, E = global_P, global_E


def ditch_check(E, F):
    voxel, origin = F["voxel"], F["origin"]
    P = origin + (E["I"] + 0.5) * voxel
    giz = E["giz"]
    zg = origin[2] + (giz[E["I"][:, 0], E["I"][:, 1]] + 0.5) * voxel
    hag = P[:, 2] - zg                         # height above (our) ground
    box = (P[:, 0] > 76) & (P[:, 0] < 90) & (P[:, 1] > -8) & (P[:, 1] < -1)
    above = box & np.isfinite(hag) & (hag > 0.25) & (hag < 2.5)
    cnt = {CLASSES[c]: int(((E["cls"] == c) & above).sum()) for c in range(10)}
    veh = above & (E["cls"] == 7)
    res = {"box": "x 76..90, y -8..-1", "voxels_above_ground_by_class": cnt}
    if veh.any():
        res["vehicle_x_range"] = [round(float(P[veh, 0].min()), 1), round(float(P[veh, 0].max()), 1)]
        res["vehicle_y_range"] = [round(float(P[veh, 1].min()), 1), round(float(P[veh, 1].max()), 1)]
        res["vehicle_height_above_ground_max"] = round(float(hag[veh].max()), 2)
        # x histogram (1 m) to see the two cars
        h, e = np.histogram(P[veh, 0], bins=np.arange(76, 91, 1.0))
        res["vehicle_x_hist_1m"] = h.tolist()
    return res


def road_check(E, F):
    voxel, origin = F["voxel"], F["origin"]
    I = E["I"]
    road = np.isin(E["cls"], [0, 1])
    Z = E["Zs"]
    # flatness: local roughness of the column heightfield on road columns (3x3 max-min)
    rc = np.zeros(Z.shape, bool)
    rc[I[road, 0], I[road, 1]] = True
    Zf = np.where(np.isfinite(Z), Z, np.nan)
    pad = np.pad(Zf, 1, constant_values=np.nan)
    st_ = np.stack([pad[i:i + Z.shape[0], j:j + Z.shape[1]] for i in range(3) for j in range(3)])
    with np.errstate(all="ignore"):
        rough = (np.nanmax(st_, 0) - np.nanmin(st_, 0))[rc]
    # continuity: along the trajectory, fraction of 1 m stations with road within 2 m laterally
    from scipy.spatial import cKDTree
    Pr = origin[:2] + (I[road, :2] + 0.5) * voxel
    T = F["traj"]
    d, _ = cKDTree(Pr).query(T[:, :2], k=1)
    return {"road_voxels": int(road.sum()), "roughness_3x3_median_m": round(float(np.nanmedian(rough)), 3),
            "roughness_3x3_p95_m": round(float(np.nanpercentile(rough, 95)), 3),
            "camera_positions_with_road_within_2m": round(float((d < 2.0).mean()), 3)}


REPORT_NOTES = """## What worked / what failed

- Depth model: MoGe-2 (Ruicheng/moge-2-vitl-normal) was tried first with our pinhole FOV and failed on
  these night frames: on the front camera the road-fitted and dense-fitted scales disagreed ~1.8x
  (log-depth slope b=1.7 vs the road heightfield); with a free FOV it estimated 67-70 deg instead of
  44 deg; on the pillars it was ~6x off against the OpenMVS points. Depth Anything V2 Metric Outdoor
  Large was near-metric out of the box (slope b~1.0 on the road, scale ~0.85 front, ~1.07 pillars vs
  dense) and is the depth source. MoGe cache kept in cache/depth_moge.
- Scale references: for the front camera the road heightfield (ray-marched ground mesh, only where seg
  says ground) is the cleanest reference; the OpenMVS dense-cloud z-buffer compresses far depth
  (slope ~0.5; far trees/snow points) so it is down-weighted. Pillars use OpenMVS .dmap (present for
  almost every frame) + dense; their road is only seen at grazing angles. Per-view Huber IRLS in
  log-depth, rejected if <30 inliers / <20 % inliers / >2x off the camera median, then a 9-frame
  running median per camera.
- Segmentation: Mask2Former Swin-L Mapillary Vistas works well on gamma-lifted night frames (road, lane
  markings, snow, poles/street lights, the crashed cars and the people next to them). The night sky is
  often labelled "Tunnel" and is dropped with Sky / Ego Vehicle / Car Mount.
- Fusion: per-view log-odds (hit +0.85*conf, free -0.4*conf, conf = 1/(1+(d/15)^2)); rays capped at
  35 m front / 25 m sides; far front pixels (>22 m) only feed ground classes because mono depth puts a
  car at 30 m several metres short; no carving within 0.4 m of the road heightfield (grazing rays
  would eat the road); flying pixels at depth discontinuities dropped. Ground classes are collapsed to
  a smoothed one-voxel heightfield (5x5 median, slope gaps filled) so the road is flat and continuous;
  objects stay raw 3D voxels.
- Moving traffic: the undistorted frames do not black out every moving car (an oncoming car is visible
  at the crash site). Free-space carving from later frames removes most ghosts; leftovers show up as
  vehicle voxels near the lanes.
- Not done: Depth Anything 3 / multi-view depth, repeaters/rear cameras, two-model agreement masking.
  Lane polylines are best effort (histogram peaks of lane-marking voxels in station/lateral coords).
"""


def write_report(out: Path, S, astats):
    ev = json.loads((out / "eval_voxel.json").read_text()) if (out / "eval_voxel.json").exists() else {}
    L = ["# v3 occupancy report", "",
         "Per-frame learned metric depth (Depth Anything V2 Metric Outdoor Large) + Mask2Former Mapillary "
         "semantics, scale-aligned per view to the metric references and fused into log-odds voxels with "
         "free-space carving (`occ_v3.py`).", "",
         f"- voxel {S['occ']['voxel']} m, origin {S['occ']['origin']}", 
         f"- exported voxels: {S['occ']['count']} (lite prefix {S['occ']['lite']}), occ.bin {S['occ_bin_mb']} MB",
         f"- views fused: {S['views_used']}; keep rule: log-odds > {S['l_thr']}, hit in >= {S['min_views']} views", "",
         "## Classes", "", "| class | voxels |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in S["classes"].items()]
    L += ["", "## Scale alignment (per camera)", "",
          "| camera | views ok | median scale | p10-p90 | median MAD (log) | median inliers | jitter (log) | residual by depth (log) |",
          "|---|---|---|---|---|---|---|---|"]
    for c, a in astats.items():
        L.append(f"| {c} | {a['good']}/{a['views']} | {a['scale_median']} | {a['scale_p10_p90']} | {a['median_mad_log']} | "
                 f"{a['median_inliers']} | {a['frame_to_frame_jitter_log']} | {a['residual_log_by_depth']} |")
    d = S["ditch"]
    L += ["", "## Ditch cars (x 76..90, y -8..-1, 0.25-2.5 m above ground)", "", "```", json.dumps(d, indent=1), "```",
          "", "## Road", "", "```", json.dumps(S["road"], indent=1), "```", "",
          f"Lanes: {S['lanes']['lane']} lane-marking polylines, {S['lanes']['edge']} road-edge polylines.", ""]
    if ev:
        L += ["## Voxel size comparison", "", "```", json.dumps(ev, indent=1), "```", ""]
    L += [REPORT_NOTES]
    (out / "report.md").write_text(chr(10).join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("chunk", type=Path)
    ap.add_argument("--voxel", type=float, default=0.2)
    ap.add_argument("--stage", default="all")
    ap.add_argument("--cams", default="front,left_pillar,right_pillar")
    ap.add_argument("--gpu-frac", type=float, default=0.28)
    ap.add_argument("--l-thr", type=float, default=0.9, help="log-odds threshold (0.85 ~ p 0.7)")
    ap.add_argument("--min-views", type=int, default=3)
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--site", type=Path, default=Path("docs"), help="static site root; files go to <site>/v3")
    a = ap.parse_args()
    chunk = a.chunk
    out = chunk / "14_v3"
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    views = load_meta(chunk, a.cams.split(","))
    print(f"{len(views)} views ({a.cams})", flush=True)
    stages = ["infer", "align", "fuse", "export"] if a.stage == "all" else a.stage.split(",")
    if "infer" in stages or "depth" in stages:
        infer_depth(chunk, views, cache, a.gpu_frac)
    if "infer" in stages or "seg" in stages:
        infer_seg(chunk, views, cache, a.gpu_frac)
    if stages in (["depth"], ["seg"]):
        return
    if "align" in stages or not (out / "align.json").exists():
        align(chunk, views, cache, out)
    al = json.loads((out / "align.json").read_text())
    fdir = cache / f"fuse_{a.voxel:.2f}"
    if "fuse" in stages or not (fdir / "meta.json").exists():
        F = fuse(chunk, views, cache, al["views"], a.voxel, a.gpu_frac)
        save_fused(F, fdir)
    if "export" in stages:
        F = load_fused(fdir)
        E = extract(F, l_thr=a.l_thr, min_views=a.min_views)
        print(f"extract: {len(E['I'])} voxels (ground {E['n_ground']}, objects {E['n_obj']})", flush=True)
        meta, order = write_occ(E, F, out)
        lj = lanes(E, F)
        (out / "lanes.json").write_text(json.dumps(lj))
        dc = ditch_check(E, F)
        rd = road_check(E, F)
        cls_counts = {CLASSES[c]: int((E["cls"] == c).sum()) for c in range(10)}
        summary = {"occ": meta, "classes": cls_counts, "ditch": dc, "road": rd, "lanes": {
            "lane": sum(l["type"] == "lane" for l in lj["lines"]), "edge": sum(l["type"] == "edge" for l in lj["lines"])},
            "views_used": F["views_used"], "l_thr": a.l_thr, "min_views": a.min_views,
            "occ_bin_mb": round((out / "occ.bin").stat().st_size / 1e6, 2)}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1), flush=True)
        if not a.no_preview:
            previews(E, F, out, views)
        write_report(out, summary, al["stats"])
        dst = a.site / "v3"
        dst.mkdir(parents=True, exist_ok=True)
        for fn in ("occ.bin", "occ.json", "lanes.json"):
            shutil.copy2(out / fn, dst / fn)
        print(f"copied to {dst}", flush=True)
    if "eval" in stages:
        # occupancy statistics at other voxel sizes (fusion only, no export)
        res = {}
        for vx in (0.15, 0.25):
            fd = cache / f"fuse_{vx:.2f}"
            if not (fd / "meta.json").exists():
                save_fused(fuse(chunk, views, cache, al["views"], vx, a.gpu_frac), fd)
            F = load_fused(fd)
            E = extract(F, l_thr=a.l_thr, min_views=a.min_views)
            res[vx] = {"voxels": len(E["I"]), "ground": E["n_ground"], "objects": E["n_obj"],
                       "mb": round(len(E["I"]) * 10 / 1e6, 1), "ditch": ditch_check(E, F)["voxels_above_ground_by_class"]}
            print(vx, res[vx], flush=True)
        (out / "eval_voxel.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
