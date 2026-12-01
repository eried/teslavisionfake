#!/usr/bin/env python3
"""v3 occupancy for ANY decrypted TeslaCam minute, without COLMAP.

Poses come from the car's own telemetry (SEI: speed + compass heading, dead
reckoning), the camera rig from rig_car.json (solved once on chunk_01), depth /
semantics / fusion from occ_v3.py. One minute -> a standalone viewer page.

  python occ_minute.py <decrypted_dir> <clip_prefix> [--out work_min/<name>] [--site docs/m/<name>]
  python occ_minute.py --all <decrypted_dir>            # every complete 6-camera minute + docs/m/index.html
  python occ_minute.py --build-rig work_car/chunk_01    # (re)write rig_car.json from the solved rig

Stages (cached in --out): frames (pinhole views of front + pillars at --fps), infer (Depth Anything V2
metric + Mask2Former, occ_v3), align (per-view depth scale against the road plane of the known rig),
fuse (occ_v3 log-odds fusion, in ~100 m segments along the drive), export (occ.bin / occ.json /
lanes.json / path.json / telemetry.json + viewer).

Privacy: the site gets a local metric frame only (start = origin, x = initial heading). No GPS,
no clip names, no time of day. The clip -> neutral-name mapping stays in work_min/names.json.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

import occ_v3 as ov

ROOT = Path(__file__).resolve().parent
RIG = ROOT / "rig_car.json"
CAMS6 = ["front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"]
USE = ["front", "left_pillar", "right_pillar"]
OUT_W = 1024                     # pinhole view width (= occ_v3 inference width)
NAME_RE = re.compile(r"^(\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d)-(" + "|".join(CAMS6) + r")\.mp4$")


# ---------------------------------------------------------------------------
# rig (built once from the solved chunk_01 model)

def build_rig(chunk: Path, dest: Path = RIG) -> dict:
    """Vehicle frame: x forward, y left, z up, origin on the ground under mid-wheelbase.
    Rotations: chunk_01 solved rig (COLMAP rigs.txt, relative to front) placed in the vehicle frame by
    the front camera's mean orientation against the driving direction in the metric ground frame.
    Positions: cameras_car.yaml approximate_rig; front height measured above the chunk_01 ground mesh."""
    import pipeline
    import rig_fix
    import splat_train as st
    from scipy.spatial import cKDTree
    cfg = pipeline.load_yaml(ROOT / "cameras_car.yaml")
    cams = {}
    import envmap
    model = chunk / "03_sparse" / "0"
    cam_txt = envmap.read_cameras_txt(model / "cameras.txt")
    names = {}
    for im in envmap.read_images_txt(model / "images.txt"):
        names.setdefault(im["camera_id"], im["name"].split("/")[0])
    path = json.loads((chunk / "09_env" / "car_path.json").read_text(encoding="utf-8"))["frames"]
    P = np.array([f["smooth_position_m"] for f in path])
    d = np.gradient(P[:, :2], axis=0)
    ht = np.arctan2(d[:, 1], d[:, 0])
    Rs = []
    for f, h in zip(path, ht):
        A = np.array(f["camera_axes_ground"])          # columns: camera x, y, z in the ground frame
        Rs.append(rotz(-h) @ A)
    U, _, Vt = np.linalg.svd(np.mean(Rs, 0))
    R_veh_front = U @ Vt
    rots = rig_fix.solved_rotations(model)            # cam_from_rig (rig = front)
    # front camera height above the reconstructed ground
    g, _ = st.ground_seed(chunk, P, corridor=6, spacing=0.2)
    tr = cKDTree(g[:, :2])
    hs = [p[2] - np.median(g[i, 2]) for p in P for i in [tr.query_ball_point(p[:2], 0.8)] if i]
    h_front = float(np.median(hs))
    approx = cfg["approximate_rig"]
    for cid, name in sorted(names.items()):
        c = cam_txt[cid]
        R = R_veh_front @ rots[name].T
        pos = list(map(float, approx[name]["position"]))
        if name == "front":
            pos[2] = round(h_front, 3)
        z = R[:, 2]
        cams[name] = {"model": c["model"], "w": c["w"], "h": c["h"], "params": [float(x) for x in c["params"]],
                      "R_veh_cam": np.round(R, 6).tolist(), "position": pos,
                      "yaw_deg": round(math.degrees(math.atan2(z[1], z[0])), 2),
                      "pitch_deg": round(math.degrees(math.asin(z[2])), 2)}
    rig = {"vehicle_frame": "x forward, y left, z up, metres; origin on the ground under mid-wheelbase",
           "camera_axes": "R_veh_cam columns = camera x (right), y (down), z (optical axis) in the vehicle frame",
           "source": "rotations: solved COLMAP rig (chunk_01, global mapper + rig_fix); positions: cameras_car.yaml "
                     "approximate_rig, front height measured above the chunk_01 ground mesh; intrinsics: "
                     "published HW4 equidistant lenses (cameras_car.yaml)",
           "cameras": cams}
    dest.write_text(json.dumps(rig, indent=1), encoding="utf-8")
    print(f"rig -> {dest}: front height {h_front:.3f} m; " +
          ", ".join(f"{k} yaw {v['yaw_deg']} pitch {v['pitch_deg']}" for k, v in cams.items()))
    return rig


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def roty(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def pinhole_spec(cam: dict, width: int = OUT_W):
    """Pinhole view of a fisheye camera (same axes): hfov 96 % of the lens, capped at 100 deg."""
    import envmap
    fx, _, cx, cy, k1, k2, fish = envmap._radial(cam)
    half = max(cx, cam["w"] - cx) / fx
    hfov = min(2 * half if fish else 2 * math.atan(half), math.radians(104)) * 0.96
    vfov_src = 2 * (max(cy, cam["h"] - cy) / fx if fish else math.atan(max(cy, cam["h"] - cy) / fx))
    f = (width / 2) / math.tan(hfov / 2)
    h = int(round(2 * f * math.tan(min(vfov_src * 0.96, math.radians(100)) / 2)))
    h -= h % 2
    uu, vv = np.meshgrid(np.arange(width) + 0.5, np.arange(h) + 0.5)
    rays = np.stack([(uu - width / 2) / f, (vv - h / 2) / f, np.ones_like(uu)], -1).reshape(-1, 3)
    uv, ok = envmap.project(cam, rays)
    mx = np.where(ok, uv[:, 0], -1).astype(np.float32).reshape(h, width)
    my = np.where(ok, uv[:, 1], -1).astype(np.float32).reshape(h, width)
    K = np.array([[f, 0, width / 2], [0, f, h / 2], [0, 0, 1]], np.float32)
    pre = min(1.0, f / fx * 1.15)            # shrink the source first (INTER_AREA) so remap does not alias
    return {"K": K, "w": width, "h": h, "mx": mx * pre, "my": my * pre, "pre": pre}


# ---------------------------------------------------------------------------
# minute discovery / naming

def list_minutes(ddir: Path) -> dict:
    out = {}
    for p in ddir.iterdir():
        m = NAME_RE.match(p.name)
        if m:
            out.setdefault(m.group(1), {})[m.group(2)] = p
    return {k: v for k, v in sorted(out.items()) if all(c in v for c in CAMS6)}


def neutral_name(prefix: str, ddir: Path) -> str:
    """e<event>_m<minute>: event folders under input/from_car (sorted), minutes sorted within each."""
    roots = [ddir.parent, ROOT / "input" / "from_car"]
    for root in roots:
        evs = sorted(d for d in root.iterdir() if d.is_dir() and re.match(r"^\d{4}-\d\d-\d\d_", d.name)) \
            if root.is_dir() else []
        for ei, ev in enumerate(evs, 1):
            mins = sorted({m.group(1) for p in ev.iterdir() if (m := NAME_RE.match(p.name))})
            if prefix in mins:
                return f"e{ei}_m{mins.index(prefix) + 1}"
    return "x_" + re.sub(r"\D", "", prefix)[-6:]


def names_file(work_root: Path, prefix: str, name: str):
    fn = work_root / "names.json"
    d = json.loads(fn.read_text(encoding="utf-8")) if fn.exists() else {}
    d[name] = prefix
    fn.parent.mkdir(parents=True, exist_ok=True)
    fn.write_text(json.dumps(d, indent=1, sort_keys=True), encoding="utf-8")


# ---------------------------------------------------------------------------
# telemetry, sync, trajectory

def telemetry(mp4: Path) -> dict:
    fn = mp4.with_suffix(".telemetry.json")
    if not fn.exists():
        import tesla_sei
        fn.write_text(json.dumps(tesla_sei.extract(mp4)), encoding="utf-8")
    return json.loads(fn.read_text(encoding="utf-8"))


def frame_pts(mp4: Path) -> np.ndarray:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                        "-of", "csv=p=0", str(mp4)], capture_output=True, text=True, check=True)
    return np.array(sorted(float(x) for x in r.stdout.split() if x.strip() not in ("", "N/A")))


def _ticks(frames) -> np.ndarray:
    """Frame indices where the ~10 Hz CAN/GPS values update (identical events in every camera)."""
    i = np.array([f["i"] for f in frames])
    s = np.array([f.get("heading_deg", 0) + 1000 * f.get("lat", 0) + 1000 * f.get("lon", 0) for f in frames])
    return i[1:][np.diff(s) != 0]


def sync_offsets(teles: dict) -> dict:
    """camera frame j shows the same moment as front frame j + off (matched update ticks)."""
    tf = set(_ticks(teles["front"]["frames"]).tolist())
    res = {"front": {"off": 0, "match": 1.0}}
    for c, t in teles.items():
        if c == "front":
            continue
        tc = _ticks(t["frames"])
        best = max(range(-40, 41), key=lambda o: len(tf & set((tc + o).tolist())))
        res[c] = {"off": best, "match": round(len(tf & set((tc + best).tolist())) / max(len(tc), 1), 3)}
    return res


def trajectory(tele: dict, pts: np.ndarray) -> dict:
    """Dead reckoning: telemetry speed integrated along the compass heading (both CAN values; GPS is
    only used for nothing here — it was worse than dead reckoning on chunk_01). Local frame: start =
    origin, x = initial heading, z up (flat until refine_vertical)."""
    fr = [f for f in tele["frames"] if "speed_mps" in f or "heading_deg" in f]
    n = len(pts)
    idx = np.array([f["i"] for f in fr])
    keep = idx < n
    fr, idx = [f for f, k in zip(fr, keep) if k], idx[keep]
    tt = pts[idx]
    v = np.array([f.get("speed_mps", 0.0) for f in fr])
    hd = np.array([f.get("heading_deg", np.nan) for f in fr])
    ok = np.isfinite(hd)
    hu = np.degrees(np.unwrap(np.radians(hd[ok])))
    # heading is held between ~10 Hz updates: interpolate between update instants
    upd = np.r_[0, np.flatnonzero(np.diff(hu) != 0) + 1]
    yaw_c = np.radians(90.0 - np.interp(pts, tt[ok][upd], hu[upd]))      # ENU yaw, per front frame
    vv = np.interp(pts, tt, v)
    yaw = yaw_c - yaw_c[0]
    dt = np.diff(pts)
    vx, vy = vv * np.cos(yaw), vv * np.sin(yaw)
    x = np.r_[0, np.cumsum((vx[1:] + vx[:-1]) / 2 * dt)]
    y = np.r_[0, np.cumsum((vy[1:] + vy[:-1]) / 2 * dt)]
    s = np.r_[0, np.cumsum((vv[1:] + vv[:-1]) / 2 * dt)]
    return {"t": pts, "pos": np.c_[x, y, np.zeros(n)], "yaw": yaw, "pitch": np.zeros(n), "speed": vv,
            "station": s, "heading_deg": (90.0 - np.degrees(yaw_c)) % 360}


def veh_R(traj, i):
    return rotz(traj["yaw"][i]) @ roty(-traj["pitch"][i])


def cam_pose(traj, i, rc):
    """world->camera 4x4 and centre for rig camera rc at front frame i."""
    Rwv = veh_R(traj, i)
    Rwc = Rwv @ np.array(rc["R_veh_cam"])
    C = traj["pos"][i] + Rwv @ np.array(rc["position"])
    V = np.eye(4, dtype=np.float32)
    V[:3, :3] = Rwc.T
    V[:3, 3] = -Rwc.T @ C
    return V, C.astype(np.float32)


# ---------------------------------------------------------------------------
# frames

def select_frames(traj, fps: float, still_s: float = 1.5, min_move: float = 0.25) -> list:
    t, s = traj["t"], traj["station"]
    step = 1.0 / fps
    sel, last_t, last_s = [], -1e9, -1e9
    for i in range(len(t)):
        if t[i] - last_t < step - 1e-3:
            continue
        if s[i] - last_s < min_move and t[i] - last_t < still_s:
            continue
        sel.append(i)
        last_t, last_s = t[i], s[i]
    return sel


def extract_frames(files: dict, rig: dict, sel: list, offs: dict, fdir: Path) -> dict:
    specs = {}
    for c in USE:
        rc = rig["cameras"][c]
        sp = pinhole_spec({"model": rc["model"], "params": rc["params"], "w": rc["w"], "h": rc["h"]})
        specs[c] = {"K": sp["K"].tolist(), "w": sp["w"], "h": sp["h"]}
        need = {i - offs[c]["off"]: i for i in sel}          # camera frame -> front frame
        todo = {j: i for j, i in need.items() if j >= 0 and not (fdir / c / f"{i:06d}.jpg").exists()}
        (fdir / c).mkdir(parents=True, exist_ok=True)
        if not todo:
            continue
        cap = cv2.VideoCapture(str(files[c]))
        j, last = 0, max(todo)
        t0 = time.time()
        while j <= last:
            if not cap.grab():
                break
            if j in todo:
                ok, img = cap.retrieve()
                if ok:
                    if sp["pre"] < 1:
                        img = cv2.resize(img, None, fx=sp["pre"], fy=sp["pre"], interpolation=cv2.INTER_AREA)
                    out = cv2.remap(img, sp["mx"], sp["my"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                    cv2.imwrite(str(fdir / c / f"{todo[j]:06d}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 93])
            j += 1
        cap.release()
        print(f"frames {c}: {len(todo)} views in {time.time() - t0:.0f}s", flush=True)
    return specs


def make_views(traj, rig, sel, specs, fdir: Path) -> list:
    views = []
    for c in USE:
        sp = specs[c]
        for i in sel:
            src = fdir / c / f"{i:06d}.jpg"
            if not src.exists():
                continue
            V, C = cam_pose(traj, i, rig["cameras"][c])
            views.append({"name": f"{c}/{i:06d}.jpg", "cam": c, "key": f"{c}_{i:06d}", "frame": i, "src": src,
                          "K": np.array(sp["K"], np.float32), "V": V, "C": C, "w": sp["w"], "h": sp["h"]})
    views.sort(key=lambda v: (v["cam"], v["frame"]))
    return views


# ---------------------------------------------------------------------------
# depth scale against the road plane

ROAD_RANGE = {"front": (3.0, 25.0), "side": (2.0, 10.0)}


def align_road(views, rig, cache: Path, out: Path, ds: int = 4):
    """Per view: Huber fit of log(ref/pred) where ref = depth of the flat road plane under the car
    (rig height + orientation) on road / lane pixels; then per camera smoothing as occ_v3.align."""
    res, allp = {}, {}
    for v in views:
        rc = rig["cameras"][v["cam"]]
        pred = np.load(cache / ov.DEPTH_DIR / f"{v['key']}.npy").astype(np.float32)[::ds, ::ds]
        seg = cv2.imread(str(cache / "seg" / f"{v['key']}.png"), 0)[::ds, ::ds]
        h, w = pred.shape
        K = v["K"]
        uu, vv = np.meshgrid((np.arange(w) * ds + 0.5 * ds), (np.arange(h) * ds + 0.5 * ds))
        r = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], -1)
        rv = r @ np.array(rc["R_veh_cam"]).T
        cz = rc["position"][2]
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = np.where(rv[..., 2] < -1e-3, -cz / rv[..., 2], 0)
        lo, hi = ROAD_RANGE["front" if v["cam"] == "front" else "side"]
        m = (seg <= 1) & (pred > 0.5) & (lam > lo) & (lam < hi)
        ent = {"cam": v["cam"], "frame": v["frame"], "n": int(m.sum()), "inl": 0, "mad": 1.0, "s_raw": None}
        if m.sum() >= 20:
            x = np.log(lam[m]) - np.log(pred[m])
            mu, inl, mad = ov.robust_log_scale(x, np.ones(len(x)))
            ent.update(inl=int(inl.sum()), mad=mad, s_raw=float(math.exp(mu)))
            allp[v["key"]] = (pred[m][inl], x[inl] - mu)
        res[v["key"]] = ent
    stats = {}
    for cam in sorted({v["cam"] for v in views}):
        keys = [v["key"] for v in views if v["cam"] == cam]
        lr = np.array([math.log(res[k]["s_raw"]) if res[k]["s_raw"] else np.nan for k in keys])
        good = np.array([res[k]["inl"] >= 30 and res[k]["inl"] >= 0.2 * max(res[k]["n"], 1) for k in keys]) & np.isfinite(lr)
        med = float(np.median(lr[good])) if good.any() else 0.0
        good &= np.abs(lr - med) < math.log(2.0)
        idx = np.arange(len(keys))
        filled = np.interp(idx, idx[good], lr[good]) if good.sum() >= 2 else np.full(len(keys), med)
        sm = np.array([np.median(filled[max(0, i - 4):i + 5]) for i in idx])
        for k, val, gd in zip(keys, sm, good):
            res[k]["s"] = float(math.exp(val))
            res[k]["good"] = bool(gd)
        jit = float(np.median(np.abs(np.diff(lr[good])))) if good.sum() > 2 else None
        stats[cam] = {"views": len(keys), "good": int(good.sum()), "scale_median": round(math.exp(med), 3),
                      "scale_p10_p90": [round(float(np.exp(np.percentile(lr[good], q))), 3) for q in (10, 90)]
                      if good.any() else None,
                      "median_mad_log": round(float(np.median([res[k]["mad"] for k in keys if res[k]["s_raw"]] or [1])), 3),
                      "median_inliers": int(np.median([res[k]["inl"] for k in keys])),
                      "frame_to_frame_jitter_log": round(jit, 3) if jit else None}
        print("align", cam, stats[cam], flush=True)
    (out / "align.json").write_text(json.dumps({"stats": stats, "views": res}, indent=1), encoding="utf-8")
    return res, stats


def refine_vertical(traj, views, rig, cache: Path, align_res: dict, ds: int = 4, step: float = 2.0,
                    smooth: float = 300.0, grade_w: float = 0.3) -> dict:
    """Road profile z(station) from the front camera: road points 4-25 m ahead, expressed in the vehicle
    frame, give the height of the road ahead relative to the car's own (road-following) plane:
        z(s + d) - z(s) - d * (z(s + 1.4) - z(s - 1.4)) / 2.8 = h        (wheelbase ~2.9 m)
    solved by linear least squares with a 2nd-difference smoothness prior. The mean slope bias of all
    views (rig pitch error) is removed first. Returns pitch / z per front frame."""
    from scipy.sparse import lil_matrix, vstack, diags
    from scipy.sparse.linalg import lsqr
    rc = rig["cameras"]["front"]
    S = traj["station"]
    L = S[-1]
    nz = max(int(math.ceil(L / step)) + 16, 8)
    # one scale for the whole minute: the per-view scales were fitted against a FLAT road and would
    # partly flatten the very grade changes measured here
    s_cam = float(np.median([a["s_raw"] for k, a in align_res.items() if a.get("good") and a["cam"] == "front"]
                            or [1.0]))
    per_view = []
    for v in views:
        if v["cam"] != "front":
            continue
        a = align_res.get(v["key"])
        if not a or not a.get("good"):
            continue
        pred = np.load(cache / ov.DEPTH_DIR / f"{v['key']}.npy").astype(np.float32)[::ds, ::ds] * s_cam
        seg = cv2.imread(str(cache / "seg" / f"{v['key']}.png"), 0)[::ds, ::ds]
        h, w = pred.shape
        K = v["K"]
        uu, vv = np.meshgrid((np.arange(w) * ds + 0.5 * ds), (np.arange(h) * ds + 0.5 * ds))
        m = (seg <= 1) & (pred > 4) & (pred < 25) & ~ov.flying_mask(pred)
        if m.sum() < 50:
            continue
        r = np.stack([(uu[m] - K[0, 2]) / K[0, 0], (vv[m] - K[1, 2]) / K[1, 1], np.ones(m.sum())], -1) * pred[m][:, None]
        P = r @ np.array(rc["R_veh_cam"]).T + np.array(rc["position"])      # vehicle frame
        P = P[np.abs(P[:, 1]) < 4]
        if len(P) < 50:
            continue
        # robust per-distance-bin median height
        bins = np.arange(4, 26, 3.0)
        for b0 in bins:
            mm = (P[:, 0] >= b0) & (P[:, 0] < b0 + 3)
            if mm.sum() >= 15:
                per_view.append((v["frame"], float(np.median(P[mm, 0])), float(np.median(P[mm, 2]))))
    if len(per_view) < 30:
        return {"applied": False, "reason": "too few road observations"}
    pv = np.array(per_view)
    # bias: a constant slope over all views (rig pitch error) -> remove
    slope_all = float(np.polyfit(pv[:, 1], pv[:, 2], 1)[0])
    pv[:, 2] -= slope_all * pv[:, 1] + float(np.median(pv[:, 2] - slope_all * pv[:, 1]))
    pv[:, 2] = np.clip(pv[:, 2], -1.5, 1.5)
    off = 8                                                              # padding nodes before s=0
    def node(sv):
        return (sv / step) + off
    A = lil_matrix((len(pv), nz))
    for k, (fi, d, hgt) in enumerate(pv):
        s0 = S[int(fi)]
        for sv, wgt in ((s0 + d, 1.0), (s0, -1.0), (s0 + 1.4, -d / 2.8), (s0 - 1.4, d / 2.8)):
            q = node(sv)
            i0 = int(np.clip(math.floor(q), 0, nz - 2))
            fr = float(np.clip(q - i0, 0, 1))
            A[k, i0] += wgt * (1 - fr)
            A[k, i0 + 1] += wgt * fr
    b = pv[:, 2]
    lam = smooth / step ** 2
    D2 = diags([np.ones(nz - 2), -2 * np.ones(nz - 2), np.ones(nz - 2)], [0, 1, 2], shape=(nz - 2, nz)) * lam
    # a constant grade is invisible to a car-mounted camera (heights are relative to the car's own
    # plane): weak prior towards zero grade keeps the null space at bay
    D1 = diags([-np.ones(nz - 1), np.ones(nz - 1)], [0, 1], shape=(nz - 1, nz)) * grade_w
    anchor = lil_matrix((1, nz)); anchor[0, off] = 10.0
    M = vstack([A.tocsr(), D2.tocsr(), D1.tocsr(), anchor.tocsr()])
    z = lsqr(M, np.r_[b, np.zeros(nz - 2), np.zeros(nz - 1), 0.0], atol=1e-10, btol=1e-10, iter_lim=50000)[0]
    zs = np.interp(node(S), np.arange(nz), z)
    zf = np.interp(node(S + 1.4), np.arange(nz), z); zb = np.interp(node(S - 1.4), np.arange(nz), z)
    pitch = np.arctan2(zf - zb, 2.8)
    # car origin z and pitch (the car follows the road)
    traj["pos"][:, 2] = zs
    traj["pitch"] = pitch
    resid = (A.tocsr() @ z) - b
    return {"applied": True, "observations": int(len(pv)), "rig_slope_bias": round(slope_all, 4),
            "z_range_m": [round(float(zs.min()), 2), round(float(zs.max()), 2)],
            "pitch_deg_p5_p95": [round(float(np.degrees(np.percentile(pitch, q))), 2) for q in (5, 95)],
            "residual_m_median_abs": round(float(np.median(np.abs(resid))), 3)}


# ---------------------------------------------------------------------------
# fusion in segments along the drive

def ground_grid(traj, lo, hi, cell=0.5):
    from scipy.spatial import cKDTree
    x0, y0 = lo[0], lo[1]
    nx, ny = int(math.ceil((hi[0] - x0) / cell)) + 1, int(math.ceil((hi[1] - y0) / cell)) + 1
    gx, gy = np.meshgrid(x0 + np.arange(nx) * cell, y0 + np.arange(ny) * cell)
    _, j = cKDTree(traj["pos"][:, :2]).query(np.c_[gx.ravel(), gy.ravel()], k=1)
    H = traj["pos"][j, 2].reshape(ny, nx).astype(np.float32)
    return {"H": H, "x0": float(x0), "y0": float(y0), "cell": cell}


def fuse_segments(views, traj, align_res, cache: Path, voxel: float, frac: float, seg_len: float = 100.0,
                  corridor: float = 35.0, l_thr: float = 0.9, min_views: int = 3):
    from scipy.spatial import cKDTree
    S = traj["station"]
    sv = np.array([S[v["frame"]] for v in views])
    total = S[-1]
    nseg = max(1, int(math.ceil(total / seg_len)))
    # global grid origin (multiple of voxel, consistent with occ_v3.fuse's floor(lo / voxel))
    Cs = np.array([v["C"] for v in views])
    zmin, zmax = float(traj["pos"][:, 2].min()), float(traj["pos"][:, 2].max())
    zlim = (math.floor((zmin - 4.0) / voxel) * voxel, zmax + 15.0)
    g_lo = np.array([Cs[:, 0].min() - corridor - 1, Cs[:, 1].min() - corridor - 1, zlim[0]])
    g_origin = np.floor(g_lo / voxel) * voxel
    front_frames = sorted({v["frame"] for v in views if v["cam"] == "front"})
    path_pts = traj["pos"][front_frames] + np.array([0, 0, 1.3])
    ptree = cKDTree(traj["pos"][:, :2])
    parts = []
    used = 0
    for k in range(nseg):
        s0, s1 = k * seg_len, (k + 1) * seg_len if k < nseg - 1 else total + 1
        sel = [v for v, s in zip(views, sv) if s0 - corridor - 1 <= s <= s1 + 3]
        if len(sel) < 3:
            continue
        C = np.array([v["C"] for v in sel])
        lo = C.min(0)[:2] - corridor - 3
        hi = C.max(0)[:2] + corridor + 3
        gh = ground_grid(traj, lo, hi)
        print(f"segment {k + 1}/{nseg}: station {s0:.0f}-{min(s1, total):.0f} m, {len(sel)} views", flush=True)
        F = ov.fuse(None, sel, cache, align_res, voxel, frac, corridor=corridor, gh=gh, zlim=zlim)
        used += F["views_used"]
        E = ov.extract(F, l_thr=l_thr, min_views=min_views, corridor=corridor)
        P = F["origin"] + (E["I"] + 0.5) * voxel
        _, j = ptree.query(P[:, :2], k=1)
        own = (S[j] >= s0) & (S[j] < s1)
        if k == 0:
            own |= S[j] < s1
        I = E["I"][own] + np.round((F["origin"] - g_origin) / voxel).astype(int)
        parts.append({"I": I, "rgb": E["rgb"][own], "cls": E["cls"][own], "score": E["score"][own]})
        print(f"  segment voxels kept {own.sum()} / {len(own)}", flush=True)
        del F
    E = {k: np.concatenate([p[k] for p in parts]) for k in ("I", "rgb", "cls", "score")}
    lk = E["I"] @ np.array([1 << 40, 1 << 20, 1], dtype=np.int64)
    _, first = np.unique(lk, return_index=True)
    E = {k: v[first] for k, v in E.items()}
    Fg = {"voxel": voxel, "origin": g_origin, "path": path_pts, "traj": Cs, "views_used": used}
    return E, Fg


# ---------------------------------------------------------------------------
# export

def write_path_tele(traj, tele, out: Path, rig, hz_path: float = 18.0, hz_tele: float = 12.0):
    t = traj["t"]
    cam = np.array(rig["cameras"]["front"]["position"])
    step = max(1, int(round((len(t) / max(t[-1] - t[0], 1e-6)) / hz_path)))
    idx = list(range(0, len(t), step))
    pos = [(traj["pos"][i] + veh_R(traj, i) @ cam).round(4).tolist() for i in idx]
    (out / "path.json").write_text(json.dumps({
        "positions": pos, "headings": [round(float(traj["yaw"][i]), 5) for i in idx], "smoothed": True,
        "source": "telemetry dead reckoning (occ_minute.py)"}), encoding="utf-8")
    fr = tele["frames"]
    ii = np.array([f["i"] for f in fr])
    okf = ii < len(t)
    fr = [f for f, o in zip(fr, okf) if o]
    tf = t[[f["i"] for f in fr]]
    dist = np.interp(tf, t, traj["station"])
    L = max(float(traj["station"][-1]), 1e-6)
    stp = max(1, int(round(len(fr) / ((tf[-1] - tf[0]) * hz_tele))))
    rows = []
    for k in range(0, len(fr), stp):
        f = fr[k]
        rows.append([round(dist[k] / L, 5), round(float(tf[k] - t[0]), 3), round(f.get("speed_mps", 0.0) * 3.6, 1),
                     round(f.get("accel_pedal", 0.0), 1), round(f.get("steering_deg", 0.0), 1),
                     int(bool(f.get("brake"))), int(bool(f.get("blinker_left"))), int(bool(f.get("blinker_right"))),
                     int(f.get("autopilot", 0)), round(f.get("ax", 0.0), 2), round(f.get("ay", 0.0), 2),
                     round(f.get("heading_deg", 0.0), 1)])
    (out / "telemetry.json").write_text(json.dumps({
        "cols": ["f", "t", "kmh", "pedal", "steer", "brake", "blink_l", "blink_r", "autopilot", "ax", "ay", "heading"],
        "length_m": round(L, 1), "rows": rows}), encoding="utf-8")


def write_site(work: Path, site: Path, name: str):
    site.mkdir(parents=True, exist_ok=True)
    for fn in ("occ.bin", "occ.json", "lanes.json", "path.json", "telemetry.json"):
        shutil.copy2(work / fn, site / fn)
    html = (ROOT / "web" / "v3" / "index.html").read_text(encoding="utf-8")
    depth = len(site.resolve().relative_to((ROOT / "docs").resolve()).parts) if \
        site.resolve().is_relative_to((ROOT / "docs").resolve()) else 2
    up = "../" * depth
    reps = [
        ('const S = f => "../" + f;',
         f'const S = f => (/^car\\.(glb|json)$/.test(f) ? "{up}" : "") + f;   // car from the site root, the rest local'),
        ('<a class="lnk" href="../">v1 viewer</a>', '<a class="lnk" href="../">All drives</a>'),
        ('<a class="lnk" href="../v2/">v2: splats</a>', f'<a class="lnk" href="{up}v3/">Reference (COLMAP) v3</a>'),
        ("<title>Street reconstruction v3 · Occupancy</title>", f"<title>Drive {name} · Occupancy</title>"),
    ]
    for a, b in reps:
        assert html.count(a) == 1, a
        html = html.replace(a, b)
    # other links of the reference page that point into its own site folder make no sense here
    html = re.sub(r'\s*<a class="lnk" id="vmin"[^>]*>[^<]*</a>', "", html)
    (site / "index.html").write_text(html, encoding="utf-8")
    (site / "env").mkdir(exist_ok=True)                     # no reflection maps: empty list, no 404
    (site / "env" / "index.json").write_text("[]", encoding="utf-8")
    preset = ROOT / "docs" / "v3" / "preset.json"
    if preset.exists():
        shutil.copy2(preset, site / "preset.json")


def topdown_preview(E, Fg, out: Path):
    I = E["I"]
    mx = I.max(0) + 1
    top = np.full((mx[0], mx[1]), -1, np.int64)
    o = np.argsort(I[:, 2])
    top[I[o, 0], I[o, 1]] = o
    img = np.zeros((mx[0], mx[1], 3), np.uint8) + 20
    m = top >= 0
    img[m] = ov.CLASS_RGB[E["cls"][top[m]]]
    img = img.transpose(1, 0, 2)[::-1]
    s = min(1.0, 4000 / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(out / "topdown_class.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------------------
# validation against the COLMAP path of chunk_01

def kabsch(A, B, scale=False):
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, S, Vt = np.linalg.svd(H)
    D = np.eye(A.shape[1]); D[-1, -1] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    s = float((S * np.diag(D)).sum() / ((A - ca) ** 2).sum()) if scale else 1.0
    r = np.linalg.norm(s * (A - ca) @ R.T + cb - B, axis=1)
    return {"rms_m": round(float(np.sqrt((r ** 2).mean())), 3), "max_m": round(float(r.max()), 3),
            "median_m": round(float(np.median(r)), 3), "scale": round(s, 4)}


def validate(prefix: str, traj, rig, out: Path):
    man = ROOT / "work_car" / "00_ingest" / "manifest.json"
    if not man.exists():
        return None
    m = json.loads(man.read_text(encoding="utf-8"))
    for c in m["chunks"]:
        if Path(c["cameras"]["front"]["path"]).name != f"{prefix}-front.mp4":
            continue
        chunk = ROOT / "work_car" / c["id"]
        cp = chunk / "09_env" / "car_path.json"
        tm = json.loads((chunk / "frames_timing.json").read_text(encoding="utf-8"))
        if not cp.exists():
            return None
        P = np.array([f["smooth_position_m"] for f in json.loads(cp.read_text(encoding="utf-8"))["frames"]])
        ts = tm["start_ms"] / 1000 + np.arange(len(P)) / tm["fps"]
        cam = np.array(rig["cameras"]["front"]["position"])
        mine = np.array([traj["pos"][i] + veh_R(traj, i) @ cam for i in range(len(traj["t"]))])
        A = np.stack([np.interp(ts, traj["t"], mine[:, k]) for k in range(3)], 1)
        res = {"chunk": c["id"], "window_s": [tm["start_ms"] / 1000, tm["end_ms"] / 1000], "points": len(P),
               "colmap_path_length_m": round(float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), 1),
               "telemetry_path_length_m": round(float(np.linalg.norm(np.diff(A, axis=0), axis=1).sum()), 1),
               "rigid_2d": kabsch(A[:, :2], P[:, :2]), "rigid_3d": kabsch(A, P),
               "similarity_2d": kabsch(A[:, :2], P[:, :2], scale=True),
               "colmap_z_range_m": [round(float(P[:, 2].min()), 2), round(float(P[:, 2].max()), 2)],
               "telemetry_z_range_m": [round(float(A[:, 2].min()), 2), round(float(A[:, 2].max()), 2)]}
        (out / "validation.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("validation vs COLMAP:", json.dumps(res), flush=True)
        return res
    return None


# ---------------------------------------------------------------------------

def run_minute(ddir: Path, prefix: str, out: Path, site: Path, name: str, fps: float = 12.0, voxel: float = 0.2,
               frac: float = 0.3, stages: str = "all", vertical: bool = True) -> dict:
    T = {}
    t_all = time.time()
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    rig = json.loads(RIG.read_text(encoding="utf-8"))
    files = {c: ddir / f"{prefix}-{c}.mp4" for c in CAMS6}
    t0 = time.time()
    teles = {c: telemetry(files[c]) for c in USE}
    offs = sync_offsets(teles)
    pts = frame_pts(files["front"])
    traj = trajectory(teles["front"], pts)
    print(f"{prefix} -> {name}: {pts[-1]:.1f} s, {traj['station'][-1]:.0f} m driven; sync {offs}", flush=True)
    sel = select_frames(traj, fps)
    specs = extract_frames(files, rig, sel, offs, out / "frames")
    T["frames_s"] = round(time.time() - t0)
    views = make_views(traj, rig, sel, specs, out / "frames")
    print(f"{len(views)} views ({len(sel)} instants at <= {fps} fps)", flush=True)
    t0 = time.time()
    ov.infer_depth(None, views, cache, frac)
    ov.infer_seg(None, views, cache, frac)
    T["infer_s"] = round(time.time() - t0)
    t0 = time.time()
    al, astats = align_road(views, rig, cache, out)
    vinfo = {"applied": False}
    if vertical:
        vinfo = refine_vertical(traj, views, rig, cache, al)
        print("vertical:", vinfo, flush=True)
        if vinfo.get("applied"):          # new poses; the depth scales (vehicle frame) are unchanged
            views = make_views(traj, rig, sel, specs, out / "frames")
    T["align_s"] = round(time.time() - t0)
    val = validate(prefix, traj, rig, out)
    t0 = time.time()
    E, Fg = fuse_segments(views, traj, al, cache, voxel, frac)
    T["fuse_s"] = round(time.time() - t0)
    t0 = time.time()
    meta, _ = ov.write_occ(E, Fg, out)
    try:
        lj = ov.lanes(E, Fg)
    except Exception as exc:  # noqa: BLE001 (very short / standstill drives)
        print("lanes skipped:", exc)
        lj = {"lines": []}
    (out / "lanes.json").write_text(json.dumps(lj), encoding="utf-8")
    write_path_tele(traj, teles["front"], out, rig)
    topdown_preview(E, Fg, out)
    write_site(out, site, name)
    T["export_s"] = round(time.time() - t0)
    T["total_s"] = round(time.time() - t_all)
    cls = {ov.CLASSES[c]: int((E["cls"] == c).sum()) for c in range(10)}
    summary = {"name": name, "duration_s": round(float(pts[-1]), 1), "length_m": round(float(traj["station"][-1]), 1),
               "max_kmh": round(float(traj["speed"].max() * 3.6)), "views": len(views), "instants": len(sel),
               "fps": fps, "sync": offs, "align": astats, "vertical": vinfo, "occ": meta, "classes": cls,
               "lanes": {"lane": sum(l["type"] == "lane" for l in lj["lines"]),
                         "edge": sum(l["type"] == "edge" for l in lj["lines"])},
               "timing": T, "validation": val}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    # public summary for the index page (no clip name / time / place)
    pub = {k: summary[k] for k in ("name", "duration_s", "length_m", "max_kmh")}
    pub["voxels"] = meta["count"]
    (site / "info.json").write_text(json.dumps(pub), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("name", "length_m", "views", "classes", "timing")}), flush=True)
    return summary


INDEX_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Drives · Occupancy</title><link rel="icon" href="data:,">
<style>
:root { --bg:#0d0f12; --fg:#e6e8ea; --mut:#8b939c; --line:#2f343b; --acc:#3e8bff; }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; }
main { max-width:860px; margin:0 auto; padding:32px 16px; }
h1 { font-size:22px; margin:0 0 6px; } p { color:var(--mut); margin:0 0 20px; }
table { width:100%; border-collapse:collapse; } th, td { text-align:left; padding:9px 8px; border-bottom:1px solid var(--line); }
th { color:var(--mut); font-weight:500; font-size:13px; } td.n { font-variant-numeric:tabular-nums; }
a { color:var(--acc); text-decoration:none; } a:hover { text-decoration:underline; }
</style></head><body><main>
<h1>Drives: Tesla-display-style occupancy</h1>
<p>Each TeslaCam minute reconstructed without photogrammetry: poses from the car's own speed and heading,
metric depth (Depth Anything V2) and semantics (Mask2Former) per frame, fused into 20 cm voxels.
No location is published. <a href="../v3/">Reference drive (COLMAP poses)</a> · <a href="../">Home</a></p>
<table><thead><tr><th>Drive</th><th>Length</th><th>Duration</th><th>Top speed</th><th>Voxels</th></tr></thead>
<tbody>
ROWS
</tbody></table></main></body></html>
"""


def write_index(mroot: Path):
    rows = []
    for d in sorted(mroot.iterdir(), key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.name)]):
        fn = d / "info.json"
        if d.is_dir() and fn.exists():
            i = json.loads(fn.read_text(encoding="utf-8"))
            rows.append(f'<tr><td><a href="{d.name}/">{d.name}</a></td><td class="n">{i["length_m"]:.0f} m</td>'
                        f'<td class="n">{i["duration_s"]:.0f} s</td><td class="n">{i["max_kmh"]} km/h</td>'
                        f'<td class="n">{i["voxels"] / 1e6:.2f} M</td></tr>')
    (mroot / "index.html").write_text(INDEX_HTML.replace("ROWS", "\n".join(rows)), encoding="utf-8")
    print(f"index: {len(rows)} drives -> {mroot / 'index.html'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("args", nargs="*", help="<decrypted_dir> <clip_prefix>")
    ap.add_argument("--all", type=Path, help="process every complete 6-camera minute in this folder")
    ap.add_argument("--build-rig", type=Path, help="write rig_car.json from a solved chunk (work_car/chunk_01)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--site", type=Path)
    ap.add_argument("--fps", type=float, default=12.0, help="perception rate (instants per second)")
    ap.add_argument("--voxel", type=float, default=0.2)
    ap.add_argument("--gpu-frac", type=float, default=0.3)
    ap.add_argument("--no-vertical", action="store_true", help="flat road profile (skip z / pitch from depth)")
    ap.add_argument("--force", action="store_true", help="--all: redo minutes that already have a page")
    a = ap.parse_args()
    if a.build_rig:
        build_rig(a.build_rig)
        return
    work_root, mroot = ROOT / "work_min", ROOT / "docs" / "m"
    if a.all:
        mins = list_minutes(a.all)
        print(f"{len(mins)} complete minutes in {a.all}")
        for prefix in mins:
            name = neutral_name(prefix, a.all)
            names_file(work_root, prefix, name)
            site = mroot / name
            if (site / "info.json").exists() and not a.force:
                print(f"{name}: done, skipping")
                continue
            try:
                run_minute(a.all, prefix, work_root / name, site, name, a.fps, a.voxel, a.gpu_frac,
                           vertical=not a.no_vertical)
            except Exception as exc:  # noqa: BLE001 (keep the batch going)
                import traceback
                traceback.print_exc()
                print(f"{name}: FAILED {exc}", flush=True)
            write_index(mroot)
        write_index(mroot)
        return
    if len(a.args) != 2:
        ap.error("need <decrypted_dir> <clip_prefix> (or --all / --build-rig)")
    ddir, prefix = Path(a.args[0]), a.args[1]
    name = neutral_name(prefix, ddir)
    names_file(work_root, prefix, name)
    out = a.out or work_root / name
    site = a.site or mroot / name
    run_minute(ddir, prefix, out, site, name, a.fps, a.voxel, a.gpu_frac, vertical=not a.no_vertical)
    if site.parent.resolve() == mroot.resolve():
        write_index(mroot)


if __name__ == "__main__":
    main()
