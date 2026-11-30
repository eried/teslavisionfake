#!/usr/bin/env python3
"""Tesla-Vision-style road users for the viewer: detect, place in 3D, track.

Instead of hoping the photogrammetry keeps a dark car in a snowy ditch, every
camera frame is run through an instance-segmentation model and each detection
is placed in the scene from the solved camera pose:

  1. unmasked pinhole views are rendered from 01_frames (dense_prep layout),
  2. YOLO-seg finds cars / trucks / buses / bikes / people in every view,
  3. the dense cloud is projected into the view; the nearest depth band inside
     the instance mask gives the object's 3D surface (fallback: the box's
     ground-contact ray against the road plane),
  4. detections are clustered in the ground plane over time: a cluster seen
     from many frames at one spot is a STATIC object (parked, crashed), the
     rest are linked into MOVING tracks with a timestamp per sample.

Writes 13_objects/objects.json (ground frame: x fwd, y left, z up, metres;
time t = seconds since the chunk start, the same clock as telemetry.json)
and 13_objects/objects_sheet.jpg for review.

  python objects.py work_car/chunk_01 [--model yolo11l-seg.pt] [--conf 0.2]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

import envmap
import printable

CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
SIZE = {"car": (4.6, 1.9, 1.6), "truck": (6.5, 2.4, 2.8), "bus": (11, 2.6, 3.2),
        "person": (0.5, 0.5, 1.75), "bicycle": (1.8, 0.6, 1.5), "motorcycle": (2.1, 0.8, 1.4)}


def ground_frame(chunk: Path):
    gf = json.loads((chunk / "08_print" / "ground_frame.json").read_text(encoding="utf-8"))
    return {"R": np.array(gf["R"]), "origin": np.array(gf["origin"]), "scale": float(gf["scale"]),
            "road_z": float(gf["road_z"])}


def make_views(chunk: Path, out: Path) -> Path:
    import dense_prep
    views = out / "views"
    if not (views / "sparse" / "images.txt").exists():
        dense_prep.build(chunk / "03_sparse" / "0", chunk / "01_frames", views, max_size=1600)
    return views


def load_cams(views: Path, gf: dict):
    cams = envmap.read_cameras_txt(views / "sparse" / "cameras.txt")
    ims = envmap.read_images_txt(views / "sparse" / "images.txt")
    zr = np.array([0, 0, gf["road_z"]])
    out = []
    for im in ims:
        c = cams[im["camera_id"]]
        fx, fy, cx, cy = c["params"][:4]
        R = im["R_cw"] @ gf["R"].T
        t = R @ zr + gf["scale"] * (im["R_cw"] @ gf["origin"] + im["t"])
        out.append({"name": im["name"], "K": (fx, fy, cx, cy), "R": R, "t": t, "w": c["w"], "h": c["h"],
                    "C": -R.T @ t})
    return out


def detect(views: Path, cams: list, model_name: str, conf: float, fps: float, batch: int = 16):
    from ultralytics import YOLO
    model = YOLO(model_name)
    dets = []
    for i in range(0, len(cams), batch):
        chunk_cams = cams[i:i + batch]
        res = model.predict([str(views / "images" / c["name"]) for c in chunk_cams], conf=conf, iou=0.5,
                            classes=list(CLASSES), imgsz=1280, verbose=False, retina_masks=True)
        for c, r in zip(chunk_cams, res):
            if r.masks is None:
                continue
            frame = int(Path(c["name"]).stem)
            for k in range(len(r.boxes)):
                box = r.boxes.xyxy[k].tolist()
                # skip the ego car body / huge glare blobs
                if (box[2] - box[0]) * (box[3] - box[1]) > 0.45 * c["w"] * c["h"]:
                    continue
                m = r.masks.data[k].cpu().numpy() > 0.5
                dets.append({"view": c["name"], "cam": c["name"].split("/")[0], "frame": frame,
                             "t": (frame - 1) / fps, "cls": CLASSES[int(r.boxes.cls[k])],
                             "conf": float(r.boxes.conf[k]), "box": box, "mask": m})
        print(f"  detect {min(i + batch, len(cams))}/{len(cams)}: {len(dets)} so far", flush=True)
    return dets


def locate(dets: list, cams: list, cloud: np.ndarray):
    """3D position of each detection from the cloud points inside its mask."""
    by_name = {c["name"]: c for c in cams}
    from scipy.spatial import cKDTree
    tree = cKDTree(cloud[:, :2])
    for d in dets:
        c = by_name[d["view"]]
        fx, fy, cx, cy = c["K"]
        idx = tree.query_ball_point(c["C"][:2], r=70.0)
        P = cloud[idx]
        Xc = P @ c["R"].T + c["t"]
        ok = Xc[:, 2] > 0.5
        u = fx * Xc[:, 0] / np.where(ok, Xc[:, 2], 1) + cx
        v = fy * Xc[:, 1] / np.where(ok, Xc[:, 2], 1) + cy
        ok &= (u >= 0) & (u < c["w"] - 1) & (v >= 0) & (v < c["h"] - 1)
        m = cv2.erode(d["mask"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        mh, mw = m.shape
        uu = (u[ok] * mw / c["w"]).astype(int).clip(0, mw - 1)
        vv = (v[ok] * mh / c["h"]).astype(int).clip(0, mh - 1)
        inside = np.flatnonzero(ok)[m[vv, uu]]
        d["xyz"], d["src"] = None, None
        ys_, xs_ = np.nonzero(d["mask"])
        if len(xs_):
            mu, mv = xs_.mean() * c["w"] / mw, ys_.mean() * c["h"] / mh
        else:
            mu, mv = (d["box"][0] + d["box"][2]) / 2, (d["box"][1] + d["box"][3]) / 2
        r_ = c["R"].T @ np.array([(mu - cx) / fx, (mv - cy) / fy, 1.0])
        d["C"], d["ray"] = c["C"], r_ / np.linalg.norm(r_)
        if len(inside) >= 12:
            z = Xc[inside, 2]
            near = np.percentile(z, 15)
            band = inside[(z >= near * 0.9) & (z <= near + 3.0)]   # front surface, ignore what's behind
            if len(band) >= 8:
                d["xyz"], d["src"], d["npts"] = np.median(P[band], axis=0), "cloud", int(len(band))
        if d["xyz"] is None:
            # ground-contact ray: bottom centre of the box against z = 0
            x0, y0, x1, y1 = d["box"]
            ray_c = np.array([((x0 + x1) / 2 - cx) / fx, (y1 - cy) / fy, 1.0])
            ray = c["R"].T @ ray_c
            if ray[2] < -1e-3:
                s = -c["C"][2] / ray[2]
                if s < 60:
                    d["xyz"], d["src"] = c["C"] + s * ray, "ray"
        if d["xyz"] is not None:
            d["dist"] = float(np.linalg.norm(d["xyz"][:2] - c["C"][:2]))
            d["bearing"] = math.atan2(d["xyz"][1] - c["C"][1], d["xyz"][0] - c["C"][0])
    return [d for d in dets if d["xyz"] is not None]


def ground_z(ctree, cloud: np.ndarray, x: float, y: float, r: float = 3.0, fallback: float = 0.0) -> float:
    """Local ground height: a low percentile of the cloud around (x, y)."""
    idx = ctree.query_ball_point([x, y], r=r)
    if len(idx) < 20:
        return fallback
    return float(np.percentile(cloud[idx, 2], 6))


def cluster(dets: list, path_xy: np.ndarray, path_h: np.ndarray, cloud: np.ndarray):
    """Static objects (one spot, seen for a while) and moving tracks."""
    from scipy.spatial import cKDTree as _T
    ctree = _T(cloud[:, :2])
    pts = np.array([d["xyz"][:2] for d in dets])
    ts = np.array([d["t"] for d in dets])
    n = len(dets)
    # Seeded clustering (no chaining): strongest detection first, everything
    # within 2 m of the running centre joins, at most one detection per image.
    from scipy.spatial import cKDTree
    tree = cKDTree(pts)
    wt = np.array([(2.0 if d["src"] == "cloud" else 0.7) * d["conf"] / (1 + d["dist"] / 15) for d in dets])
    person = np.array([d["cls"] == "person" for d in dets])
    free = np.ones(n, bool)
    groups = {}
    for seed in np.argsort(-wt):
        if not free[seed]:
            continue
        c = pts[seed]
        members = [seed]
        for _ in range(3):
            cand = [j for j in tree.query_ball_point(c, r=2.0) if free[j] and person[j] == person[seed]]
            cand.sort(key=lambda j: np.linalg.norm(pts[j] - c))
            members, seen = [], set()
            for j in cand:
                if dets[j]["view"] in seen:
                    continue
                seen.add(dets[j]["view"])
                members.append(j)
            if seed not in members:
                members.append(seed)
            c = (pts[members] * wt[members, None]).sum(0) / wt[members].sum()
        free[members] = False
        groups[seed] = members
    static, rest = [], []
    for g in groups.values():
        span = ts[g].max() - ts[g].min()
        frames = len({dets[i]["frame"] for i in g})
        if frames >= 4 and span >= 0.6:
            static.append(g)
        else:
            rest.extend(g)
    # Depth is the weak axis of a single view (a car with no dense points of its
    # own takes the depth of what is behind it). Merge a smaller cluster into a
    # bigger one when its camera rays pass through the bigger one's centre.
    FAM = lambda c_: "person" if c_ == "person" else ("bike" if c_ in ("bicycle", "motorcycle") else "vehicle")

    def centre(g):
        w = np.array([(2.0 if dets[i]["src"] == "cloud" else 0.7) * dets[i]["conf"] / (1 + dets[i]["dist"] / 15) for i in g])
        return (np.array([dets[i]["xyz"] for i in g]) * w[:, None]).sum(0) / w.sum()

    REAR = ("back", "left_repeater", "right_repeater")

    def ray_hits(i, X, loose=False):
        d = dets[i]
        v = X - d["C"]
        s_ = float(v @ d["ray"])
        if s_ <= 0:
            return False
        miss = np.linalg.norm(v - s_ * d["ray"])
        if loose and d["cam"].startswith(REAR):     # low-res rear views, weaker poses
            return miss < 2.5 + 0.04 * s_
        return miss < 1.0 + 0.02 * s_

    static.sort(key=len, reverse=True)
    merged = []
    for g in static:
        fam = FAM(dets[g[0]]["cls"])
        for A in merged:
            if FAM(dets[A["g"][0]]["cls"]) != fam:
                continue
            # two separate detections in one image are two objects: never merge them
            if {dets[i]["view"] for i in g} & {dets[i]["view"] for i in A["g"]}:
                continue
            hits = sum(ray_hits(i, A["c"]) for i in g)
            if hits >= 0.6 * len(g):
                A["g"].extend(g)
                break
        else:
            merged.append({"g": list(g), "c": centre(g)})
    # Everything static that we drive past is seen by a forward camera first; a
    # cluster made only of rear-facing views is a depth ghost of something else.
    FWD = ("front", "left_pillar", "right_pillar")
    merged = [m for m in merged if sum(dets[i]["cam"] in FWD for i in m["g"]) >= 2]
    # Same object detected twice (double masks / two depth guesses): keep the stronger.
    kept = []
    for m in sorted(merged, key=lambda m: -len(m["g"])):
        if any(FAM(dets[k["g"][0]]["cls"]) == FAM(dets[m["g"][0]]["cls"]) and np.linalg.norm(k["c"][:2] - m["c"][:2]) < 2.2
               for k in kept):
            continue
        kept.append(m)
    merged = kept
    static = [m["g"] for m in merged]
    # leftover single detections / would-be tracks that point at a static object
    keep_rest = []
    for i in rest:
        fam = FAM(dets[i]["cls"])
        tgt = next((m for m in merged if FAM(dets[m["g"][0]]["cls"]) in (fam, "person", "vehicle") and ray_hits(i, m["c"], loose=True)
                    and dets[i]["view"] not in {dets[j]["view"] for j in m["g"]}), None)
        (tgt["g"].append(i) if tgt is not None else keep_rest.append(i))
    rest = keep_rest
    centres = {id(m["g"]): m["c"] for m in merged}
    objs = []
    ptree = cKDTree(path_xy)
    for g in static:
        w = np.array([(2.0 if dets[i]["src"] == "cloud" else 0.7) * dets[i]["conf"] / (1 + dets[i]["dist"] / 15)
                      for i in g])
        xyz = np.array([dets[i]["xyz"] for i in g])
        c = centres[id(g)].copy()
        cls = max({dets[i]["cls"] for i in g}, key=lambda k: sum(w[j] for j, i in enumerate(g) if dets[i]["cls"] == k))
        # a car's 3D surface median sits on its near side: push half a width away from the road
        dpath, k = ptree.query(c[:2])
        h = float(path_h[k])
        if cls in ("car", "truck", "bus"):
            away = c[:2] - path_xy[k]
            nrm = np.linalg.norm(away)
            if nrm > 1e-3:
                c[:2] += away / nrm * SIZE[cls][1] * 0.4
        objs.append({"cls": cls, "x": round(float(c[0]), 2), "y": round(float(c[1]), 2),
                     "z": round(float(np.clip(ground_z(ctree, cloud, c[0], c[1], fallback=float(c[2]) - SIZE[cls][2] / 2),
                                              c[2] - SIZE[cls][2] * 0.75, c[2] - SIZE[cls][2] * 0.3)), 2),
                     "yaw": round(h, 3), "n": len(g), "t0": round(float(ts[g].min()), 2), "t1": round(float(ts[g].max()), 2),
                     "conf": round(float(np.mean([dets[i]["conf"] for i in g])), 2),
                     "spread_m": round(float(np.sqrt(((xyz[:, :2] - c[:2]) ** 2).sum(1).mean())), 2),
                     "dets": g})
    # Moving tracks: greedy link in time order.
    rest.sort(key=lambda i: ts[i])
    tracks = []
    for i in rest:
        best, bd = None, 1e9
        for tr in tracks:
            j = tr[-1]
            dt = ts[i] - ts[j]
            if dt <= 0 or dt > 0.6 or dets[i]["cls"] != dets[j]["cls"] and "person" in (dets[i]["cls"], dets[j]["cls"]):
                continue
            dd = np.linalg.norm(pts[i] - pts[j])
            if dd < 4 + 35 * dt and dd < bd:
                best, bd = tr, dd
        (best.append(i) if best is not None else tracks.append([i]))
    moving = []
    for tr in tracks:
        if len(tr) < 4:
            continue
        T = ts[tr]
        P = pts[tr]
        # smooth & resample at 6 Hz
        tt = np.arange(T.min(), T.max() + 1e-6, 1 / 6)
        ux, ix = np.unique(T, return_index=True)
        Px = np.array([np.median(P[T == t_], axis=0) for t_ in ux])
        if len(ux) >= 3:
            k = np.ones(3) / 3
            Px = np.stack([np.convolve(np.pad(Px[:, j], 1, mode="edge"), k, "valid") for j in range(2)], 1)
        xs = np.interp(tt, ux, Px[:, 0])
        ys = np.interp(tt, ux, Px[:, 1])
        if len(tt) > 1:
            vx, vy = np.gradient(xs, tt), np.gradient(ys, tt)
        else:
            vx, vy = np.zeros(1), np.zeros(1)
        sp = np.hypot(vx, vy)
        if len(tt) > 1 and np.median(sp) < 1.0:
            continue     # not really moving: noise of a static detection
        cls = max({dets[i]["cls"] for i in tr}, key=lambda c_: sum(dets[i]["cls"] == c_ for i in tr))
        yaws = np.arctan2(vy, vx)
        moving.append({"cls": cls, "samples": [[round(float(a), 2), round(float(b), 2), round(float(c_), 2), round(float(y_), 3),
                                                 round(ground_z(ctree, cloud, b, c_, r=2.0), 2)]
                                                for a, b, c_, y_ in zip(tt, xs, ys, yaws)], "dets": tr})
    return objs, moving


def sheet(objs: list, dets: list, views: Path, out: Path):
    tiles = []
    for k, o in enumerate(objs):
        best = max(o["dets"], key=lambda i: dets[i]["conf"] * (dets[i]["box"][3] - dets[i]["box"][1]))
        d = dets[best]
        img = cv2.imread(str(views / "images" / d["view"]))
        x0, y0, x1, y1 = map(int, d["box"])
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 3)
        h, w = img.shape[:2]
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        s = max(x1 - x0, y1 - y0) * 3 + 200
        crop = img[max(0, cy - s // 2):cy + s // 2, max(0, cx - s // 2):cx + s // 2]
        crop = cv2.resize(crop, (360, 240))
        cv2.putText(crop, f"#{k} {o['cls']} n={o['n']} ({o['x']:.0f},{o['y']:.0f})", (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        tiles.append(crop)
    if not tiles:
        return
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(out / "objects_sheet.jpg"), np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", type=Path)
    ap.add_argument("--model", default="yolo11l-seg.pt")
    ap.add_argument("--conf", type=float, default=0.2)
    a = ap.parse_args()
    out = a.chunk / "13_objects"
    out.mkdir(parents=True, exist_ok=True)
    gf = ground_frame(a.chunk)
    views = make_views(a.chunk, out)
    cams = load_cams(views, gf)
    timing = json.loads((a.chunk / "frames_timing.json").read_text(encoding="utf-8"))
    cache = out / "dets.npz"
    if cache.exists():
        dets = list(np.load(cache, allow_pickle=True)["dets"])
    else:
        dets = detect(views, cams, a.model, a.conf, timing["fps"])
        np.savez_compressed(cache, dets=np.array(dets, dtype=object))
    print(f"{len(dets)} detections")
    xyz, _ = printable.read_ply_points(a.chunk / "04_dense" / "dense.ply")
    cloud = printable.to_ground(xyz, gf).astype(np.float32)
    cloud = cloud[::3]
    dets = locate(dets, cams, cloud)
    print(f"{len(dets)} located ({sum(d['src'] == 'cloud' for d in dets)} from the cloud)")
    cp = json.loads((a.chunk / "09_env" / "car_path.json").read_text(encoding="utf-8"))["frames"]
    path_xy = np.array([f.get("smooth_position_m", f["camera_position_m"])[:2] for f in cp])
    path_h = np.array([f.get("smooth_heading_rad", f["heading_rad"]) for f in cp])
    objs, moving = cluster(dets, path_xy, path_h, cloud)
    sheet(objs, dets, views, out)
    for o in objs:
        o.pop("dets")
    for m in moving:
        m.pop("dets")
    (out / "objects.json").write_text(json.dumps({"static": objs, "moving": moving}, indent=1), encoding="utf-8")
    print(f"{len(objs)} static, {len(moving)} moving -> {out / 'objects.json'}")
    for o in objs:
        print(f"  {o['cls']:8s} ({o['x']:7.1f},{o['y']:6.1f},{o['z']:5.1f}) n={o['n']:3d} t={o['t0']}-{o['t1']} spread={o['spread_m']}")


if __name__ == "__main__":
    main()
