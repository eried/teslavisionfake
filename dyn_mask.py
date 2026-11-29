#!/usr/bin/env python3
"""Mask only MOVING road users; keep parked cars as part of the scene.

Needs a solved model (03_sparse/0) and the ground frame (08_print/ground_frame.json).
For every YOLO instance (car/truck/bus/motorcycle/bicycle/person):
  1. take its ground-contact pixel (bottom centre of the box),
  2. back-project it with the solved camera pose + lens and intersect the road
     plane under the camera -> a world (x, y) position,
  3. an instance is STATIC if, at least `min_dt` seconds earlier or later, some
     detection lies within `radius` metres of the same spot. Moving cars (the
     one following us, oncoming traffic) never revisit a spot.
Static instances are kept; moving ones are masked (dilated), plus the ego/HUD
masks as before. Writes 02_masks/ (COLMAP layout) and 02_masks/dynamic_sheet.jpg
(red = masked moving, green = kept parked) and 02_masks/vehicles.json.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np

import envmap
import pipeline

LOGGER = logging.getLogger("dyn_mask")
CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def _unproject(cam: dict, u: float, v: float) -> np.ndarray:
    """Pixel -> unit ray in camera coordinates (x right, y down, z forward)."""
    fx, fy, cx, cy, k1, k2, fisheye = envmap._radial(cam)
    x, y = (u - cx) / fx, (v - cy) / fy
    r_d = math.hypot(x, y)
    if r_d < 1e-9:
        return np.array([0, 0, 1.0])
    # Invert the radial model numerically (k1, k2 may be 0).
    r = r_d
    for _ in range(20):
        f = r * (1 + k1 * r * r + k2 * r ** 4) - r_d
        df = 1 + 3 * k1 * r * r + 5 * k2 * r ** 4
        r -= f / df
    if fisheye:          # r is the angle theta
        th = r
        d = np.array([math.sin(th) * x / r_d, math.sin(th) * y / r_d, math.cos(th)])
    else:                # r is tan(theta)
        d = np.array([x / r_d * r, y / r_d * r, 1.0])
    return d / np.linalg.norm(d)


def detect(chunk: Path, conf: float = 0.3) -> list[dict]:
    from ultralytics import YOLO
    cfg = pipeline.load_yaml(pipeline.ROOT / "config.yaml")
    model = YOLO((cfg.get("mask") or {}).get("yolo_model") or "yolov8n-seg.pt")
    gf = json.loads((chunk / "08_print" / "ground_frame.json").read_text(encoding="utf-8"))
    Rg, origin, scale, road_z = np.array(gf["R"]), np.array(gf["origin"]), gf["scale"], gf["road_z"]
    timing = json.loads((chunk / "frames_timing.json").read_text(encoding="utf-8"))
    mdir = chunk / "03_sparse" / "0"
    cams = envmap.read_cameras_txt(mdir / "cameras.txt")
    images = envmap.read_images_txt(mdir / "images.txt")
    # Each camera's own mounting height above the road (rig layout, metres).
    rig = (pipeline.load_yaml(pipeline.ROOT / "cameras.yaml").get("approximate_rig") or {})
    cam_hs = {c: float((spec.get("position") or [0, 0, 1.3])[2]) for c, spec in rig.items()}
    dets = []
    for im in images:
        cname, fname = im["name"].split("/", 1)
        path = chunk / "01_frames" / cname / fname
        res = model.predict(str(path), conf=conf, classes=list(CLASSES), verbose=False)[0]
        if res.masks is None:
            continue
        C = Rg @ (im["C"] - origin) * scale
        C[2] -= road_z
        R_wc = im["R_cw"].T
        t_s = (timing["start_ms"] + (int(Path(fname).stem) - 1) * 1000.0 / timing["fps"]) / 1000.0
        H, W = res.orig_shape
        for k, (box, cls) in enumerate(zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int))):
            x1, y1, x2, y2 = box
            bw = x2 - x1
            # Glare / road-surface false positives: huge, or wide and touching the bottom.
            if (bw * (y2 - y1) > 0.35 * W * H or bw > 0.55 * W
                    or (bw > 0.35 * W and y2 > 0.85 * H)):
                continue
            ray_c = _unproject(cams[im["camera_id"]], (x1 + x2) / 2, y2)
            ray_g = Rg @ (R_wc @ ray_c)
            road = C[2] - cam_hs.get(cname, 1.3)   # road height under this camera
            pos = None
            if ray_g[2] < -1e-3:
                s = (road - C[2]) / ray_g[2]
                if 0 < s < 80:
                    pos = (C + s * ray_g)[:2]
            dets.append({"image": im["name"], "cam": cname, "frame": fname, "t": t_s, "k": k,
                         "cls": CLASSES[int(cls)], "box": [float(v) for v in box],
                         "xy": None if pos is None else [float(pos[0]), float(pos[1])],
                         "dist": None if pos is None else float(np.linalg.norm(pos - C[:2]))})
    return dets


def _tracks(dets: list[dict], max_gap: int = 2) -> list[list[int]]:
    """Link detections of the same object in nearby frames of the same camera."""
    parent = list(range(len(dets)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_cam: dict[str, list[int]] = {}
    for i, d in enumerate(dets):
        by_cam.setdefault(d["cam"], []).append(i)
    for idx in by_cam.values():
        for a in idx:
            fa = int(Path(dets[a]["frame"]).stem)
            ba = dets[a]["box"]
            ca = ((ba[0] + ba[2]) / 2, (ba[1] + ba[3]) / 2); wa = ba[2] - ba[0]
            for b in idx:
                fb = int(Path(dets[b]["frame"]).stem)
                if not 0 < fb - fa <= max_gap:
                    continue
                bb = dets[b]["box"]
                cb = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2); wb = bb[2] - bb[0]
                if math.dist(ca, cb) < 0.6 * max(wa, wb) + 25 and 0.4 < wb / max(wa, 1) < 2.5:
                    parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for i in range(len(dets)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def classify(dets: list[dict], radius: float = 3.0, min_dt: float = 1.0) -> None:
    pts = [(i, d) for i, d in enumerate(dets) if d["xy"] is not None]
    for i, d in pts:
        d["static"] = False
        for j, e in pts:
            if abs(e["t"] - d["t"]) >= min_dt and math.dist(e["xy"], d["xy"]) < radius * (1 + max(d["dist"], e["dist"]) / 40):
                d["static"] = True
                break
    for d in dets:
        d.setdefault("static", False)   # no ground position (e.g. sky-side box) -> treat as moving
    tracks = _tracks(dets)

    def track_vote():
        for g in tracks:
            frac = sum(dets[i]["static"] for i in g) / len(g)
            for i in g:
                dets[i]["track_static_frac"] = round(frac, 2)
                dets[i]["static"] = frac >= 0.3

    # One decision per tracked object: parked for a meaningful part of its track -> keep.
    track_vote()
    # Cross-camera: a detection at a spot where ANOTHER camera confirmed a parked
    # vehicle is that vehicle (the rear fisheye localises far objects poorly).
    anchors = [d for d in dets if d["static"] and d["xy"] is not None]
    for d in dets:
        if d["static"] or d["xy"] is None:
            continue
        # Wider tolerance for the rear fisheye (poor far / off-axis localisation).
        tol = (6.0 + 0.25 * d["dist"]) if d["cam"] == "back" else (4.0 + 0.12 * d["dist"])
        if any(a["cam"] != d["cam"] and math.dist(a["xy"], d["xy"]) < tol for a in anchors):
            d["static"] = True
            d["static_by"] = "other camera"
    track_vote()
    # A track confirmed by another camera at a parked spot is that parked vehicle.
    for g in tracks:
        if any(dets[i].get("static_by") == "other camera" for i in g):
            for i in g:
                dets[i]["static"] = True


def write_masks(chunk: Path, dets: list[dict], dilate_px: int = 9) -> None:
    import cv2
    from PIL import Image
    from ultralytics import YOLO
    cfg = pipeline.load_yaml(pipeline.ROOT / "config.yaml")
    mask_cfg = cfg.get("mask") or {}
    model = YOLO(mask_cfg.get("yolo_model") or "yolov8n-seg.pt")
    by_image: dict[str, list[dict]] = {}
    for d in dets:
        by_image.setdefault(d["image"], []).append(d)
    frames, dest = chunk / "01_frames", chunk / "02_masks"
    tiles = []
    hud = {}
    for cam_dir in sorted(p for p in frames.iterdir() if p.is_dir()):
        cam = cam_dir.name
        (dest / cam).mkdir(parents=True, exist_ok=True)
        for img_path in sorted(cam_dir.glob("*.jpg")):
            im = Image.open(img_path).convert("RGB")
            m = pipeline._white_mask(im.size)
            tmpl = pipeline._load_ego_template(cfg, cam, im.size)
            if tmpl is not None:
                from PIL import ImageChops
                m = ImageChops.darker(m, tmpl)
            if cam not in hud:
                hud[cam] = pipeline._hud_bottom_px(im, cfg)
            m = pipeline._apply_hud(m, hud[cam])
            m = np.array(m)
            mine = by_image.get(f"{cam}/{img_path.name}", [])
            moving = [d for d in mine if not d["static"]]
            if moving:
                res = model.predict(str(img_path), conf=0.3, classes=list(CLASSES), verbose=False)[0]
                if res.masks is not None:
                    for d in moving:
                        if d["k"] < len(res.masks.data):
                            obj = cv2.resize((res.masks.data[d["k"]].cpu().numpy() * 255).astype(np.uint8), im.size)
                            obj = cv2.dilate(obj, np.ones((dilate_px * 2 + 1,) * 2, np.uint8))
                            m[obj > 127] = 0
            Image.fromarray(m).save(dest / cam / f"{img_path.name}.png")
            if mine and len(tiles) < 24:
                vis = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
                vis[m == 0] = (vis[m == 0] * 0.4 + np.array([0, 0, 150])).astype(np.uint8)
                for d in mine:
                    x1, y1, x2, y2 = (int(v) for v in d["box"])
                    col = (0, 220, 0) if d["static"] else (0, 0, 255)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                    cv2.putText(vis, ("KEEP " if d["static"] else "MASK ") + d["cls"], (x1, max(12, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
                cv2.putText(vis, f"{cam} {img_path.stem}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                tiles.append(cv2.resize(vis, (368, 264)))
    if tiles:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        cv2.imwrite(str(dest / "dynamic_sheet.jpg"), sheet)


def number_tracks(dets: list[dict]) -> list[list[int]]:
    """Stable 1-based track numbers (sorted by camera, then first frame)."""
    tracks = sorted(_tracks(dets), key=lambda g: (dets[g[0]]["cam"], min(int(Path(dets[i]["frame"]).stem) for i in g)))
    for n, g in enumerate(tracks, 1):
        for i in g:
            dets[i]["track"] = n
    return tracks


def apply_overrides(dets: list[dict], path: Path) -> int:
    """Manual calls per clip, applied in order (later rules win):
    [{"cam": "back" | "*", "time": [16.2, 18.4] (seconds) or "frames": [82, 93], "action": "keep"|"remove",
    "classes": ["car"] (optional), "note": "..."}]. Applied after the automatic rules."""
    if not path.exists():
        return 0
    rules = json.loads(path.read_text(encoding="utf-8"))
    n = 0
    for d in dets:
        f = int(Path(d["frame"]).stem)
        for r in rules:
            if "track" in r:
                if d.get("track") in (r["track"] if isinstance(r["track"], list) else [r["track"]]):
                    d["static"] = r["action"] == "keep"
                    d["override"] = r.get("note", r["action"])
                    n += 1
                continue
            if r.get("cam") not in (None, "*", d["cam"]):
                continue
            lo, hi = r.get("frames", [0, 10 ** 9])
            t0, t1 = r.get("time", [-1e9, 1e9])          # seconds, survives a new fps
            if not (lo <= f <= hi and t0 <= d["t"] <= t1) or (r.get("classes") and d["cls"] not in r["classes"]):
                continue
            d["static"] = r["action"] == "keep"
            d["override"] = r.get("note", r["action"])
            n += 1
    return n


def track_sheet(chunk: Path, dets: list[dict]) -> Path:
    """One tile per tracked object (green = kept, red = masked), numbered for overrides."""
    import cv2
    tracks = number_tracks(dets)
    tiles = []
    for n, g in enumerate(tracks, 1):
        g = sorted(g, key=lambda i: int(Path(dets[i]["frame"]).stem))
        x = dets[g[len(g) // 2]]
        im = cv2.imread(str(chunk / "01_frames" / x["cam"] / x["frame"]))
        x1, y1, x2, y2 = (int(v) for v in x["box"])
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 220, 0) if x["static"] else (0, 0, 255), 3)
        f0, f1 = int(Path(dets[g[0]]["frame"]).stem), int(Path(dets[g[-1]]["frame"]).stem)
        label = f"#{n} {x['cam']} f{f0}-{f1} {x['cls']} {'KEEP' if x['static'] else 'MASK'}"
        im = cv2.resize(im, (362, int(im.shape[0] * 362 / im.shape[1])))
        cv2.rectangle(im, (0, 0), (362, 20), (0, 0, 0), -1)
        cv2.putText(im, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
        tiles.append(im)
    out = chunk / "02_masks" / "vehicle_tracks.jpg"
    if tiles:
        h = max(t.shape[0] for t in tiles)
        tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    return out


def run(chunk: Path) -> dict:
    dets = detect(chunk)
    classify(dets)
    number_tracks(dets)
    n_over = apply_overrides(dets, chunk / "02_masks" / "vehicle_overrides.json")
    if n_over:
        LOGGER.info("%d detections set by vehicle_overrides.json", n_over)
    (chunk / "02_masks").mkdir(parents=True, exist_ok=True)
    (chunk / "02_masks" / "vehicles.json").write_text(json.dumps(dets, indent=1), encoding="utf-8")
    write_masks(chunk, dets)
    track_sheet(chunk, dets)
    n_s = sum(d["static"] for d in dets)
    LOGGER.info("%d detections: %d kept (parked), %d masked (moving)", len(dets), n_s, len(dets) - n_s)
    return {"detections": len(dets), "kept": n_s}


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", nargs="?", default="work/chunk_01", type=Path)
    run(ap.parse_args().chunk)
