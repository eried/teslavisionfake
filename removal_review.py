#!/usr/bin/env python3
"""Pictures + data for reviewing every 3D cleanup removal (08_print/removals.json).

For each of the largest spike / floater groups it finds the camera frame that
saw the spot from closest (front, pillars, repeaters, rear), crops around it and
also crops the top view of the height field. The rest are summarised as one
"all smaller" item per kind. Output goes to <out>/ as img/rm_<id>_cam.jpg,
img/rm_<id>_top.jpg and removals_review.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import envmap


def build(chunk: Path, out: Path, n_spikes: int = 40, n_floaters: int = 20) -> list[dict]:
    import cv2
    groups = json.loads((chunk / "08_print" / "removals.json").read_text(encoding="utf-8"))
    gf = json.loads((chunk / "08_print" / "ground_frame.json").read_text(encoding="utf-8"))
    Rg, origin, scale, road_z = np.array(gf["R"]), np.array(gf["origin"]), gf["scale"], gf["road_z"]
    mdir = chunk / "03_sparse" / "0"
    cams = envmap.read_cameras_txt(mdir / "cameras.txt")
    images = envmap.read_images_txt(mdir / "images.txt")
    Cg = np.array([(Rg @ (im["C"] - origin) * scale) - [0, 0, road_z] for im in images])
    top = cv2.imread(str(chunk / "08_print" / "grid_color.png"), cv2.IMREAD_UNCHANGED)
    hgt = cv2.imread(str(chunk / "08_print" / "grid_height.png"), cv2.IMREAD_UNCHANGED)
    (out / "img").mkdir(parents=True, exist_ok=True)
    spikes = [g for g in groups if g["kind"] == "spike"]
    floats = [g for g in groups if g["kind"] == "floater"]
    shown = spikes[:n_spikes] + floats[:n_floaters]
    items = []
    for g in shown:
        P = np.array([g["x"], g["y"], max(g["z_med"], 0.3)])
        best = None
        d_all = np.linalg.norm(Cg - P, axis=1)
        for i in np.argsort(d_all)[:40]:
            if d_all[i] < 3:
                continue
            im = images[i]
            Pw = (P + [0, 0, road_z]) / scale @ Rg + origin
            Xc = (im["R_cw"] @ Pw + im["t"])[None]
            uv, ok = envmap.project(cams[im["camera_id"]], Xc)
            if ok[0] and 40 < uv[0, 0] < 684 and 30 < uv[0, 1] < 440:
                best = (i, uv[0], d_all[i])
                break
        cam_name = None
        if best:
            i, (u, v), dist = best
            im = images[i]
            cam_name, fname = im["name"].split("/", 1)
            frame = cv2.imread(str(chunk / "01_frames" / cam_name / fname))[:470, :724]
            frame = cv2.convertScaleAbs(frame, alpha=1.7, beta=6)
            f = envmap._radial(cams[im["camera_id"]])[0]
            ext = max(np.sqrt(g["area_m2"]), 1.0) * 2.5
            half = int(np.clip(f * ext / max(dist, 1) , 45, 200))
            x0, y0 = int(max(0, u - half)), int(max(0, v - half))
            x1, y1 = int(min(724, u + half)), int(min(470, v + half))
            crop = frame[y0:y1, x0:x1].copy()
            cv2.circle(crop, (int(u - x0), int(v - y0)), max(8, half // 3), (60, 200, 255), 2)
            crop = cv2.resize(crop, (300, int(300 * crop.shape[0] / max(crop.shape[1], 1))))
            cv2.imwrite(str(out / "img" / f"rm_{g['id']}_cam.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 84])
        # Top view (row = +y; flip so +y is up), colour and height side by side.
        r0, r1, c0, c1 = g["bbox"]
        pad = 14
        sl = (slice(max(0, r0 - pad), r1 + pad), slice(max(0, c0 - pad), c1 + pad))
        tc, th = top[sl][..., :3].copy(), hgt[sl][..., :3].copy()
        for img in (tc, th):
            cv2.rectangle(img, (c0 - sl[1].start, r0 - sl[0].start), (c1 - sl[1].start - 1, r1 - sl[0].start - 1),
                          (60, 200, 255), 1)
        t = np.flipud(np.hstack([tc, th]))
        t = cv2.resize(t, (300, max(60, int(300 * t.shape[0] / t.shape[1]))), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(out / "img" / f"rm_{g['id']}_top.jpg"), t, [cv2.IMWRITE_JPEG_QUALITY, 84])
        items.append({"id": g["id"], "kind": g["kind"], "area": g["area_m2"], "z": g["z_med"], "zmax": g["z_max"],
                      "jump": g["jump_m"], "cam": cam_name, "dist": round(float(best[2]), 1) if best else None,
                      "x": g["x"], "y": g["y"], "has_cam": bool(best)})
    for kind, rest in (("spike", spikes[n_spikes:]), ("floater", floats[n_floaters:])):
        if rest:
            items.append({"id": "S*" if kind == "spike" else "F*", "kind": kind, "group_of": len(rest),
                          "area": round(sum(g["area_m2"] for g in rest), 1),
                          "ids": [g["id"] for g in rest]})
    (out / "removals_review.json").write_text(json.dumps(items), encoding="utf-8")
    return items


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", nargs="?", default="work/chunk_01", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    items = build(a.chunk, a.out)
    print(len(items), "review items")
