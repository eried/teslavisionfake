#!/usr/bin/env python3
"""Pseudo training views for the v2 splats, cleaned with NVIDIA Difix (Difix3D+ idea).

The splats are trained only from the car's own cameras, so views from beside or above
the driven path show floaters, smears and holes. This renders such off-path views,
fixes each one with Difix (single-step diffusion, conditioned on the nearest real
frame), and saves them with their poses. `splat_train.py --resume ... --extra ...`
then fine-tunes the splats on real + fixed views.

Writes <chunk>/13_difix/: raw/*.jpg (splat render), fixed/*.jpg (Difix output),
views.json (name, V world->cam in ground metres, K, w, h, ref).

Difix3D is under the NVIDIA non-commercial license (fine for this project).

  tools/v4env.bat difix_views.py work_car/chunk_01 --splat 12_splat_final [--every 4]
"""
from __future__ import annotations

import argparse
import json
import math
import time
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools" / "Difix3D" / "src"))

import splat_train  # noqa: E402  (load_views)
import v4_data       # noqa: E402  (Splat renderer)

# (name, move in camera-horizontal coords: right, forward; world up; extra pitch down, deg)
VARIANTS = [("L2", -2.0, 0.0, 0.0, 0.0), ("R2", 2.0, 0.0, 0.0, 0.0),
            ("up3", 0.0, 0.0, 3.0, 12.0), ("chase", 0.0, -6.0, 2.5, 10.0),
            ("L1up", -1.2, -2.0, 1.5, 6.0), ("R1up", 1.2, -2.0, 1.5, 6.0)]


def moved(V: np.ndarray, right: float, fwd: float, up: float, pitch_deg: float) -> np.ndarray:
    R, t = V[:3, :3].astype(np.float64), V[:3, 3].astype(np.float64)
    C = -R.T @ t
    x = R[0].copy(); x[2] = 0; x /= np.linalg.norm(x) + 1e-9          # camera right, horizontal
    f = R[2].copy(); f[2] = 0; f /= np.linalg.norm(f) + 1e-9          # camera forward, horizontal
    C2 = C + right * x + fwd * f + np.array([0, 0, up])
    th = math.radians(pitch_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(th), -math.sin(th)], [0, math.sin(th), math.cos(th)]])
    R2 = Rx @ R
    out = np.eye(4, dtype=np.float32)
    out[:3, :3], out[:3, 3] = R2, -R2 @ C2
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chunk", type=Path)
    ap.add_argument("--splat", default="12_splat_final")
    ap.add_argument("--every", type=int, default=4, help="use every Nth front frame")
    ap.add_argument("--max-w", type=int, default=1024)
    ap.add_argument("--out", default="13_difix")
    ap.add_argument("--scale", type=float, default=1.0, help="scale the off-path offsets (progressive rounds)")
    ap.add_argument("--half", action="store_true", help="fp16 Difix (about half the VRAM)")
    ap.add_argument("--limit", type=int, default=0, help="only this many base frames (testing)")
    a = ap.parse_args()
    dev = "cuda"
    out = a.chunk / a.out
    for d in ("raw", "fixed"):
        (out / d).mkdir(parents=True, exist_ok=True)

    views = splat_train.load_views(a.chunk, a.max_w, ["front"])
    views.sort(key=lambda v: v["name"])
    base = views[:: a.every]
    if a.limit:
        base = base[: a.limit]
    sp = v4_data.Splat(a.chunk / a.splat / "params.pt", dev)

    from pipeline_difix import DifixPipeline
    dt = torch.float16 if a.half else torch.float32
    pipe = DifixPipeline.from_pretrained("nvidia/difix_ref", trust_remote_code=True, torch_dtype=dt).to(dev)
    pipe.set_progress_bar_config(disable=True)

    meta = []
    t0 = time.time()
    for i, v in enumerate(base):
        w, h = v["w"], v["h"]
        w8, h8 = w // 8 * 8, h // 8 * 8
        ref = Image.fromarray(v["rgb"].numpy()).resize((w8, h8), Image.BICUBIC)
        Vs = [moved(v["V"], var[1] * a.scale, var[2] * a.scale, var[3] * a.scale, var[4] * a.scale) for var in VARIANTS]
        imgs = sp.render(np.stack(Vs), v["K"], w, h).cpu().numpy()
        for (name, *_), Vn, img in zip(VARIANTS, Vs, imgs):
            stem = f"{Path(v['name']).stem}_{name}"
            raw = (img * 255 + 0.5).astype(np.uint8)
            cv2.imwrite(str(out / "raw" / f"{stem}.jpg"), cv2.cvtColor(raw, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            with torch.no_grad():
                fx = pipe("remove degradation", image=Image.fromarray(raw).resize((w8, h8), Image.BICUBIC),
                          ref_image=ref, num_inference_steps=1, timesteps=[199], guidance_scale=0.0).images[0]
            fx = np.asarray(fx.resize((w, h), Image.BICUBIC))
            cv2.imwrite(str(out / "fixed" / f"{stem}.jpg"), cv2.cvtColor(fx, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            meta.append({"name": stem, "V": Vn.tolist(), "K": v["K"].tolist(), "w": w, "h": h, "ref": v["name"]})
        if i % 10 == 0:
            print(f"frame {i}/{len(base)}  {time.time() - t0:.0f}s", flush=True)
    (out / "views.json").write_text(json.dumps({"splat": a.splat, "variants": [x[0] for x in VARIANTS], "views": meta}))
    print(f"done: {len(meta)} views -> {out}")


if __name__ == "__main__":
    main()
