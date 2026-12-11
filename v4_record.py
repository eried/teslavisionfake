#!/usr/bin/env python3
"""v4: record the generated chase-camera views for the browser (no model runs there).

For every frame of the drive and a fixed grid of virtual cameras (9 orbit angles x
2 heights), sample the trained v4 model (2 MeanFlow steps, previous frame fed back),
decode with the SD VAE and tile the 9 angles 3x3 into one H.264 video per height.
The same grid is also rendered straight from the v2 splat (the training target), and
a test video shows the chase view with cameras switched off.

Writes <site>/v4/: gen_chase.mp4, gen_high.mp4, splat_chase.mp4, splat_high.mp4,
tests.mp4, v4.json, index.html (from web/v4).

  tools/v4env.bat v4_record.py work_car/chunk_01 --site docs [--steps 2]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

import v4_data as D
from v4_train import RealityNet, sample

ROOT = Path(__file__).resolve().parent
YAWS = [-60, -45, -30, -15, 0, 15, 30, 45, 60]
HEIGHTS = {"chase": (7.5, 2.8), "high": (9.5, 8.0)}      # name: (distance, height) in metres


class Writer:
    def __init__(self, path: Path, w: int, h: int, fps: float):
        self.p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "24", "-pix_fmt", "yuv420p",
             "-g", "18", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def add(self, rgb: np.ndarray):
        self.p.stdin.write(np.ascontiguousarray(rgb).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def tile(imgs: np.ndarray, cols: int = 3) -> np.ndarray:            # [n, h, w, 3] -> grid
    n, h, w, _ = imgs.shape
    rows = (n + cols - 1) // cols
    out = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i in range(n):
        out[(i // cols) * h:(i // cols + 1) * h, (i % cols) * w:(i % cols + 1) * w] = imgs[i]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", type=Path)
    ap.add_argument("--site", type=Path, default=Path("docs"))
    ap.add_argument("--splat", default="12_splat_final")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=0, help="test: record only the first N frames")
    ap.add_argument("--data", default="15_v4", help="data folder inside <chunk> (cams.npy, runs.json)")
    ap.add_argument("--model", type=Path, default=None, help="model.pt (default <chunk>/<data>/model.pt)")
    ap.add_argument("--no-feedback", action="store_true", help="do not feed the previous output back")
    a = ap.parse_args()
    dev = "cuda"
    root = a.chunk / a.data
    out = a.site / "v4"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((root / "runs.json").read_text(encoding="utf-8"))
    ck = torch.load(a.model or root / "model.pt", map_location=dev, weights_only=False)
    model = RealityNet(d=ck["cfg"]["dim"], depth=ck["cfg"]["depth"]).to(dev).eval()
    model.load_state_dict(ck["ema"])
    vae = D.load_vae(dev, half=False)          # fp16 decoding can give NaNs with this VAE
    sp = D.Splat(a.chunk / a.splat / "params.pt", dev)
    cams = torch.from_numpy(np.load(root / "cams.npy")).to(dev).float()
    org, hd = D.car_track(a.chunk)
    n = min(len(org), len(cams))
    if a.max_frames:
        n = min(n, a.max_frames)
    K = D.intrinsics()
    W, H = D.W, D.H
    ft = a.chunk / "frames_timing.json"
    fps = float(json.loads(ft.read_text(encoding="utf-8")).get("fps", 18.0)) if ft.exists() else 18.0

    grid = [(name, yaw, dv, hv) for name, (dv, hv) in HEIGHTS.items() for yaw in YAWS]
    G = len(grid)
    pose = RealityNet.pose_vec(torch.tensor([g[1] for g in grid], device=dev, dtype=torch.float32),
                               torch.tensor([g[2] for g in grid], device=dev, dtype=torch.float32),
                               torch.tensor([g[3] for g in grid], device=dev, dtype=torch.float32))
    # tests (chase, straight behind): all cameras / no front camera / no cameras
    test_pose = pose[[YAWS.index(0)] * 3]
    gen = torch.Generator(device=dev).manual_seed(1)
    noise = torch.randn(G, 4, H // 8, W // 8, device=dev, generator=gen)
    tnoise = noise[[YAWS.index(0)] * 3]
    writers = {k: Writer(out / f"{k}.mp4", 3 * W, 3 * H, fps)
               for k in ("gen_chase", "gen_high", "splat_chase", "splat_high")}
    wtest = Writer(out / "tests.mp4", 2 * W, 2 * H, fps)
    prev = torch.zeros(G, 4, H // 8, W // 8, device=dev)
    tprev = torch.zeros(3, 4, H // 8, W // 8, device=dev)

    def decode(z):
        with torch.no_grad():
            x = torch.cat([vae.decode(z[i:i + 9] / 0.18215).sample for i in range(0, len(z), 9)])
        return ((x.clamp(-1, 1) + 1) * 127.5).permute(0, 2, 3, 1).round().byte().cpu().numpy()

    for i in range(n):
        c = cams[i:i + 1]
        ctx = model.encode_ctx(c.expand(G, -1, -1, -1))
        z = sample(model, prev, ctx, pose, steps=a.steps, noise=noise)
        if not a.no_feedback:
            prev = z
        Vs = np.stack([D.chase_view(org[i], hd[i], yaw, dv, hv) for _, yaw, dv, hv in grid])
        sp_rgb = (sp.render(Vs, K) * 255).round().byte().cpu().numpy()
        g_rgb = decode(z)
        writers["gen_chase"].add(tile(g_rgb[:9]))
        writers["gen_high"].add(tile(g_rgb[9:]))
        writers["splat_chase"].add(tile(sp_rgb[:9]))
        writers["splat_high"].add(tile(sp_rgb[9:]))
        # camera ablation
        tc = c.expand(3, -1, -1, -1).clone()
        tc[1, 0] = 0                    # front camera off
        tc[2] = 0                       # all cameras off
        tz = sample(model, tprev, model.encode_ctx(tc), test_pose, steps=a.steps, noise=tnoise)
        if not a.no_feedback:
            tprev = tz
        t_rgb = decode(tz)
        wtest.add(tile(np.concatenate([t_rgb, sp_rgb[YAWS.index(0):YAWS.index(0) + 1]]), cols=2))
        if i % 50 == 0:
            print(f"frame {i}/{n}", flush=True)
    for w_ in list(writers.values()) + [wtest]:
        w_.close()
    (out / "v4.json").write_text(json.dumps({
        "fps": fps, "frames": n, "tile": [W, H], "cols": 3, "hfov": D.HFOV, "yaws": YAWS,
        "heights": {k: {"dist": dv, "height": hv} for k, (dv, hv) in HEIGHTS.items()},
        "steps": a.steps, "car_back": D.CAR_BACK, "car_down": D.CAR_DOWN,
        "tests": ["all cameras", "front camera off", "all cameras off", "splat target"]}), encoding="utf-8")
    shutil.copy2(ROOT / "web" / "v4" / "index.html", out / "index.html")
    print(f"recorded {n} frames x {G} views -> {out}")


if __name__ == "__main__":
    main()
