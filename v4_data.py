#!/usr/bin/env python3
"""v4 training data: a "Reality View"-style generative chase camera.

Targets are v2 splat renders from virtual cameras placed around the car (behind,
beside, above), in runs of consecutive frames, so a model can also learn to use
the previous frame. Conditioning comes from DINOv2 features of the six real
cameras at the same instant. Everything is stored as Stable Diffusion VAE latents.

Writes <chunk>/15_v4/:
  lat.npy      float16 [P, T, 4, 36, 64]  target latents (512x288 renders)
  runs.json    per run: start frame, yaw (deg, 0 = behind), distance, height
  cams.npy     float16 [N, 6, 96, 384]    DINOv2-small tokens per frame and camera
  preview/     a few renders

  tools/v4env.bat v4_data.py work_car/chunk_01 [--runs 640 --run-len 40]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch

CAMS = ["front", "left_pillar", "right_pillar", "left_repeater", "right_repeater", "back"]
W, H, HFOV = 512, 288, 75.0
CAR_BACK, CAR_DOWN = 1.85, 1.3      # front camera -> car origin (same as the web viewers)


def intrinsics(w: int = W, h: int = H, hfov: float = HFOV) -> np.ndarray:
    f = (w / 2) / math.tan(math.radians(hfov) / 2)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], np.float32)


def car_track(chunk: Path):
    """Car origin (on the road, centre of the car) and heading for every front frame."""
    fr = json.loads((chunk / "09_env" / "car_path.json").read_text(encoding="utf-8"))["frames"]
    P = np.array([f["smooth_position_m"] for f in fr], np.float64)
    hd = np.array([f["smooth_heading_rad"] for f in fr], np.float64)
    org = P - CAR_BACK * np.stack([np.cos(hd), np.sin(hd), np.zeros_like(hd)], 1)
    org[:, 2] -= CAR_DOWN
    return org, hd


def chase_view(org: np.ndarray, hd: float, yaw_deg: float, dist: float, height: float) -> np.ndarray:
    """World->camera (OpenCV: x right, y down, z forward) for a camera orbiting the car.
    yaw 0 = straight behind, +90 = on the car's left side."""
    a = hd + math.pi + math.radians(yaw_deg)
    c = org + np.array([dist * math.cos(a), dist * math.sin(a), height])
    lead = 2.5 * max(math.cos(math.radians(yaw_deg)), 0.0)
    g = org + np.array([lead * math.cos(hd), lead * math.sin(hd), 0.7])
    z = g - c
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    V = np.eye(4, dtype=np.float32)
    V[:3, :3], V[:3, 3] = R, -R @ c
    return V


class Splat:
    def __init__(self, path: Path, dev: str = "cuda"):
        p = torch.load(path, map_location="cpu", weights_only=False)
        L, ctr = float(p["L"]), torch.tensor(np.asarray(p["ctr"]), dtype=torch.float32)
        self.means = (p["means"].float() * L + ctr).to(dev)
        self.scales = torch.exp(p["scales"].float() + math.log(L)).to(dev)
        self.quats = p["quats"].float().to(dev)
        self.op = torch.sigmoid(p["opacities"].float()).to(dev)
        self.cols = torch.cat([p["sh0"], p["shN"]], 1).float().to(dev)
        self.sh = int(round(math.sqrt(self.cols.shape[1]))) - 1
        self.dev = dev

    @torch.no_grad()
    def render(self, Vs: np.ndarray, K: np.ndarray, w: int = W, h: int = H) -> torch.Tensor:
        from gsplat import rasterization
        Vm = torch.from_numpy(np.asarray(Vs, np.float32)).to(self.dev)
        Km = torch.from_numpy(np.repeat(K[None], len(Vs), 0)).to(self.dev)
        img, _, _ = rasterization(self.means, self.quats, self.scales, self.op, self.cols, Vm, Km, w, h,
                                  sh_degree=self.sh, near_plane=0.3, far_plane=600.0, packed=False,
                                  rasterize_mode="antialiased")
        return img.clamp(0, 1)          # [B, h, w, 3]


def sample_pose(rng: np.random.Generator):
    # +-70 deg only: v2 has no data from beside the road, side views are smears
    yaw = float(np.clip(rng.normal(0, 20), -70, 70)) if rng.random() < 0.6 else rng.uniform(-70, 70)
    height = rng.uniform(1.8, 4.0) if rng.random() < 0.6 else rng.uniform(4.0, 10.0)
    dist = rng.uniform(5.5, 11.0)
    return float(yaw), float(dist), float(height)


def load_vae(dev: str, half: bool = True):
    from diffusers import AutoencoderKL
    v = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse").to(dev).eval()
    return v.half() if half else v


@torch.no_grad()
def cam_features(chunk: Path, n: int, dev: str) -> np.ndarray:
    from transformers import Dinov2Model
    m = Dinov2Model.from_pretrained("facebook/dinov2-small").to(dev).eval().half()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = np.zeros((n, len(CAMS), 96, 384), np.float16)
    lut = (np.linspace(0, 1, 256) ** 0.6 * 255).astype(np.uint8)    # lift the night exposure
    for i in range(n):
        ims = []
        for c in CAMS:
            f = chunk / "01_frames" / c / f"{i + 1:06d}.jpg"
            img = cv2.imread(str(f))
            if img is None:
                img = np.zeros((224, 336, 3), np.uint8)
            img = cv2.LUT(cv2.resize(img, (336, 224), interpolation=cv2.INTER_AREA), lut)
            ims.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        x = torch.from_numpy(np.stack(ims)).to(dev).permute(0, 3, 1, 2).half() / 255
        x = (x - mean) / std
        tok = m(pixel_values=x).last_hidden_state[:, 1:]               # [6, 16*24, 384]
        tok = tok.view(len(CAMS), 16, 24, 384).permute(0, 3, 1, 2)
        tok = torch.nn.functional.avg_pool2d(tok, 2).flatten(2).transpose(1, 2)   # [6, 96, 384]
        out[i] = tok.float().cpu().numpy().astype(np.float16)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", type=Path)
    ap.add_argument("--splat", default="12_splat_final")
    ap.add_argument("--runs", type=int, default=640)
    ap.add_argument("--run-len", type=int, default=40)
    ap.add_argument("--out", default="15_v4", help="output folder inside <chunk>")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"
    out = a.chunk / a.out
    (out / "preview").mkdir(parents=True, exist_ok=True)
    org, hd = car_track(a.chunk)
    n = len(org)
    print(f"{n} frames")
    if (out / "cams.npy").exists() and np.load(out / "cams.npy", mmap_mode="r").shape[0] == n:
        feats = np.load(out / "cams.npy", mmap_mode="r")
    else:
        feats = cam_features(a.chunk, n, dev)
        np.save(out / "cams.npy", feats)
    print("camera tokens", feats.shape)
    torch.cuda.empty_cache()

    sp = Splat(a.chunk / a.splat / "params.pt", dev)
    vae = load_vae(dev)
    K = intrinsics()
    rng = np.random.default_rng(a.seed)
    T = a.run_len
    lat = np.lib.format.open_memmap(out / "lat.npy", mode="w+", dtype=np.float16, shape=(a.runs, T, 4, H // 8, W // 8))
    runs = []
    for r in range(a.runs):
        yaw, dist, height = sample_pose(rng)
        s = int(rng.integers(0, n - T + 1))
        Vs = [chase_view(org[s + k], hd[s + k], yaw, dist, height) for k in range(T)]
        # small camera batches: gsplat's unpacked projection is [cameras x Gaussians]
        rgb = torch.cat([sp.render(np.stack(Vs[i:i + 8]), K) for i in range(0, T, 8)])   # [T, H, W, 3]
        with torch.no_grad():
            x = (rgb.permute(0, 3, 1, 2) * 2 - 1).half()
            z = torch.cat([vae.encode(x[i:i + 8]).latent_dist.mean for i in range(0, T, 8)]).float() * 0.18215
        lat[r] = z.cpu().numpy().astype(np.float16)
        runs.append({"start": s, "yaw": round(yaw, 2), "dist": round(dist, 2), "height": round(height, 2)})
        if r < 12:
            cv2.imwrite(str(out / "preview" / f"run{r:03d}.jpg"),
                        cv2.cvtColor((rgb[T // 2].cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        if r % 50 == 0:
            print(f"run {r}/{a.runs}  yaw {yaw:6.1f} dist {dist:4.1f} h {height:4.1f}  "
                  f"lat std {float(z.float().std()):.3f}", flush=True)
    lat.flush()
    (out / "runs.json").write_text(json.dumps({"W": W, "H": H, "hfov": HFOV, "run_len": T, "frames": n,
                                               "cams": CAMS, "runs": runs}), encoding="utf-8")
    print(f"wrote {a.runs} runs x {T} frames -> {out}")


if __name__ == "__main__":
    main()
