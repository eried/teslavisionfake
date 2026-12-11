#!/usr/bin/env python3
"""v4: train a small conditional MeanFlow model that paints a third-person view.

Inspired by Tesla's FSD v15 "Reality View" (a ~1B conditional mean-flow model on top
of camera features). This is a toy version for one drive:

  condition  = DINOv2 tokens of the 6 real cameras at time t  (cross-attention)
             + virtual camera pose around the car (yaw, distance, height)  (adaLN)
             + the previous output frame (concatenated channels, noise-augmented)
  output     = SD-VAE latent of the view (512x288)
  targets    = v2 splat renders (v4_data.py)

MeanFlow (Geng et al. 2025, arXiv 2505.13447) learns the average velocity
u(z_t, r, t) so that z_r = z_t - (t - r) u; one or a few steps give an image.

  tools/v4env.bat v4_train.py work_car/chunk_01 [--steps 40000 --batch 24]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------- model
def sincos_2d(h: int, w: int, d: int) -> torch.Tensor:
    gy, gx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    om = 1.0 / 10000 ** (torch.arange(d // 4, dtype=torch.float32) / (d // 4))
    out = [torch.sin(gx.flatten()[:, None] * om), torch.cos(gx.flatten()[:, None] * om),
           torch.sin(gy.flatten()[:, None] * om), torch.cos(gy.flatten()[:, None] * om)]
    return torch.cat(out, 1)


def t_embed(t: torch.Tensor, d: int) -> torch.Tensor:
    half = d // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = (t[:, None].float() * 1000) * f[None]
    return torch.cat([torch.cos(a), torch.sin(a)], 1)


def attn(q, k, v, heads):
    B, N, D = q.shape
    q = q.view(B, N, heads, D // heads).transpose(1, 2)
    k = k.view(B, k.shape[1], heads, D // heads).transpose(1, 2)
    v = v.view(B, v.shape[1], heads, D // heads).transpose(1, 2)
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.n1, self.n2, self.n3 = (nn.LayerNorm(d, elementwise_affine=False, eps=1e-6) for _ in range(3))
        self.qkv, self.o1 = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.q2, self.kv2, self.o2 = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate="tanh"), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 9 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c, ctx):
        s1, b1, g1, s2, b2, g2, s3, b3, g3 = self.ada(F.silu(c))[:, None].chunk(9, -1)
        h = self.n1(x) * (1 + s1) + b1
        q, k, v = self.qkv(h).chunk(3, -1)
        x = x + g1 * self.o1(attn(q, k, v, self.h))
        h = self.n2(x) * (1 + s2) + b2
        k, v = self.kv2(ctx).chunk(2, -1)
        x = x + g2 * self.o2(attn(self.q2(h), k, v, self.h))
        h = self.n3(x) * (1 + s3) + b3
        return x + g3 * self.mlp(h)


class RealityNet(nn.Module):
    def __init__(self, d: int = 512, depth: int = 12, heads: int = 8, lat_hw=(36, 64), n_cams: int = 6,
                 cam_tokens: int = 96, cam_dim: int = 384, p: int = 2):
        super().__init__()
        self.p, self.hw = p, lat_hw
        gh, gw = lat_hw[0] // p, lat_hw[1] // p
        self.inp = nn.Linear(8 * p * p, d)                       # noisy latent + previous frame
        self.register_buffer("pos", sincos_2d(gh, gw, d)[None])
        self.cam_in = nn.Sequential(nn.LayerNorm(cam_dim), nn.Linear(cam_dim, d))
        self.cam_pos = nn.Parameter(torch.zeros(1, n_cams * cam_tokens, d))
        nn.init.normal_(self.cam_pos, std=0.02)
        self.t1 = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.t2 = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        self.pose = nn.Sequential(nn.Linear(4, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(depth))
        self.nf = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.ada_f = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, 4 * p * p)
        for m in (self.ada_f, self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    @staticmethod
    def pose_vec(yaw_deg, dist, height):
        y = torch.deg2rad(yaw_deg)
        return torch.stack([torch.sin(y), torch.cos(y), (dist - 8) / 3, (height - 5) / 4], 1)

    def encode_ctx(self, cams):                                  # [B, 6, 96, 384] -> [B, 576, d]
        return self.cam_in(cams.flatten(1, 2)) + self.cam_pos

    def forward(self, z, r, t, prev, ctx, pose):
        B, C, Hh, Ww = z.shape
        p = self.p
        x = torch.cat([z, prev], 1)
        x = x.view(B, 8, Hh // p, p, Ww // p, p).permute(0, 2, 4, 1, 3, 5).reshape(B, (Hh // p) * (Ww // p), 8 * p * p)
        x = self.inp(x) + self.pos
        c = self.t1(t_embed(t, 256)) + self.t2(t_embed(t - r, 256)) + self.pose(pose)
        for b in self.blocks:
            x = b(x, c, ctx)
        s, sh = self.ada_f(F.silu(c))[:, None].chunk(2, -1)
        x = self.out(self.nf(x) * (1 + s) + sh)
        x = x.view(B, Hh // p, Ww // p, 4, p, p).permute(0, 3, 1, 4, 2, 5).reshape(B, 4, Hh, Ww)
        return x


@torch.no_grad()
def sample(model, prev, ctx, pose, steps: int = 2, noise=None):
    z = noise if noise is not None else torch.randn(prev.shape, device=prev.device)
    ts = torch.linspace(1, 0, steps + 1, device=prev.device)
    for i in range(steps):
        t = ts[i].expand(len(z))
        r = ts[i + 1].expand(len(z))
        z = z - (t - r)[:, None, None, None] * model(z, r, t, prev, ctx, pose)
    return z


# ----------------------------------------------------------------- data
class Data:
    """One or more 15_v4 data folders (several drives train one model)."""
    def __init__(self, roots: list[Path], dev: str):
        self.dev = dev
        self.runs, lat_t, cams, self.val = [], [], [], []
        off = 0
        self.T = None
        self.val_lat = []
        for root in roots:
            lat = np.load(root / "lat.npy", mmap_mode="r")
            meta = json.loads((root / "runs.json").read_text(encoding="utf-8"))
            assert self.T in (None, meta["run_len"]), "all data folders need the same run length"
            self.T = meta["run_len"]
            c = np.load(root / "cams.npy")
            n = len(meta["runs"])
            nv = max(8, n // 40)
            base = len(self.runs)
            for r in meta["runs"]:
                self.runs.append({**r, "start": r["start"] + off})
            # train runs first (indices base .. base+n-nv-1), val runs last per folder
            lat_t.append(torch.from_numpy(np.ascontiguousarray(lat[: n - nv])))
            self.val_lat.append(np.ascontiguousarray(lat[n - nv:]))
            self.val += list(range(base + n - nv, base + n))
            cams.append(torch.from_numpy(c))
            off += len(c)
        self.lat_t = torch.cat(lat_t).to(dev)
        self.cams = torch.cat(cams).to(dev)                         # fp16 [N, 6, 96, 384]
        # map global run index -> row in lat_t (train) or val_lat
        self.train, self.row = [], {}
        k = 0
        vset = set(self.val)
        for i in range(len(self.runs)):
            if i not in vset:
                self.train.append(i)
                self.row[i] = k
                k += 1
        self.pose_all = torch.tensor([[r["yaw"], r["dist"], r["height"]] for r in self.runs], device=dev)
        self.row_t = torch.full((len(self.runs),), -1, dtype=torch.long, device=dev)
        for i, r in self.row.items():
            self.row_t[i] = r

    def batch(self, B: int, cam_drop: float = 0.1, prev_drop: float = 0.15):
        ri = torch.tensor(random.choices(self.train, k=B), device=self.dev)
        k = torch.randint(0, self.T, (B,), device=self.dev)
        rr = self.row_t[ri]
        x = self.lat_t[rr, k].float()
        prev = self.lat_t[rr, (k - 1).clamp(min=0)].float()
        sig = torch.rand(B, 1, 1, 1, device=self.dev) * 0.4
        prev = prev + sig * torch.randn_like(prev)
        drop = (torch.rand(B, device=self.dev) < prev_drop) | (k == 0)
        prev = torch.where(drop[:, None, None, None], torch.zeros_like(prev), prev)
        starts = torch.tensor([self.runs[i]["start"] for i in ri.tolist()], device=self.dev)
        cams = self.cams[starts + k].float()
        keep = (torch.rand(B, cams.shape[1], 1, 1, device=self.dev) > cam_drop).float()
        cams = cams * keep
        pv = self.pose_all[ri]
        pose = RealityNet.pose_vec(pv[:, 0], pv[:, 1], pv[:, 2])
        return x, prev, cams, pose


# ----------------------------------------------------------------- training
def sample_tr(B: int, dev: str, ratio: float = 0.25):
    a = torch.sigmoid(torch.randn(B, device=dev) * 1.0 - 0.4)
    b = torch.sigmoid(torch.randn(B, device=dev) * 1.0 - 0.4)
    t, r = torch.maximum(a, b), torch.minimum(a, b)
    same = torch.rand(B, device=dev) > ratio
    r = torch.where(same, t, r)
    return t, r


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", type=Path)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data", default="", help="comma list of 15_v4 data folders (default <chunk>/15_v4)")
    ap.add_argument("--out", default="15_v4", help="folder inside <chunk> for model.pt")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast for the gradient pass")
    a = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    root = a.chunk / a.out
    root.mkdir(parents=True, exist_ok=True)
    data = Data([Path(d) for d in a.data.split(",")] if a.data else [a.chunk / "15_v4"], dev)
    model = RealityNet(d=a.dim, depth=a.depth).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    step0 = 0
    ck = root / "model.pt"
    if a.resume and ck.exists():
        s = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(s["model"])
        ema.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"])
        step0 = s["step"]
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M  train runs {len(data.train)}  "
          f"val runs {len(data.val)}", flush=True)
    t0 = time.time()
    run = None
    for step in range(step0, a.steps):
        lr = a.lr * min(1.0, (step + 1) / 1000) * (0.5 * (1 + math.cos(math.pi * step / a.steps)) * 0.9 + 0.1)
        for g in opt.param_groups:
            g["lr"] = lr
        x, prev, cams, pose = data.batch(a.batch)
        B = len(x)
        t, r = sample_tr(B, dev)
        e = torch.randn_like(x)
        tt = t[:, None, None, None]
        z = (1 - tt) * x + tt * e
        v = e - x
        ctx = model.encode_ctx(cams)

        # du/dt along the flow (tangent (v, 0, 1)) by a central difference: the target is
        # stop-gradient anyway, and this keeps the fused attention kernels (no forward-mode AD).
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
            u = model(z, r, t, prev, ctx, pose).float()
        with torch.no_grad():
            eps = 0.02
            ctx_ng = ctx.detach()
            up = model(z + eps * v, r, t + eps, prev, ctx_ng, pose)
            um = model(z - eps * v, r, t - eps, prev, ctx_ng, pose)
            dudt = (up - um) / (2 * eps)
        u_tgt = (v - (t - r)[:, None, None, None] * dudt).detach()
        err = ((u - u_tgt) ** 2).flatten(1).mean(1)
        w = 1.0 / (err.detach() + 1e-3)                           # adaptive weighting, p = 1
        loss = (w * err).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            dec = min(0.9995, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - dec)
        run = err.mean().item() if run is None else 0.98 * run + 0.02 * err.mean().item()
        if step % a.log_every == 0 or step == a.steps - 1:
            msg = (f"step {step:6d}  mse(u) {run:.4f}  lr {lr:.2e}  {time.time() - t0:.0f}s  "
                   f"peak {torch.cuda.max_memory_allocated() / 1e9:.1f}GB")
            if step % 2500 == 0 or step == a.steps - 1:
                msg += "  " + evaluate(ema, data)
            print(msg, flush=True)
        if (step + 1) % 5000 == 0 or step == a.steps - 1:
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "step": step + 1, "cfg": {"dim": a.dim, "depth": a.depth}}, ck)
    print("done", flush=True)


@torch.no_grad()
def evaluate(model, data: Data, n: int = 48) -> str:
    """Held-out runs: latent MSE of 1- and 2-step samples (teacher-forced previous frame)."""
    g = torch.Generator(device=data.dev).manual_seed(0)
    lat = torch.from_numpy(np.concatenate(data.val_lat)).to(data.dev).float()    # [V, T, 4, h, w]
    V, T = lat.shape[:2]
    vi = torch.arange(n, device=data.dev) % V
    k = (torch.arange(n, device=data.dev) * 7) % T
    x = lat[vi, k]
    prev = torch.where((k == 0)[:, None, None, None], torch.zeros_like(x), lat[vi, (k - 1).clamp(min=0)])
    starts = torch.tensor([data.runs[data.val[i]]["start"] for i in vi.tolist()], device=data.dev)
    cams = data.cams[starts + k].float()
    pv = data.pose_all[torch.tensor(data.val, device=data.dev)[vi]]
    pose = RealityNet.pose_vec(pv[:, 0], pv[:, 1], pv[:, 2])
    ctx = model.encode_ctx(cams)
    noise = torch.randn(x.shape, device=data.dev, generator=g)
    out = []
    for s in (1, 2, 4):
        y = sample(model, prev, ctx, pose, steps=s, noise=noise)
        out.append(f"val{s} {F.mse_loss(y, x).item():.4f}")
    y = sample(model, prev, model.encode_ctx(torch.zeros_like(cams)), pose, steps=2, noise=noise)
    out.append(f"nocam2 {F.mse_loss(y, x).item():.4f}")
    return " ".join(out)


if __name__ == "__main__":
    main()
