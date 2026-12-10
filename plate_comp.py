#!/usr/bin/env python3
"""Composite the rendered car (RGBA, with shadow-catcher alpha) over the real
front-camera video, frame-synced, and encode an MP4.

  python plate_comp.py work/chunk_01 [--fps 25] [--scale 2]

Plates: the front camera clip from the chunk's synced start (frames_timing.json),
resampled to --fps, cropped to the picture area (no HUD bar / padding).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

import pipeline


def extract_plates(chunk: Path, fps: int, dest: Path, size: tuple[int, int], crop=(724, 470)) -> int:
    cfg, cams = pipeline.configs_for_chunk(chunk)
    ref = next((c for c, s in (cams.get("cameras") or {}).items() if s and s.get("ref_sensor")), "front")
    manifest = pipeline.load_manifest(cfg)
    chunk_info = next(c for c in manifest["chunks"] if c["id"] == chunk.name)
    src = Path(chunk_info["cameras"][ref]["path"])
    timing = json.loads((chunk / "frames_timing.json").read_text(encoding="utf-8"))
    sync = pipeline.load_sync(cfg)
    off = float(((sync.get("cameras") or {}).get(ref) or {}).get("offset_ms", 0))
    ss = (timing["start_ms"] - off) / 1000.0
    dur = (timing["end_ms"] - timing["start_ms"]) / 1000.0
    # The crop is for the app's HUD-strip exports (picture in the top-left 724x470).
    # Decrypted TeslaCam originals are the full frame: no crop.
    pr = subprocess.run([str(pipeline.ffmpeg_bin()).replace("ffmpeg", "ffprobe"), "-v", "error", "-select_streams", "v:0",
                         "-show_entries", "stream=width,height", "-of", "csv=p=0", str(src)],
                        capture_output=True, text=True)
    try:
        sw, sh = (int(x) for x in pr.stdout.strip().split(",")[:2])
        if sw > 1500:
            crop = (sw, sh)
    except ValueError:
        pass
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.glob("*.png"):
        old.unlink()
    subprocess.run([str(pipeline.ffmpeg_bin()), "-v", "error", "-y", "-ss", f"{ss:.3f}", "-i", str(src),
                    "-t", f"{dur:.3f}", "-vf", f"fps={fps},crop={crop[0]}:{crop[1]}:0:0,scale={size[0]}:{size[1]}",
                    str(dest / "%04d.png")], check=True)
    return len(list(dest.glob("*.png")))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", type=Path)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--credit", default=None, help="text burned into the corner (licence attribution)")
    args = ap.parse_args()
    anim = args.chunk / "10_anim"
    renders = sorted(anim.glob("frame_*.png"))
    credit = args.credit
    if credit is None:
        cfg = pipeline.load_yaml(pipeline.ROOT / "config.yaml")
        credit = ((cfg.get("anim") or {}).get("credit") or "")
    if not renders:
        raise SystemExit("No renders in 10_anim (run blender_anim.py first).")
    h, w = cv2.imread(str(renders[0]), cv2.IMREAD_UNCHANGED).shape[:2]
    n = extract_plates(args.chunk, args.fps, anim / "plate", (w, h))
    out_dir = anim / "comp"
    out_dir.mkdir(exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    done = 0
    for r in renders:
        k = int(r.stem.split("_")[-1])
        plate = anim / "plate" / f"{k:04d}.png"
        if not plate.exists():
            continue
        rgba = cv2.imread(str(r), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
        bg = cv2.imread(str(plate)).astype(np.float32) / 255
        a = rgba[..., 3:4]
        # Shadow catcher: transparent where there is no shadow, black*alpha where there is.
        comp = np.clip((bg * (1 - a) + rgba[..., :3] * a) * 255, 0, 255).astype(np.uint8)
        if credit:
            h_, w_ = comp.shape[:2]
            fs = max(0.4, w_ / 2400)
            cv2.putText(comp, credit, (int(12 * fs / 0.6), h_ - int(14 * fs / 0.6)), cv2.FONT_HERSHEY_SIMPLEX,
                        fs, (190, 190, 190), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"{k:04d}.png"), comp)
        done += 1
    mp4 = anim / "animation.mp4"
    subprocess.run([str(pipeline.ffmpeg_bin()), "-v", "error", "-y", "-framerate", str(args.fps),
                    "-i", str(out_dir / "%04d.png"), "-map_metadata", "-1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    str(mp4)], check=True)
    print(f"{done} frames composited over {n} plates -> {mp4}")


if __name__ == "__main__":
    main()
