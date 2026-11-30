#!/usr/bin/env python3
"""Per-frame telemetry from decrypted Tesla dashcam clips (H.264 SEI, firmware 2025+).

Each video frame carries a user-data SEI whose payload starts with b"BBBi" followed by
a protobuf message (Tesla's documented dashcam SeiMetadata):

   1 version  2 gear_state  3 frame_seq_no  4 vehicle_speed_mps  5 accelerator_pedal_position
   6 steering_wheel_angle  7 blinker_on_left  8 blinker_on_right  9 brake_applied
  10 autopilot_state  11 latitude_deg  12 longitude_deg  13 heading_deg
  14/15/16 linear_acceleration_mps2_x/y/z

  python tesla_sei.py clip-front.mp4 [out.json]

Output: {"fps": .., "frames": [{"i": frame_index, "t": seconds, <fields>}, ...]}.
GPS is private: keep it out of anything published (docs/).
"""

from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
from pathlib import Path

FIELDS = {1: "version", 2: "gear", 3: "seq", 4: "speed_mps", 5: "accel_pedal", 6: "steering_deg",
          7: "blinker_left", 8: "blinker_right", 9: "brake", 10: "autopilot", 11: "lat", 12: "lon",
          13: "heading_deg", 14: "ax", 15: "ay", 16: "az"}


def _unescape(nal: bytes) -> bytes:
    return nal.replace(b"\x00\x00\x03", b"\x00\x00")


def _varint(b: bytes, i: int) -> tuple[int, int]:
    v = s = 0
    while True:
        c = b[i]; i += 1
        v |= (c & 0x7F) << s; s += 7
        if c < 0x80:
            return v, i


def parse_proto(b: bytes) -> dict:
    out, i = {}, 0
    while i < len(b):
        key, i = _varint(b, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 1:
            v = struct.unpack_from("<d", b, i)[0]; i += 8
        elif wt == 5:
            v = struct.unpack_from("<f", b, i)[0]; i += 4
        elif wt == 2:
            n, i = _varint(b, i); v = b[i:i + n]; i += n
        else:
            break
        if f in FIELDS and not isinstance(v, bytes):
            out[FIELDS[f]] = v
    return out


def extract(mp4: Path) -> dict:
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=r_frame_rate", "-of", "csv=p=0", str(mp4)], capture_output=True, text=True)
    num, den = (probe.stdout.strip() or "36/1").split("/")
    fps = float(num) / float(den)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-c", "copy", "-bsf:v", "h264_mp4toannexb",
                          "-f", "h264", "-"], capture_output=True, check=True).stdout
    starts = [m.end() for m in re.finditer(b"\x00\x00\x01", raw)]
    frames, fi = [], -1
    pending = None
    for k, s in enumerate(starts):
        e = starts[k + 1] - 3 if k + 1 < len(starts) else len(raw)
        nal = raw[s:e]
        if not nal:
            continue
        t = nal[0] & 0x1F
        if t == 6:
            j = nal.find(b"BBBi")
            if j >= 0:
                body = _unescape(nal[j + 4:]).rstrip(b"\x00")
                if body.endswith(b"\x80"):
                    body = body[:-1]  # rbsp trailing bits
                try:
                    pending = parse_proto(body)
                except (IndexError, struct.error):
                    pending = None
        elif t in (1, 5):  # slice: first slice of a picture (first_mb_in_slice == 0 -> leading bit 1)
            if nal[1] & 0x80:
                fi += 1
                if pending is not None:
                    frames.append({"i": fi, "t": round(fi / fps, 4), **pending})
                    pending = None
    return {"source": mp4.name, "fps": fps, "n_frames": fi + 1, "frames": frames}


def main() -> None:
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".telemetry.json")
    d = extract(src)
    out.write_text(json.dumps(d), encoding="utf-8")
    fr = d["frames"]
    print(f"{len(fr)} telemetry records for {d['n_frames']} frames at {d['fps']:.2f} fps -> {out}")
    if fr:
        sp = [f.get("speed_mps", 0) * 3.6 for f in fr]
        print(f"speed {min(sp):.1f}-{max(sp):.1f} km/h; gps fixes {sum(1 for f in fr if f.get('lat'))}")


if __name__ == "__main__":
    main()
