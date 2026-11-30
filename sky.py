#!/usr/bin/env python3
"""Sun and Moon direction for a chunk, from its SEI GPS + clip time (local only).

Writes <out>/sky.json with directions in the viewer's scene frame and nothing
that reveals where or when the clip was recorded (no lat/lon, no timestamp):

  {"sun":  {"angle": <scene yaw rad>, "elev_deg": ..},
   "moon": {"angle": .., "elev_deg": .., "illum": 0..1, "waxing": bool}}

Positions use Paul Schlyter's low-precision formulas ("How to compute
planetary positions"), good to about 1 degree, plenty for lighting.

  python sky.py work_car/chunk_01 --out docs
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

RAD = math.pi / 180


def _rev(x: float) -> float:
    return x % 360.0


def _sun_ecl(d: float):
    w = 282.9404 + 4.70935e-5 * d
    e = 0.016709 - 1.151e-9 * d
    M = _rev(356.0470 + 0.9856002585 * d)
    E = M + e / RAD * math.sin(M * RAD) * (1 + e * math.cos(M * RAD))
    xv = math.cos(E * RAD) - e
    yv = math.sqrt(1 - e * e) * math.sin(E * RAD)
    v = math.atan2(yv, xv) / RAD
    r = math.hypot(xv, yv)
    lon = _rev(v + w)
    return lon, 0.0, r, M, w


def _moon_ecl(d: float):
    N = _rev(125.1228 - 0.0529538083 * d)
    i = 5.1454
    w = _rev(318.0634 + 0.1643573223 * d)
    a = 60.2666
    e = 0.054900
    M = _rev(115.3654 + 13.0649929509 * d)
    E = M + e / RAD * math.sin(M * RAD) * (1 + e * math.cos(M * RAD))
    for _ in range(5):
        E = E - (E - e / RAD * math.sin(E * RAD) - M) / (1 - e * math.cos(E * RAD))
    xv = a * (math.cos(E * RAD) - e)
    yv = a * math.sqrt(1 - e * e) * math.sin(E * RAD)
    v = math.atan2(yv, xv) / RAD
    r = math.hypot(xv, yv)
    xh = r * (math.cos(N * RAD) * math.cos((v + w) * RAD) - math.sin(N * RAD) * math.sin((v + w) * RAD) * math.cos(i * RAD))
    yh = r * (math.sin(N * RAD) * math.cos((v + w) * RAD) + math.cos(N * RAD) * math.sin((v + w) * RAD) * math.cos(i * RAD))
    zh = r * math.sin((v + w) * RAD) * math.sin(i * RAD)
    lon = math.atan2(yh, xh) / RAD
    lat = math.atan2(zh, math.hypot(xh, yh)) / RAD
    # Main perturbations.
    _, _, _, Ms, ws = _sun_ecl(d)
    Ls = _rev(Ms + ws)
    Lm = _rev(N + w + M)
    D = Lm - Ls
    F = Lm - N
    lon += (-1.274 * math.sin((M - 2 * D) * RAD) + 0.658 * math.sin(2 * D * RAD) - 0.186 * math.sin(Ms * RAD)
            - 0.059 * math.sin((2 * M - 2 * D) * RAD) - 0.057 * math.sin((M - 2 * D + Ms) * RAD)
            + 0.053 * math.sin((M + 2 * D) * RAD) + 0.046 * math.sin((2 * D - Ms) * RAD)
            + 0.041 * math.sin((M - Ms) * RAD) - 0.035 * math.sin(D * RAD) - 0.031 * math.sin((M + Ms) * RAD))
    lat += (-0.173 * math.sin((F - 2 * D) * RAD) - 0.055 * math.sin((M - F - 2 * D) * RAD)
            - 0.046 * math.sin((M + F - 2 * D) * RAD) + 0.033 * math.sin((F + 2 * D) * RAD))
    r += -0.58 * math.cos((M - 2 * D) * RAD) - 0.46 * math.cos(2 * D * RAD)
    return _rev(lon), lat, r


def _altaz(lon_ecl: float, lat_ecl: float, d: float, lat: float, lon: float, ut_h: float, r_earth: float | None = None):
    ecl = 23.4393 - 3.563e-7 * d
    x = math.cos(lon_ecl * RAD) * math.cos(lat_ecl * RAD)
    y = math.sin(lon_ecl * RAD) * math.cos(lat_ecl * RAD)
    z = math.sin(lat_ecl * RAD)
    ye = y * math.cos(ecl * RAD) - z * math.sin(ecl * RAD)
    ze = y * math.sin(ecl * RAD) + z * math.cos(ecl * RAD)
    ra = math.atan2(ye, x) / RAD
    dec = math.atan2(ze, math.hypot(x, ye)) / RAD
    _, _, _, Ms, ws = _sun_ecl(d)
    gmst0 = _rev(Ms + ws + 180) / 15.0
    lst = gmst0 + ut_h + lon / 15.0
    ha = (lst * 15.0 - ra) * RAD
    xh = math.cos(ha) * math.cos(dec * RAD)
    yh = math.sin(ha) * math.cos(dec * RAD)
    zh = math.sin(dec * RAD)
    xhor = xh * math.sin(lat * RAD) - zh * math.cos(lat * RAD)
    zhor = xh * math.cos(lat * RAD) + zh * math.sin(lat * RAD)
    az = _rev(math.atan2(yh, xhor) / RAD + 180)   # from north, clockwise
    alt = math.asin(max(-1, min(1, zhor))) / RAD
    if r_earth:  # topocentric parallax (Moon)
        alt -= math.asin(1 / r_earth) / RAD * math.cos(alt * RAD)
    return az, alt


def sun_moon(when: datetime, lat: float, lon: float) -> dict:
    when = when.astimezone(timezone.utc)
    ut_h = when.hour + when.minute / 60 + when.second / 3600
    d = (367 * when.year - 7 * (when.year + (when.month + 9) // 12) // 4 + 275 * when.month // 9 + when.day - 730530) + ut_h / 24
    slon, slat, _, _, _ = _sun_ecl(d)
    saz, salt = _altaz(slon, slat, d, lat, lon, ut_h)
    mlon, mlat, mr = _moon_ecl(d)
    maz, malt = _altaz(mlon, mlat, d, lat, lon, ut_h, r_earth=mr)
    elong = math.acos(math.cos((slon - mlon) * RAD) * math.cos(mlat * RAD))
    illum = (1 - math.cos(elong)) / 2
    waxing = _rev(mlon - slon) < 180
    return {"sun": {"az_deg": saz, "elev_deg": salt}, "moon": {"az_deg": maz, "elev_deg": malt,
                                                              "illum": illum, "waxing": waxing}}


def build(chunk: Path, out: Path) -> Path | None:
    import pipeline
    manifest = json.loads((chunk.parent / "00_ingest" / "manifest.json").read_text(encoding="utf-8"))
    c = next(c for c in manifest["chunks"] if c["id"] == chunk.name)
    video = Path(c["cameras"]["front"]["path"])
    tele = video.with_suffix(".telemetry.json")
    cp = chunk / "09_env" / "car_path.json"
    if not tele.is_file() or not cp.is_file():
        return None
    timing = json.loads((chunk / "frames_timing.json").read_text(encoding="utf-8"))
    t0, t1 = timing["start_ms"] / 1000, timing["end_ms"] / 1000
    fr = [f for f in json.loads(tele.read_text(encoding="utf-8"))["frames"] if t0 <= f["t"] <= t1 and f.get("lat")]
    if not fr:
        return None
    lat = float(np.median([f["lat"] for f in fr]))
    lon = float(np.median([f["lon"] for f in fr]))
    probe = str(pipeline.ffmpeg_bin()).replace("ffmpeg", "ffprobe")
    tags = json.loads(subprocess.run([probe, "-v", "error", "-show_entries", "format_tags", "-of", "json", str(video)],
                                     capture_output=True, text=True).stdout).get("format", {}).get("tags", {})
    created = datetime.fromisoformat(tags["creation_time"].replace("Z", "+00:00"))
    when = datetime.fromtimestamp(created.timestamp() + (t0 + t1) / 2, tz=timezone.utc)
    sky = sun_moon(when, lat, lon)
    # Scene yaw of north: scene heading h (ccw from +x) vs compass heading c (cw
    # from north). Something at azimuth A sits at scene angle off - A, off = h + c.
    frames = json.loads(cp.read_text(encoding="utf-8"))["frames"]
    hs = np.array([f.get("smooth_heading_rad", f["heading_rad"]) for f in frames])
    tt = np.linspace(t0, t1, len(hs))
    ct = np.array([f["t"] for f in fr])
    cc = np.unwrap(np.radians([f["heading_deg"] for f in fr]))
    c_at = np.interp(tt, ct, cc)
    off = float(np.angle(np.mean(np.exp(1j * (hs + c_at)))))
    res = {}
    for k in ("sun", "moon"):
        b = dict(sky[k])
        b["angle"] = round(off - math.radians(b.pop("az_deg")), 4)
        b["elev_deg"] = round(b["elev_deg"], 2)
        if "illum" in b:
            b["illum"] = round(b["illum"], 3)
        res[k] = b
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sky.json"
    path.write_text(json.dumps(res), encoding="utf-8")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("chunk", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    p = build(a.chunk, a.out)
    print(p.read_text() if p else "no telemetry / path: sky.json not written")


if __name__ == "__main__":
    main()
