#!/usr/bin/env python3
"""Rebuild a rig config: solved rotations + measured (metric) camera positions.

Global SfM on forward driving recovers the cameras' relative ROTATIONS well,
but the rig TRANSLATIONS are weakly constrained and can drift absurdly (one
run put the rear camera 17 m from the front one on a 4.8 m car). The physical
layout is known to a few centimetres (cameras.yaml approximate_rig), so:

    rotation    <- the solved model's rigs.txt
    translation <- cameras.yaml approximate_rig (metres)

The result is written as a COLMAP rig_config.json for rig_configurator; the
mapper is then run with the rig held fixed. The model also comes out in metres.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def solved_rotations(model_dir: Path) -> dict[str, np.ndarray]:
    """camera name -> R (cam_from_rig) from a TXT model's rigs.txt."""
    names = {}
    lines = [l for l in (model_dir / "images.txt").read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    for l in lines[::2]:
        if l.strip():
            p = l.split()
            names.setdefault(int(p[8]), p[9].replace("\\", "/").split("/")[0])
    out = {}
    for l in (model_dir / "rigs.txt").read_text(encoding="utf-8").splitlines():
        if not l or l.startswith("#"):
            continue
        p = l.split()
        out[names[int(p[3])]] = np.eye(3)  # reference sensor
        i = 4
        while i < len(p):
            sid, has = int(p[i + 1]), int(p[i + 2])
            if has:
                q = list(map(float, p[i + 3:i + 7]))
                out[names[sid]] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
                i += 10
            else:
                i += 3
    return out


def _cam_axes_in_vehicle(spec: dict) -> np.ndarray:
    import pipeline
    R, _ = pipeline._vehicle_from_cam(spec)
    return np.array(R)  # columns = camera x, y, z in vehicle coords


def write(model_dir: Path, cameras_cfg: dict, ref: str, dest: Path) -> dict:
    rots = solved_rotations(model_dir)
    approx = cameras_cfg.get("approximate_rig") or {}
    R_veh_ref = _cam_axes_in_vehicle(approx[ref])        # vehicle <- ref cam
    p_ref = np.array(approx[ref]["position"], float)
    cams = [{"image_prefix": f"{ref}/", "ref_sensor": True}]
    report = {}
    for cam, R in rots.items():
        if cam == ref:
            continue
        p_cam = np.array(approx[cam]["position"], float)
        c_rig = R_veh_ref.T @ (p_cam - p_ref)              # camera centre in the ref-camera frame, metres
        t = -R @ c_rig
        q = Rotation.from_matrix(R).as_quat()              # x y z w
        cams.append({"image_prefix": f"{cam}/",
                     "cam_from_rig_rotation": [round(float(q[3]), 8), round(float(q[0]), 8),
                                               round(float(q[1]), 8), round(float(q[2]), 8)],
                     "cam_from_rig_translation": [round(float(v), 5) for v in t]})
        z = R.T @ np.array([0, 0, 1.0])  # camera optical axis in ref frame
        report[cam] = {"yaw_deg_vs_ref": round(float(np.degrees(np.arctan2(z[0], z[2]))), 1),
                       "baseline_m": round(float(np.linalg.norm(c_rig)), 3)}
    dest.write_text(json.dumps([{"cameras": cams}], indent=2), encoding="utf-8")
    return report
