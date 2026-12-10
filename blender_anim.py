"""Blender script: animate a car along the solved path with real-street reflections.

Run (Blender 4.2+ / 5.x):
  tools/blender/blender.exe -b -P blender_anim.py -- work/chunk_01 [--car path/to/model_y.glb]
        [--fps 25] [--res 1280x720] [--samples 64] [--engine CYCLES|EEVEE] [--frames N] [--save-blend]

Inputs (from the pipeline):
  08_print/environment_m.ply   reconstructed street surface, metres, ground frame (x fwd, y left, z up)
  09_env/env_XXXXXX.png        per-rig-frame 360 maps from the six cameras (vehicle-aligned)
  09_env/car_path.json         reference (front) camera position + heading per rig frame
  frames_timing.json           extraction fps (rig frame spacing in seconds)

"Baked reflections": the world shader is the 360 map captured by the car's
own cameras at that exact moment, rotated to the car's heading, so the paint and glass
reflect the real street as the car drives the solved path. The street mesh
adds ground contact, shadows and near-field reflections.

--car: a .glb/.gltf/.fbx/.obj/.blend with the car facing +X (or -Y; use --car-yaw),
       origin at ground level under the middle of the wheelbase, metres.
       Without it a simple placeholder with Model Y proportions is built.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy  # type: ignore
from mathutils import Euler, Vector  # type: ignore

# Model Y (2025+) nominal size, metres.
CAR_L, CAR_W, CAR_H, WHEELBASE = 4.79, 1.92, 1.62, 2.89
# Reference (windshield) camera on the car: forward of mid-wheelbase, height.
REF_CAM_OFFSET = Vector((1.85, 0.0, 1.30))
# World-map rotation per frame = ENV_ROT_SIGN * heading + ENV_ROT_OFFSET (verified
# with --view dashcam against the real front-camera frame).
ENV_ROT_SIGN, ENV_ROT_OFFSET = -1.0, 0.0
HEADLIGHT_W = 400.0
CAR_WHEELS = []
CAR_HEIGHT_FROM = "path"  # "path": solved path height where the car is; "camera": flat road from our camera


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("chunk", type=Path)
    ap.add_argument("--car", type=Path)
    ap.add_argument("--car-yaw", type=float, default=0.0, help="extra yaw (deg) to make the model face +X")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--res", default="1280x720")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    ap.add_argument("--frames", type=int, default=0, help="limit rendered frames (0 = all)")
    ap.add_argument("--color", default="0.045,0.048,0.052", help="paint RGB 0..1 (default: dark grey, like Stealth Grey)")
    ap.add_argument("--car-style", default="modely", choices=["modely", "simple"])
    ap.add_argument("--keep-paint", action="store_true", help="keep the imported model's own paint colour")
    ap.add_argument("--save-blend", action="store_true")
    ap.add_argument("--view", default="plate", choices=["plate", "chase", "dashcam"],
                    help="plate = matchmove: solved front-camera pose over the real video, car driving ahead; "
                         "chase = virtual camera behind the car; dashcam = front camera, car hidden (alignment check)")
    ap.add_argument("--lead", type=float, default=12.0, help="plate view: how far ahead the car drives (m)")
    ap.add_argument("--car-height", default="path", choices=["path", "camera"])
    ap.add_argument("--env-rot", default="", help="override 'sign,offset_deg' for the world map rotation")
    ap.add_argument("--street-visible", action="store_true", help="render the street mesh directly")
    ap.add_argument("--exposure", type=float, default=1.5, help="film exposure (stops); night footage is dark")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--export-car", type=Path, help="only export the restyled, wheel-rigged car as .glb")
    return ap.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_ply(path: Path):
    if hasattr(bpy.ops.wm, "ply_import"):
        bpy.ops.wm.ply_import(filepath=str(path))
    else:
        bpy.ops.import_mesh.ply(filepath=str(path))
    obj = bpy.context.selected_objects[0]
    mat = bpy.data.materials.new("street")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    attr = nt.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = obj.data.color_attributes[0].name if obj.data.color_attributes else "Col"
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.8
    obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.use_smooth = True
    return obj


def paint_material(rgb):
    mat = bpy.data.materials.new("car_paint")
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Metallic"].default_value = 0.6
    b.inputs["Roughness"].default_value = 0.25
    for name in ("Coat Weight", "Clearcoat"):
        if name in b.inputs:
            b.inputs[name].default_value = 1.0
    for name in ("Coat Roughness", "Clearcoat Roughness"):
        if name in b.inputs:
            b.inputs[name].default_value = 0.03
    return mat


def simple_material(name, rgb, rough=0.5, metallic=0.0, transmission=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    b = mat.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metallic
    key = "Transmission Weight" if "Transmission Weight" in b.inputs else "Transmission"
    b.inputs[key].default_value = transmission
    return mat


def placeholder_car(rgb):
    """Rough crossover with Model Y proportions (not a likeness of the real car)."""
    root = bpy.data.objects.new("car", None)
    bpy.context.collection.objects.link(root)
    paint = paint_material(rgb)
    glass = simple_material("glass", (0.02, 0.02, 0.025), rough=0.02, metallic=0.0, transmission=0.0)
    tyre = simple_material("tyre", (0.02, 0.02, 0.02), rough=0.7)
    rim = simple_material("rim", (0.5, 0.5, 0.52), rough=0.3, metallic=1.0)

    def add(obj, mat):
        obj.data.materials.append(mat)
        obj.parent = root
        bpy.ops.object.shade_smooth()
        return obj

    # Lower body.
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.62))
    body = bpy.context.object
    body.scale = (CAR_L, CAR_W, 0.78)
    bev = body.modifiers.new("bevel", "BEVEL"); bev.width = 0.22; bev.segments = 6
    add(body, paint)
    # Greenhouse (glass roof, fastback).
    bpy.ops.mesh.primitive_cube_add(size=1, location=(-0.25, 0, 1.25))
    cab = bpy.context.object
    cab.scale = (2.9, CAR_W * 0.86, 0.62)
    bev = cab.modifiers.new("bevel", "BEVEL"); bev.width = 0.28; bev.segments = 6
    taper = cab.modifiers.new("taper", "SIMPLE_DEFORM"); taper.deform_method = "TAPER"
    taper.deform_axis = "Z"; taper.factor = -0.35
    add(cab, glass)
    # Tail-light bar (Model Y has a full-width rear light signature).
    tail = bpy.data.materials.new("tail_light")
    tail.use_nodes = True
    tb = tail.node_tree.nodes["Principled BSDF"]
    tb.inputs["Base Color"].default_value = (0.3, 0.0, 0.0, 1)
    tb.inputs["Emission Color"].default_value = (1.0, 0.02, 0.01, 1)
    tb.inputs["Emission Strength"].default_value = 3.0
    for sy in (0.62, -0.62):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(-CAR_L / 2 + 0.02, sy, 0.86))
        lamp = bpy.context.object
        lamp.scale = (0.06, 0.5, 0.07)
        add(lamp, tail)
    for sx in (WHEELBASE / 2, -WHEELBASE / 2):
        for sy in (CAR_W / 2 - 0.12, -(CAR_W / 2 - 0.12)):
            bpy.ops.mesh.primitive_cylinder_add(radius=0.36, depth=0.26, location=(sx, sy, 0.36),
                                                rotation=(math.pi / 2, 0, 0))
            add(bpy.context.object, tyre)
            bpy.ops.mesh.primitive_cylinder_add(radius=0.24, depth=0.27, location=(sx, sy, 0.36),
                                                rotation=(math.pi / 2, 0, 0))
            add(bpy.context.object, rim)
    return root


# --- Procedural 2025+ Model Y ("Juniper") approximation ------------------------
# Built from published dimensions (L 4.79, W 1.92, H 1.62 m, wheelbase 2.89 m)
# and the side profile; not a factory model. Use --car for a licensed mesh.
# Stations: x (m, + = front), z bottom, beltline, top (hood/roof/deck),
# half-width at the body, half-width at the roof.
MY_STATIONS = [
    (2.395, 0.36, 0.56, 0.64, 0.78, 0.70),
    (2.300, 0.24, 0.64, 0.76, 0.88, 0.82),
    (2.050, 0.19, 0.80, 0.86, 0.94, 0.90),
    (1.700, 0.18, 0.90, 0.92, 0.96, 0.92),
    (1.350, 0.17, 0.96, 0.98, 0.96, 0.90),
    (1.000, 0.17, 0.99, 1.30, 0.96, 0.74),
    (0.600, 0.17, 1.00, 1.52, 0.96, 0.67),
    (0.100, 0.17, 1.01, 1.61, 0.96, 0.66),
    (-0.500, 0.17, 1.02, 1.62, 0.96, 0.66),
    (-1.100, 0.17, 1.03, 1.56, 0.96, 0.65),
    (-1.600, 0.18, 1.04, 1.42, 0.96, 0.64),
    (-2.000, 0.20, 1.05, 1.20, 0.95, 0.72),
    (-2.250, 0.26, 1.02, 1.12, 0.92, 0.80),
    (-2.395, 0.40, 0.98, 1.05, 0.82, 0.76),
]
GLASS_X = (-1.98, 1.34)


def _my_ring(zb, belt, top, wb, wr):
    """Half cross-section (y >= 0) from bottom centre to top centre."""
    pts = [(0.0, zb), (wb * 0.80, zb), (wb * 0.97, zb + 0.08), (wb, zb + 0.22),
           (wb, belt - 0.04), (wb * 0.985, belt)]
    if top - belt > 0.12:   # greenhouse with tumblehome
        pts += [(wr + (wb - wr) * 0.55, belt + (top - belt) * 0.45), (wr, top - 0.10),
                (wr * 0.80, top - 0.03), (0.0, top)]
    else:                    # hood / rear deck
        pts += [(wb * 0.90, top - 0.02), (wb * 0.5, top), (0.0, top + 0.01)]
    return pts


def _belt_at(x):
    s = MY_STATIONS
    for (x0, _, b0, *_r0), (x1, _2, b1, *_r1) in zip(s, s[1:]):
        if x1 <= x <= x0:
            w = (x0 - x) / (x0 - x1)
            return b0 * (1 - w) + b1 * w
    return 1.0


def model_y_car(rgb):
    import bmesh
    import numpy as np
    root = bpy.data.objects.new("car", None)
    bpy.context.collection.objects.link(root)
    paint = paint_material(rgb)
    glass = simple_material("glass", (0.01, 0.01, 0.012), rough=0.03)
    trim = simple_material("trim", (0.015, 0.015, 0.015), rough=0.4)
    tyre = simple_material("tyre", (0.018, 0.018, 0.018), rough=0.75)
    rim = simple_material("rim", (0.06, 0.06, 0.065), rough=0.35, metallic=0.8)

    me = bpy.data.meshes.new("model_y_body")
    bm = bmesh.new()
    rings = []
    n = 0
    for x, zb, belt, top, wb, wr in MY_STATIONS:
        h = np.array(_my_ring(zb, belt, top, wb, wr))
        seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(h, axis=0), axis=1))]
        u = np.linspace(0, seg[-1], 13)
        hy = np.interp(u, seg, h[:, 0])
        hz = np.interp(u, seg, h[:, 1])
        full = list(zip(hy, hz)) + [(-y, z) for y, z in zip(hy[::-1][1:-1], hz[::-1][1:-1])]
        rings.append([bm.verts.new((x, float(y), float(z))) for y, z in full])
        n = len(full)
    for r0, r1 in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    body = bpy.data.objects.new("model_y_body", me)
    bpy.context.collection.objects.link(body)
    body.parent = root
    me.materials.append(paint)
    me.materials.append(glass)
    for poly in me.polygons:
        c = poly.center
        if GLASS_X[0] < c.x < GLASS_X[1] and c.z > _belt_at(c.x) + 0.05:
            poly.material_index = 1
        poly.use_smooth = True
    sub = body.modifiers.new("smooth", "SUBSURF")
    sub.levels = 2
    sub.render_levels = 2
    # Wheel arches: cut cylinders through the smoothed shell.
    arch_x = (WHEELBASE / 2 + 0.03, -WHEELBASE / 2 + 0.03)
    for k, ax in enumerate(arch_x):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.43, depth=2.6, location=(ax, 0, 0.37),
                                            rotation=(math.pi / 2, 0, 0), vertices=48)
        cutter = bpy.context.object
        cutter.name = f"arch_cutter_{k}"
        cutter.hide_render = True
        cutter.hide_viewport = True
        cutter.parent = root
        boo = body.modifiers.new(f"arch_{k}", "BOOLEAN")
        boo.operation = "DIFFERENCE"
        boo.solver = "EXACT"
        boo.object = cutter
    # Surface extents of the smoothed body, to seat lights/mirrors on it.
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg).to_mesh()
    import numpy as _np
    V = _np.array([v.co[:] for v in ev.vertices])
    body.evaluated_get(dg).to_mesh_clear()

    def surface_x(z, front):
        band = V[_np.abs(V[:, 2] - z) < 0.05]
        return float(band[:, 0].max() if front else band[:, 0].min())

    def surface_y(x, z):
        band = V[(_np.abs(V[:, 0] - x) < 0.08) & (_np.abs(V[:, 2] - z) < 0.06)]
        return float(_np.abs(band[:, 1]).max()) if len(band) else 0.95

    def box(name, loc, scale, mat):
        bpy.ops.mesh.primitive_cube_add(size=1, location=loc)
        o = bpy.context.object
        o.name = name
        o.scale = scale
        bev = o.modifiers.new("bevel", "BEVEL")
        bev.width = min(scale) * 0.35
        bev.segments = 3
        o.data.materials.append(mat)
        o.parent = root
        bpy.ops.object.shade_smooth()
        return o

    # Full-width rear light bar + light clusters (2025 Model Y signature).
    tail = bpy.data.materials.new("tail_light")
    tail.use_nodes = True
    tb = tail.node_tree.nodes["Principled BSDF"]
    tb.inputs["Base Color"].default_value = (0.25, 0.0, 0.0, 1)
    tb.inputs["Emission Color"].default_value = (1.0, 0.02, 0.01, 1)
    tb.inputs["Emission Strength"].default_value = 3.0
    xr = surface_x(1.0, front=False)
    box("rear_light_bar", (xr + 0.004, 0, 1.0), (0.02, 2 * surface_y(xr + 0.05, 1.0) * 0.86, 0.022), tail)
    xr2 = surface_x(0.98, front=False)
    for sy in (0.62, -0.62):
        box("rear_cluster", (xr2 + 0.02, sy, 0.975), (0.05, 0.30, 0.05), tail)
    # Front light bar (daytime running light).
    drl = bpy.data.materials.new("front_light")
    drl.use_nodes = True
    fb = drl.node_tree.nodes["Principled BSDF"]
    fb.inputs["Emission Color"].default_value = (1.0, 0.98, 0.95, 1)
    fb.inputs["Emission Strength"].default_value = 2.0
    xf = surface_x(0.74, front=True)
    box("front_light_bar", (xf - 0.004, 0, 0.74), (0.02, 2 * surface_y(xf - 0.05, 0.74) * 0.85, 0.012), drl)
    ym = surface_y(1.18, 1.02)
    for sgn in (1, -1):
        box("mirror", (1.18, sgn * (ym + 0.07), 1.04), (0.16, 0.14, 0.08), paint)
    box("diffuser", (surface_x(0.35, front=False) + 0.10, 0, 0.32), (0.18, 1.40, 0.08), trim)
    # Wheels: 20 in (tyre radius ~0.37 m), dark aero covers.
    for sx in (WHEELBASE / 2 + 0.03, -WHEELBASE / 2 + 0.03):
        for sy in (0.83, -0.83):
            bpy.ops.mesh.primitive_cylinder_add(radius=0.37, depth=0.25, location=(sx, sy, 0.37),
                                                rotation=(math.pi / 2, 0, 0), vertices=48)
            o = bpy.context.object
            o.data.materials.append(tyre)
            o.parent = root
            bev = o.modifiers.new("bevel", "BEVEL")
            bev.width = 0.05
            bev.segments = 4
            bpy.ops.object.shade_smooth()
            bpy.ops.mesh.primitive_cylinder_add(radius=0.25, depth=0.255, location=(sx, sy, 0.37),
                                                rotation=(math.pi / 2, 0, 0), vertices=48)
            o = bpy.context.object
            o.data.materials.append(rim)
            o.parent = root
            bpy.ops.object.shade_smooth()
    return root


def import_car(path: Path, yaw_deg: float, paint_rgb=None):
    """Import a downloaded car model and normalise it for the shot:
    longest horizontal axis -> X (front = +X after --car-yaw), length scaled to
    a Model Y (4.79 m), wheels on z=0, origin under the middle of the body.
    Body paint is recoloured (--color) and red lamp materials made emissive."""
    from mathutils import Matrix
    ext = path.suffix.lower()
    before = set(bpy.data.objects)
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    elif ext == ".blend":
        with bpy.data.libraries.load(str(path)) as (src, dst):
            dst.objects = src.objects
        for o in dst.objects:
            bpy.context.collection.objects.link(o)
    else:
        raise SystemExit(f"Unsupported car format: {ext}")
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    size = hi - lo
    root = bpy.data.objects.new("car_model", None)
    bpy.context.collection.objects.link(root)
    for o in new:
        if o.parent is None:
            mw = o.matrix_world.copy()
            o.parent = root
            o.matrix_world = mw
    # Normalise: centre, ground, rotate long axis to X, scale to Model Y length.
    centre = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    rot = 0.0 if size.x >= size.y else -math.pi / 2
    length = max(size.x, size.y)
    s = CAR_L / max(length, 1e-6)
    norm = (Matrix.Rotation(rot + math.radians(yaw_deg), 4, "Z") @ Matrix.Scale(s, 4)
            @ Matrix.Translation(-centre))
    for o in root.children:
        o.matrix_world = norm @ o.matrix_world
    print(f"[car] imported {len(meshes)} meshes, raw size {tuple(round(v, 3) for v in size)}, "
          f"scale {s:.4f}, long axis {'X' if rot == 0 else 'Y'}")
    _restyle_car(meshes, paint_rgb)
    global CAR_WHEELS
    CAR_WHEELS = rig_wheels(root, meshes)
    holder = bpy.data.objects.new("car_driver", None)
    bpy.context.collection.objects.link(holder)
    root.parent = holder
    return holder


WHEEL_RADIUS = 0.36


def rig_wheels(root, meshes):
    """Give each wheel its own pivot so it can spin.

    Tyres are found by material ("rubber"/"tyre"/"tire") and size; any mesh whose
    vertices all sit inside a wheel's cylinder joins that wheel. Meshes that merge
    the parts of all four wheels (common in downloaded models) are split per wheel.
    Returns the pivot empties (rotate about their local Y to roll forward)."""
    import bmesh
    import numpy as np
    bpy.context.view_layer.update()

    def bbox(o):
        pts = np.array([(o.matrix_world @ v.co)[:] for v in o.data.vertices])
        return pts.min(0), pts.max(0)

    tyres = []
    for o in meshes:
        names = " ".join(s.material.name.lower() for s in o.material_slots if s.material)
        if not any(k in names for k in ("rubber", "tyre", "tire")):
            continue
        lo, hi = bbox(o)
        size = hi - lo
        if 0.4 < size[0] < 0.95 and 0.4 < size[2] < 0.95 and size[1] < 0.45:
            tyres.append(((lo + hi) / 2, max(size[0], size[2]) / 2))
    if len(tyres) < 4:
        print(f"[car] wheel rig skipped: found {len(tyres)} tyres")
        return []
    tyres = sorted(tyres, key=lambda c: (c[0][0], c[0][1]))[:4]
    centres = np.array([c for c, _ in tyres])
    radius = float(np.median([r for _, r in tyres]))
    global WHEEL_RADIUS
    WHEEL_RADIUS = radius
    pivots = []
    for k, c in enumerate(centres):
        e = bpy.data.objects.new(f"wheel_{k}", None)
        bpy.context.collection.objects.link(e)
        e.parent = root
        e.location = c.tolist()
        pivots.append(e)
    bpy.context.view_layer.update()   # pivots' world matrices must be current before parenting

    def attach(obj, pivot):
        mw = obj.matrix_world.copy()
        obj.parent = pivot
        obj.matrix_parent_inverse = pivot.matrix_world.inverted()
        obj.matrix_world = mw

    def owner(P):
        """Wheel index for each vertex, -1 if not inside any wheel cylinder."""
        own = -np.ones(len(P), int)
        for k, c in enumerate(centres):
            d = np.hypot(P[:, 0] - c[0], P[:, 2] - c[2])
            inside = (d < radius * 1.12) & (np.abs(P[:, 1] - c[1]) < 0.32)
            own[inside & (own < 0)] = k
        return own

    for o in list(meshes):
        if o.name not in bpy.data.objects:
            continue
        P = np.array([(o.matrix_world @ v.co)[:] for v in o.data.vertices])
        own = owner(P)
        if (own < 0).mean() > 0.02:
            continue                      # body part, not (only) wheel
        ks = np.unique(own[own >= 0])
        if len(ks) == 1:
            attach(o, pivots[ks[0]])
            continue
        # Split a merged multi-wheel mesh into one object per wheel.
        for k in ks:
            part = o.copy()
            part.data = o.data.copy()
            bpy.context.collection.objects.link(part)
            bm = bmesh.new()
            bm.from_mesh(part.data)
            bm.verts.ensure_lookup_table()
            drop = [v for v in bm.verts if own[v.index] != k]
            bmesh.ops.delete(bm, geom=drop, context="VERTS")
            bm.to_mesh(part.data)
            bm.free()
            attach(part, pivots[k])
        bpy.data.objects.remove(o, do_unlink=True)
    n = sum(len(p.children) for p in pivots)
    print(f"[car] wheel rig: 4 pivots, {n} parts, radius {radius:.3f} m")
    return pivots


def _restyle_car(meshes, paint_rgb, paint_name: str | None = None):
    """Recolour the body paint; make red lamp materials glow.

    Body paint = the largest material that is not glass/rubber/chrome/black/light
    (downloaded models often have big black interior/trim materials), unless
    paint_name names it. Red materials (base colour clearly red) become lamps.
    """
    area = {}
    for o in meshes:
        for poly in o.data.polygons:
            if poly.material_index < len(o.material_slots):
                m = o.material_slots[poly.material_index].material
                if m:
                    area[m] = area.get(m, 0.0) + poly.area

    def bsdf_of(m):
        return next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if m.use_nodes else None

    skip = ("glass", "rubber", "tyre", "tire", "chrome", "mirror", "black", "light", "lamp", "interior",
            "seat", "iron", "metal", "plastic", "logo", "plate")
    for m in area:
        b = bsdf_of(m)
        if b is None:
            continue
        r, g, bl = b.inputs["Base Color"].default_value[:3]
        if r > 0.6 and g < 0.4 and bl < 0.4:
            b.inputs["Emission Color"].default_value = (1.0, 0.03, 0.02, 1)
            b.inputs["Emission Strength"].default_value = 3.0
            print(f"[car] tail light material: {m.name}")
    if paint_rgb is None or not area:
        return
    if paint_name:
        cands = [m for m in area if m.name == paint_name]
    else:
        cands = []
        for m in area:
            b = bsdf_of(m)
            if b is None or any(k in m.name.lower() for k in skip):
                continue
            lum = sum(b.inputs["Base Color"].default_value[:3]) / 3
            if 0.03 < lum < 0.6:
                cands.append(m)
    if not cands:
        print("[car] no body paint material found; keeping the model's colours")
        return
    paint = max(cands, key=lambda m: area[m])
    b = bsdf_of(paint)
    for l in list(b.inputs["Base Color"].links):
        paint.node_tree.links.remove(l)
    b.inputs["Base Color"].default_value = (*paint_rgb, 1)
    b.inputs["Metallic"].default_value = 0.6
    b.inputs["Roughness"].default_value = 0.3
    if "Coat Weight" in b.inputs:
        b.inputs["Coat Weight"].default_value = 1.0
        b.inputs["Coat Roughness"].default_value = 0.03
    print(f"[car] body paint material: {paint.name} ({area[paint]:.1f} m2) -> {paint_rgb}")

def setup_world(env_dir: Path, frames: list[dict], step: int):
    world = bpy.data.worlds.new("street_env")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    mapping = nt.nodes.new("ShaderNodeMapping")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    img = bpy.data.images.load(str(env_dir / frames[0]["env"]))
    img.source = "SEQUENCE"
    env.image = img
    iu = env.image_user
    # The window must span the whole animation: outside it Blender finds no image
    # and the world turns "missing texture" magenta. frame_offset picks the map.
    iu.frame_duration = len(frames) * max(step, 1) * 4
    iu.frame_start = 1
    iu.use_auto_refresh = True
    # Hold each 360 map for `step` render frames: image index = floor((f-1)/step)+1.
    fc = iu.driver_add("frame_offset")
    fc.driver.expression = f"(floor((frame-1)/{step})+1) - frame"
    nt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Strength"].default_value = 1.0
    # The maps are vehicle-aligned (centre column = car forward). Blender's
    # equirect centre looks along +X, so the world is rotated by -heading.
    rot = mapping.inputs["Rotation"]
    return rot


def animate(car, rot_socket, frames, step, cam_follow=True):
    scene = bpy.context.scene
    prev = None
    for i, fr in enumerate(frames):
        f = 1 + i * step
        h = fr["heading_rad"]
        if prev is not None:  # unwrap heading
            while h - prev > math.pi:
                h -= 2 * math.pi
            while h - prev < -math.pi:
                h += 2 * math.pi
        prev = h
        cam = Vector(fr["camera_position_m"])
        off = REF_CAM_OFFSET.copy()
        off.rotate(Euler((0, 0, h)))
        pos = cam - off
        pos.z = cam.z - REF_CAM_OFFSET.z  # wheels on the road under the camera
        car.location = pos
        car.rotation_euler = Euler((0, 0, h))
        car.keyframe_insert("location", frame=f)
        car.keyframe_insert("rotation_euler", frame=f)
        rot_socket.default_value = (0, 0, ENV_ROT_SIGN * h + ENV_ROT_OFFSET)
        rot_socket.keyframe_insert("default_value", frame=f)
    scene.frame_start = 1
    scene.frame_end = 1 + (len(frames) - 1) * step
    # Chase camera parented to an empty that follows the car's position + heading.
    cam_data = bpy.data.cameras.new("chase")
    cam_data.lens = 28
    cam = bpy.data.objects.new("chase", cam_data)
    scene.collection.objects.link(cam)
    cam.parent = car
    cam.location = (-7.5, -2.5, 2.4)
    track = cam.constraints.new("TRACK_TO")
    target = bpy.data.objects.new("look_at", None)
    scene.collection.objects.link(target)
    target.parent = car
    target.location = (1.0, 0, 0.8)
    track.target = target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"
    scene.camera = cam


def road_ribbon(frames, half_width: float = 5.0, extend: float = 40.0):
    """A clean road surface along the smoothed ego path (camera height below it).

    Used as the shadow catcher in the plate shot: the heightfield's measured
    roadside bumps poked through the car near the road edge."""
    import numpy as np
    key = "smooth_position_m" if all("smooth_position_m" in f for f in frames) else "camera_position_m"
    P = np.array([f[key] for f in frames], float)
    P[:, 2] -= REF_CAM_OFFSET.z
    d = np.gradient(P[:, :2], axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    # Extend both ends straight so the car can drive past the last solved frame.
    P = np.r_[[P[0] - np.r_[d[0], 0] * extend], P, [P[-1] + np.r_[d[-1], 0] * extend]]
    d = np.r_[[d[0]], d, [d[-1]]]
    nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)
    verts = []
    for p, nv in zip(P, nrm):
        verts.append((p[0] + nv[0] * half_width, p[1] + nv[1] * half_width, p[2]))
        verts.append((p[0] - nv[0] * half_width, p[1] - nv[1] * half_width, p[2]))
    faces = [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(P) - 1)]
    me = bpy.data.meshes.new("road_ribbon")
    me.from_pydata(verts, [], faces)
    me.update()
    obj = bpy.data.objects.new("road_ribbon", me)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(simple_material("road", (0.08, 0.08, 0.09), rough=0.6))
    return obj

def _path_arrays(frames, mount_pitch=None):
    """Positions, headings, camera axes (columns x right, y down, z fwd) and arc length.

    Uses the smoothed, speed-timed ego path (envmap.smooth_car_path) when present:
    the camera then rides the smooth path with a constant mount pitch, like the
    real camera bolted to the car, instead of every keyframe's jittery SfM pose."""
    import numpy as np
    smooth = all("smooth_position_m" in f for f in frames)
    if smooth:
        P = np.array([f["smooth_position_m"] for f in frames], float)
        H = np.array([f["smooth_heading_rad"] for f in frames], float)
        R = np.array([f["road_pitch_rad"] for f in frames], float)
        A = []
        for h, rp in zip(H, R):
            pt = rp + (mount_pitch or 0.0)
            z = np.array([math.cos(pt) * math.cos(h), math.cos(pt) * math.sin(h), math.sin(pt)])
            x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
            y = np.cross(z, x)
            A.append(np.stack([x, y, z], axis=1))
        A = np.array(A)
    else:
        P = np.array([f["camera_position_m"] for f in frames], float)
        H = np.unwrap(np.array([f["heading_rad"] for f in frames], float))
        R = np.zeros(len(frames))
        A = np.array([f.get("camera_axes_ground") or np.eye(3).tolist() for f in frames], float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
    return P, H, A, s, R


def plate_shot(scene, car, rot_socket, env_image_user, frames, kf_fps: float, fps: int, lead: float,
               mount_pitch=None):
    """Matchmove: camera = (smoothed) front camera; car = `lead` metres ahead on the path."""
    import numpy as np
    from mathutils import Matrix
    P, H, A, s, RP = _path_arrays(frames, mount_pitch)
    n_out = int((len(frames) - 1) * fps / kf_fps) + 1
    cam_data = bpy.data.cameras.new("plate")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.angle = math.radians(46.2)  # front camera HFOV (equidistant ~ pinhole at this FOV)
    cam = bpy.data.objects.new("plate", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    flip = Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))  # COLMAP cam (x r, y d, z f) -> Blender cam
    for f in range(1, n_out + 1):
        k = (f - 1) * kf_fps / fps                   # fractional key-frame index
        i0 = min(int(k), len(frames) - 2); w = k - i0
        cpos = P[i0] * (1 - w) + P[i0 + 1] * w
        ax = A[i0] * (1 - w) + A[i0 + 1] * w
        u, _, vt = np.linalg.svd(ax); ax = u @ vt     # re-orthonormalise
        cam.matrix_world = Matrix.Translation(Vector(cpos)) @ (Matrix(ax.tolist()) @ flip).to_4x4()
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)
        # Car: `lead` metres further along the path (camera track), wheels on the road.
        sc = s[i0] * (1 - w) + s[i0 + 1] * w + lead
        j = int(np.clip(np.searchsorted(s, sc) - 1, 0, len(s) - 2))
        wj = (sc - s[j]) / max(s[j + 1] - s[j], 1e-6)
        if j == len(s) - 2 and wj > 1:  # past the end of the solved path: keep going straight
            ccam = P[-1] + (sc - s[-1]) * np.array([math.cos(H[-1]), math.sin(H[-1]), 0.0])
            hd = H[-1]
        else:
            wj = float(np.clip(wj, 0, 1))
            ccam = P[j] * (1 - wj) + P[j + 1] * wj
            hd = H[j] * (1 - wj) + H[j + 1] * wj
        road_pitch = float(RP[min(j, len(RP) - 1)] * (1 - min(wj, 1.0)) + RP[min(j + 1, len(RP) - 1)] * min(wj, 1.0))
        off = REF_CAM_OFFSET.copy(); off.rotate(Euler((0, 0, hd)))
        pos = Vector(ccam) - off
        # Height from OUR camera (mounted REF_CAM_OFFSET.z above the road), i.e. the
        # road is taken as locally flat over `lead` metres. This ignores small
        # vertical drift of the solved path, which made the car float.
        pos.z = (cpos[2] if CAR_HEIGHT_FROM == "camera" else ccam[2]) - REF_CAM_OFFSET.z
        car.location = pos
        car.rotation_euler = Euler((0, -road_pitch, hd))  # nose follows the road slope
        car.keyframe_insert("location", frame=f)
        car.keyframe_insert("rotation_euler", frame=f)
        for wpiv in CAR_WHEELS:   # roll: angle = distance / radius about the axle (local Y)
            wpiv.rotation_euler = Euler((0, sc / WHEEL_RADIUS, 0))
            wpiv.keyframe_insert("rotation_euler", frame=f)
        # Reflections: the 360 map captured nearest to where the car is now.
        jj = int(min(len(frames) - 1, round(j + min(wj, 1.0))))
        env_image_user.frame_offset = (jj + 1) - f
        env_image_user.keyframe_insert("frame_offset", frame=f)
        rot_socket.default_value = (0, 0, ENV_ROT_SIGN * H[jj] + ENV_ROT_OFFSET)
        rot_socket.keyframe_insert("default_value", frame=f)
    for obj in [car, cam] + list(CAR_WHEELS):
        if obj.animation_data and obj.animation_data.action:
            _set_linear(obj.animation_data.action)
    scene.frame_start, scene.frame_end = 1, n_out
    # The ego car's own headlights light whatever drives ahead of it at night.
    for side in (0.72, -0.72):
        ld = bpy.data.lights.new(f"headlight_{side}", "SPOT")
        ld.energy = HEADLIGHT_W
        ld.spot_size = math.radians(55)
        ld.spot_blend = 0.6
        ld.color = (1.0, 0.97, 0.9)
        lo = bpy.data.objects.new(ld.name, ld)
        scene.collection.objects.link(lo)
        lo.parent = cam
        # Camera local frame: x right, y up, -z forward. Lamps are ~0.6 m lower,
        # ~0.5 m ahead of the windshield camera, tilted slightly down.
        lo.location = (side, -0.6, -0.5)
        lo.rotation_euler = Euler((math.radians(-2), 0, 0))
        # Light linking: headlights light the car only (on the shadow-catcher street
        # they would composite as grey slabs over the real, already-lit road).
        coll = bpy.data.collections.get("car_parts")
        if coll is None:
            coll = bpy.data.collections.new("car_parts")
            for o in car.children_recursive:
                if o.type == "MESH":
                    coll.objects.link(o)
        try:
            lo.light_linking.receiver_collection = coll
        except AttributeError:
            pass
    # Render the car + its shadow only; it is composited over the real video.
    scene.render.film_transparent = True
    return n_out


def _set_linear(action):
    try:
        curves = action.fcurves
    except AttributeError:  # Blender 5 layered actions
        curves = [fc for layer in action.layers for strip in layer.strips
                  for bag in strip.channelbags for fc in bag.fcurves]
    for fc in curves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"


def main():
    a = parse_args()
    chunk = a.chunk.resolve()
    env_dir = chunk / "09_env"
    path = json.loads((env_dir / "car_path.json").read_text(encoding="utf-8"))["frames"]
    timing = json.loads((chunk / "frames_timing.json").read_text(encoding="utf-8"))
    step = max(1, round(a.fps / float(timing["fps"])))
    clear_scene()
    scene = bpy.context.scene
    scene.render.fps = a.fps
    w, h = (int(x) for x in a.res.lower().split("x"))
    scene.render.resolution_x, scene.render.resolution_y = w, h
    if a.view == "plate" and not a.street_visible:
        street = road_ribbon(json.loads((env_dir / "car_path.json").read_text(encoding="utf-8"))["frames"])
    else:
        street = import_ply(chunk / "08_print" / "environment_m.ply")
    street.name = "street"
    if not a.street_visible:
        # Backplate setup: the real 360 footage is what the camera sees; the
        # reconstructed street only catches the car's shadow and shows up in
        # its reflections (the heightfield looks blocky seen directly).
        street.is_shadow_catcher = True
    rgb = tuple(float(x) for x in a.color.split(","))
    if a.export_car:
        clear_scene()
        holder = import_car(a.car, a.car_yaw, None if a.keep_paint else rgb)
        bpy.ops.object.select_all(action="DESELECT")
        for o in [holder] + list(holder.children_recursive):
            o.select_set(True)
        bpy.ops.export_scene.gltf(filepath=str(a.export_car), export_format="GLB", use_selection=True,
                                  export_apply=True, export_yup=True)
        print(f"[car] exported rigged car to {a.export_car}")
        return
    if a.car:
        car = import_car(a.car, a.car_yaw, None if a.keep_paint else rgb)
    elif a.car_style == "modely":
        car = model_y_car(rgb)
    else:
        car = placeholder_car(rgb)
    rot = setup_world(env_dir, path, step)
    global ENV_ROT_SIGN, ENV_ROT_OFFSET
    if a.env_rot:
        sg, off = a.env_rot.split(",")
        ENV_ROT_SIGN, ENV_ROT_OFFSET = float(sg), math.radians(float(off))
    global CAR_HEIGHT_FROM
    CAR_HEIGHT_FROM = a.car_height
    if a.view == "plate":
        env_node = next(n for n in scene.world.node_tree.nodes if n.type == "TEX_ENVIRONMENT")
        env_node.image_user.driver_remove("frame_offset")
        path_meta = json.loads((env_dir / "car_path.json").read_text(encoding="utf-8"))
        plate_shot(scene, car, rot, env_node.image_user, path, float(timing["fps"]), a.fps, a.lead,
                   path_meta.get("mount_pitch_rad"))
        scene.view_settings.view_transform = "AgX"  # rolls bright red off to white (Standard clipped to magenta)
    else:
        animate(car, rot, path, step)
    if a.view == "dashcam":
        cam = scene.camera
        cam.constraints.clear()
        cam.parent = car
        cam.location = REF_CAM_OFFSET
        cam.rotation_euler = Euler((math.pi / 2, 0, -math.pi / 2))  # look along +X
        cam.data.sensor_fit = "HORIZONTAL"
        cam.data.angle = math.radians(46.2)
        for o in car.children_recursive:
            o.hide_render = True
    if a.engine == "CYCLES":
        scene.render.engine = "CYCLES"
        scene.cycles.samples = a.samples
        scene.cycles.use_denoising = True
        # keep the synced scene / BVH between frames (otherwise each frame spends ~10 s
        # on the CPU rebuilding a long street), and resume by skipping frames on disk
        scene.render.use_persistent_data = True
        scene.render.use_overwrite = False
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                for d in prefs.devices:
                    d.use = True
                scene.cycles.device = "GPU"
                break
            except Exception:  # noqa: BLE001
                continue
    else:
        scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} else "BLENDER_EEVEE"
    if a.view != "plate":
        scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
        scene.view_settings.exposure = a.exposure

    if a.frames:
        scene.frame_end = min(scene.frame_end, scene.frame_start + a.frames - 1)
    out = chunk / "10_anim"
    out.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out / "frame_")
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    if a.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"))
    if not a.no_render:
        bpy.ops.render.render(animation=True)
        print(f"Rendered frames to {out}. Combine: ffmpeg -framerate {a.fps} -i {out}/frame_%04d.png "
              f"-c:v libx264 -pix_fmt yuv420p {out}/animation.mp4")


if __name__ == "__main__":
    main()
