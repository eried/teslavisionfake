"""Blender: render a studio preview of 08_print/print.ply (vertex colors).
  tools/blender/blender.exe -b -P print_preview_blender.py -- work/chunk_01
"""
import bpy, math, sys
from pathlib import Path
from mathutils import Vector
chunk = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
bpy.ops.wm.ply_import(filepath=str(chunk / "08_print" / "print.ply"))
obj = bpy.context.selected_objects[0]
mat = bpy.data.materials.new("pla"); mat.use_nodes = True
nt = mat.node_tree; b = nt.nodes["Principled BSDF"]
vc = nt.nodes.new("ShaderNodeVertexColor"); vc.layer_name = obj.data.color_attributes[0].name
nt.links.new(vc.outputs["Color"], b.inputs["Base Color"]); b.inputs["Roughness"].default_value = 0.55
obj.data.materials.append(mat)
bb = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
ctr = sum(bb, Vector()) / 8; size = max((max(v[i] for v in bb) - min(v[i] for v in bb)) for i in range(3))
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam)
cam.data.lens = 50
cam.location = ctr + Vector((-0.35 * size, -0.75 * size, 0.45 * size))
cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler(); sc.camera = cam
for loc, e in (((-1, -1, 2), 4.0), ((1, 0.5, 1.5), 2.0)):
    l = bpy.data.objects.new("l", bpy.data.lights.new("l", "SUN")); l.data.energy = e
    l.rotation_euler = (Vector((0, 0, 0)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); sc.collection.objects.link(l)
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.9, 0.9, 0.92, 1)
w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
sc.render.engine = "CYCLES"; sc.cycles.samples = 64; sc.cycles.device = "GPU"
p = bpy.context.preferences.addons["cycles"].preferences
try:
    p.compute_device_type = "OPTIX"; p.get_devices(); [setattr(d, "use", True) for d in p.devices]
except Exception:
    sc.cycles.device = "CPU"
sc.render.resolution_x, sc.render.resolution_y = 1600, 900
sc.render.filepath = str(chunk / "08_print" / "print_preview.png")
bpy.ops.render.render(write_still=True)
