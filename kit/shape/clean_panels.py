"""Build a clean, smooth panel surface over a generated car body, for shading glossy paint: the body is wrapped
in a closed shell whose grid (voxel remesh) is coarser than the generator's bumps, fitted back onto the body,
lightly relaxed, then subdivided into smooth curved panels. Use it to shade the body (kit/match/render_studio.py
RETOPO=<skin.glb>): reflections follow the clean panels while the body keeps its own outline and openings.

  Blender -b --python-exit-code 1 -P kit/shape/clean_panels.py -- <car.glb> <out skin.glb>

Settings (environment):
  VOXEL=0.06    grid size (metres): bigger = smoother panels, less detail
  RELAX=4       light smoothing passes on the fitted grid
  SUB=2         subdivision levels on the final surface
  NAMES=body    objects whose name starts with this make up the body
"""
import os, sys
import bpy, bmesh

SRC, OUT = sys.argv[sys.argv.index("--") + 1:][:2]
E = lambda k, d: float(os.environ.get(k, d))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)
sc = bpy.context.scene
body = [o for o in sc.objects if o.type == "MESH" and o.name.startswith(os.environ.get("NAMES", "body"))]
for o in list(sc.objects):
    if o not in body:
        bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.object.select_all(action="DESELECT")
for o in body:
    o.select_set(True)
bpy.context.view_layer.objects.active = body[0]
if len(body) > 1:
    bpy.ops.object.join()
src = bpy.context.view_layer.objects.active
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

shell = src.copy(); shell.data = src.data.copy(); sc.collection.objects.link(shell); shell.name = "shell"
bm = bmesh.new(); bm.from_mesh(shell.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.002); bm.to_mesh(shell.data); bm.free()
bpy.ops.object.select_all(action="DESELECT"); shell.select_set(True); bpy.context.view_layer.objects.active = shell
shell.data.remesh_voxel_size = E("VOXEL", 0.06)   # coarser than the generator's bumps: the shell is the even grid
bpy.ops.object.voxel_remesh()
print("grid faces", len(shell.data.polygons), flush=True)

sw = shell.modifiers.new("fit", "SHRINKWRAP"); sw.target = src; sw.wrap_method = "NEAREST_SURFACEPOINT"
bpy.ops.object.modifier_apply(modifier="fit")
rl = shell.modifiers.new("relax", "SMOOTH"); rl.iterations = int(E("RELAX", 4)); rl.factor = 0.5
bpy.ops.object.modifier_apply(modifier="relax")
sd = shell.modifiers.new("sd", "SUBSURF"); sd.levels = sd.render_levels = int(E("SUB", 2))
bpy.ops.object.modifier_apply(modifier="sd")
for p in shell.data.polygons:
    p.use_smooth = True
print("skin faces", len(shell.data.polygons), flush=True)
bpy.data.objects.remove(src, do_unlink=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_materials="NONE")
print("WROTE", OUT, flush=True)
