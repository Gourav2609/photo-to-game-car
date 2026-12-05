"""Replace the main panels of a generated car body with a clean smooth surface (kit/shape/clean_panels.py): body
faces lying within NEAR metres of the clean surface are removed and the clean surface is used there; body faces
further away (lights, intakes, vents, mirrors, wings) are kept; clean-surface faces that bridge openings (far from
the body) are dropped. Wheels and other objects are copied unchanged.

  Blender -b --python-exit-code 1 -P kit/shape/hybrid_body.py -- <car.glb> <skin.glb> <out.glb>

Settings (environment):
  NEAR=0.015   metres: closer than this, the clean surface replaces the body
  ZMIN=0.25    only replace panels at or above this height (the lower body keeps its own detail)
"""
import os, sys
import bpy, bmesh
from mathutils.bvhtree import BVHTree

CAR, SKIN, OUT = sys.argv[sys.argv.index("--") + 1:][:3]
E = lambda k, d: float(os.environ.get(k, d))
NEAR, ZMIN = E("NEAR", 0.015), E("ZMIN", 0.25)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=CAR)
car_objs = set(bpy.context.scene.objects)
bpy.ops.import_scene.gltf(filepath=SKIN)
skin = [o for o in bpy.context.scene.objects if o not in car_objs and o.type == "MESH"][0]
for o in [o for o in bpy.context.scene.objects if o not in car_objs and o is not skin]:
    bpy.data.objects.remove(o, do_unlink=True)
body = [o for o in car_objs if o.type == "MESH" and o.name.startswith("body")][0]


def world_bm(o):
    bm = bmesh.new(); bm.from_mesh(o.data); bm.transform(o.matrix_world); return bm


bb = world_bm(body); sb = world_bm(skin)
bt = BVHTree.FromBMesh(bb); st = BVHTree.FromBMesh(sb)
drop_body = [f for f in bb.faces if f.calc_center_median().z >= ZMIN and (st.find_nearest(f.calc_center_median())[3] or 1) < NEAR]
keep_skin = set(f for f in sb.faces if f.calc_center_median().z >= ZMIN and (bt.find_nearest(f.calc_center_median())[3] or 1) < NEAR)
print("body faces replaced", len(drop_body), "of", len(bb.faces), "| clean faces used", len(keep_skin), "of", len(sb.faces), flush=True)

# body: remove replaced faces (in its own space)
inv = body.matrix_world.inverted()
bb.transform(inv)
bmesh.ops.delete(bb, geom=drop_body, context="FACES")
bb.to_mesh(body.data); bb.free()
# clean surface: keep only the panels, give it the body's paint material, join into the body
bmesh.ops.delete(sb, geom=[f for f in sb.faces if f not in keep_skin], context="FACES")
sb.transform(inv)
me = bpy.data.meshes.new("panels"); sb.to_mesh(me); sb.free()
for p in me.polygons:
    p.use_smooth = True
if body.data.materials:
    me.materials.append(body.data.materials[0])
po = bpy.data.objects.new("body_panels", me); bpy.context.scene.collection.objects.link(po)
po.matrix_world = body.matrix_world.copy()
if body.parent:
    po.parent = body.parent; po.matrix_parent_inverse = body.matrix_parent_inverse.copy()
bpy.data.objects.remove(skin, do_unlink=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB")
print("WROTE", OUT, flush=True)
