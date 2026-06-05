# preview_nadir.py — 구운 .dae 를 import 해서 top-down(nadir) PNG 한 장 렌더.
# 검출학습은 위에서 내려다보는 시점이라 nadir 식별성 확인용.
# blender --background --python preview_nadir.py -- --input <dae> --output <png> [--yaw <deg>]
import bpy, sys, math
import mathutils

argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
args = {"input": None, "output": None, "yaw": "0"}
i = 0
while i < len(argv):
    if argv[i] in ("--input", "--output", "--yaw"):
        args[argv[i][2:]] = argv[i+1]; i += 2
    else:
        i += 1
yaw = math.radians(float(args["yaw"]))

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.collada_import(filepath=args["input"])

mn = mathutils.Vector((1e9, 1e9, 1e9)); mx = mathutils.Vector((-1e9, -1e9, -1e9))
for o in bpy.data.objects:
    if o.type == "MESH":
        for v in o.data.vertices:
            w = o.matrix_world @ v.co
            for k in range(3):
                mn[k] = min(mn[k], w[k]); mx[k] = max(mx[k], w[k])
center = (mn+mx)/2
size = mx-mn
print("BBOX min=%s max=%s size=%s" % (tuple(round(x, 3) for x in mn),
      tuple(round(x, 3) for x in mx), tuple(round(x, 3) for x in size)))

# nadir camera: directly above center, looking straight down (-Z)
cam_data = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cam_data)
bpy.context.scene.collection.objects.link(cam)
span = max(size.x, size.y) * 1.4 + 0.5
cam.location = (center.x, center.y, center.z + span*2 + 2)
cam.rotation_euler = (0, 0, yaw)  # look straight down, optional yaw about Z
cam_data.type = 'ORTHO'
cam_data.ortho_scale = span * 2
bpy.context.scene.camera = cam

light_data = bpy.data.lights.new("sun", "SUN"); light = bpy.data.objects.new("sun", light_data)
bpy.context.scene.collection.objects.link(light)
light.rotation_euler = (math.radians(20), 0, math.radians(30)); light_data.energy = 5

sc = bpy.context.scene
sc.render.engine = 'BLENDER_WORKBENCH'
sc.render.resolution_x = 480; sc.render.resolution_y = 480
sc.render.filepath = args["output"]
bpy.ops.render.render(write_still=True)
print("NADIR_DONE -> %s" % args["output"])
