# Usage: blender -b -t 1 --factory-startup --python-exit-code 1 -P tools/make_playground.py
"""Original motion, skin and collision fixtures. Coordinates here follow glTF (+Y up, +Z forward)."""
from math import acos, atan2, cos, hypot, pi, sin, sqrt
from pathlib import Path
import json
import struct
import sys
import tempfile

import bpy
from mathutils import Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_test_assets import OUT, box, camera, export, material, place, png

WORLD = OUT / "world" / "test" / "playground" / "export"
BODY = OUT / "characters" / "figure" / "export"
CLIPS = OUT / "anim" / "figure"


def blender(p):
    x, y, z = p
    return Vector((x, -z, y))


def materials(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    flat = png(folder, "flat", 8, lambda u, v: (128, 128, 255), True)
    matte = png(folder, "matte", 16, lambda u, v: (255, 190, 0), True)
    polish = png(folder, "polish", 8, lambda u, v: (255, 8, 255), True)

    def surface(name, rgb, metal=False):
        base = png(folder, name, 32, lambda u, v: rgb if int(u*8) % 2 or int(v*8) % 2
                   else tuple(round(.96*c) for c in rgb))
        return material(name, base, flat, polish if metal else matte)
    return surface


def playground(surface):
    def block(name, size, pos, mat, tilt=0):
        for prefix in ("", "col."):
            obj = box(prefix + name, blender(pos), tuple(map(abs, blender(size))), None if prefix else mat)
            if tilt:
                obj.rotation_euler.x = tilt
                bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)

    # Mirror beside the walking lane. There is room to see feet, their
    # shadows and the entire reflected pose at once.
    floor = surface("sand", (186, 164, 133))
    wall = surface("plaster", (196, 201, 211))
    timber = surface("timber", (126, 75, 43))
    ledge = surface("slate", (87, 101, 129))
    silver = surface("polished", (245, 248, 255), True)
    block("floor", (32, .4, 36), (0, -.2, 0), floor)
    block("wall", (15, 4, .35), (0, 2, 6), wall)
    block("mirror", (.13, 2.1, 7), (1.64, 1.05, -2), silver)
    for i in range(5):
        h = .22 * (i + 1)
        block(f"step-{i}", (2.4, h, .52), (-3.5, h/2, 1 + .52*i), ledge)
    block("landing", (5, 1.1, 1.7), (-4.8, .55, 4.19), ledge)
    block("slope", (2.4, .2, hypot(3.5, 1.1)), (-6.1, .45, 1.59), timber, -atan2(1.1, 3.5))
    for i in range(6):
        block(f"post-{i}", (.35, 3.5, .35), (4.25, 1.75, -6 + i*2), timber)
    export("course", WORLD)
    scene = dict(name="playground", assets={"course": "course.glb"}, placements=[place("course")],
                 cameras=[camera("stride", [-3.8, 1.64, -5.5], [1.2, .90, -2], 32),
                          camera("side", [-4, 1, -1.5], [0, .9, -1.5], 38)],
                 markers=[dict(name="player-start", position=[0, 0, -3.5], rotation=[0, 0, 0, 1])],
                 sun=dict(hour=7.5, direction_to_sun=[-.56, .83, .37]))
    budget = dict(triangles=1000, texture_megabytes=1, largest_texture=256)
    for suffix, data in (("scene", scene), ("budget", budget)):
        (WORLD / f"playground.{suffix}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def figure(surface):
    rig = bpy.data.armatures.new("Joints")
    obj = bpy.data.objects.new("Figure", rig)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")

    def joint(name, parent, position):
        bone = rig.edit_bones.new(name)
        bone.head = blender(position)
        bone.tail = bone.head + Vector((0, 0, .06))
        if parent:
            bone.parent = rig.edit_bones[parent]

    joint("root", None, (0, 0, 0))
    joint("hips", "root", (0, .945, 0))
    joint("spine", "hips", (0, 1.05, 0))
    joint("chest", "spine", (0, 1.25, 0))
    joint("neck", "chest", (0, 1.46, 0))
    joint("head", "neck", (0, 1.515, 0))
    for s, side in ((1, ".L"), (-1, ".R")):
        joint("clavicle"+side, "chest", (s*.075, 1.39, 0))
        joint("arm"+side, "clavicle"+side, (s*.23, 1.39, 0))
        joint("forearm"+side, "arm"+side, (s*.23, 1.10, 0))
        joint("hand"+side, "forearm"+side, (s*.23, .84, 0))
        joint("thigh"+side, "hips", (s*.103, .945, 0))
        joint("shin"+side, "thigh"+side, (s*.103, .515, 0))
        joint("foot"+side, "shin"+side, (s*.103, .085, 0))
        joint("toe"+side, "foot"+side, (s*.103, .04, .125))
        joint("elbow"+side, "arm"+side, (s*.23, 1.10, 0))
        joint("knee"+side, "thigh"+side, (s*.103, .515, 0))
    bpy.ops.object.mode_set(mode="OBJECT")
    paint = surface("porcelain", (250, 250, 250))
    parts = []
    ivory, blue, gold = (.90, .83, .70), (.038, .075, .16), (.86, .40, .07)

    def part(pos, radius, color, *groups):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, location=blender(pos))
        mesh = bpy.context.object
        mesh.scale = tuple(map(abs, blender(radius)))
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        bpy.ops.object.shade_smooth()
        mesh.data.materials.append(paint)
        tint = mesh.data.color_attributes.new(name="Tint", type="FLOAT_COLOR", domain="POINT")
        for entry in tint.data:
            entry.color = (*color, 1)
        weights = (1,) if len(groups) == 1 else (.46, .44, .06, .04)
        for name, weight in zip(groups, weights, strict=True):
            mesh.vertex_groups.new(name=name).add(list(range(len(mesh.data.vertices))), weight, "REPLACE")
        parts.append(mesh)

    part((0, .957, 0), (.17, .115, .113), blue, "hips")
    part((0, 1.125, 0), (.13, .165, .10), blue, "spine")
    part((0, 1.315, 0), (.207, .19, .125), ivory, "chest")
    part((0, 1.495, 0), (.078, .092, .073), blue, "neck")
    part((0, 1.635, 0), (.114, .137, .124), ivory, "head")
    part((0, 1.648, .069), (.112, .042, .077), blue, "head")
    part((0, 1.647, .119), (.073, .015, .035), gold, "head")
    for s, side in ((1, ".L"), (-1, ".R")):
        x = s * .23
        arm, forearm, clavicle = ("arm"+side, "forearm"+side, "clavicle"+side)
        part((x, 1.39, 0), (.083, .083, .083), gold, clavicle, arm, "chest", "spine")
        part((x, 1.245, 0), (.063, .14, .067), blue, arm)
        part((x, 1.1, 0), (.055, .055, .055), gold, arm, forearm, "elbow"+side, clavicle)
        part((x, .97, 0), (.06, .127, .061), ivory, forearm)
        part((x, .788, .01), (.047, .089, .056), blue, "hand"+side)
        x = s * .103
        thigh, shin = ("thigh"+side, "shin"+side)
        part((x, .945, 0), (.09, .09, .09), gold, "hips", thigh, "spine", "root")
        part((x, .73, 0), (.084, .217, .095), blue, thigh)
        part((x, .515, 0), (.072, .072, .072), gold, thigh, shin, "knee"+side, "hips")
        part((x, .30, 0), (.07, .211, .078), ivory, shin)
        part((x, .102, 0), (.054, .058, .06), gold, "foot"+side)
        part((x, .056, .065), (.068, .056, .145), blue, "foot"+side)
    bpy.ops.object.select_all(action="DESELECT")
    for m in parts:
        m.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    mesh = bpy.context.object
    mesh.name = "Jointed"
    mesh.parent = obj
    mesh.modifiers.new("Pose", "ARMATURE").object = obj
    export("figure", BODY)
    stabilize(BODY / "figure.glb")


def stabilize(path):
    """Blender varies the triangle order and smooth-normal sums of joined meshes across exports."""
    raw = bytearray(path.read_bytes())
    end = 20 + struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:end])
    primitive, = doc["meshes"][0]["primitives"]

    def data(index, kind):
        accessor = doc["accessors"][index]
        view = doc["bufferViews"][accessor["bufferView"]]
        assert accessor["componentType"] == kind and not accessor.get("byteOffset", 0)
        start = end + 8 + view.get("byteOffset", 0)
        return memoryview(raw)[start:start + view["byteLength"]]

    attrs = primitive["attributes"]
    positions = list(struct.iter_unpack("<3f", data(attrs["POSITION"], 5126)))
    uv = [Vector(t) for t in struct.iter_unpack("<2f", data(attrs["TEXCOORD_0"], 5126))]
    indices = data(primitive["indices"], 5123)
    normals = data(attrs["NORMAL"], 5126)
    tangents = data(attrs["TANGENT"], 5126)
    along = [Vector() for _ in positions]
    accumulated = {p: Vector() for p in positions}  # shared across UV seams
    for i, tri in enumerate(sorted(struct.iter_unpack("<3H", indices))):
        struct.pack_into("<3H", indices, 6*i, *tri)
        a, b, c = (Vector(positions[v]) for v in tri)
        normal = (b-a).cross(c-a)
        u, v, w = (uv[k] for k in tri)
        du, dv = v - u, w - u
        tangent = ((b-a) * dv.y - (c-a) * du.y) / du.cross(dv)
        for v in tri:
            accumulated[positions[v]] += normal
            along[v] += tangent
    for i, point in enumerate(positions):
        normal = accumulated[point].normalized()
        tangent = along[i] - normal * along[i].dot(normal)
        struct.pack_into("<3f", normals, 12*i, *normal)
        struct.pack_into("<3f", tangents, 16*i, *tangent.normalized())  # keep the handedness
    path.write_bytes(raw)


# A 30 Hz clip stores one sample at each end, including the last pose of
# a loop. Lengths differ deliberately. Each travel distance is per cycle.
GAITS = {"walk": (30, 1.34, .56, .15), "jog": (22, 2.04, .39, .28), "run": (18, 3.12, .30, .43)}


def keys(name, t):
    tracks = {}

    def rotate(bone, q):
        tracks[bone, "rotation"] = (q.x, q.y, q.z, q.w)

    def angle(bone, x, y=0):
        rotate(bone, Quaternion((0, 1, 0), y) @ Quaternion((1, 0, 0), x))

    def stride(phase, length, support, lift):
        # The supporting foot moves back by exactly the distance the root
        # advances. Match that velocity at both ends of the swing, too.
        u = (phase + support/2) % 1
        v = max(0, (u - support) / (1 - support))
        return length * (support/2 - u + v*v*(3 - 2*v)), lift * sin(pi*v)**2

    feet = [(0, 0), (0, 0)]
    foot_yaw = [0, 0]
    advance = lean = swing = bow = yaw = 0
    height = .918
    if name in GAITS:
        _, length, support, lift = GAITS[name]
        advance = length*t
        feet = [stride(t + offset, length, support, lift) for offset in (0, .5)]
        swing = .26 * length * sin(2*pi*t)
        lean, bow = .06 * length, .38 * length
        height = .902 + .018*cos(4*pi*t)
    elif name == "idle":
        angle("chest", .023 * sin(2*pi*t))
        height += .003 * sin(2*pi*t)
    elif name.startswith("turn-"):
        turn = (1 if name == "turn-left" else -1) * pi/2
        yaw = turn * t*t*(3 - 2*t)
        # Each foot turns only while raised. Cancel the body's rotation
        # at the planted ankle, including its offset from the root.
        for i in range(2):
            u = min(1, max(0, 2*t - i))
            foot_yaw[i] = turn * u*u*(3 - 2*u) - yaw
        feet = [(0, .085 * max(0, s*sin(2*pi*t))) for s in (1, -1)]
        swing = .18*sin(2*pi*t)
    elif name in ("start", "stop"):
        a = t if name == "start" else 1-t
        advance = .19 * (t*t if name == "start" else 1-a*a)
        lean, swing, bow = .12*a, .255*a, .5*a
        if name == "start":
            feet = [(-.19*a*a, 0), (.19*a, .10*sin(pi*.7*a))]
        else:
            feet = [(-.19*a, .10*sin(pi*a)), (.19*a*a, 0)]
    else:
        airborne = name == "jump-air"
        a = 1 if airborne else (t if name == "jump-takeoff" else 1-t)
        height -= .12*sin(pi*a)
        height += .02*a
        lean = .30*sin(pi*a) + .14*a
        bow = .8*a
        swing = -.7*a
        feet = [(.19*a, .22*a), (-.24*a, .15*a)]
        if airborne:
            lean += .025*sin(2*pi*t)
    # Two equal links. Lower the pelvis enough to reach each ankle.
    for z, lift in feet:
        height = min(height, .085 + lift + sqrt(.859**2 - z*z))
    tracks["root", "translation"] = (0, 0, advance)
    angle("root", 0, yaw)
    tracks["hips", "translation"] = (0, height, 0)
    angle("spine", lean)
    angle("head", -lean * .76)
    for i, side in enumerate((".L", ".R")):
        z, lift = feet[i]
        dy = height - .085 - lift
        offset = (1-2*i) * .103
        dx = offset * (cos(foot_yaw[i]) - 1)
        z -= offset * sin(foot_yaw[i])
        roll = Quaternion((0, 0, 1), atan2(dx, dy))
        half = acos(min(1, hypot(dx, dy, z) / .86))
        aim = atan2(z, hypot(dx, dy))
        rotate("thigh"+side, roll @ Quaternion((1, 0, 0), -aim - half))
        angle("shin"+side, 2*half)
        rotate("foot"+side, Quaternion((1, 0, 0), aim - half) @ roll.inverted()
               @ Quaternion((0, 1, 0), foot_yaw[i]))
        angle("arm"+side, (1-2*i)*-swing + .42*bow - lean)
        angle("forearm"+side, -.17 - bow)
    return tracks


def clips():
    """Keep the exact exported skeleton. Write animation-only GLBs without duplicating mesh or textures."""
    raw = (BODY / "figure.glb").read_bytes()
    end = 20 + struct.unpack_from("<I", raw, 12)[0]
    source = json.loads(raw[20:end])
    skin, = source["skins"]
    joints = skin["joints"]
    indices = {old: i for i, old in enumerate(joints)}
    nodes = []
    for old in joints:
        bone = source["nodes"][old].copy()
        if "children" in bone:
            bone["children"] = [indices[child] for child in bone["children"]]
        # All bones point straight up in the bind pose. Key in model axes.
        assert abs(bone.get("rotation", [0, 0, 0, 1])[3]) > .99999, bone
        nodes.append(bone)
    index = {v["name"]: i for i, v in enumerate(nodes)}
    view = source["bufferViews"][source["accessors"][skin["inverseBindMatrices"]]["bufferView"]]
    offset = end + 8 + view.get("byteOffset", 0)
    bind = raw[offset:offset + view["byteLength"]]
    CLIPS.mkdir(parents=True, exist_ok=True)
    lengths = {name: gait[0] for name, gait in GAITS.items()}
    lengths.update({"idle": 60, "turn-left": 16, "turn-right": 16, "start": 7, "stop": 8,
                    "jump-takeoff": 5, "jump-air": 18, "jump-land": 7})
    for name, count in lengths.items():
        blob = bytearray(bind)
        views = [dict(buffer=0, byteLength=len(blob))]
        accessors = [dict(bufferView=0, componentType=5126, type="MAT4", count=len(nodes))]

        def add(values, kind, **options):
            data = b"".join(struct.pack("<" + "f"*len(v), *v) for v in values)
            views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data)))
            blob.extend(data)
            accessors.append(dict(bufferView=len(views)-1, componentType=5126, type=kind,
                                  count=len(values), **options))
            return len(accessors)-1

        frames = [keys(name, i/count) for i in range(count+1)]
        times = add([(i/30,) for i in range(count+1)], "SCALAR", min=[0], max=[count/30])
        channels, samplers = [], []
        for joint, path in frames[0]:
            values = [frame[joint, path] for frame in frames]
            output = add(values, "VEC4" if path == "rotation" else "VEC3")
            channels.append(dict(sampler=len(samplers), target=dict(node=index[joint], path=path)))
            samplers.append(dict(input=times, output=output))
        doc = dict(asset={"version": "2.0"}, nodes=nodes, scenes=[dict(nodes=[index["root"]])], scene=0,
                   skins=[dict(inverseBindMatrices=0, joints=list(range(len(nodes))))],
                   animations=[dict(name=name, channels=channels, samplers=samplers)], accessors=accessors,
                   bufferViews=views, buffers=[dict(byteLength=len(blob))])
        text = json.dumps(doc, separators=(",", ":")).encode()
        text += b" " * (-len(text) % 4)
        (CLIPS / (name + ".glb")).write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28+len(text)+len(blob),
                                                         len(text), b"JSON") + text
                                             + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def figure_cameras():
    cameras = {
        "poses": {
            "portrait": {
                "head": {"rotation": [0.0, 0.0871557, 0.0, 0.9961947]},
            },
            "relaxed": {
                "arm.L": {"rotation": [0.0, 0.0, 0.1305262, 0.9914449]},
                "arm.R": {"rotation": [0.0, 0.0, -0.1305262, 0.9914449]},
            },
        },
        "cameras": [
            {
                "name": "ref-face",
                "position": [0.0, 1.55, 1.0],
                "rotation": [0.0, 0.0, 0.0, 1.0],
                "vertical_fov_degrees": 24.0,
                "pose": "portrait",
                "hour": 15.5,
                "light_azimuth_degrees": 62.0,
            },
            {
                "name": "ref-front",
                "position": [0.0, 0.9, 4.0],
                "rotation": [0.0, 0.0, 0.0, 1.0],
                "vertical_fov_degrees": 30.0,
                "pose": "relaxed",
                "hour": 15.5,
                "light_azimuth_degrees": 57.0,
            },
            {
                "name": "ref-side",
                "position": [4.0, 0.9, 0.0],
                "rotation": [0.0, 0.7071068, 0.0, 0.7071068],
                "vertical_fov_degrees": 30.0,
                "pose": "relaxed",
                "hour": 15.5,
                "light_azimuth_degrees": 57.0,
            },
            {
                "name": "ref-back",
                "position": [0.0, 0.9, -4.0],
                "rotation": [0.0, 1.0, 0.0, 0.0],
                "vertical_fov_degrees": 30.0,
                "pose": "relaxed",
                "hour": 15.5,
                "light_azimuth_degrees": 57.0,
            },
        ],
    }
    (BODY / "figure.cameras.json").write_text(json.dumps(cameras, indent=2) + "\n", encoding="utf-8")


def main():
    with tempfile.TemporaryDirectory(dir=OUT.parent) as folder:
        surface = materials(Path(folder))
        playground(surface)
        figure(surface)
    figure_cameras()
    clips()


if __name__ == "__main__":
    main()
