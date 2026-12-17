# Usage: blender -b --factory-startup --python-exit-code 1 -P tools/lighting_cards.py -- ART OUTPUT [--gpu-tools DIR]
"""Render the reference setup and export the very same test geometry for tatara-cook."""
import argparse
import json
from math import radians, tan
from pathlib import Path
import sys
import struct

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_test_assets import box, camera, export, material, place, png

ALBEDO = {"white": .8, "grey": .18, "ground": .3}


def export_cards(name, folder):
    # Blender exports the white PNG but can discard its linear Multiply
    # node. Carry that factor explicitly to avoid 8-bit albedo rounding.
    export(name, folder)
    path = folder / (name + ".glb")
    raw = path.read_bytes()
    end = 20 + struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:end])
    for mat in doc["materials"]:
        value = ALBEDO[mat["name"].removeprefix("m.")]
        mat["pbrMetallicRoughness"]["baseColorFactor"] = [value, value, value, 1]
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 20 + len(text) + len(raw) - end,
                                 len(text), b"JSON") + text + raw[end:])


def gltf(v):
    return [v[0], v[2], -v[1]]


def set_camera(scene, view):
    data = bpy.data.cameras.new(view["name"])
    data.sensor_fit = "VERTICAL"
    data.lens = data.sensor_height / (2 * tan(radians(view["vertical_fov_degrees"]) / 2))
    cam = bpy.data.objects.new(view["name"], data)
    scene.collection.objects.link(cam)
    x, y, z, w = view["rotation"]
    pos = Vector(view["position"])
    cam.matrix_world = (Matrix.Rotation(radians(90), 4, 'X') @ Matrix.Translation(pos)
                        @ Quaternion((w, x, y, z)).to_matrix().to_4x4())
    scene.camera = cam
    bpy.context.view_layer.update()


def render(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def write_scene(folder, name, light, view, model, placement=None):
    data = dict(name=name, assets={model: model + ".glb"}, placements=[placement or place(model)],
                cameras=[view], markers=[dict(name="player-start", position=[0, 0, 0], rotation=[0, 0, 0, 1])],
                sun=light["sun"], exposure_stops=light["exposure_stops"])
    budget = dict(triangles=512, texture_megabytes=1, largest_texture=16)
    for suffix, contents in (("scene", data), ("budget", budget)):
        (folder / f"{name}.{suffix}.json").write_text(json.dumps(contents, indent=2) + "\n", encoding="utf-8")


def make_materials(folder):
    group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    flat = png(folder, "flat", 8, lambda u, v: (128, 128, 255), True)
    matte = png(folder, "matte", 8, lambda u, v: (255, 255, 0), True)
    white = png(folder, "one", 8, lambda u, v: (255, 255, 255))
    materials = {}
    for name, value in ALBEDO.items():
        mat = material(name, white, flat, matte)
        nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
        base = nodes["Principled BSDF"].inputs["Base Color"]
        factor = nodes.new("ShaderNodeMixRGB")
        factor.blend_type = "MULTIPLY"
        factor.inputs[0].default_value = 1
        factor.inputs[2].default_value = (value, value, value, 1)
        link(base.links[0].from_socket, factor.inputs[1])
        link(factor.outputs[0], base)
        materials[name] = mat
    return materials


def cards(scene, folder, sun, mats):
    # Looking northeast. The roof extends west to shade the left pair from
    # the low sun. The open south edge leaves a view of sky and sunlit ground.
    eye, target = (-6.5, -8, 4.3), (0, 0, .91)
    view = camera("cards", gltf(eye), gltf(target), 27)
    set_camera(scene, view)
    box("ground", (0, 0, -.05), (160, 160, .1), mats["ground"])
    box("roof", (-4.0, 2.25, 1.85), (6.5, 2.95, .1), mats["ground"])
    centers = {}
    up = Vector((0, 0, 1))
    for group, center, normal in (("shade", (-2, 1.85, .81), Vector((-.6, -.8, 0))),
                                  ("flat", (-.54, -.66, .013), up),
                                  ("sun", (2, -1.65, .81), sun)):
        right = up.cross(normal).normalized() if normal != up else Vector((.8, -.6, 0))
        for offset, name in ((-.56, "white"), (.56, "grey")):
            pos = Vector(center) + offset * right
            obj = box(group + "-" + name, pos, (1, 1, .02), mats[name])
            obj.rotation_mode = "QUATERNION"
            obj.rotation_quaternion = Matrix((right, normal.cross(right), normal)).transposed().to_quaternion()
            centers[obj.name] = pos + .01 * normal
    bpy.context.view_layer.update()
    pixels = {}
    for name, pos in centers.items():
        blocked, _, _, _, obj, _ = scene.ray_cast(bpy.context.evaluated_depsgraph_get(), pos + sun * .002, sun)
        assert blocked == name.startswith("shade") and (not blocked or obj.name == "roof"), (name, obj)
        p = world_to_camera_view(scene, scene.camera, pos)
        pixels[name] = [round(p.x * scene.render.resolution_x), round((1-p.y) * scene.render.resolution_y)]
        print(name, pixels[name], "roof" if blocked else "open")
    (folder / "centers.json").write_text(json.dumps(pixels, indent=2) + "\n", encoding="utf-8")
    return view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("art", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu-tools", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    yard = args.art.resolve() / "world/shiromine/yard"
    sys.path.insert(0, str(yard / "build"))
    import light_ref

    light = json.loads((yard / "export/yard.scene.json").read_text(encoding="utf-8"))
    ref = next(c for c in light["cameras"] if c["name"] == "ref-yard")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    light_ref.install(scene)
    light_ref.checks(scene, 64)
    scene.cycles.diffuse_bounces = 1
    scene.cycles.use_adaptive_sampling = False
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 640, 360, 100
    if args.gpu_tools:
        sys.path.insert(0, str(args.gpu_tools.resolve()))
        import cycles_gpu
        print("Device", cycles_gpu.use(scene))
    set_camera(scene, ref)
    render(scene, folder / "sky-blender.png")
    mats = make_materials(folder)
    view = cards(scene, folder, Vector(light_ref.sun_vector()), mats)
    render(scene, folder / "cards-blender.png")
    export_cards("cards", folder)
    write_scene(folder, "cards", light, view, "cards")
    write_scene(folder, "sky", light, ref, "cards", place("cards", y=-500, z=1000))

    # Opaque double-sided surfaces throughout. The inside receives no
    # external light even with the reference sun and environment enabled.
    mats["white"].use_backface_culling = False
    box("closed", (0, 0, 0), (4, 4, 4), mats["white"])
    export_cards("closed", folder)
    write_scene(folder, "closed", light, camera("inside", [0, 0, 0], [0, 0, -1], 60), "closed")


if __name__ == "__main__":
    main()
