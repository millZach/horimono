# Usage: blender -b --factory-startup --python-exit-code 1 -P tools/make_test_assets.py
"""Regenerate the small, original glTF fixtures. Blender 5.2, never needed by the build."""
import json
from math import atan2, cos, hypot, pi, sin, sqrt
from pathlib import Path
import struct
import tempfile
import zlib

import bpy
from mathutils import Quaternion

OUT = Path(__file__).resolve().parents[1] / "tests" / "assets"


def png(folder, name, size, pixel, data=False):
    """Write exact 8-bit samples, including colour behind transparent texels."""
    path = folder / (name + ".png")
    channels = len(pixel(0, 0))

    def chunk(tag, payload):
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

    rows = bytearray()
    for j in range(size):
        rows.append(0)
        for i in range(size):
            rows.extend(pixel((i + .5) / size, (j + .5) / size))
    header = struct.pack(">2I5B", size, size, 8, 6 if channels == 4 else 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 9))
                     + chunk(b"IEND", b""))
    image = bpy.data.images.load(str(path))
    if data:
        image.colorspace_settings.name = "Non-Color"
    return image


def mask(u, v):
    # A clipped outline, a circular aperture and two slots are all visible
    # directly, on the shadow receiver and upside down in the mirror.
    x, y = abs(u - .5), abs(v - .5)
    radius = hypot(x, y)
    solid = x + y < .83 and radius > .21 and not (.315 < y < .402 and x < .27)
    line = .24 < radius < .266 or .75 < x + y < .774
    rgb = (234, 200, 128) if line else (38, 64, 113)
    return (*rgb, 255 if solid else 0)


def ridges(u, v):
    x, y = .35 * sin(12 * pi * u), .2 * cos(12 * pi * v)
    return tuple(round(127.5 * (1 + n)) for n in (x, y, sqrt(1 - x*x - y*y)))


def material(name, base, normal, orm, *, cutout=False, emission=None):
    mat = bpy.data.materials.new("m." + name)
    mat.use_backface_culling = not cutout
    nodes, connect = mat.node_tree.nodes, mat.node_tree.links.new
    shader = nodes["Principled BSDF"].inputs

    def tex(image):
        node = nodes.new("ShaderNodeTexImage")
        node.image = image
        return node.outputs

    color = tex(base)
    connect(color["Color"], shader["Base Color"])
    if cutout:
        test = nodes.new("ShaderNodeMath")
        test.operation = "GREATER_THAN"
        test.inputs[1].default_value = .5
        connect(color["Alpha"], test.inputs[0])
        connect(test.outputs[0], shader["Alpha"])
    bump = nodes.new("ShaderNodeNormalMap")
    connect(tex(normal)["Color"], bump.inputs["Color"])
    connect(bump.outputs[0], shader["Normal"])
    split = nodes.new("ShaderNodeSeparateColor")
    connect(tex(orm)["Color"], split.inputs[0])
    connect(split.outputs["Green"], shader["Roughness"])
    connect(split.outputs["Blue"], shader["Metallic"])
    occlusion = nodes.new("ShaderNodeGroup")
    occlusion.node_tree = bpy.data.node_groups["glTF Material Output"]
    connect(split.outputs["Red"], occlusion.inputs["Occlusion"])
    if emission:
        connect(tex(emission)["Color"], shader["Emission Color"])
        shader["Emission Strength"].default_value = 3
    return mat


def box(name, pos, size, mat=None):
    bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    if mat:
        obj.data.materials.append(mat)
    return obj


def export(name, folder=OUT):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (name + ".glb")
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", export_yup=True,
                              export_tangents=True, export_vertex_color="ACTIVE", export_cameras=False,
                              export_attributes=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    raw = path.read_bytes()
    doc = json.loads(raw[20:20 + struct.unpack_from("<I", raw, 12)[0]])
    for mat in doc["materials"]:
        pbr = mat["pbrMetallicRoughness"]
        assert "baseColorTexture" in pbr and "normalTexture" in mat
        assert mat["occlusionTexture"]["index"] == pbr["metallicRoughnessTexture"]["index"]
    if name == "card":
        assert doc["materials"][0]["alphaMode"] == "MASK" and doc["materials"][0]["doubleSided"]
        assert "_WIND" in doc["meshes"][0]["primitives"][0]["attributes"]
    if name == "beacon":
        assert any("emissiveTexture" in m for m in doc["materials"])


def geometry(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    flat = png(folder, "flat", 8, lambda u, v: (128, 128, 255), True)
    matte = png(folder, "matte", 16, lambda u, v: (255, 222, 0), True)
    tile = png(folder, "tile", 128, lambda u, v: (166, 154, 135) if (int(40*u) + int(40*v)) % 2
               else (184, 173, 157))
    floor = material("floor", tile, flat, matte)
    box("Deck", (0, 0, -.1), (24, 21, .2), floor)
    box("col.deck", (0, 0, -.1), (24, 21, .2))
    export("floor")

    silver = png(folder, "silver", 16, lambda u, v: (246, 250, 255))
    polish = png(folder, "polish", 8, lambda u, v: (255, 9, 255), True)
    box("Mirror", (0, 0, .012), (3.35, 3.7, .024), material("silver", silver, flat, polish))
    export("mirror")

    bpy.ops.mesh.primitive_plane_add(size=2.1, location=(0, 0, 1.05), rotation=(pi/2, 0, 0))
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    card = bpy.context.object
    card.name = "Card"
    card.data.materials.append(material("stencil", png(folder, "stencil", 256, mask), flat, matte, cutout=True))
    wind = card.data.attributes.new(name="_WIND", type="FLOAT2", domain="POINT")
    for vertex, entry in zip(card.data.vertices, wind.data):
        entry.vector = (float(vertex.co.z > 0), .25)
    export("card")

    bump = png(folder, "ribbed", 64, ridges, True)
    enamel = png(folder, "enamel", 32, lambda u, v: (136, 71, 39) if v < .75 else (163, 93, 44))
    orm = png(folder, "enamel-orm", 64, lambda u, v: (200 + int(54 * u), 100 + int(58 * v), 52), True)
    light = png(folder, "glow", 32, lambda u, v: (255, 164, 38) if int(u*32) % 4 else (56, 29, 4))
    box("Block", (0, 0, .65), (.72, .72, 1.3), material("enamel", enamel, bump, orm))
    box("Cap", (0, 0, 1.43), (.74, .74, .26), material("lens", silver, flat, matte, emission=light))
    box("col.beacon", (0, 0, .78), (.74, .74, 1.56))
    export("beacon")


def camera(name, eye, target, fov):
    x, y, z = (a - b for a, b in zip(target, eye))
    q = Quaternion((0, 1, 0), atan2(-x, -z)) @ Quaternion((1, 0, 0), atan2(y, hypot(x, z)))
    return dict(name=name, position=eye, rotation=[q.x, q.y, q.z, q.w], vertical_fov_degrees=fov)


def place(asset, x=0, z=0, angle=0, height=1, y=0):
    return dict(asset=asset, position=[x, y, z], rotation=[0, sin(angle/2), 0, cos(angle/2)], scale=[1, height, 1])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT.parent) as folder:
        geometry(Path(folder))
    scene = dict(
        name="fixture", assets={a: a + ".glb" for a in ("floor", "card", "mirror", "beacon")},
        placements=[place("floor"), place("card", -1.5, y=.9), place("mirror", -1, 1.88),
                    place("beacon", -8.2, 3.15, .15, .55), place("beacon", -4.45, 5.5, .7, 1.05),
                    place("beacon", 6.25, .1, -.4, 1.5), place("beacon", 4.9, 3.7, .3, .8)],
        cameras=[camera("wide", [1.05, 8.6, 13.5], [-.5, .55, 1.6], 45),
                 camera("cutout", [.25, 4.3, 6.5], [.05, .7, .05], 44)],
        markers=[dict(name="player-start", position=[1, 0, 3], rotation=[0, 0, 0, 1])],
        sun=dict(hour=12, direction_to_sun=[-.82, .36, .77]))
    budget = dict(triangles=256, texture_megabytes=1, largest_texture=256)
    for suffix, data in (("scene", scene), ("budget", budget)):
        (OUT / f"fixture.{suffix}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
