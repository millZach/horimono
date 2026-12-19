# Usage: python tools/test_cook.py build/release/bin/tatara-cook tests/assets
"""Exercise the offline cooker against real, locally mutated Blender exports."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

COOKER, FIXTURES = (Path(arg).resolve() for arg in sys.argv[1:3])
del sys.argv[1:3]


def change_glb(path, edit):
    raw = path.read_bytes()
    end = 20 + struct.unpack_from("<I", raw, 12)[0]
    doc, blob = json.loads(raw[20:end]), bytearray(raw[end+8:])

    def append(chunk):
        views = doc["bufferViews"]
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(chunk)))
        blob.extend(chunk)
        blob.extend(b"\0" * (-len(blob) % 4))
        doc["buffers"][0]["byteLength"] = len(blob)
        return len(views) - 1

    edit(doc, append)
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(text) + len(blob), len(text), b"JSON")
                     + text + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def png(size):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    header = struct.pack(">2I5B", size, size, 8, 2, 0, 0, 0)
    rows = (b"\0" + b"\x80\x80\xff" * size) * size
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows))
            + chunk(b"IEND", b""))


class Cooker(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(work.cleanup)
        self.source = Path(work.name) / "source exports"
        self.out = Path(work.name) / "cooked"
        shutil.copytree(FIXTURES, self.source, ignore=shutil.ignore_patterns("characters", "anim", "world"))
        self.card = self.source / "card.glb"

    def cook(self, *errors, jobs=None, extra=()):
        args = [COOKER, *extra, self.source, self.out]
        if jobs is not None:
            args.extend(["--jobs", str(jobs)])
        result = subprocess.run(args, capture_output=True, text=True)
        if errors:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            for error in errors:
                self.assertIn(error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def update(self, suffix, **values):
        path = self.source / f"fixture.{suffix}.json"
        data = json.loads(path.read_text())
        data.update(values)
        path.write_text(json.dumps(data))

    def test_missing_texture(self):
        change_glb(self.card, lambda doc, _: doc["materials"][0].pop("normalTexture"))
        self.cook("card.glb", "Missing embedded normal texture")

    def test_non_power_of_two(self):
        change_glb(self.card, lambda doc, add: doc["images"][0].update(bufferView=add(png(6))))
        self.cook("card.glb", "power of two")

    def test_missing_marker(self):
        self.update("scene", markers=[])
        self.cook("fixture.scene.json", "player-start")

    def test_lighting_edits_and_invalid_stops(self):
        self.cook()
        scene = self.out / "fixture.scene"
        old = scene.read_bytes()
        sun = dict(hour=7.5, direction_to_sun=[.6, .45, .66], color=[1, .65, .4],
                   strength=13.2, angle_degrees=.48)
        air = dict(color=[.02, .103, .267], stops=[[0, 0], [850, .062], [9500, .65]])
        self.update("scene", exposure_stops=-.25, sun=sun, air=air)
        self.assertIn("Built 0 meshes, 0 textures", self.cook())
        self.assertNotEqual(old, scene.read_bytes())
        # Optional eye-adaptation scene fields validate cleanly without rebuilding meshes/textures.
        before_eye = scene.read_bytes()
        self.update("scene", exposure_stops=-.25, sun=sun, air=air,
                    eye_adaptation=True, eye_anchor_log2=-3.5, exposure_range_stops=[-1.0, 2.5])
        self.assertIn("Built 0 meshes, 0 textures", self.cook())
        self.assertNotEqual(before_eye, scene.read_bytes())
        self.update("scene", exposure_stops=-.25, sun=sun, air=air, eye_adaptation="yes")
        self.cook("eye_adaptation")
        for bad_anchor in ("bad", 500.0, -500.0):
            self.update("scene", exposure_stops=-.25, sun=sun, air=air, eye_adaptation=False,
                        eye_anchor_log2=bad_anchor)
            self.cook("eye_anchor_log2")
        for bad_range in ([1.0], [2.0, 1.0], ["a", 1.0], [500.0, 500.0], [-500.0, -500.0], [-1.0, 200.0]):
            self.update("scene", exposure_stops=-.25, sun=sun, air=air, eye_adaptation=False,
                        eye_anchor_log2=-3.0, exposure_range_stops=bad_range)
            self.cook("exposure_range_stops")
        self.update("scene", exposure_stops=126.0, sun=sun, air=air, eye_adaptation=False,
                    eye_anchor_log2=-3.0, exposure_range_stops=[-1.0, 4.0])
        self.cook("exposure_range_stops")
        # Raw NaN in JSON is rejected instead of producing an invalid cooked file.
        scene_json = self.source / "fixture.scene.json"
        raw_doc = json.loads(scene_json.read_text())
        raw_doc.update(exposure_stops=-.25, sun=sun, air=air, eye_adaptation=False,
                       eye_anchor_log2=-3.0, exposure_range_stops=[-1.5, 4.0])
        valid_text = json.dumps(raw_doc)
        scene_json.write_text(valid_text.replace("[-1.5, 4.0]", "[NaN, 4.0]", 1))
        self.cook("fixture.scene.json")
        scene_json.write_text(valid_text)
        for field, value in (("color", [1, -1, 1]), ("strength", -1), ("angle_degrees", 180)):
            self.update("scene", sun={**sun, field: value})
            self.cook(field)
        for stops in ([], [[1, 0], [1, .5]], [[1, 0], [0, .5]], [[2, 1.1]], [[-1, 0]]):
            self.update("scene", sun=sun, air=dict(air, stops=stops))
            self.cook("air stop")

    def test_largest_texture(self):
        self.cook()
        self.update("budget", largest_texture=128)
        self.cook("card.glb", "largest_texture")

    def test_asset_triangle_limit(self):
        self.update("budget", triangles=20)
        self.cook("beacon.glb", "triangle budget")

    def test_placements_count_toward_triangle_limit(self):
        self.update("budget", triangles=121)
        self.cook("beacon", "scene triangle budget")

    def test_mip_bytes_count_once_even_on_cache_hits(self):
        self.update("budget", texture_megabytes=124000 / 2**20)
        self.cook()
        self.update("budget", texture_megabytes=123999 / 2**20)
        self.cook("mirror.glb", "texture_megabytes")

    def test_more_than_four_weights(self):
        def weighted(doc, add):
            attrs = doc["meshes"][0]["primitives"][0]["attributes"]
            count = doc["accessors"][attrs["POSITION"]]["count"]
            for i, weights in enumerate(((.2, .2, .2, .2), (.2, 0, 0, 0))):
                view = add(struct.pack("<4f", *weights) * count)
                attrs[f"WEIGHTS_{i}"] = len(doc["accessors"])
                doc["accessors"].append(dict(bufferView=view, componentType=5126, count=count, type="VEC4"))
        change_glb(self.card, weighted)
        self.cook("card.glb", "More than four weights on vertex 0")

    def test_blending_rejected(self):
        change_glb(self.card, lambda doc, _: doc["materials"][0].update(alphaMode="BLEND"))
        self.cook("card.glb", "Alpha blending")

    def character(self):
        for folder in ("characters", "anim"):
            shutil.copytree(FIXTURES / folder, self.source / folder)
        return self.source / "characters/figure/export/figure.glb"

    def test_art_tree_and_animation_cache(self):
        self.character()
        shutil.copytree(FIXTURES / "world", self.source / "world")
        self.assertIn("11 clips", self.cook())
        self.assertTrue((self.out / "playground.scene").exists())
        self.assertTrue((self.out / "figure.rig").exists())
        self.assertEqual(len(list((self.out / "figure").glob("*.clip"))), 11)
        self.assertIn("Built 0 meshes, 0 textures, 0 clips", self.cook())
        path = self.out / "figure/walk.clip"
        path.write_bytes(path.read_bytes()[:15])
        self.assertIn("Built 0 meshes, 0 textures, 1 clips", self.cook())

    def test_assembled_scene_uses_nested_models_and_ignores_placement_fragments(self):
        shutil.copytree(FIXTURES / "world", self.source / "world")
        export = self.source / "world/test/playground/export"
        (export / "group").mkdir()
        (export / "course.glb").rename(export / "group/course.glb")
        (export / "group.scene.json").write_text('{"placements":[]}')
        path = export / "playground.scene.json"
        doc = json.loads(path.read_text())
        doc["assets"]["course"] = "group/course.glb"
        path.write_text(json.dumps(doc))
        self.assertIn("playground: 1 placements", self.cook())
        doc["assets"]["course"] = "../course.glb"
        path.write_text(json.dumps(doc))
        self.cook("course", "local GLB")

    def test_missing_root(self):
        def rename(doc, _):
            next(n for n in doc["nodes"] if n["name"] == "root")["name"] = "origin"
        change_glb(self.character(), rename)
        self.cook("figure.glb", "root joint")

    def test_joint_limit(self):
        def expand(doc, add):
            skin = doc["skins"][0]
            while len(skin["joints"]) < 129:
                skin["joints"].append(len(doc["nodes"]))
                doc["nodes"].append(dict(name="extra" + str(len(doc["nodes"]))))
            matrices = doc["accessors"][skin["inverseBindMatrices"]]
            matrices.update(bufferView=add(bytes(64*129)), count=129)
        change_glb(self.character(), expand)
        self.cook("figure.glb", "128 joints")

    def test_clip_joint_mismatch(self):
        self.character()
        self.cook()
        change_glb(self.source / "anim/figure/walk.glb",
                   lambda doc, _: next(n for n in doc["nodes"] if n["name"] == "hips").update(name="wrong"))
        self.cook("walk.glb", "does not match skeleton")

    def test_clip_without_skin_must_name_each_joint_once(self):
        def duplicate(doc, _):
            next(n for n in doc["nodes"] if n["name"] == "elbow.L")["name"] = "forearm.L"

        self.character()
        path = self.source / "anim/figure/walk.glb"
        change_glb(path, lambda doc, _: doc.pop("skins"))
        self.cook()
        # A repeated sibling has a valid name, parent and total node count.
        change_glb(path, duplicate)
        self.cook("walk.glb", "Duplicate clip joint", "forearm.L")

    def test_wind_type(self):
        def change(doc, _):
            attrs = doc["meshes"][0]["primitives"][0]["attributes"]
            attrs["_WIND"] = attrs["NORMAL"]
        change_glb(self.card, change)
        self.cook("card.glb", "_WIND must have two components")

    def test_incremental(self):
        self.assertIn("Built 4 meshes, 10 textures", self.cook())
        for file in self.out.iterdir():
            os.utime(file, (1000000000, 1000000000))
        before = {file: file.stat().st_mtime_ns for file in self.out.iterdir()}
        self.card.touch()
        self.assertIn("Built 0 meshes, 0 textures", self.cook())
        self.assertEqual(before, {file: file.stat().st_mtime_ns for file in self.out.iterdir()})
        self.update("scene", sun=dict(hour=13, direction_to_sun=[0, 1, 0]))
        self.assertIn("Built 0 meshes, 0 textures", self.cook())
        self.assertEqual([p.name for p, t in before.items() if p.stat().st_mtime_ns != t], ["fixture.scene"])
        stamp = self.card.stat().st_mtime_ns
        change_glb(self.card, lambda doc, _: doc["nodes"][0].update(translation=[1, 2, 3]))
        os.utime(self.card, ns=(stamp, stamp))
        self.assertIn("Built 1 meshes, 0 textures", self.cook())
        change_glb(self.card, lambda doc, add: doc["images"][0].update(bufferView=add(png(32))))
        self.assertIn("Built 1 meshes, 1 textures", self.cook())
        self.assertTrue(all(p.stat().st_mtime_ns == t for p, t in before.items() if p.suffix != ".scene"))

    def test_parallel_cook_is_reproducible(self):
        doc = json.loads((self.source / "fixture.scene.json").read_text())
        # Identical models and distinct models sharing maps can race to
        # populate the same cache entries.
        self.update("scene", assets={**doc["assets"], "another": "beacon.glb"})
        self.assertIn("Built 4 meshes, 10 textures", self.cook(jobs=1))
        expected = {p.name: p.read_bytes() for p in self.out.iterdir()}
        shutil.rmtree(self.out)
        self.assertIn("Built 4 meshes, 10 textures", self.cook(jobs=8))
        self.assertEqual(expected, {p.name: p.read_bytes() for p in self.out.iterdir()})
        next(self.out.glob("*.bc")).write_bytes(b"partial")
        self.assertIn("1 textures", self.cook(jobs=4))
        self.assertEqual(expected, {p.name: p.read_bytes() for p in self.out.iterdir()})

    def test_jobs_needs_positive_integer(self):
        for value in (0, -1, "2.5", "a"):
            self.cook("--jobs", jobs=value)

    def test_material_contract_classification_and_mip_policy_cache(self):
        # Verify contract prefixes classify cleanly, clear eyes split into the clear
        # mesh stream, and distinct mip policies (ordinary vs MASK vs hair) never collide
        # in the texture cache even when given identical source PNG bytes.
        def read_mesh(path):
            raw = path.read_bytes()
            pos = 0
            def take(fmt):
                nonlocal pos
                sz = struct.calcsize(fmt)
                v = struct.unpack_from(fmt, raw, pos)
                pos += sz
                return v
            magic, ver = take("<2I")
            self.assertEqual(magic, 0x48534D54)
            self.assertEqual(ver, 9)
            tex_n = take("<I")[0]
            texs = [take("<2Q2I") for _ in range(tex_n)]
            mat_n = take("<I")[0]
            mats = [raw[pos + i * 96:pos + (i + 1) * 96] for i in range(mat_n)]
            pos += mat_n * 96
            name_n = take("<I")[0]
            names = []
            for _ in range(name_n):
                n = take("<I")[0]
                names.append(raw[pos:pos + n].decode())
                pos += n
            counts = []
            for _ in range(3):  # solid, masked, clear
                vn = take("<I")[0]; pos += vn * 64
                in_ = take("<I")[0]; pos += in_ * 4
                sn = take("<I")[0]; pos += sn * 20
                en = take("<I")[0]; pos += en * 36
                counts.append(in_ // 3)
            return texs, mats, names, counts

        # 1. Hair scalp vs foliage MASK vs ordinary using identical PNG bytes -> 3 distinct albedo keys.
        beacon = self.source / "beacon.glb"
        change_glb(self.card, lambda doc, _: doc["materials"][0].update(name="m.hair-scalp"))
        self.cook()
        meshes = {p.name: read_mesh(p) for p in self.out.glob("*.mesh")}
        hair_mesh = next(v for v in meshes.values() if "m.hair-scalp" in v[2])
        hair_flags = struct.unpack_from("<I", hair_mesh[1][0], 80)[0]
        self.assertEqual(hair_flags & 15, 6)   # SurfaceKind::hair
        self.assertTrue(hair_flags & 16)       # MaterialFlag::stochasticAlpha
        hair_albedo_key = hair_mesh[0][struct.unpack_from("<I", hair_mesh[1][0], 32)[0]][:2]

        # Rename same card to m.hair-brow -> deterministic hairShort with hairCoverage (never maskCoverage inflation).
        change_glb(self.card, lambda doc, _: doc["materials"][0].update(name="m.hair-brow"))
        self.cook()
        meshes2 = {p.name: read_mesh(p) for p in self.out.glob("*.mesh")}
        brow_mesh = next(v for v in meshes2.values() if "m.hair-brow" in v[2])
        brow_flags = struct.unpack_from("<I", brow_mesh[1][0], 80)[0]
        self.assertEqual(brow_flags & 15, 7)   # SurfaceKind::hairShort
        self.assertFalse(brow_flags & 16)      # deterministic alpha (no stochasticAlpha)
        brow_albedo_key = brow_mesh[0][struct.unpack_from("<I", brow_mesh[1][0], 32)[0]][:2]
        self.assertEqual(hair_albedo_key, brow_albedo_key)

        # Rename same card to ordinary foliage MASK -> maskCoverage key, distinct from hairCoverage.
        change_glb(self.card, lambda doc, _: doc["materials"][0].update(name="m.foliage-leaf"))
        self.cook()
        meshes_fol = {p.name: read_mesh(p) for p in self.out.glob("*.mesh")}
        fol_mesh = next(v for v in meshes_fol.values() if "m.foliage-leaf" in v[2])
        fol_albedo_key = fol_mesh[0][struct.unpack_from("<I", fol_mesh[1][0], 32)[0]][:2]
        self.assertNotEqual(hair_albedo_key, fol_albedo_key)

        # 2. Clear cornea routes its triangles to clear mesh while keeping beacon's opaque m.lens (12 tris) in solid.
        change_glb(beacon, lambda doc, _: doc["materials"][0].update(name="m.eye-cornea"))
        self.cook()
        meshes3 = {p.name: read_mesh(p) for p in self.out.glob("*.mesh")}
        cornea = next(v for v in meshes3.values() if "m.eye-cornea" in v[2])
        self.assertEqual(cornea[3][0], 12)
        self.assertEqual(cornea[3][1], 0)
        self.assertGreater(cornea[3][2], 0)
        cornea_flags = struct.unpack_from("<I", cornea[1][0], 80)[0]
        self.assertEqual(cornea_flags & 15, 4) # SurfaceKind::eyeCornea
        self.assertTrue(cornea_flags & 128)    # MaterialFlag::clearLayer

        # 3. Skin, cloth and unknown m.* names classify accurately.
        for mat_name, expected_kind in (("m.skin-head", 1), ("m.skin-body", 2),
                                        ("m.eye-white", 3), ("m.cloth-gi", 8),
                                        ("m.plaster-wall", 0)):
            change_glb(beacon, lambda doc, _: doc["materials"][0].update(name=mat_name))
            self.cook()
            cur = {p.name: read_mesh(p) for p in self.out.glob("*.mesh")}
            found = next(v for v in cur.values() if mat_name in v[2])
            flags = struct.unpack_from("<I", found[1][0], 80)[0]
            self.assertEqual(flags & 15, expected_kind, mat_name)

    @staticmethod
    def read_cooked_vertices(mesh_path):
        raw = mesh_path.read_bytes()
        off = 0
        magic, _version = struct.unpack_from("<2I", raw, off)
        assert magic == 0x48534D54
        off += 8
        tex_n, = struct.unpack_from("<I", raw, off); off += 4 + tex_n * 24
        mat_n, = struct.unpack_from("<I", raw, off); off += 4 + mat_n * 96
        name_n, = struct.unpack_from("<I", raw, off); off += 4
        for _ in range(name_n):
            slen, = struct.unpack_from("<I", raw, off); off += 4 + slen
        vertices = []
        for _ in range(3):  # solid, masked, clear
            vn, = struct.unpack_from("<I", raw, off); off += 4
            for _ in range(vn):
                px, py, pz, _m, nx, ny, nz, _t, tx, ty, tz, tw, u, v, _wx, _wy = struct.unpack_from("<3fI3fI4f2f2f", raw, off)
                vertices.append(((px, py, pz), (nx, ny, nz), (tx, ty, tz, tw), (u, v)))
                off += 64
            in_n, = struct.unpack_from("<I", raw, off); off += 4 + in_n * 4
            inf_n, = struct.unpack_from("<I", raw, off); off += 4 + inf_n * 20
            em_n, = struct.unpack_from("<I", raw, off); off += 4 + em_n * 36
        return vertices

    def set_attribute(self, path, name, values, fmt, acc_type):
        def edit(doc, add):
            attrs = doc["meshes"][0]["primitives"][0]["attributes"]
            view = add(b"".join(struct.pack(fmt, *v) for v in values))
            attrs[name] = len(doc["accessors"])
            doc["accessors"].append(dict(bufferView=view, componentType=5126, count=len(values), type=acc_type))
        change_glb(path, edit)

    def assert_valid_basis(self, vertices):
        self.assertTrue(vertices)
        for _pos, n, t, _uv in vertices:
            self.assertTrue(all(math.isfinite(c) for c in n + t))
            nlen = math.sqrt(sum(c * c for c in n))
            tlen = math.sqrt(t[0] ** 2 + t[1] ** 2 + t[2] ** 2)
            self.assertAlmostEqual(nlen, 1.0, places=4)
            self.assertAlmostEqual(tlen, 1.0, places=4)
            self.assertAlmostEqual(sum(a * b for a, b in zip(n, t[:3])), 0.0, places=4)
            self.assertIn(t[3], (-1.0, 1.0))

    def test_zero_tangent_repaired(self):
        self.cook()
        before = set(self.out.glob("*.mesh"))
        self.set_attribute(self.card, "TANGENT", [(0.0, 0.0, 0.0, 1.0)] * 4, "<4f", "VEC4")
        out = self.cook()
        self.assertIn("card.glb", out)
        self.assertIn("Plane", out)
        self.assertIn("4", out)
        added = list(set(self.out.glob("*.mesh")) - before)
        self.assertEqual(len(added), 1)
        verts = self.read_cooked_vertices(added[0])
        self.assert_valid_basis(verts)
        # Card lies in the XY plane with U along +X; UV-derived tangent must point along +X.
        for _pos, _n, t, _uv in verts:
            self.assertGreater(abs(t[0]), 0.99)

    def test_parallel_tangent_repaired(self):
        self.cook()
        before = set(self.out.glob("*.mesh"))
        # Card normals are along +Z (0, 0, 1).
        self.set_attribute(self.card, "TANGENT", [(0.0, 0.0, 1.0, 1.0)] * 4, "<4f", "VEC4")
        out = self.cook()
        self.assertIn("card.glb", out)
        self.assertIn("Plane", out)
        self.assertIn("4", out)
        added = list(set(self.out.glob("*.mesh")) - before)
        self.assertEqual(len(added), 1)
        self.assert_valid_basis(self.read_cooked_vertices(added[0]))

    def test_non_finite_tangent_repaired(self):
        self.cook()
        before = set(self.out.glob("*.mesh"))
        nan, inf = float("nan"), float("inf")
        self.set_attribute(self.card, "TANGENT",
                           [(nan, 0.0, 0.0, 1.0), (inf, 0.0, 0.0, 1.0), (1.0, 0.0, 0.0, nan), (1.0, 0.0, 0.0, 0.0)],
                           "<4f", "VEC4")
        out = self.cook()
        self.assertIn("card.glb", out)
        self.assertIn("Plane", out)
        self.assertIn("4", out)
        added = list(set(self.out.glob("*.mesh")) - before)
        self.assertEqual(len(added), 1)
        self.assert_valid_basis(self.read_cooked_vertices(added[0]))

    def test_degenerate_uv_tangent_falls_back_to_perpendicular(self):
        self.cook()
        before = set(self.out.glob("*.mesh"))
        self.set_attribute(self.card, "TANGENT", [(0.0, 0.0, 0.0, 1.0)] * 4, "<4f", "VEC4")
        self.set_attribute(self.card, "TEXCOORD_0", [(0.5, 0.5)] * 4, "<2f", "VEC2")
        out = self.cook()
        self.assertIn("card.glb", out)
        self.assertIn("Plane", out)
        added = list(set(self.out.glob("*.mesh")) - before)
        self.assertEqual(len(added), 1)
        self.assert_valid_basis(self.read_cooked_vertices(added[0]))

    def test_invalid_normals_rejected(self):
        self.set_attribute(self.card, "NORMAL",
                           [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0)],
                           "<3f", "VEC3")
        self.cook("card.glb", "Plane", "2", "normal")
        self.set_attribute(self.card, "NORMAL",
                           [(float("nan"), 0.0, 1.0), (0.0, float("inf"), 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0)],
                           "<3f", "VEC3")
        self.cook("card.glb", "Plane", "2", "normal")

    def test_non_finite_positions_and_uvs_rejected(self):
        self.set_attribute(self.card, "TEXCOORD_0",
                           [(float("nan"), 0.0), (float("inf"), 0.0), (1.0, 0.0), (1.0, 1.0)],
                           "<2f", "VEC2")
        self.cook("card.glb", "Plane", "2", "UV")
        self.set_attribute(self.card, "POSITION",
                           [(float("nan"), 0.0, 0.0), (0.0, float("inf"), 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)],
                           "<3f", "VEC3")
        self.cook("card.glb", "Plane", "2", "position")

    def test_texture_quality_flags_isolate_cache(self):
        # Use a tiny 16x16 albedo so full BC7 finishes in milliseconds.
        change_glb(self.card, lambda doc, add: doc["images"][0].update(bufferView=add(png(16))))
        self.cook(extra=("--quick",))
        quick_bc = set(self.out.glob("*.bc"))
        quick_mesh = set(self.out.glob("*.mesh"))
        out = self.cook(extra=("--high",))
        self.assertNotIn("Built 0 meshes, 0 textures", out)
        self.assertGreater(len(set(self.out.glob("*.bc")) - quick_bc), 0)
        self.assertGreater(len(set(self.out.glob("*.mesh")) - quick_mesh), 0)
        # Switching back to --quick hits the original cache with zero rebuilds.
        self.assertIn("Built 0 meshes, 0 textures", self.cook(extra=("--quick",)))

    def test_character_cameras_and_assembled_glb_precedence(self):
        fig = self.character()
        export = fig.parent
        cam_path = export / "figure.cameras.json"
        # Public test figure now ships with figure.cameras.json; verify it cooks cleanly first.
        out_default = self.cook()
        self.assertIn("figure: 26 joints, 1 meshes, 11 clips, 4 cameras", out_default)

        # Missing <character>.cameras.json is valid for rigs without reference views.
        cam_path.unlink()
        out = self.cook()
        self.assertIn("figure: 26 joints, 1 meshes, 11 clips", out)
        self.assertNotIn("cameras", out)

        # Stray partial GLB beside <character>.glb is ignored and logged when assembled <character>.glb exists.
        shutil.copyfile(fig, export / "figure-base.glb")
        out = self.cook()
        self.assertIn("figure: 26 joints, 1 meshes, 11 clips", out)
        self.assertIn("figure: ignoring figure-base.glb because figure.glb exists", out)

        # Valid <character>.cameras.json cooks cleanly with zero mesh/texture/clip rebuilds.
        rig_path = self.out / "figure.rig"
        before_rig = rig_path.read_bytes()
        valid = {
            "poses": {
                "portrait": {
                    "head": {"rotation": [0.0, 0.0871557, 0.0, 0.9961947]}
                }
            },
            "cameras": [
                {
                    "name": "ref-face",
                    "position": [0.0, 1.56, 1.0],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "vertical_fov_degrees": 24.0,
                    "pose": "portrait",
                    "hour": 10.5,
                    "light_azimuth_degrees": 38.0,
                    "exposure_stops": 1.9,
                },
                {
                    "name": "ref-front",
                    "position": [0.0, 0.87, 9.0],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "vertical_fov_degrees": 11.4,
                },
            ],
        }
        cam_path.write_text(json.dumps(valid))
        out = self.cook()
        self.assertIn("2 cameras", out)
        self.assertIn("Built 0 meshes, 0 textures, 0 clips", out)
        self.assertNotEqual(before_rig, rig_path.read_bytes())

        # Invalid joint, pose, duplicate name, FOV, or hour fails naming the camera file.
        for bad_doc, needle in (
            ({**valid, "poses": {"portrait": {"no_such_joint": {"rotation": [0, 0, 0, 1]}}}}, "no_such_joint"),
            ({**valid, "cameras": [{**valid["cameras"][0], "pose": "missing"}]}, "Unknown pose"),
            ({**valid, "cameras": [valid["cameras"][0], valid["cameras"][0]]}, "Duplicate camera"),
            ({**valid, "cameras": [{**valid["cameras"][0], "vertical_fov_degrees": 0.0}]}, "field of view"),
            ({**valid, "cameras": [{**valid["cameras"][0], "hour": 25.0}]}, "hour"),
            ({**valid, "cameras": [{**valid["cameras"][0], "exposure_stops": "bright"}]}, "exposure_stops"),
        ):
            cam_path.write_text(json.dumps(bad_doc))
            self.cook("figure.cameras.json", needle)

    @staticmethod
    def set_figure_mesh_nodes(glb_path, mesh_specs):
        """Replace figure.glb's drawable nodes with one skinned glTF mesh node per (mesh_name, [(mat_name, alpha_mode)])."""
        def edit(doc, _):
            base_mat = json.loads(json.dumps(doc["materials"][0]))
            base_prim = json.loads(json.dumps(doc["meshes"][0]["primitives"][0]))
            old_mesh_nodes = {i for i, n in enumerate(doc["nodes"]) if "mesh" in n}
            skin_idx = next(doc["nodes"][i]["skin"] for i in old_mesh_nodes if "skin" in doc["nodes"][i])
            parent_node = next(
                n for n in doc["nodes"]
                if any(c in old_mesh_nodes for c in n.get("children", ()))
            )
            parent_node["children"] = [c for c in parent_node["children"] if c not in old_mesh_nodes]
            for i in old_mesh_nodes:
                doc["nodes"][i].pop("mesh", None)
                doc["nodes"][i].pop("skin", None)
            doc["materials"] = []
            doc["meshes"] = []
            mat_ids = {}
            for mesh_name, mat_specs in mesh_specs:
                prims = []
                for mat_name, alpha_mode in mat_specs:
                    key = (mat_name, alpha_mode)
                    if key not in mat_ids:
                        mat = json.loads(json.dumps(base_mat))
                        mat["name"] = mat_name
                        if alpha_mode == "MASK":
                            mat["alphaMode"] = "MASK"
                            mat["alphaCutoff"] = 0.5
                            mat["doubleSided"] = True
                        else:
                            mat.pop("alphaMode", None)
                            mat.pop("alphaCutoff", None)
                            mat.pop("doubleSided", None)
                        mat_ids[key] = len(doc["materials"])
                        doc["materials"].append(mat)
                    prim = json.loads(json.dumps(base_prim))
                    prim["material"] = mat_ids[key]
                    prims.append(prim)
                mesh_idx = len(doc["meshes"])
                doc["meshes"].append(dict(name=mesh_name, primitives=prims))
                node_idx = len(doc["nodes"])
                doc["nodes"].append(dict(name=mesh_name, mesh=mesh_idx, skin=skin_idx))
                parent_node["children"].append(node_idx)
        change_glb(glb_path, edit)

    @staticmethod
    def set_figure_materials(glb_path, specs):
        """Clone figure.glb's skinned primitive into one glTF mesh with one primitive per (material_name, alpha_mode)."""
        Cooker.set_figure_mesh_nodes(glb_path, [("Sphere", specs)])

    @staticmethod
    def write_minimal_groom(export_dir, character="figure", fallback_part=None, proxy=None,
                            fallback_material_prefix="m.hair-"):
        guides, pts = 4, 4
        bin_name = f"{character}-groom.bin"
        buf = bytearray(struct.pack("<4s5I", b"TGRS", 1, guides, pts, 0, 16))
        for g in range(guides):
            buf.extend(struct.pack("<2I8f", 0, 0, 5.0, 3e-4, 0.6, 4e-5, 1.4e-5, 0.0, 0.0, 0.0))
        for g in range(guides):
            for k in range(pts):
                buf.extend(struct.pack("<3f", 0.005 * g, 0.01 * k, 0.02))
        (export_dir / bin_name).write_bytes(buf)
        doc = {
            "version": 1,
            "buffer": bin_name,
            "root_joint": "head",
            "tie_joint": "head",
            "fallback_part": fallback_part,
            "fallback_material_prefix": fallback_material_prefix,
            "proxy": proxy,
            "guide_count": guides,
            "guide_points_per_strand": pts,
            "strand_count": 0,
            "strand_points_per_strand": 16,
        }
        (export_dir / f"{character}-groom.json").write_text(json.dumps(doc, indent=2))

    def read_groom_fallback_mesh_index(self, groom_path):
        raw = groom_path.read_bytes()
        magic, ver, _skel_key, _root_j, _tie_j, fb_idx = struct.unpack_from("<2IQ3I", raw, 0)
        self.assertEqual(magic, 0x4D524754)
        self.assertEqual(ver, 1)
        return fb_idx

    def read_rig_mesh_stats(self, rig_path):
        """Return ordered (stream_name, used_material_names, vertex_count, index_count) matching loadRig()."""
        raw = rig_path.read_bytes()
        magic, ver, model_n = struct.unpack_from("<3I", raw, 0)
        self.assertEqual(magic, 0x47495254)
        self.assertEqual(ver, 9)
        slots = []
        off = 12
        for _ in range(model_n):
            hi, lo = struct.unpack_from("<2Q", raw, off)
            off += 16
            mesh_raw = (self.out / f"{hi:016x}{lo:016x}.mesh").read_bytes()
            mpos = 8
            tex_n, = struct.unpack_from("<I", mesh_raw, mpos); mpos += 4 + tex_n * 24
            mat_n, = struct.unpack_from("<I", mesh_raw, mpos); mpos += 4 + mat_n * 96
            name_n, = struct.unpack_from("<I", mesh_raw, mpos); mpos += 4
            names = []
            for _ in range(name_n):
                slen, = struct.unpack_from("<I", mesh_raw, mpos); mpos += 4
                names.append(mesh_raw[mpos:mpos + slen].decode())
                mpos += slen
            for stream in ("solid", "masked", "clear"):
                vn, = struct.unpack_from("<I", mesh_raw, mpos); mpos += 4
                used = set()
                for vi in range(vn):
                    mat_idx, = struct.unpack_from("<I", mesh_raw, mpos + vi * 64 + 12)
                    used.add(names[mat_idx])
                mpos += vn * 64
                in_n, = struct.unpack_from("<I", mesh_raw, mpos); mpos += 4 + in_n * 4
                inf_n, = struct.unpack_from("<I", mesh_raw, mpos); mpos += 4 + inf_n * 20
                em_n, = struct.unpack_from("<I", mesh_raw, mpos); mpos += 4 + em_n * 36
                if in_n > 0:
                    slots.append((stream, sorted(used), vn, in_n))
        return slots

    def read_rig_mesh_slots(self, rig_path):
        """Return ordered (stream_name, used_material_names) matching loadRig()."""
        return [(s, mats) for s, mats, _, _ in self.read_rig_mesh_stats(rig_path)]

    def test_assembled_character_with_fallback_part_and_clear_mesh(self):
        fig = self.character()
        export = fig.parent
        # Assembled character holds brows (m.hair-brow), opaque tie (m.hair-tie), and clear cornea,
        # while hair cards (m.hair-scalp) live in a separate fallback_part GLB.
        hair = export / "figure-hair.glb"
        shutil.copyfile(fig, hair)
        shutil.copyfile(fig, export / "figure-base.glb")
        self.set_figure_materials(fig, [
            ("m.skin-head", "OPAQUE"),
            ("m.hair-brow", "MASK"),
            ("m.hair-tie", "OPAQUE"),
            ("m.eye-cornea", "OPAQUE"),
        ])
        self.set_figure_materials(hair, [("m.hair-scalp", "MASK")])
        self.write_minimal_groom(export, fallback_part="figure-hair.glb")

        out = self.cook()
        self.assertIn("figure: 26 joints, 2 meshes", out)
        self.assertIn("figure: ignoring figure-base.glb because figure.glb exists", out)
        self.assertNotIn("ignoring figure-hair.glb", out)
        fb_idx = self.read_groom_fallback_mesh_index(self.out / "figure.groom")
        slots = self.read_rig_mesh_slots(self.out / "figure.rig")
        self.assertEqual(slots[fb_idx], ("masked", ["m.hair-scalp"]))

        # Also test sort order where fallback_part sorts AFTER figure.glb (verifies clear mesh indexing).
        hair_after = export / "figure_hair.glb"
        hair.rename(hair_after)
        self.write_minimal_groom(export, fallback_part="figure_hair.glb")
        out2 = self.cook()
        self.assertIn("figure: 26 joints, 2 meshes", out2)
        self.assertNotIn("ignoring figure_hair.glb", out2)
        fb_idx2 = self.read_groom_fallback_mesh_index(self.out / "figure.groom")
        slots2 = self.read_rig_mesh_slots(self.out / "figure.rig")
        self.assertEqual(fb_idx2, 3)  # solid=0, masked=1, clear=2 on figure.glb -> fallback_part at 3
        self.assertEqual(slots2[fb_idx2], ("masked", ["m.hair-scalp"]))

    def test_assembled_character_with_duplicate_hair_cards_and_fallback_part_refuses(self):
        fig = self.character()
        export = fig.parent
        hair = export / "figure-hair.glb"
        shutil.copyfile(fig, hair)
        self.set_figure_materials(fig, [
            ("m.skin-head", "OPAQUE"),
            ("m.hair-scalp", "MASK"),
        ])
        self.set_figure_materials(hair, [("m.hair-scalp", "MASK")])
        self.write_minimal_groom(export, fallback_part="figure-hair.glb")
        self.cook("drawn twice", "figure.glb", "figure-hair.glb")

    def test_assembled_character_without_fallback_part_requires_exclusive_hair_mesh(self):
        fig = self.character()
        export = fig.parent
        self.write_minimal_groom(export, fallback_part=None)

        # Mixed glTF mesh with m.hair-brow alongside m.hair-scalp falls back to unsplit cook and refuses with stream rule.
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("HairAndBrows", [("m.hair-scalp", "MASK"), ("m.hair-brow", "MASK")]),
        ])
        self.cook("figure.glb", "m.hair-brow", "fallbackMeshIndex", "only hair cards",
                  "glTF mesh of their own in the same file")

        # Mixed glTF mesh with non-m.hair lash material alongside m.hair-scalp must also refuse.
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("HairAndLash", [("m.hair-scalp", "MASK"), ("m.lash", "MASK")]),
        ])
        self.cook("figure.glb", "m.lash", "fallbackMeshIndex", "only hair cards",
                  "glTF mesh of their own in the same file")

        # Separate cards-only glTF mesh beside brows and body splits cleanly into its own hair-card mesh.
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
            ("Hair", [("m.hair-scalp", "MASK")]),
        ])
        self.cook()
        fb_idx = self.read_groom_fallback_mesh_index(self.out / "figure.groom")
        slots = self.read_rig_mesh_slots(self.out / "figure.rig")
        self.assertEqual(slots, [
            ("solid", ["m.skin-head"]),
            ("masked", ["m.hair-brow"]),
            ("masked", ["m.hair-scalp"]),
        ])
        self.assertEqual(fb_idx, 2)

    def test_sim_inputs_beside_assembled_character_not_drawn_or_ignored(self):
        fig = self.character()
        export = fig.parent
        # Unskinned card.glb would fail character skinning if mistakenly loaded as a drawn part.
        shutil.copyfile(self.card, export / "figure-hair-proxy.glb")
        shutil.copyfile(self.card, export / "custom-proxy.glb")
        shutil.copyfile(fig, export / "figure-base.glb")
        self.write_minimal_groom(export, fallback_part=None, proxy="custom-proxy.glb")

        out = self.cook()
        self.assertIn("figure: 26 joints, 1 meshes", out)
        self.assertIn("figure: ignoring figure-base.glb because figure.glb exists", out)
        self.assertNotIn("figure-hair-proxy.glb", out)
        self.assertNotIn("custom-proxy.glb", out)

    def test_m1_non_card_hair_exclusion_prefix_and_suffix(self):
        fig = self.character()
        export = fig.parent
        # Non-default prefix ("m.hair" and "m.") must still exclude m.hair-brow and m.hair-tie.
        self.set_figure_materials(fig, [
            ("m.skin-head", "OPAQUE"),
            ("m.hair-scalp", "MASK"),
            ("m.hair-brow", "MASK"),
        ])
        for prefix in ("m.hair", "m."):
            self.write_minimal_groom(export, fallback_part=None, fallback_material_prefix=prefix)
            self.cook("figure.glb", "m.hair-brow", "fallbackMeshIndex", "only hair cards")

        # Assembled file with only m.hair-brow + m.hair-tie alongside fallback_part must succeed under non-default prefix.
        hair = export / "figure-hair.glb"
        shutil.copyfile(fig, hair)
        self.set_figure_materials(fig, [
            ("m.skin-head", "OPAQUE"),
            ("m.hair-brow", "MASK"),
            ("m.hair-tie", "OPAQUE"),
        ])
        self.set_figure_materials(hair, [("m.hair-scalp", "MASK")])
        self.write_minimal_groom(export, fallback_part="figure-hair.glb", fallback_material_prefix="m.hair")
        self.cook()
        hair.unlink()

        # Whole-word non-card exclusions (including Blender ".001" and "-left" suffixes) stay excluded.
        for non_card in ("m.hair-brow.001", "m.hair-brows", "m.hair-lash", "m.hair-lash-left",
                         "m.hair-lashes", "m.hair-tie.001", "m.hair-ties"):
            self.set_figure_mesh_nodes(fig, [
                ("Body", [("m.skin-head", "OPAQUE")]),
                ("HairMix", [("m.hair-scalp", "MASK"), (non_card, "MASK")]),
            ])
            self.write_minimal_groom(export, fallback_part=None, fallback_material_prefix="m.hair-")
            self.cook("figure.glb", non_card, "fallbackMeshIndex", "only hair cards")

        # Whole-word check must NOT swallow real hair-card names starting with "brow" or "tie".
        for real_card in ("m.hair-brown", "m.hair-browncards", "m.hair-tied-back"):
            # 1. Cards-only glTF mesh in assembled figure.glb -> split and recorded in fallbackMeshIndex.
            self.set_figure_mesh_nodes(fig, [
                ("Body", [("m.skin-head", "OPAQUE")]),
                ("Hair", [(real_card, "MASK")]),
            ])
            self.write_minimal_groom(export, fallback_part=None, fallback_material_prefix="m.hair-")
            out = self.cook()
            self.assertNotIn("no hair-card fallback", out)
            fb_idx = self.read_groom_fallback_mesh_index(self.out / "figure.groom")
            slots = self.read_rig_mesh_slots(self.out / "figure.rig")
            self.assertEqual(slots[fb_idx], ("masked", [real_card]))

            # 2. Alone in fallback_part beside figure.glb -> accepted as hair cards.
            shutil.copyfile(fig, hair)
            self.set_figure_materials(fig, [("m.skin-head", "OPAQUE")])
            self.set_figure_materials(hair, [(real_card, "MASK")])
            self.write_minimal_groom(export, fallback_part="figure-hair.glb", fallback_material_prefix="m.hair-")
            self.cook()

            # 3. Left in figure.glb while figure-hair.glb holds cards -> refused as drawn twice.
            self.set_figure_materials(fig, [
                ("m.skin-head", "OPAQUE"),
                (real_card, "MASK"),
            ])
            self.set_figure_materials(hair, [("m.hair-scalp", "MASK")])
            self.cook("drawn twice", "figure.glb", "figure-hair.glb", real_card)
            hair.unlink()

    def test_m2_fallback_part_exclusive_mesh_and_duplicate_hair_materials(self):
        fig = self.character()
        export = fig.parent
        hair = export / "figure-hair.glb"
        shutil.copyfile(fig, hair)

        # Duplicate m.hair-tie in both assembled figure.glb and fallback_part must refuse naming material and both files.
        self.set_figure_materials(fig, [
            ("m.skin-head", "OPAQUE"),
            ("m.hair-brow", "MASK"),
            ("m.hair-tie", "OPAQUE"),
        ])
        self.set_figure_materials(hair, [
            ("m.hair-tie", "OPAQUE"),
            ("m.hair-scalp", "MASK"),
        ])
        self.write_minimal_groom(export, fallback_part="figure-hair.glb")
        self.cook("m.hair-tie", "figure.glb", "figure-hair.glb", "drawn twice")

        # Brows in fallback_part's masked mesh (even when absent from figure.glb) must refuse.
        self.set_figure_materials(fig, [("m.skin-head", "OPAQUE")])
        self.set_figure_materials(hair, [
            ("m.hair-scalp", "MASK"),
            ("m.hair-brow", "MASK"),
        ])
        self.write_minimal_groom(export, fallback_part="figure-hair.glb")
        self.cook("figure-hair.glb", "m.hair-brow", "fallbackMeshIndex", "only hair cards")

    def test_l2_opaque_hair_picks_solid_not_masked_brow(self):
        fig = self.character()
        export = fig.parent
        self.write_minimal_groom(export, fallback_part=None)

        # Assembled file: opaque m.hair-cards mixed with m.skin-head in one glTF mesh falls back to unsplit and refuses solid mesh.
        self.set_figure_mesh_nodes(fig, [
            ("HeadWithHair", [("m.skin-head", "OPAQUE"), ("m.hair-cards", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
        ])
        self.cook("figure.glb", "solid mesh", "m.skin-head")

        # Separate part (no assembled file): opaque m.hair-cards sharing solid mesh with m.skin-head MUST refuse (L1).
        part = export / "figure-part.glb"
        fig.rename(part)
        self.set_figure_materials(part, [
            ("m.skin-head", "OPAQUE"),
            ("m.hair-cards", "OPAQUE"),
            ("m.hair-brow", "MASK"),
        ])
        self.cook("figure-part.glb", "solid mesh", "m.skin-head", "only hair cards")

        # Separate part with opaque m.hair-cards alone in solid (plus m.hair-brow in masked) picks solid, not brows.
        self.set_figure_materials(part, [
            ("m.hair-cards", "OPAQUE"),
            ("m.hair-brow", "MASK"),
        ])
        self.cook()
        fb_idx = self.read_groom_fallback_mesh_index(self.out / "figure.groom")
        slots = self.read_rig_mesh_slots(self.out / "figure.rig")
        self.assertEqual(slots[fb_idx], ("solid", ["m.hair-cards"]))

        # Separate parts: mixed masked mesh and named fallback_part with no hair cards must also refuse (L1).
        self.set_figure_materials(part, [
            ("m.hair-scalp", "MASK"),
            ("m.hair-brow", "MASK"),
        ])
        self.cook("figure-part.glb", "m.hair-brow", "only hair cards")

        self.set_figure_materials(part, [
            ("m.skin-head", "OPAQUE"),
            ("m.hair-brow", "MASK"),
        ])
        self.write_minimal_groom(export, fallback_part="figure-part.glb")
        self.cook("figure-part.glb", "m.hair-brow", "only hair cards")

    def test_l3_empty_fallback_strings_keep_guards_and_log_no_fallback(self):
        fig = self.character()
        export = fig.parent
        # Empty fallback_part must act as null (not bypass mixed-cutout refusal).
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("HairMix", [("m.hair-scalp", "MASK"), ("m.hair-brow", "MASK")]),
        ])
        self.write_minimal_groom(export, fallback_part="", fallback_material_prefix="m.hair-")
        self.cook("figure.glb", "m.hair-brow", "fallbackMeshIndex")

        # Empty fallback_material_prefix must act as null (default "m.hair-", not bypass duplicate-card refusal).
        hair = export / "figure-hair.glb"
        shutil.copyfile(fig, hair)
        self.set_figure_materials(fig, [
            ("m.skin-head", "OPAQUE"),
            ("m.hair-scalp", "MASK"),
        ])
        self.set_figure_materials(hair, [("m.hair-scalp", "MASK")])
        self.write_minimal_groom(export, fallback_part="figure-hair.glb", fallback_material_prefix="")
        self.cook("drawn twice", "figure.glb", "figure-hair.glb")
        hair.unlink()

        # Character with no hair-card mesh cooks cleanly, records UINT32_MAX, and prints a notice.
        self.set_figure_materials(fig, [("m.skin-head", "OPAQUE")])
        self.write_minimal_groom(export, fallback_part="", fallback_material_prefix="")
        out = self.cook()
        self.assertEqual(self.read_groom_fallback_mesh_index(self.out / "figure.groom"), 0xFFFFFFFF)
        self.assertIn("no hair-card fallback", out)

    def test_l4_fallback_part_requires_exact_case(self):
        fig = self.character()
        export = fig.parent
        hair = export / "figure-hair.glb"
        shutil.copyfile(fig, hair)
        self.set_figure_materials(fig, [("m.skin-head", "OPAQUE")])
        self.set_figure_materials(hair, [("m.hair-scalp", "MASK")])
        self.write_minimal_groom(export, fallback_part="Figure-Hair.glb")
        self.cook("Figure-Hair.glb", "missing")

    def test_l5_refused_groom_preserves_previous_rig_and_groom(self):
        fig = self.character()
        export = fig.parent
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Hair", [("m.hair-scalp", "MASK")]),
        ])
        self.write_minimal_groom(export, fallback_part=None)
        self.cook()
        rig_before = (self.out / "figure.rig").read_bytes()
        groom_before = (self.out / "figure.groom").read_bytes()

        # Mutate figure.glb so its Hair mesh mixes m.hair-brow -> refuses and leaves previous rig/groom untouched.
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Hair", [("m.hair-scalp", "MASK"), ("m.hair-brow", "MASK")]),
        ])
        self.cook("figure.glb", "m.hair-brow", "fallbackMeshIndex")
        self.assertEqual((self.out / "figure.rig").read_bytes(), rig_before)
        self.assertEqual((self.out / "figure.groom").read_bytes(), groom_before)

    def test_fallback_part_refusal_wording_distinguishes_causes(self):
        fig = self.character()
        export = fig.parent
        shutil.copyfile(self.card, export / "figure-hair-proxy.glb")

        # Each expected substring cannot come from the filename or any of the other three messages (L5).
        cases = (
            ("absent-hair.glb", "is missing from the export folder"),
            ("skeleton.glb", "no drawable mesh"),
            ("figure-hair-proxy.glb", "is a simulation input"),
            ("sub/figure-hair.glb", "plain filename"),
        )
        for fb_value, expected in cases:
            self.write_minimal_groom(export, fallback_part=fb_value)
            self.cook(fb_value, expected)

    def test_r5_l2_duplicate_suffix_and_non_hair_fallback_note(self):
        fig = self.character()
        export = fig.parent
        hair = export / "figure-hair.glb"
        shutil.copyfile(fig, hair)

        # m.hair-tie in figure.glb and m.hair-tie.001 in figure-hair.glb count as the same material.
        self.set_figure_materials(fig, [
            ("m.skin-head", "OPAQUE"),
            ("m.hair-tie", "OPAQUE"),
        ])
        self.set_figure_materials(hair, [
            ("m.hair-tie.001", "OPAQUE"),
            ("m.hair-scalp", "MASK"),
        ])
        self.write_minimal_groom(export, fallback_part="figure-hair.glb")
        self.cook("m.hair-tie", "figure.glb", "figure-hair.glb", "drawn twice")

        # Non-m.hair- material in fallback_part prints one line naming the file and material.
        self.set_figure_materials(fig, [("m.skin-head", "OPAQUE")])
        self.set_figure_materials(hair, [
            ("m.skin-head", "OPAQUE"),
            ("m.hair-scalp", "MASK"),
        ])
        out = self.cook()
        self.assertIn("figure-hair.glb", out)
        self.assertIn("m.skin-head", out)

    def test_r5_l3_removes_stale_groom_when_source_deleted(self):
        fig = self.character()
        export = fig.parent
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Hair", [("m.hair-scalp", "MASK")]),
        ])
        self.write_minimal_groom(export, fallback_part=None)
        self.cook()
        self.assertTrue((self.out / "figure.groom").is_file())

        (export / "figure-groom.json").unlink()
        (export / "figure-groom.bin").unlink()
        out = self.cook()
        self.assertFalse((self.out / "figure.groom").exists())
        self.assertIn("Removed stale", out)
        self.assertIn("figure.groom", out)

    def test_r5_l4_proxy_requires_exact_case(self):
        fig = self.character()
        export = fig.parent
        shutil.copyfile(self.card, export / "custom-proxy.glb")
        self.write_minimal_groom(export, fallback_part=None, proxy="Custom-Proxy.glb")
        self.cook("Custom-Proxy.glb", "case")

    def test_r5_l6_non_matching_prefix_message_names_prefix(self):
        fig = self.character()
        export = fig.parent
        hair = export / "figure-hair.glb"
        shutil.copyfile(fig, hair)
        self.set_figure_materials(fig, [("m.skin-head", "OPAQUE")])
        self.set_figure_materials(hair, [("m.hair-front", "MASK")])
        self.write_minimal_groom(export, fallback_part="figure-hair.glb", fallback_material_prefix="m.hair-scalp")
        self.cook("figure-hair.glb", "not matching 'm.hair-scalp'; check fallback_material_prefix")

    def test_r5_refused_clip_preserves_previous_outputs(self):
        fig = self.character()
        export = fig.parent
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Hair", [("m.hair-scalp", "MASK")]),
        ])
        self.write_minimal_groom(export, fallback_part=None)
        self.cook()
        rig_before = (self.out / "figure.rig").read_bytes()
        groom_before = (self.out / "figure.groom").read_bytes()
        clips_before = {p.name: p.read_bytes() for p in sorted((self.out / "figure").glob("*.clip"))}
        self.assertGreater(len(clips_before), 1)

        # Change figure.glb so mesh key (and therefore every clip's bind-pose key and figure.rig) WOULD change,
        # while breaking walk.glb (which sorts late alphabetically) so earlier clips would be overwritten without L5.
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-body", "OPAQUE")]),
            ("Hair", [("m.hair-scalp", "MASK")]),
        ])
        change_glb(self.source / "anim/figure/walk.glb",
                   lambda doc, _: next(n for n in doc["nodes"] if n["name"] == "hips").update(name="wrong"))
        self.cook("walk.glb", "does not match skeleton")
        self.assertEqual((self.out / "figure.rig").read_bytes(), rig_before)
        self.assertEqual((self.out / "figure.groom").read_bytes(), groom_before)
        clips_after = {p.name: p.read_bytes() for p in sorted((self.out / "figure").glob("*.clip"))}
        self.assertEqual(clips_after, clips_before)

    def test_r6_mixed_gltf_mesh_refuses_naming_mesh_and_both_materials(self):
        fig = self.character()
        export = fig.parent
        self.write_minimal_groom(export, fallback_part=None)

        # Round 8 L1: a file with a mixed glTF mesh beside a cards-only glTF mesh is NOT split
        # and falls back to the stream-level check (mixed brows refuse naming the non-card material).
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-body", "OPAQUE")]),
            ("MixedScalpBrow", [("m.hair-front", "MASK"), ("m.hair-brow", "MASK")]),
            ("HairBack", [("m.hair-back", "MASK")]),
        ])
        self.cook("figure.glb", "m.hair-brow", "fallbackMeshIndex must name a mesh that holds only hair cards",
                  "glTF mesh of their own in the same file")

    def test_r6_two_cards_only_gltf_meshes_join_into_one_hair_mesh(self):
        fig = self.character()
        export = fig.parent
        self.write_minimal_groom(export, fallback_part=None)

        # Measure single cards-only glTF mesh vertex and index counts first.
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
            ("Tie", [("m.hair-tie", "OPAQUE")]),
            ("HairFront", [("m.hair-front", "MASK")]),
        ])
        self.cook()
        fb_single = self.read_groom_fallback_mesh_index(self.out / "figure.groom")
        stats_single = self.read_rig_mesh_stats(self.out / "figure.rig")
        _, _, one_verts, one_indices = stats_single[fb_single]
        self.assertGreater(one_verts, 0)
        self.assertGreater(one_indices, 0)

        # Now add a second cards-only glTF mesh; both must join into ONE hair mesh with summed counts.
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
            ("Tie", [("m.hair-tie", "OPAQUE")]),
            ("HairFront", [("m.hair-front", "MASK")]),
            ("HairBack", [("m.hair-back", "MASK")]),
        ])
        out = self.cook()
        self.assertIn("figure: 26 joints, 2 meshes", out)
        fb_two = self.read_groom_fallback_mesh_index(self.out / "figure.groom")
        stats_two = self.read_rig_mesh_stats(self.out / "figure.rig")
        self.assertEqual(len(stats_two), 3)
        self.assertEqual(stats_two[0][:2], ("solid", ["m.hair-tie", "m.skin-head"]))
        self.assertEqual(stats_two[1][:2], ("masked", ["m.hair-brow"]))
        self.assertEqual(fb_two, 2)
        self.assertEqual(stats_two[fb_two], ("masked", ["m.hair-back", "m.hair-front"], one_verts * 2, one_indices * 2))

    def test_r6_add_change_remove_groom_cache_identity(self):
        def snapshot_dir(root):
            return {
                str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(root.rglob("*"))
                if p.is_file()
            }

        fig = self.character()
        export = fig.parent
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
            ("Tie", [("m.hair-tie", "OPAQUE")]),
            ("Hair", [("m.hair-scalp", "MASK")]),
        ])

        # 1. Baseline cook with no groom file.
        self.cook()
        baseline = snapshot_dir(self.out)
        self.assertNotIn("figure.groom", baseline)

        # 2. Add groom file -> splits hair cards into a second .mesh and prunes the unsplit .mesh.
        self.write_minimal_groom(export, fallback_part=None, fallback_material_prefix="m.hair-")
        out_add = self.cook()
        self.assertIn("figure: 26 joints, 2 meshes", out_add)
        with_groom = snapshot_dir(self.out)
        self.assertIn("figure.groom", with_groom)
        self.assertEqual(self.read_groom_fallback_mesh_index(self.out / "figure.groom"), 2)
        self.assertEqual(len([k for k in with_groom if k.endswith(".mesh")]),
                         len([k for k in baseline if k.endswith(".mesh")]) + 1)

        # 3. Change groom prefix -> re-cooks split meshes and prunes old split meshes.
        self.write_minimal_groom(export, fallback_part=None, fallback_material_prefix="m.hair-scalp")
        out_chg = self.cook()
        self.assertIn("figure: 26 joints, 2 meshes", out_chg)
        changed_groom = snapshot_dir(self.out)
        self.assertNotEqual(changed_groom["figure.rig"], with_groom["figure.rig"])
        self.assertEqual(len([k for k in changed_groom if k.endswith(".mesh")]),
                         len([k for k in with_groom if k.endswith(".mesh")]))

        # 4. Remove groom file -> removes figure.groom and stale split meshes; matches baseline byte-for-byte.
        (export / "figure-groom.json").unlink()
        (export / "figure-groom.bin").unlink()
        out_rm = self.cook()
        self.assertIn("figure: 26 joints, 1 meshes", out_rm)
        self.assertIn("Removed stale", out_rm)
        after_remove = snapshot_dir(self.out)
        self.assertEqual(after_remove, baseline)

    def snapshot_out(self):
        return {
            str(p.relative_to(self.out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(self.out.rglob("*"))
            if p.is_file()
        }

    def test_r7_m1_narrow_prefix_refuses_remaining_hair_cards(self):
        fig = self.character()
        export = fig.parent
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
            ("Tie", [("m.hair-tie", "OPAQUE")]),
            ("HairFront", [("m.hair-front", "MASK")]),
            ("HairBack", [("m.hair-back", "MASK")]),
        ])
        self.write_minimal_groom(export, fallback_part=None, fallback_material_prefix="m.hair-front")
        self.cook("m.hair-back", "m.hair-front", "figure-groom.json", "rename it out of 'm.hair-'")

    def test_r7_rule2_single_mixed_mesh_fallback_and_mixed_plus_cards_refusal(self):
        fig = self.character()
        export = fig.parent
        self.write_minimal_groom(export, fallback_part=None)

        # (a) One-mesh figure with solid body + cut-out hair cards cooks unsplit (1 model, same as b50308e).
        self.set_figure_materials(fig, [
            ("m.skin-head", "OPAQUE"),
            ("m.hair-scalp", "MASK"),
        ])
        out = self.cook()
        self.assertIn("figure: 26 joints, 1 meshes", out)
        fb_idx = self.read_groom_fallback_mesh_index(self.out / "figure.groom")
        slots = self.read_rig_mesh_slots(self.out / "figure.rig")
        self.assertEqual(slots, [("solid", ["m.skin-head"]), ("masked", ["m.hair-scalp"])])
        self.assertEqual(fb_idx, 1)

        # (b) Cards mixed with brows in one cut-out mesh refuses with older stream message + new sentence.
        self.set_figure_materials(fig, [
            ("m.skin-head", "OPAQUE"),
            ("m.hair-scalp", "MASK"),
            ("m.hair-brow", "MASK"),
        ])
        self.cook("figure.glb", "m.hair-brow", "fallbackMeshIndex must name a mesh that holds only hair cards",
                  "glTF mesh of their own in the same file")

        # (c) Round 8 L1: head mesh with opaque skin + cut-out hairline cards beside separate cut-out hair mesh
        # cooks unsplit with exit 0, one cut-out mesh holding both card materials, and fallbackMeshIndex naming it.
        self.set_figure_mesh_nodes(fig, [
            ("Head", [("m.skin-head", "OPAQUE"), ("m.hair-line", "MASK")]),
            ("HairScalp", [("m.hair-scalp", "MASK")]),
        ])
        out_c = self.cook()
        self.assertIn("figure: 26 joints, 1 meshes", out_c)
        fb_c = self.read_groom_fallback_mesh_index(self.out / "figure.groom")
        slots_c = self.read_rig_mesh_slots(self.out / "figure.rig")
        self.assertEqual(slots_c, [("solid", ["m.skin-head"]), ("masked", ["m.hair-line", "m.hair-scalp"])])
        self.assertEqual(fb_c, 1)

    def test_r7_m2_no_groom_quality_switch_keeps_both_meshes(self):
        self.character()
        def rig_mesh_path():
            raw = (self.out / "figure.rig").read_bytes()
            hi, lo = struct.unpack_from("<2Q", raw, 12)
            return self.out / f"{hi:016x}{lo:016x}.mesh"

        # No groom: --quick -> --high -> --quick -> --high keeps both meshes and hits cache on repeats.
        self.cook(extra=("--quick",))
        quick_mesh = rig_mesh_path()
        self.assertTrue(quick_mesh.is_file())
        self.cook(extra=("--high",))
        high_mesh = rig_mesh_path()
        self.assertNotEqual(quick_mesh, high_mesh)
        self.assertTrue(quick_mesh.is_file())
        self.assertTrue(high_mesh.is_file())
        out_q2 = self.cook(extra=("--quick",))
        self.assertIn("Built 0 meshes, 0 textures", out_q2)
        self.assertTrue(quick_mesh.is_file())
        self.assertTrue(high_mesh.is_file())
        out_h2 = self.cook(extra=("--high",))
        self.assertIn("Built 0 meshes, 0 textures", out_h2)
        self.assertTrue(quick_mesh.is_file())
        self.assertTrue(high_mesh.is_file())

    def test_r7_l1_blocked_groom_write_leaves_no_stale_groom_beside_new_rig(self):
        fig = self.character()
        export = fig.parent
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
            ("Hair", [("m.hair-scalp", "MASK")]),
        ])
        self.write_minimal_groom(export, fallback_part=None)
        self.cook()
        rig_before = (self.out / "figure.rig").read_bytes()
        self.assertTrue((self.out / "figure.groom").is_file())

        # Move hair cards into a separate fallback_part so figure.rig changes, and block figure.groom write.
        hair = export / "figure-hair.glb"
        shutil.copyfile(fig, hair)
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
        ])
        self.set_figure_materials(hair, [("m.hair-scalp", "MASK")])
        self.write_minimal_groom(export, fallback_part="figure-hair.glb")
        (self.out / "figure.groom.tmp").mkdir()
        self.cook("Cannot write", "figure.groom.tmp")
        self.assertNotEqual((self.out / "figure.rig").read_bytes(), rig_before)
        self.assertFalse((self.out / "figure.groom").exists())

    def test_r7_l3_two_separate_parts_with_hair_cards_refused(self):
        fig = self.character()
        export = fig.parent
        body = export / "a-body.glb"
        hair_b = export / "b-hair.glb"
        hair_c = export / "c-hair.glb"
        shutil.copyfile(fig, body)
        shutil.copyfile(fig, hair_b)
        shutil.copyfile(fig, hair_c)
        fig.unlink()
        self.set_figure_materials(body, [("m.skin-head", "OPAQUE")])
        self.set_figure_materials(hair_b, [("m.hair-front", "MASK")])
        self.set_figure_materials(hair_c, [("m.hair-back", "MASK")])
        self.write_minimal_groom(export, fallback_part=None)
        self.cook("b-hair.glb", "c-hair.glb", "rename it out of 'm.hair-'")

    def test_r7_l4_refused_cook_leaves_meshes_and_named_files_identical(self):
        fig = self.character()
        export = fig.parent
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
            ("Hair", [("m.hair-scalp", "MASK")]),
        ])
        self.write_minimal_groom(export, fallback_part=None)
        self.cook()
        before = self.snapshot_out()

        # 1. Refused split cook (new split .mesh keys would be built, then figure-groom.bin fails) leaves outputs identical.
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-body", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
            ("Hair", [("m.hair-scalp", "MASK")]),
        ])
        (export / "figure-groom.bin").write_bytes(b"BAD!")
        self.cook("figure-groom.bin")
        self.assertEqual(self.snapshot_out(), before)

        # 2. Refused unsplit fallback cook (new unsplit .mesh key would be built, then groom.cpp refuses) leaves outputs identical.
        self.write_minimal_groom(export, fallback_part=None)
        self.set_figure_materials(fig, [
            ("m.skin-body", "OPAQUE"),
            ("m.hair-scalp", "MASK"),
            ("m.hair-brow", "MASK"),
        ])
        self.cook("figure.glb", "m.hair-brow", "fallbackMeshIndex")
        self.assertEqual(self.snapshot_out(), before)

    def test_r7_l4_shared_mesh_survives_stale_removal(self):
        fig = self.character()
        export = fig.parent
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
            ("Hair", [("m.hair-scalp", "MASK")]),
        ])

        # Case 1 (L5): another rig ("alpha.rig", sorting BEFORE "figure" so it cannot rebuild the
        # mesh after figure runs) references the exact same unsplit mesh key.
        alpha_export = self.source / "characters/alpha/export"
        alpha_export.mkdir(parents=True)
        shutil.copyfile(fig, alpha_export / "alpha.glb")
        self.cook()
        rig_raw = (self.out / "figure.rig").read_bytes()
        hi, lo = struct.unpack_from("<2Q", rig_raw, 12)
        shared_mesh = self.out / f"{hi:016x}{lo:016x}.mesh"
        self.assertTrue(shared_mesh.is_file())

        # Adding a groom splits figure off shared_mesh, but alpha.rig still references it -> must survive
        # and only figure's 2 split meshes are built.
        self.write_minimal_groom(export, fallback_part=None)
        out_add = self.cook()
        self.assertIn("Built 2 meshes, 0 textures", out_add)
        self.assertTrue(shared_mesh.is_file())

        # Case 2: remove alpha character and instead have fixture.scene reference the exact same mesh.
        shutil.rmtree(self.source / "characters/alpha")
        (self.out / "alpha.rig").unlink()
        (export / "figure-groom.json").unlink()
        (export / "figure-groom.bin").unlink()
        self.update("budget", triangles=100000)
        shutil.copyfile(fig, self.card)
        self.cook()
        self.assertTrue(shared_mesh.is_file())

        self.write_minimal_groom(export, fallback_part=None)
        self.cook()
        self.assertTrue(shared_mesh.is_file())

    def test_r7_l4_no_groom_figure_rig_stored_sha256(self):
        self.character()
        self.cook()
        # Stored SHA-256 of stock figure.rig cooked at version 9 (matching 7c15b37) with no groom; CI goes red if a no-groom key changes.
        digest = hashlib.sha256((self.out / "figure.rig").read_bytes()).hexdigest()
        self.assertEqual(digest, "199f58637fe9dd1f48f768d9cb12a867adc899f38739871722b5b5347e422e3c")

    def test_r7_l4_prefix_change_selects_different_mesh(self):
        fig = self.character()
        export = fig.parent
        # HairA (1 primitive) and HairB (2 primitives) have distinct non-m.hair- prefixes and distinct vertex/index counts.
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("HairA", [("m.carda-front", "MASK")]),
            ("HairB", [("m.cardb-back", "MASK"), ("m.cardb-side", "MASK")]),
        ])
        self.write_minimal_groom(export, fallback_part=None, fallback_material_prefix="m.carda-")
        self.cook()
        fb_a = self.read_groom_fallback_mesh_index(self.out / "figure.groom")
        stats_a = self.read_rig_mesh_stats(self.out / "figure.rig")
        self.assertEqual(fb_a, 2)  # L5: split hair mesh sits at index 2 (solid=0, other masked=1, split hair=2)
        _, mats_a, v_a, i_a = stats_a[fb_a]
        self.assertEqual(mats_a, ["m.carda-front"])

        self.write_minimal_groom(export, fallback_part=None, fallback_material_prefix="m.cardb-")
        self.cook()
        fb_b = self.read_groom_fallback_mesh_index(self.out / "figure.groom")
        stats_b = self.read_rig_mesh_stats(self.out / "figure.rig")
        self.assertEqual(fb_b, 2)  # L5: must name the newly split hair mesh at index 2, not main masked at 1
        _, mats_b, v_b, i_b = stats_b[fb_b]
        self.assertEqual(mats_b, ["m.cardb-back", "m.cardb-side"])
        self.assertEqual((v_b, i_b), (v_a * 2, i_a * 2))

    def test_r8_m1_unhidden_hair_cards_notice_all_layouts(self):
        fig = self.character()
        export = fig.parent

        # Layout 1: mixed head (skin + cut-out m.hair-front) + opaque m.hair-back mesh, prefix m.hair-front.
        self.set_figure_mesh_nodes(fig, [
            ("Head", [("m.skin-head", "OPAQUE"), ("m.hair-front", "MASK")]),
            ("BackCards", [("m.hair-back", "OPAQUE")]),
        ])
        self.write_minimal_groom(export, fallback_part=None, fallback_material_prefix="m.hair-front")
        out1 = self.cook()
        self.assertIn("m.hair-back", out1)
        self.assertIn("figure.glb", out1)
        self.assertIn("fallback_material_prefix", out1)
        self.assertIn("m.hair-front", out1)

        # Layout 2: separate parts b-hair.glb (m.hair-front) + c-hair.glb (m.hair-back), prefix m.hair-front.
        body = export / "a-body.glb"
        hair_b = export / "b-hair.glb"
        hair_c = export / "c-hair.glb"
        shutil.copyfile(fig, body)
        shutil.copyfile(fig, hair_b)
        shutil.copyfile(fig, hair_c)
        fig.unlink()
        self.set_figure_materials(body, [("m.skin-head", "OPAQUE")])
        self.set_figure_materials(hair_b, [("m.hair-front", "MASK")])
        self.set_figure_materials(hair_c, [("m.hair-back", "MASK")])
        self.write_minimal_groom(export, fallback_part=None, fallback_material_prefix="m.hair-front")
        out2 = self.cook()
        self.assertIn("m.hair-back", out2)
        self.assertIn("c-hair.glb", out2)
        self.assertIn("fallback_material_prefix", out2)
        self.assertIn("m.hair-front", out2)

        # Layout 3: same two separate parts with fallback_part="b-hair.glb", default prefix m.hair-.
        # Prefix already matches m.hair-back, so advise putting cards in one mesh or renaming (not check prefix).
        self.write_minimal_groom(export, fallback_part="b-hair.glb", fallback_material_prefix="m.hair-")
        out3 = self.cook()
        self.assertIn("m.hair-back", out3)
        self.assertIn("c-hair.glb", out3)
        self.assertIn("put the cards in one mesh or rename the material out of the card names", out3)
        self.assertNotIn("check fallback_material_prefix", out3)

        # Layout 4: custom prefix (m.wig-) across two separate parts with fallback_part naming the first:
        # m.wig-back sits outside fallbackMeshIndex and must still emit the notice with one-mesh/rename advice,
        # and b-hair.glb's own custom-prefix hair-card material must NOT be called a non-hair material.
        self.set_figure_materials(hair_b, [("m.wig-front", "MASK")])
        self.set_figure_materials(hair_c, [("m.wig-back", "MASK")])
        self.write_minimal_groom(export, fallback_part="b-hair.glb", fallback_material_prefix="m.wig-")
        out4 = self.cook()
        self.assertIn("m.wig-back", out4)
        self.assertIn("c-hair.glb", out4)
        self.assertIn("put the cards in one mesh or rename the material out of the card names", out4)
        self.assertNotIn("check fallback_material_prefix", out4)
        self.assertNotIn("holds non-hair material(s)", out4)

        # A genuine non-hair material in a custom-prefix fallback_part still triggers the non-hair notice
        # without misclassifying the custom-prefix hair-card material.
        self.set_figure_materials(hair_b, [("m.wig-front", "MASK"), ("m.cloth-cord", "OPAQUE")])
        out4_nonhair = self.cook()
        self.assertIn("holds non-hair material(s) (m.cloth-cord)", out4_nonhair)
        self.assertNotIn("(m.wig-front", out4_nonhair)

        # Clean cook with no unhidden cards prints no notice.
        hair_c.unlink()
        out_clean = self.cook()
        self.assertNotIn("left outside fallbackMeshIndex", out_clean)

    def test_r8_l3_blocked_rig_write_preserves_old_groom_and_later_cleans_split_meshes(self):
        fig = self.character()
        export = fig.parent
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
            ("Hair", [("m.hair-scalp", "MASK")]),
        ])
        self.write_minimal_groom(export, fallback_part=None)
        self.cook()
        rig_before = (self.out / "figure.rig").read_bytes()
        groom_before = (self.out / "figure.groom").read_bytes()
        split_meshes = [
            self.out / f"{hi:016x}{lo:016x}.mesh"
            for hi, lo in (struct.unpack_from("<2Q", rig_before, 12 + i * 16) for i in range(2))
        ]
        for mp in split_meshes:
            self.assertTrue(mp.is_file())

        # Remove groom source while figure.rig.tmp is blocked: old rig AND old groom must stay whole.
        (export / "figure-groom.json").unlink()
        (export / "figure-groom.bin").unlink()
        rig_blocker = self.out / "figure.rig.tmp"
        rig_blocker.mkdir()
        self.cook("Cannot write", "figure.rig.tmp")
        self.assertEqual((self.out / "figure.rig").read_bytes(), rig_before)
        self.assertEqual((self.out / "figure.groom").read_bytes(), groom_before)

        # Unblock figure.rig.tmp and cook again: groom and BOTH old split meshes must be removed.
        rig_blocker.rmdir()
        self.cook()
        self.assertFalse((self.out / "figure.groom").exists())
        for mp in split_meshes:
            self.assertFalse(mp.exists())

    def test_r8_l4_blocked_stale_groom_fails_while_blocked_stale_mesh_warns(self):
        fig = self.character()
        export = fig.parent
        # Part 1: separate parts where rig does not change; stale figure.groom cannot be removed -> MUST fail cook.
        part = export / "figure-part.glb"
        fig.rename(part)
        self.set_figure_materials(part, [("m.skin-head", "OPAQUE"), ("m.hair-scalp", "MASK")])
        self.write_minimal_groom(export, fallback_part=None)
        self.cook()
        (export / "figure-groom.json").unlink()
        (export / "figure-groom.bin").unlink()
        groom_path = self.out / "figure.groom"
        groom_path.unlink()
        groom_path.mkdir()
        (groom_path / "lock").write_text("x")
        self.cook("Cannot remove old", "figure.groom")
        shutil.rmtree(groom_path)

        # Part 2: stale .mesh cannot be removed -> prints warning to stderr and exits 0 with outputs saved.
        part.rename(fig)
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
            ("Hair", [("m.hair-scalp", "MASK")]),
        ])
        self.write_minimal_groom(export, fallback_part=None)
        self.cook()
        rig_raw = (self.out / "figure.rig").read_bytes()
        hi, lo = struct.unpack_from("<2Q", rig_raw, 12 + 16)
        hair_mesh = self.out / f"{hi:016x}{lo:016x}.mesh"
        self.assertTrue(hair_mesh.is_file())
        (export / "figure-groom.json").unlink()
        (export / "figure-groom.bin").unlink()
        hair_mesh.unlink()
        hair_mesh.mkdir()
        (hair_mesh / "lock").write_text("x")
        res = subprocess.run([COOKER, self.source, self.out], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Warning: could not remove stale", res.stderr)
        self.assertIn(hair_mesh.name, res.stderr)
        self.assertFalse((self.out / "figure.groom").exists())
        shutil.rmtree(hair_mesh)

        # Part 3: blocked removal of old figure.groom when rig WOULD change fails BEFORE overwriting figure.rig.
        self.write_minimal_groom(export, fallback_part=None)
        self.cook()
        rig_split = (self.out / "figure.rig").read_bytes()
        (export / "figure-groom.json").unlink()
        (export / "figure-groom.bin").unlink()
        groom_path.unlink()
        groom_path.mkdir()
        (groom_path / "lock").write_text("x")
        self.cook("Cannot remove old", "figure.groom")
        self.assertEqual((self.out / "figure.rig").read_bytes(), rig_split)
        shutil.rmtree(groom_path)

    def test_r8_l8_identical_separate_parts_imported_and_counted_once(self):
        fig = self.character()
        export = fig.parent
        shutil.copyfile(fig, export / "a-part.glb")
        shutil.copyfile(fig, export / "b-part.glb")
        fig.unlink()
        out = self.cook()
        self.assertIn("figure: 26 joints, 2 meshes", out)
        # 4 scene meshes (floor, card, mirror, beacon) + 1 unique character mesh = 5 meshes total (not 6).
        self.assertIn("Built 5 meshes", out)

    def test_r8_unreadable_manifest_skips_stale_mesh_removal(self):
        fig = self.character()
        export = fig.parent
        self.set_figure_mesh_nodes(fig, [
            ("Body", [("m.skin-head", "OPAQUE")]),
            ("Brows", [("m.hair-brow", "MASK")]),
            ("Hair", [("m.hair-scalp", "MASK")]),
        ])
        self.cook()
        rig_raw = (self.out / "figure.rig").read_bytes()
        hi, lo = struct.unpack_from("<2Q", rig_raw, 12)
        orig_mesh = self.out / f"{hi:016x}{lo:016x}.mesh"
        self.assertTrue(orig_mesh.is_file())

        # Unreadable .rig -> skip stale mesh removal, print warning, preserve orig_mesh.
        bad_rig = self.out / "broken.rig"
        bad_rig.write_bytes(b"BAD")
        self.write_minimal_groom(export, fallback_part=None)
        res = subprocess.run([COOKER, self.source, self.out], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("skipping stale mesh removal", res.stderr)
        self.assertIn("broken.rig", res.stderr)
        self.assertTrue(orig_mesh.is_file())
        bad_rig.unlink()

        # Unreadable .scene -> skip stale mesh removal when removing groom too.
        rig_split = (self.out / "figure.rig").read_bytes()
        hi2, lo2 = struct.unpack_from("<2Q", rig_split, 12 + 16)
        hair_mesh = self.out / f"{hi2:016x}{lo2:016x}.mesh"
        bad_scene = self.out / "broken.scene"
        bad_scene.write_bytes(b"BAD")
        (export / "figure-groom.json").unlink()
        (export / "figure-groom.bin").unlink()
        res2 = subprocess.run([COOKER, self.source, self.out], capture_output=True, text=True)
        self.assertEqual(res2.returncode, 0, res2.stderr)
        self.assertIn("skipping stale mesh removal", res2.stderr)
        self.assertIn("broken.scene", res2.stderr)
        self.assertTrue(hair_mesh.is_file())
        bad_scene.unlink()


if __name__ == "__main__":
    unittest.main()
