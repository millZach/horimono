# Usage: python tools/test_cook.py build/release/bin/tatara-cook tests/assets
"""Exercise the offline cooker against real, locally mutated Blender exports."""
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


if __name__ == "__main__":
    unittest.main()
