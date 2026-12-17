# Usage: python tools/test_cook.py build/release/bin/tatara-cook tests/assets
"""Exercise the offline cooker against real, locally mutated Blender exports."""
import json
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
        shutil.copytree(FIXTURES, self.source)
        self.card = self.source / "card.glb"

    def cook(self, *errors):
        result = subprocess.run([COOKER, self.source, self.out], capture_output=True, text=True)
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


if __name__ == "__main__":
    unittest.main()
