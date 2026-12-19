# Usage: python tools/test_side_by_side.py
"""Test tools/side_by_side.py on generated images and a synthetic capture runner (no private art or GPU required)."""
import contextlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import side_by_side as sbs


def write_solid_png(path: Path, width: int, height: int, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = sbs.RawImage(width, height, fill=rgb)
    sbs._write_png_stdlib(img, path)


def write_checker_sheet(path: Path):
    """3-panel 120x80 sheet: red left [0..40], green middle [40..80], blue right [80..120]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = sbs.RawImage(120, 80, fill=(0, 0, 0))
    colors = ((210, 40, 40), (40, 200, 50), (40, 60, 220))
    for y in range(80):
        for x in range(120):
            c = colors[x // 40]
            off = (y * 120 + x) * 3
            img.data[off:off + 3] = bytes(c)
    sbs._write_png_stdlib(img, path)


def make_mock_exe(folder: Path) -> Path:
    """Create a cross-platform mock horimono command that writes a tinted PNG of the requested size."""
    script = folder / "mock_capture.py"
    script.write_text(
        "import struct, sys, zlib\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "def val(flag): return args[args.index(flag) + 1]\n"
        "w, h = (int(x) for x in val('--size').split('x'))\n"
        "cam = val('--camera')\n"
        "color = {'v-wide': (30, 120, 210), 'v-crop': (220, 180, 40), 'v-frac': (180, 40, 190)}.get(cam, (90, 90, 90))\n"
        "out = Path(val('--capture'))\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\n"
        "def chunk(tag, data):\n"
        "    return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)\n"
        "rows = (b'\\x00' + bytes(color) * w) * h\n"
        "ihdr = struct.pack('>2I5B', w, h, 8, 2, 0, 0, 0)\n"
        "out.write_bytes(b'\\x89PNG\\r\\n\\x1a\\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        wrapper = folder / "mock_horimono.cmd"
        wrapper.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        wrapper = folder / "mock_horimono.sh"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return wrapper


class SideBySideTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_missing_art_exits_cleanly(self):
        views = self.root / "views.json"
        views.write_text(json.dumps([
            {"name": "v", "camera": "cam", "hour": 7.5, "reference": "refs/a.png", "crop": None}
        ]))
        result = subprocess.run(
            [sys.executable, str(TOOLS / "side_by_side.py"),
             "--art", str(self.root / "no-such-art"),
             "--views", str(views),
             "--out", str(self.root / "out")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("No art folder", result.stdout)
        self.assertFalse((self.root / "out").exists())

    def test_missing_cooked_scene_fails_and_clears_stale(self):
        art = self.root / "art-uncooked"
        art.mkdir()
        out = self.root / "out-uncooked"
        write_solid_png(out / "stale-pair.png", 20, 20, (1, 2, 3))
        write_solid_png(out / "stale-pair-quarter.png", 10, 10, (1, 2, 3))
        write_solid_png(out / "sheet.png", 20, 20, (1, 2, 3))
        views = self.root / "views-uncooked.json"
        views.write_text(json.dumps([
            {"name": "v", "scene": "yard", "camera": "cam", "hour": 7.5, "reference": "refs/a.png", "crop": None}
        ]))
        result = subprocess.run(
            [sys.executable, str(TOOLS / "side_by_side.py"),
             "--art", str(art), "--views", str(views), "--out", str(out)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("yard.scene", result.stderr)
        self.assertFalse((out / "stale-pair.png").exists())
        self.assertFalse((out / "stale-pair-quarter.png").exists())
        self.assertFalse((out / "sheet.png").exists())

    def test_missing_reference_fails_and_clears_stale(self):
        art = self.root / "art-badref"
        (art / "cooked").mkdir(parents=True)
        (art / "cooked" / "yard.scene").write_bytes(b"placeholder")
        out = self.root / "out-badref"
        write_solid_png(out / "old-pair.png", 20, 20, (1, 2, 3))
        write_solid_png(out / "old-pair-quarter.png", 10, 10, (1, 2, 3))
        write_solid_png(out / "sheet.png", 20, 20, (1, 2, 3))
        views = self.root / "views-badref.json"
        views.write_text(json.dumps([
            {"name": "v", "scene": "yard", "camera": "cam", "hour": 7.5,
             "reference": "refs/misspelt.png", "crop": None}
        ]))
        result = subprocess.run(
            [sys.executable, str(TOOLS / "side_by_side.py"),
             "--art", str(art), "--views", str(views), "--out", str(out)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("misspelt.png", result.stderr)
        self.assertFalse((out / "old-pair.png").exists())
        self.assertFalse((out / "old-pair-quarter.png").exists())
        self.assertFalse((out / "sheet.png").exists())

    def test_mid_run_capture_failure_clears_stale_outputs(self):
        art = self.root / "art-fail"
        (art / "cooked").mkdir(parents=True)
        (art / "cooked" / "fixture.scene").write_bytes(b"placeholder")
        write_solid_png(art / "refs" / "a.png", 40, 40, (200, 100, 50))
        write_solid_png(art / "refs" / "b.png", 40, 40, (50, 100, 200))
        out = self.root / "out-fail"
        write_solid_png(out / "stale-pair.png", 20, 20, (9, 9, 9))
        write_solid_png(out / "sheet.png", 20, 20, (9, 9, 9))
        views = self.root / "views-fail.json"
        views.write_text(json.dumps([
            {"name": "first", "scene": "fixture", "camera": "v-wide", "hour": 7.5,
             "size": [40, 40], "reference": "refs/a.png", "crop": None},
            {"name": "second", "scene": "fixture", "camera": "BOOM", "hour": 7.5,
             "size": [40, 40], "reference": "refs/b.png", "crop": None},
        ]))
        script = self.root / "fail_second.py"
        script.write_text(
            "import struct, sys, zlib\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "cam = args[args.index('--camera') + 1]\n"
            "if cam == 'BOOM': sys.exit(2)\n"
            "w, h = (int(x) for x in args[args.index('--size') + 1].split('x'))\n"
            "out = Path(args[args.index('--capture') + 1])\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            "def chunk(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)\n"
            "rows = (b'\\x00' + bytes((10, 20, 30)) * w) * h\n"
            "ihdr = struct.pack('>2I5B', w, h, 8, 2, 0, 0, 0)\n"
            "out.write_bytes(b'\\x89PNG\\r\\n\\x1a\\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))\n",
            encoding="utf-8",
        )
        if os.name == "nt":
            exe = self.root / "fail_second.cmd"
            exe.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        else:
            exe = self.root / "fail_second.sh"
            exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
            exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
        result = subprocess.run(
            [sys.executable, str(TOOLS / "side_by_side.py"),
             "--art", str(art), "--views", str(views), "--out", str(out), "--exe", str(exe)],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((out / "stale-pair.png").exists())
        self.assertFalse((out / "sheet.png").exists())

    def _run_synthetic_suite(self, use_pil):
        art = self.root / ("art-pil" if use_pil else "art-stdlib")
        (art / "cooked").mkdir(parents=True)
        (art / "cooked" / "fixture.scene").write_bytes(b"placeholder")
        write_solid_png(art / "refs" / "wide.png", 160, 80, (200, 120, 60))
        write_checker_sheet(art / "refs" / "sheet.png")

        views_path = self.root / f"views-{use_pil}.json"
        views = [
            {"name": "wide", "scene": "fixture", "camera": "v-wide", "hour": 7.5,
             "size": [160, 80], "reference": "refs/wide.png", "crop": None},
            {"name": "crop-px", "scene": "fixture", "camera": "v-crop", "hour": 10.5,
             "size": [40, 80], "reference": "refs/sheet.png", "crop": [40, 0, 80, 80]},
            {"name": "crop-frac", "scene": "fixture", "camera": "v-frac", "hour": 10.5,
             "size": [80, 160], "reference": "refs/sheet.png", "crop": [2 / 3, 0.0, 1.0, 1.0]},
        ]
        views_path.write_text(json.dumps(views))
        exe = make_mock_exe(self.root)
        out = self.root / ("out-pil" if use_pil else "out-stdlib")

        rc = sbs.run_views(art, views_path, out, exe, frames=4, use_pil=use_pil)
        self.assertEqual(rc, 0)

        # Verify full-size and quarter-size dimensions (with non-occluding header bar),
        # reference-left / game-right placement, and sheet.
        wide = sbs._read_png_stdlib(out / "wide-pair.png")
        self.assertEqual(wide.size, (160 + 16 + 160, 80 + 26))
        wide_q = sbs._read_png_stdlib(out / "wide-pair-quarter.png")
        self.assertEqual(wide_q.size, (40 + 4 + 40, 20 + 18))

        # Check bottom-middle pixel of left (reference orange) vs right (game blue).
        def pixel(im, x, y):
            off = (y * im.width + x) * 3
            return tuple(im.data[off:off + 3])

        self.assertEqual(pixel(wide, 80, 26 + 40), (200, 120, 60))
        self.assertEqual(pixel(wide, 160 + 16 + 80, 26 + 40), (30, 120, 210))
        # Verify top pixel of artwork (y=26) is never covered by the label bar.
        self.assertEqual(pixel(wide, 10, 26), (200, 120, 60))

        # Pixel crop selected middle green panel; game capture is yellow.
        crop_px = sbs._read_png_stdlib(out / "crop-px-pair.png")
        self.assertEqual(crop_px.size, (40 + 16 + 40, 80 + 26))
        self.assertEqual(pixel(crop_px, 20, 26 + 40), (40, 200, 50))
        self.assertEqual(pixel(crop_px, 40 + 16 + 20, 26 + 40), (220, 180, 40))

        # Fractional crop selected right blue panel (40x80); 80x160 game capture scaled to height 80 -> 40x80.
        crop_frac = sbs._read_png_stdlib(out / "crop-frac-pair.png")
        self.assertEqual(crop_frac.size, (40 + 16 + 40, 80 + 26))
        self.assertEqual(pixel(crop_frac, 20, 26 + 40), (40, 60, 220))
        self.assertEqual(pixel(crop_frac, 40 + 16 + 20, 26 + 40), (180, 40, 190))

        sheet = sbs._read_png_stdlib(out / "sheet.png")
        self.assertEqual(sheet.width, (160 + 16 + 160) + 32)
        self.assertEqual(sheet.height, (80 + 26) * 3 + 16 * 4)

    def test_stdlib_backend(self):
        self._run_synthetic_suite(use_pil=False)

    def test_pil_backend_if_installed(self):
        if sbs.HAS_PIL:
            self._run_synthetic_suite(use_pil=True)

    def test_default_views_manifest_is_valid(self):
        views = sbs.load_views(sbs.DEFAULT_VIEWS)
        self.assertEqual([v["name"] for v in views],
                         ["ref-yard", "ref-face", "ref-front", "ref-side", "ref-back"])
        for v in views:
            for key in ("exposure_stops", "subject_position", "subject_yaw_degrees"):
                self.assertNotIn(key, v)

    def test_private_views_merge_missing_and_validation(self):
        art = self.root / "art-merge"
        (art / "cooked").mkdir(parents=True)
        (art / "cooked" / "fixture.scene").write_bytes(b"stub")
        write_solid_png(art / "refs" / "wide.png", 64, 48, (180, 140, 100))
        write_solid_png(art / "refs" / "hero.png", 48, 64, (140, 160, 190))

        public_views = self.root / "public-views.json"
        public_views.write_text(json.dumps([
            {"name": "v-yard", "scene": "fixture", "camera": "cam-yard", "hour": 7.5,
             "size": [64, 48], "reference": "refs/wide.png", "crop": None},
            {"name": "v-hero", "scene": "fixture", "camera": "cam-hero", "hour": 15.5,
             "size": [48, 64], "reference": "refs/hero.png", "crop": None},
        ]), encoding="utf-8")

        calls_log = self.root / "merge-calls.jsonl"
        mock_py = self.root / "mock_merge.py"
        mock_py.write_text(
            "import json, struct, sys, zlib\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "def opt(flag):\n"
            "    return args[args.index(flag) + 1] if flag in args else None\n"
            "w, h = (int(v) for v in opt('--size').split('x'))\n"
            f"with open({str(calls_log)!r}, 'a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps({'camera': opt('--camera'), 'time': opt('--time'),\n"
            "                        'exposure': opt('--exposure-stops'),\n"
            "                        'pos': opt('--subject-position'),\n"
            "                        'yaw': opt('--subject-yaw')}) + '\\n')\n"
            "out = Path(opt('--capture'))\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            "def chunk(tag, data):\n"
            "    return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff)\n"
            "rows = (b'\\x00' + bytes((90, 120, 150)) * w) * h\n"
            "ihdr = struct.pack('>2I5B', w, h, 8, 2, 0, 0, 0)\n"
            "out.write_bytes(b'\\x89PNG\\r\\n\\x1a\\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))\n",
            encoding="utf-8",
        )
        if os.name == "nt":
            exe = self.root / "mock_merge.cmd"
            exe.write_text(f'@"{sys.executable}" "{mock_py}" %*\r\n', encoding="utf-8")
        else:
            exe = self.root / "mock_merge.sh"
            exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{mock_py}" "$@"\n', encoding="utf-8")
            exe.chmod(exe.stat().st_mode | stat.S_IEXEC)

        # 1. Missing private file leaves public behaviour unchanged (no extra flags).
        out_pub = self.root / "out-public-only"
        self.assertIsNone(sbs.resolve_private_views(art))
        with unittest.mock.patch.object(sbs, "DEFAULT_VIEWS", public_views):
            self.assertEqual(sbs.run_views(art, public_views, out_pub, exe, frames=4, use_pil=False), 0)
        pub_calls = [json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(pub_calls, [
            {"camera": "cam-yard", "time": "7.5", "exposure": None, "pos": None, "yaw": None},
            {"camera": "cam-hero", "time": "15.5", "exposure": None, "pos": None, "yaw": None},
        ])

        # 2. Private file at <art>/refs/reference_views.json auto-merges when --views is the default file.
        calls_log.unlink()
        private_file = art / "refs" / "reference_views.json"
        private_file.write_text(json.dumps([
            {"name": "v-hero", "hour": 9.25, "exposure_stops": 1.75,
             "subject_position": [1.25, 0.5, -3.5], "subject_yaw_degrees": 45.0},
        ]), encoding="utf-8")
        out_priv = self.root / "out-with-private"
        with unittest.mock.patch.object(sbs, "DEFAULT_VIEWS", public_views):
            self.assertEqual(sbs.run_views(art, public_views, out_priv, exe, frames=4, use_pil=False), 0)
        priv_calls = [json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(priv_calls, [
            {"camera": "cam-yard", "time": "7.5", "exposure": None, "pos": None, "yaw": None},
            {"camera": "cam-hero", "time": "9.25", "exposure": "1.75", "pos": "1.25,0.5,-3.5", "yaw": "45.0"},
        ])

        # 2b. Custom --views file does NOT auto-pick <art>/refs/reference_views.json (even if it exists
        # with different view names), while an explicit --private-views still merges into a custom --views file.
        custom_views = self.root / "custom-views.json"
        custom_views.write_text(json.dumps([
            {"name": "v-custom", "scene": "fixture", "camera": "cam-custom", "hour": 14.0,
             "size": [64, 48], "reference": "refs/wide.png", "crop": None},
        ]), encoding="utf-8")
        calls_log.unlink()
        out_custom = self.root / "out-custom-no-auto"
        with unittest.mock.patch.object(sbs, "DEFAULT_VIEWS", public_views):
            self.assertEqual(sbs.run_views(art, custom_views, out_custom, exe, frames=4, use_pil=False), 0)
        custom_calls = [json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(custom_calls, [
            {"camera": "cam-custom", "time": "14.0", "exposure": None, "pos": None, "yaw": None},
        ])

        custom_priv = self.root / "custom-private.json"
        custom_priv.write_text(json.dumps([
            {"name": "v-custom", "hour": 10.5, "exposure_stops": 1.25},
        ]), encoding="utf-8")
        calls_log.unlink()
        out_custom_priv = self.root / "out-custom-explicit-priv"
        with unittest.mock.patch.object(sbs, "DEFAULT_VIEWS", public_views):
            self.assertEqual(
                sbs.run_views(art, custom_views, out_custom_priv, exe, private_views=custom_priv, frames=4, use_pil=False),
                0,
            )
        custom_priv_calls = [json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(custom_priv_calls, [
            {"camera": "cam-custom", "time": "10.5", "exposure": "1.25", "pos": None, "yaw": None},
        ])

        # 3a. Unknown key in a private entry is refused with a clear message.
        bad_key = self.root / "private-bad-key.json"
        bad_key.write_text(json.dumps([
            {"name": "v-hero", "hour": 8.0, "palette": "warm"},
        ]), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            sbs.load_views(public_views, bad_key)
        self.assertIn("Unknown key", str(ctx.exception))
        self.assertIn("palette", str(ctx.exception))

        # 3b. View name absent from the public file is refused with a clear message.
        bad_name = self.root / "private-bad-name.json"
        bad_name.write_text(json.dumps([
            {"name": "v-missing", "hour": 8.0},
        ]), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            sbs.load_views(public_views, bad_name)
        self.assertIn("v-missing", str(ctx.exception))
        self.assertIn("absent from public views", str(ctx.exception))

    def test_private_views_refuses_null_hour(self):
        public_views = self.root / "public-hour.json"
        public_views.write_text(json.dumps([
            {"name": "v-hero", "scene": "fixture", "camera": "cam-hero", "hour": 15.5,
             "size": [48, 64], "reference": "refs/hero.png", "crop": None},
        ]), encoding="utf-8")

        # "hour": null in a private entry is refused clearly (cannot strip a view's hour).
        null_hour = self.root / "private-null-hour.json"
        null_hour.write_text(json.dumps([
            {"name": "v-hero", "hour": None},
        ]), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            sbs.load_views(public_views, null_hour)
        self.assertIn("hour", str(ctx.exception))
        self.assertIn("null", str(ctx.exception).lower())

        # Optional override keys still clear cleanly when set to null.
        clear_opt = self.root / "private-clear-opt.json"
        clear_opt.write_text(json.dumps([
            {"name": "v-hero", "exposure_stops": None},
        ]), encoding="utf-8")
        merged_opt = sbs.load_views(public_views, clear_opt)
        hero = next(v for v in merged_opt if v["name"] == "v-hero")
        self.assertEqual(hero["hour"], 15.5)
        self.assertNotIn("exposure_stops", hero)

    def _run_light_sheet_suite(self, use_pil):
        # Verify --light-sheet on the public playground/figure camera with recorded CLI invocations.
        ref = self.root / f"figure-ref-{use_pil}.png"
        write_solid_png(ref, 80, 80, (190, 150, 110))
        out = self.root / f"light-sheet-{use_pil}"
        write_solid_png(out / "ref-face-light-sheet.png", 10, 10, (5, 5, 5))
        write_solid_png(out / "ref-face-az99-12.00h-50deg-pair.png", 10, 10, (5, 5, 5))

        calls_log = self.root / f"calls-{use_pil}.jsonl"
        script = self.root / f"mock_light_{use_pil}.py"
        script.write_text(
            "import json, struct, sys, zlib\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "def val(f): return args[args.index(f) + 1]\n"
            f"with open({str(calls_log)!r}, 'a', encoding='utf-8') as fh:\n"
            "    fh.write(json.dumps({'scene': val('--scene'), 'camera': val('--camera'), "
            "'time': float(val('--time')), 'az': float(val('--light-azimuth'))}) + '\\n')\n"
            "w, h = (int(x) for x in val('--size').split('x'))\n"
            "out = Path(val('--capture'))\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            "def chunk(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)\n"
            "rows = (b'\\x00' + bytes((60, 120, 180)) * w) * h\n"
            "ihdr = struct.pack('>2I5B', w, h, 8, 2, 0, 0, 0)\n"
            "out.write_bytes(b'\\x89PNG\\r\\n\\x1a\\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))\n",
            encoding="utf-8",
        )
        if os.name == "nt":
            exe = self.root / f"mock_light_{use_pil}.cmd"
            exe.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        else:
            exe = self.root / f"mock_light_{use_pil}.sh"
            exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
            exe.chmod(exe.stat().st_mode | stat.S_IEXEC)

        rc = sbs.run_light_sheet(
            art=None, views_path=sbs.DEFAULT_VIEWS, out_dir=out, exe=exe,
            camera="ref-face", azimuths=[62.0], hours=[7.5, 10.5],
            scene_override="playground", reference_override=ref, frames=4, use_pil=use_pil,
        )
        self.assertEqual(rc, 0)
        # Stale pair removed; new pairs, quarter pairs, and sheet created.
        self.assertFalse((out / "ref-face-az99-12.00h-50deg-pair.png").exists())
        sheet = sbs._read_png_stdlib(out / "ref-face-light-sheet.png")
        self.assertGreater(sheet.width, 80 * 2 + 16)
        self.assertGreater(sheet.height, (80 + 28 + 48) * 2)
        pairs = sorted(out.glob("ref-face-az62-*deg-pair.png"))
        quarters = sorted(out.glob("ref-face-az62-*deg-pair-quarter.png"))
        self.assertEqual(len(pairs), 2)
        self.assertEqual(len(quarters), 2)
        calls = [json.loads(line) for line in calls_log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(calls, [
            {"scene": "playground", "camera": "ref-face", "time": 7.5, "az": 62.0},
            {"scene": "playground", "camera": "ref-face", "time": 10.5, "az": 62.0},
        ])

    def test_light_sheet_stdlib_and_pil(self):
        self._run_light_sheet_suite(use_pil=False)
        if sbs.HAS_PIL:
            self._run_light_sheet_suite(use_pil=True)

    def test_light_sheet_cli_missing_reference_fails(self):
        result = subprocess.run(
            [sys.executable, str(TOOLS / "side_by_side.py"),
             "--light-sheet", "ref-face", "--scene", "playground",
             "--azimuths", "62", "--hours", "16.10",
             "--reference", str(self.root / "missing-ref.png"),
             "--out", str(self.root / "out-missing")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("missing-ref.png", result.stderr)

    def test_private_views_skip_notice_help_and_light_sheet_conflict(self):
        art = self.root / "art-notice"
        (art / "refs").mkdir(parents=True)
        priv = art / "refs" / "reference_views.json"
        priv.write_text(json.dumps([{"name": "ref-face", "hour": 9.0}]), encoding="utf-8")
        custom_views = self.root / "custom-views.json"
        custom_views.write_text("[]", encoding="utf-8")

        # 1. Skipping an existing <art>/refs/reference_views.json prints one notice naming --private-views.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            resolved = sbs.resolve_private_views(art, None, custom_views)
        self.assertIsNone(resolved)
        notice_lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(notice_lines), 1, f"Expected one notice line, got: {buf.getvalue()!r}")
        self.assertIn(str(priv), notice_lines[0])
        self.assertIn("--private-views", notice_lines[0])

        # 2. --help accurately says auto-loading applies only when --views is the default file
        #    and is not used by --light-sheet.
        help_res = subprocess.run(
            [sys.executable, str(TOOLS / "side_by_side.py"), "--help"],
            capture_output=True, text=True, check=True,
        )
        help_norm = " ".join(help_res.stdout.split())
        self.assertIn("only when --views is the default", help_norm)
        self.assertIn("not used by --light-sheet", help_norm)

        # 3. --light-sheet combined with --private-views is refused cleanly instead of silently ignored.
        conflict = subprocess.run(
            [sys.executable, str(TOOLS / "side_by_side.py"),
             "--light-sheet", "ref-face", "--azimuths", "62", "--hours", "12",
             "--private-views", str(priv)],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(conflict.returncode, 0, conflict.stdout + conflict.stderr)
        self.assertIn("--private-views", conflict.stderr)
        self.assertIn("--light-sheet", conflict.stderr)

    def test_private_views_unreadable_json_names_file(self):
        public_views = self.root / "public-parse.json"
        public_views.write_text(json.dumps([
            {"name": "v-hero", "scene": "fixture", "camera": "cam-hero", "hour": 15.5,
             "size": [48, 64], "reference": "refs/hero.png", "crop": None},
        ]), encoding="utf-8")
        art = self.root / "art-bad-json"
        (art / "cooked").mkdir(parents=True)
        (art / "refs").mkdir(parents=True)
        bad_priv = art / "refs" / "reference_views.json"
        for label, raw in (("broken", b"{broken json"), ("empty", b""), ("encoding", b"\xff\xfe\x00\x80")):
            bad_priv.write_bytes(raw)
            with self.assertRaises(ValueError, msg=label) as ctx:
                sbs.load_views(public_views, bad_priv)
            self.assertIn(str(bad_priv), str(ctx.exception))
            cli = subprocess.run(
                [sys.executable, str(TOOLS / "side_by_side.py"),
                 "--art", str(art), "--views", str(public_views), "--private-views", str(bad_priv)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(cli.returncode, 0, label)
            self.assertNotIn("Traceback", cli.stdout + cli.stderr)
            self.assertIn(str(bad_priv), cli.stderr)

    def test_public_views_unreadable_json_names_file(self):
        art = self.root / "art-bad-public"
        (art / "cooked").mkdir(parents=True)
        bad_pub = self.root / "bad-public-views.json"
        for label, raw in (("broken", b"{broken json"), ("empty", b""), ("encoding", b"\xff\xfe\x00\x80")):
            bad_pub.write_bytes(raw)
            with self.assertRaises(ValueError, msg=label) as ctx:
                sbs.load_views(bad_pub)
            self.assertIn(str(bad_pub), str(ctx.exception))
            cli = subprocess.run(
                [sys.executable, str(TOOLS / "side_by_side.py"),
                 "--art", str(art), "--views", str(bad_pub)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(cli.returncode, 0, label)
            self.assertNotIn("Traceback", cli.stdout + cli.stderr)
            lines = [ln for ln in cli.stderr.splitlines() if ln.strip()]
            self.assertEqual(len(lines), 1, f"Expected one error line for {label}, got: {cli.stderr!r}")
            self.assertIn(str(bad_pub), lines[0])

    def test_light_sheet_prints_notice_when_private_views_present(self):
        art = self.root / "art-ls-notice"
        (art / "refs").mkdir(parents=True)
        priv = art / "refs" / "reference_views.json"
        # Broken JSON in the private file proves --light-sheet neither reads nor merges it.
        priv.write_bytes(b"{broken json")
        ref = self.root / "ls-ref.png"
        write_solid_png(ref, 64, 64, (180, 150, 120))
        out = self.root / "ls-out"

        script = self.root / "mock_ls_notice.py"
        script.write_text(
            "import struct, sys, zlib\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "def val(f): return args[args.index(f) + 1]\n"
            "w, h = (int(x) for x in val('--size').split('x'))\n"
            "out = Path(val('--capture'))\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            "def chunk(t, d): return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xffffffff)\n"
            "rows = (b'\\x00' + bytes((80, 110, 140)) * w) * h\n"
            "ihdr = struct.pack('>2I5B', w, h, 8, 2, 0, 0, 0)\n"
            "out.write_bytes(b'\\x89PNG\\r\\n\\x1a\\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b''))\n",
            encoding="utf-8",
        )
        if os.name == "nt":
            exe = self.root / "mock_ls_notice.cmd"
            exe.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        else:
            exe = self.root / "mock_ls_notice.sh"
            exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
            exe.chmod(exe.stat().st_mode | stat.S_IEXEC)

        # 1. With a private file present (unparseable JSON), --light-sheet prints one notice and still succeeds.
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = sbs.run_light_sheet(
                art=art, views_path=sbs.DEFAULT_VIEWS, out_dir=out, exe=exe,
                camera="ref-face", azimuths=[62.0], hours=[12.0],
                scene_override="playground", reference_override=ref, frames=4, use_pil=False,
            )
        self.assertEqual(rc, 0)
        notices = [ln for ln in buf.getvalue().splitlines() if "--light-sheet" in ln and str(priv) in ln]
        self.assertEqual(len(notices), 1, f"Expected one --light-sheet skip notice, got:\n{buf.getvalue()}")

        # 2. Without a private file, no skip notice is printed.
        priv.unlink()
        buf_none = io.StringIO()
        with contextlib.redirect_stdout(buf_none):
            rc2 = sbs.run_light_sheet(
                art=art, views_path=sbs.DEFAULT_VIEWS, out_dir=out, exe=exe,
                camera="ref-face", azimuths=[62.0], hours=[12.0],
                scene_override="playground", reference_override=ref, frames=4, use_pil=False,
            )
        self.assertEqual(rc2, 0)
        self.assertNotIn("does not use", buf_none.getvalue())
        self.assertNotIn("reference_views.json", buf_none.getvalue())


if __name__ == "__main__":
    unittest.main()
