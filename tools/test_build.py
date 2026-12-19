# Usage: python tools/test_build.py
"""Test private-repo golden guard and atomic yard golden staging in tools/build.py (no GPU or private art)."""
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

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import build as build_tool
import perf as perf_tool


def make_wrapper(folder: Path, name: str, script_text: str) -> Path:
    script = folder / f"{name}.py"
    script.write_text(script_text, encoding="utf-8")
    if os.name == "nt":
        wrapper = folder / f"{name}.exe"
        # Use .cmd on Windows if invoking through wrapper; build.py uses SUFFIX = .exe,
        # so monkeypatch SUFFIX in tests when running fake scripts.
        cmd = folder / f"{name}.cmd"
        cmd.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        return cmd
    wrapper = folder / name
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return wrapper


class BuildGoldenTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_guard_refuses_inside_checkout_and_sibling_checkouts(self):
        # Direct path inside current checkout
        with self.assertRaises(SystemExit) as ctx:
            build_tool.ensure_outside_public_repo(build_tool.ROOT / "build" / "bad" / "golden" / "yard")
        self.assertIn("Refusing to write private yard goldens", str(ctx.exception))

        # Relative '..' path resolving inside checkout
        with self.assertRaises(SystemExit):
            build_tool.ensure_outside_public_repo(build_tool.ROOT / "tools" / ".." / "golden" / "yard")

        # Separate checkout / worktree holding public repo marker files
        other_repo = self.root / "other-checkout"
        (other_repo / "engine" / "include" / "tatara").mkdir(parents=True)
        (other_repo / "engine" / "include" / "tatara" / "application.hpp").write_text("// marker\n")
        (other_repo / "tools").mkdir(parents=True)
        (other_repo / "tools" / "build.py").write_text("# marker\n")
        with self.assertRaises(SystemExit) as ctx2:
            build_tool.ensure_outside_public_repo(other_repo / "art" / "golden" / "yard")
        self.assertIn("Refusing to write private yard goldens", str(ctx2.exception))

        # Symlink pointing inside the public repo (POSIX / when symlinks allowed)
        if os.name != "nt":
            link = self.root / "sneaky-link"
            link.symlink_to(build_tool.ROOT / "build")
            with self.assertRaises(SystemExit):
                build_tool.ensure_outside_public_repo(link / "golden" / "yard")

        # External art folder outside any public checkout is allowed
        external = self.root / "private-art" / "golden" / "yard"
        self.assertEqual(build_tool.ensure_outside_public_repo(external), external.resolve())

    def test_write_yard_goldens_stages_atomically(self):
        fake_build = self.root / "fake-build"
        bin_dir = fake_build / "bin"
        bin_dir.mkdir(parents=True)
        art = self.root / "art"
        (art / "cooked").mkdir(parents=True)
        (art / "cooked" / "yard.scene").write_bytes(b"cooked")
        existing = art / "golden" / "yard"
        existing.mkdir(parents=True)
        (existing / "yard-ref-yard.png").write_bytes(b"OLD_GOLDEN")

        make_wrapper(
            bin_dir, "horimono",
            "import sys\nfrom pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "out = Path(args[args.index('--capture') + 1])\n"
            "out.parent.mkdir(parents=True, exist_ok=True)\n"
            "out.write_bytes(b'NEW_GOLDEN_' + out.name.encode())\n",
        )
        make_wrapper(
            bin_dir, "compare_frames",
            "import os, sys\n"
            "if '--night' in sys.argv and os.environ.get('FAIL_NIGHT') == '1':\n"
            "    print('FAIL ' + sys.argv[2] + '  mean brightness 36.47/255')\n"
            "    sys.exit(1)\n"
            "print('PASS ' + sys.argv[2] + '  mean brightness 45.0/255')\n",
        )

        old_suffix = build_tool.SUFFIX
        build_tool.SUFFIX = ".cmd" if os.name == "nt" else ""
        try:
            # 1. Night floor fails -> existing goldens untouched and staging dir cleaned up.
            env = {**os.environ, "FAIL_NIGHT": "1"}
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as ctx:
                    build_tool.write_yard_goldens(fake_build, art, env)
            self.assertEqual(ctx.exception.code, 1)
            self.assertIn("yard-night failed the 40/255 night brightness floor", buf.getvalue())
            self.assertEqual((existing / "yard-ref-yard.png").read_bytes(), b"OLD_GOLDEN")
            self.assertFalse((existing / "yard-ref-face.png").exists())
            self.assertEqual(list((art / "golden").glob(".yard.tmp.*")), [])

            # 2. All 6 pass -> atomically replaces destination with all 6 new goldens.
            env_ok = {**os.environ, "FAIL_NIGHT": "0"}
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                build_tool.write_yard_goldens(fake_build, art, env_ok)
            self.assertIn("Wrote 6 yard goldens", buf2.getvalue())
            self.assertEqual((existing / "yard-ref-yard.png").read_bytes(), b"NEW_GOLDEN_yard-ref-yard.png")
            self.assertEqual((existing / "yard-night.png").read_bytes(), b"NEW_GOLDEN_yard-night.png")
            self.assertEqual(len(list(existing.glob("*.png"))), 6)
            self.assertEqual(list((art / "golden").glob(".yard.*")), [])
        finally:
            build_tool.SUFFIX = old_suffix

    def test_bad_private_views_prints_one_line_and_leaves_no_temp_folder(self):
        art = self.root / "bad-priv-art"
        (art / "cooked").mkdir(parents=True)
        (art / "cooked" / "yard.scene").write_bytes(b"cooked")
        (art / "refs").mkdir(parents=True)
        priv = art / "refs" / "reference_views.json"

        cases = [
            (json.dumps([{"name": "ref-face", "hour": None}]).encode("utf-8"), "hour"),
            (json.dumps([{"name": "ref-face", "palette": "warm"}]).encode("utf-8"), "Unknown key"),
            (json.dumps([{"name": "v-missing", "hour": 8.0}]).encode("utf-8"), "absent from public views"),
            (b"{broken json", str(priv)),
            (b"", str(priv)),
            (b"\xff\xfe\x00\x80", str(priv)),
        ]
        for body, needle in cases:
            priv.write_bytes(body)
            res = subprocess.run(
                [sys.executable, str(TOOLS / "build.py"), "--no-build", "--write-yard-goldens", "--art", str(art)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertNotIn("Traceback", res.stdout + res.stderr)
            lines = [ln for ln in res.stderr.splitlines() if ln.strip()]
            self.assertEqual(len(lines), 1, f"Expected one error line, got: {res.stderr!r}")
            self.assertIn(str(priv), lines[0])
            self.assertIn(needle, lines[0])
            self.assertFalse((art / "golden").exists(), "Bad private views must not create golden/ or .yard.tmp.*")

    def test_unrelated_json_error_keeps_traceback(self):
        # Catching ValueError only around yard_golden_views must not hide tracebacks
        # from unrelated JSON errors (such as a damaged vcpkg.json). Guard subprocess.run
        # so that if bootstrap ever skips Path.read_text('vcpkg.json'), the test fails
        # immediately instead of launching git/cmake/ctest recursively.
        runner = (
            "import pathlib, runpy, subprocess, sys\n"
            "orig = pathlib.Path.read_text\n"
            "def fake_read(self, *a, **kw):\n"
            "    if self.name == 'vcpkg.json': return '{broken'\n"
            "    return orig(self, *a, **kw)\n"
            "pathlib.Path.read_text = fake_read\n"
            "real_run = subprocess.run\n"
            "blocked = {'git', 'git.exe', 'cmake', 'cmake.exe', 'ctest', 'ctest.exe',\n"
            "           'bootstrap-vcpkg.sh', 'bootstrap-vcpkg.bat'}\n"
            "def guarded(args, *a, **kw):\n"
            "    prog = str(args[0]) if isinstance(args, (list, tuple)) else str(args)\n"
            "    if pathlib.Path(prog).name.lower() in blocked:\n"
            "        sys.exit(f'Refused to start {prog!r} past the damaged vcpkg.json')\n"
            "    return real_run(args, *a, **kw)\n"
            "subprocess.run = guarded\n"
            f"sys.argv = [{str(TOOLS / 'build.py')!r}]\n"
            f"runpy.run_path({str(TOOLS / 'build.py')!r}, run_name='__main__')\n"
        )
        res = subprocess.run([sys.executable, "-c", runner], capture_output=True, text=True, check=False)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Traceback", res.stderr)
        self.assertIn("JSONDecodeError", res.stderr)


class PerfHelperTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_final_position_check_enforces_one_meter_tolerance(self):
        script = self.root / "yard-walk.json"
        script.write_text("[]", encoding="utf-8")
        expected = self.root / "yard-walk.expected.json"
        expected.write_text('{"final_position": [10.0, 0.0, 5.0], "tolerance_meters": 1.0}\n', encoding="utf-8")
        ok, info = perf_tool.check_final_position({"final_position": [10.4, 0.0, 5.3]}, script, True)
        self.assertTrue(ok)
        self.assertLess(info["error_m"], 1.0)
        bad, info2 = perf_tool.check_final_position({"final_position": [11.5, 0.0, 5.0]}, script, True)
        self.assertFalse(bad)
        self.assertGreater(info2["error_m"], 1.0)
        missing, _ = perf_tool.check_final_position({}, script, True)
        self.assertFalse(missing)

    def test_table_title_names_non_default_budget(self):
        row = {
            "yard_mode": "walk", "size": "1920x1080", "hour": 7.5,
            "mean": 11.0, "p99": 14.0, "max": 18.0, "sizes": ["1920x1080"],
            "peak_mib": 2000.0, "top5": [("Lighting", 2.0)], "passed": True,
        }
        self.assertIn("## Official yard timing summary", perf_tool.format_yard_table([row]))
        custom = perf_tool.format_yard_table([row], budget_override=14.0)
        self.assertNotIn("Official", custom)
        self.assertIn("Auto budget 14 ms, non-default", custom)
        shared = perf_tool.format_yard_table([row], allow_shared=True)
        self.assertIn("[shared card]", shared)

    def test_require_clean_gpu_blocks_shared_card_unless_allowed(self):
        orig = perf_tool.query_gpu_clients
        perf_tool.query_gpu_clients = lambda: {
            "available": True, "clean": False,
            "apps": [{"pid": "123", "name": "blender", "used_memory": "1000 MiB"}],
            "summary": "123 blender (1000 MiB)",
        }
        try:
            with self.assertRaises(SystemExit) as ctx:
                perf_tool.require_clean_gpu("test", allow_shared=False)
            self.assertIn("blender", str(ctx.exception))
            info = perf_tool.require_clean_gpu("test", allow_shared=True)
            self.assertFalse(info["clean"])
        finally:
            perf_tool.query_gpu_clients = orig


if __name__ == "__main__":
    unittest.main()
