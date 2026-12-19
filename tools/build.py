# Usage: python tools/build.py [--jobs 4] [--debug] [--frame-check] [--package] [--art DIR] [--write-yard-goldens] [--no-build]
"""The same configure, shader, compile and test path on both desktops."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
VCPKG = ROOT / ".vcpkg"
WINDOWS = os.name == "nt"
SUFFIX = ".exe" if WINDOWS else ""


def run(*args, cwd=ROOT, env=None, timeout=None):
    print("+", *args, flush=True)
    subprocess.run(args, check=True, cwd=cwd, env=env, timeout=timeout)


def compiler_environment():
    env = os.environ.copy()
    if not WINDOWS or (shutil.which("cl.exe") and env.get("INCLUDE")):
        return env
    # Accept a normal Windows terminal as well as a Developer Command Prompt.
    locator = Path(env["PROGRAMFILES(X86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    installation = subprocess.check_output([
        locator, "-latest", "-products", "*", "-requires",
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"
    ], text=True).strip()
    if not installation:
        sys.exit("Install Visual Studio C++ x64 tools and the Windows SDK.")
    setup = Path(installation) / "Common7/Tools/VsDevCmd.bat"
    command = f'cmd.exe /d /s /u /c ""{setup}" -no_logo -arch=x64 -host_arch=x64 >nul && set"'
    lines = subprocess.check_output(command, encoding="utf-16le").splitlines()
    return {k.upper(): v for k, v in (line.split("=", 1) for line in lines if line.find("=") > 0)}


def bootstrap(env):
    # One Git object pins both the executable's bootstrap checksums and the ports.
    pin = json.loads((ROOT / "vcpkg.json").read_text())["builtin-baseline"]
    VCPKG.mkdir(exist_ok=True)
    if not (VCPKG / ".git").is_dir():
        run("git", "init", "--quiet", cwd=VCPKG)
    head = subprocess.run(["git", "rev-parse", "--verify", "-q", "HEAD"],
                          cwd=VCPKG, text=True, stdout=subprocess.PIPE).stdout.strip()
    if head != pin:
        run("git", "fetch", "--depth=1", "https://github.com/microsoft/vcpkg.git", pin, cwd=VCPKG)
        run("git", "checkout", "--detach", pin, cwd=VCPKG)
    if head != pin or not (VCPKG / ("vcpkg" + SUFFIX)).is_file():
        script = "bootstrap-vcpkg.bat" if WINDOWS else "bootstrap-vcpkg.sh"
        run(VCPKG / script, "-disableMetrics", env=env, cwd=VCPKG)


def check_scale_change(exe, compare, out, env):
    # Force Auto to its floor after the first 16 GPU samples. Warm-up renders
    # 60 extra frames before scene time zero, so the drum and reflection have
    # the same pose in both captures, with 1 vs 61 frames at the new size.
    first, settled = out / "scale-change.png", out / "scale-settled.png"
    full, floor = (1920, 1080), (1152, 648)
    for image, warmup in ((first, 0), (settled, 60)):
        log = image.with_suffix(".json")
        run(exe, "--scene", "test", "--validate", "--capture", image, "--timings", log, "--size", "1920x1080",
            "--camera", "wide", "--time", "22", "--render-scale", "auto", "--frame-budget", "0.5",
            "--warmup", str(warmup), "--frames", "17", env=env)
        data = json.loads(log.read_text())
        sizes = [(s["render_width"], s["render_height"]) for s in data["frames"]]
        expected = [full] * 16 + [floor] if warmup == 0 else [floor] * 17
        if data["warmup"] != warmup or sizes != expected:
            sys.exit(f"Expected Auto to drop from 1920x1080 to 1152x648 on frame 17. See {log}")
    run(compare, settled, first, "--scale-change", env=env)


def check_scale_mode_switch(exe, compare, out, env):
    # Switching Auto <-> Fixed 100% mid-run rebuilds the FrameGraph (and above
    # 1080p also changes the backing allocation size). Carried-over history and
    # tracked layouts must keep validation clean and the output within tolerance.
    for tag, size_str, frames_check in (("720p", "1280x720", (11, 23, 43)),
                                        ("1600p", "2560x1600", (11, 23, 43))):
        sub = out / f"mode-switch-{tag}"
        sub.mkdir(exist_ok=True)
        for frame_count in frames_check:
            sw_img = sub / f"sw-f{frame_count}.png"
            ref_img = sub / f"ref-f{frame_count}.png"
            run(exe, "--scene", "test", "--camera", "wide", "--time", "12", "--validate",
                "--size", size_str, "--render-scale", "auto",
                "--switch-scale", "10:1.0", "--switch-scale", "22:auto",
                "--frames", str(frame_count), "--capture", sw_img, env=env, timeout=180)
            run(exe, "--scene", "test", "--camera", "wide", "--time", "12", "--validate",
                "--size", size_str, "--render-scale", "auto",
                "--frames", str(frame_count), "--capture", ref_img, env=env, timeout=180)
            run(compare, ref_img, sw_img, "--mode-switch", env=env, timeout=60)
    # Also exercise the half-resolution indirect-light history path under a
    # moving camera and repeated backing-size switches above 1080p so a wrong
    # previous-allocation size in indirect.hlsli fails the check clearly.
    ind_sub = out / "mode-switch-indirect-1600p"
    ind_sub.mkdir(exist_ok=True)
    rapid_switches = []
    for i in range(26):
        rapid_switches += ["--switch-scale", f"{10 + i}:{'1.0' if i % 2 == 0 else 'auto'}"]
    ind_sw = ind_sub / "sw-f36.png"
    ind_ref = ind_sub / "ref-f36.png"
    run(exe, "--scene", "playground", "--camera", "follow",
        "--script", ROOT / "tests/scripts/wall.json", "--view", "indirect", "--validate",
        "--size", "2560x1600", "--render-scale", "auto", *rapid_switches,
        "--frames", "36", "--capture", ind_sw, env=env, timeout=180)
    run(exe, "--scene", "playground", "--camera", "follow",
        "--script", ROOT / "tests/scripts/wall.json", "--view", "indirect", "--validate",
        "--size", "2560x1600", "--render-scale", "auto",
        "--frames", "36", "--capture", ind_ref, env=env, timeout=180)
    run(compare, ind_ref, ind_sw, "--mode-switch", env=env, timeout=60)


def check_poison_margin(exe, out, env):
    # Fill every render-sized transient and history margin outside the active
    # 0.75-scale corner with NaN/Inf and bright magenta every frame; output must
    # stay byte-identical to the unpoisoned 0.75-scale render with validation on.
    sub = out / "poison-margin"
    sub.mkdir(exist_ok=True)
    for tag, scene, cam, size_str in (("test-1080p", "test", "wide", "1920x1080"),
                                      ("materials-eye", "materials", "eye", "960x540")):
        clean = sub / f"{tag}-clean.png"
        run(exe, "--scene", scene, "--camera", cam, "--time", "12", "--validate",
            "--size", size_str, "--render-scale", "0.75", "--frames", "12",
            "--capture", clean, env=env, timeout=180)
        clean_hash = hashlib.sha256(clean.read_bytes()).hexdigest()
        for mode in ("nan", "magenta"):
            poisoned = sub / f"{tag}-{mode}.png"
            run(exe, "--scene", scene, "--camera", cam, "--time", "12", "--validate",
                "--size", size_str, "--render-scale", "0.75", "--poison-margin", mode,
                "--frames", "12", "--capture", poisoned, env=env, timeout=180)
            got_hash = hashlib.sha256(poisoned.read_bytes()).hexdigest()
            if got_hash != clean_hash:
                sys.exit(f"Margin poison ({mode}) changed output for {tag}: {got_hash} != {clean_hash}")
            print(f"PASS poison-margin {tag} ({mode}): byte-identical ({got_hash[:16]}...)", flush=True)


def yard_golden_views(art: Path | None = None):
    import side_by_side as sbs
    try:
        private_path = sbs.resolve_private_views(art)
        views = sbs.load_views(ROOT / "tools" / "reference_views.json", private_path)
    except ValueError as error:
        sys.exit(str(error))
    entries = []
    for v in views:
        extra = []
        if v.get("exposure_stops") is not None:
            extra.extend(["--exposure-stops", str(float(v["exposure_stops"]))])
        if v.get("subject_position") is not None:
            sp = v["subject_position"]
            extra.extend(["--subject-position", f"{float(sp[0])},{float(sp[1])},{float(sp[2])}"])
        if v.get("subject_yaw_degrees") is not None:
            extra.extend(["--subject-yaw", str(float(v["subject_yaw_degrees"]))])
        entries.append((f"yard-{v['name']}", v["camera"], v["hour"], extra, []))
    entries.append(("yard-night", "ref-yard", 22, [], ["--night"]))
    return entries


def is_public_repo_root(path: Path) -> bool:
    return ((path / "engine" / "include" / "tatara" / "application.hpp").is_file()
            and (path / "tools" / "build.py").is_file())


def ensure_outside_public_repo(path: Path):
    resolved = path.resolve()
    root_resolved = ROOT.resolve()
    for candidate in (resolved, *resolved.parents):
        if candidate == root_resolved or is_public_repo_root(candidate):
            sys.exit(f"Refusing to write private yard goldens inside the public repo: {resolved}")
    return resolved


def write_yard_goldens(build, art: Path, env):
    dest = ensure_outside_public_repo(art / "golden" / "yard")
    cooked = art / "cooked" / "yard.scene"
    if not cooked.is_file():
        sys.exit(f"Missing cooked yard at {cooked}. Run tatara-cook first.")
    exe = build / "bin" / ("horimono" + SUFFIX)
    compare = build / "bin" / ("compare_frames" + SUFFIX)
    views = yard_golden_views(art)
    dest.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{dest.name}.tmp.", dir=dest.parent))
    failed = []
    try:
        for name, cam, hour, extra, flags in views:
            target = stage / f"{name}.png"
            cmd = [exe, "--art", art, "--scene", "yard", "--camera", cam, "--time", str(hour), *extra,
                   "--validate", "--size", "960x540", "--frames", "64", "--capture", target]
            print("+", *cmd, flush=True)
            cap = subprocess.run(cmd, cwd=ROOT, env=env, timeout=180)
            if cap.returncode != 0 or not target.is_file():
                print(f"FAIL {name} (capture exited {cap.returncode})", flush=True)
                failed.append(name)
                continue
            if flags:
                # Verify night brightness floor without modifying existing goldens.
                cmp_cmd = [compare, target, target, *flags]
                print("+", *cmp_cmd, flush=True)
                cmp = subprocess.run(cmp_cmd, cwd=ROOT, env=env, timeout=60)
                if cmp.returncode != 0:
                    failed.append(name)
            else:
                print(f"PASS {target} (captured)", flush=True)
        if failed:
            if failed == ["yard-night"]:
                print("No yard goldens written: yard-night failed the 40/255 night brightness floor "
                      "(no yard golden is recorded until night eye-adaptation pictures are reviewed); "
                      "existing goldens left untouched.", flush=True)
            else:
                print(f"No yard goldens written; failed views: {', '.join(failed)}; "
                      "existing goldens left untouched.", flush=True)
            sys.exit(1)
        backup = None
        if dest.exists():
            backup = dest.parent / f".{dest.name}.old.{os.getpid()}"
            if backup.exists():
                shutil.rmtree(backup)
            dest.rename(backup)
        try:
            stage.rename(dest)
        except OSError:
            if backup is not None and backup.exists() and not dest.exists():
                backup.rename(dest)
            raise
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        print(f"Wrote {len(views)} yard goldens to {dest}", flush=True)
    finally:
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)


def check_yard_goldens(build, art: Path, env, explicit_art: bool):
    cooked = art / "cooked" / "yard.scene"
    if not cooked.is_file():
        if explicit_art:
            sys.exit(f"Missing cooked yard at {cooked}. Run tatara-cook first.")
        return
    goldens = art / "golden" / "yard"
    if not goldens.is_dir():
        if explicit_art:
            sys.exit(f"Missing yard goldens in {goldens}. Record them with --art {art} --write-yard-goldens.")
        print(f"Skipping yard golden checks: no goldens in {goldens}", flush=True)
        return
    exe = build / "bin" / ("horimono" + SUFFIX)
    compare = build / "bin" / ("compare_frames" + SUFFIX)
    out = build / "frames" / "yard"
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, cam, hour, extra, flags in yard_golden_views(art):
        golden = goldens / f"{name}.png"
        if not golden.is_file():
            print(f"FAIL {name}: missing golden {golden}", flush=True)
            failed.append(name)
            continue
        actual = out / f"{name}.png"
        cmd = [exe, "--art", art, "--scene", "yard", "--camera", cam, "--time", str(hour), *extra,
               "--validate", "--size", "960x540", "--frames", "64", "--capture", actual]
        print("+", *cmd, flush=True)
        cap = subprocess.run(cmd, cwd=ROOT, env=env, timeout=180)
        if cap.returncode != 0 or not actual.is_file():
            print(f"FAIL {name} (capture exited {cap.returncode})", flush=True)
            failed.append(name)
            continue
        cmp_cmd = [compare, golden, actual, *flags]
        print("+", *cmp_cmd, flush=True)
        cmp = subprocess.run(cmp_cmd, cwd=ROOT, env=env, timeout=60)
        if cmp.returncode != 0:
            failed.append(name)
    if failed:
        if failed == ["yard-night"]:
            print("Yard frame-check failed on yard-night only (below the 40/255 night brightness floor; "
                  "no yard golden is recorded until night eye-adaptation pictures are reviewed).", flush=True)
            sys.exit(1)
        sys.exit("Yard frame-check failed for: " + ", ".join(failed))


def check_frames(build, env, art=None, explicit_art=False):
    exe = build / "bin" / ("horimono" + SUFFIX)
    compare = build / "bin" / ("compare_frames" + SUFFIX)
    out = build / "frames"
    out.mkdir(exist_ok=True)
    for name, camera, hour in (("wide", "wide", 12), ("dusk", "wide", 17.9), ("night", "wide", 22),
                               ("spheres", "spheres", 12), ("basin", "basin", 12), ("gate", "gate", 12),
                               ("wide-scaled", "wide", 12),
                               ("fixture-wide", "wide", 12), ("fixture-cutout", "cutout", 12)):
        image = out / (name + ".png")
        scene = "fixture" if name.startswith("fixture-") else "test"
        args = [exe, "--scene", scene, "--validate", "--camera", camera, "--time", str(hour)]
        if name == "wide-scaled":
            args += ["--size", "1920x1080", "--render-scale", "0.75"]
        else:
            args += ["--size", "960x540"]
        run(*args, "--capture", image, "--frames", "60", env=env, timeout=180)
        flags = {"night": ["--night"], "wide-scaled": ["--scaled"]}.get(name, [])
        run(compare, ROOT / "tests/golden" / image.name, image, *flags, env=env, timeout=60)
        if name == "wide":
            next_frame = out / "wide61.png"
            run(*args, "--capture", next_frame, "--frames", "61", env=env, timeout=180)
            run(compare, image, next_frame, "--stability", env=env, timeout=60)
    check_scale_change(exe, compare, out, env)
    check_scale_mode_switch(exe, compare, out, env)
    check_poison_margin(exe, out, env)
    for script, camera, frames in (("walk", "stride", 52), ("jump", "follow", 73),
                                   ("wall", "follow", 142), ("close", "follow", 60)):
        image = out / f"playground-{script}.png"
        run(exe, "--scene", "playground", "--camera", camera, "--validate", "--size", "960x540",
            "--script", ROOT / "tests/scripts" / f"{script}.json", "--frames", str(frames),
            "--capture", image, env=env, timeout=180)
        run(compare, ROOT / "tests/golden" / image.name, image, env=env, timeout=60)
    for cam in ("skin", "eye", "hair", "cloth", "branch"):
        image = out / f"materials-{cam}.png"
        run(exe, "--scene", "materials", "--camera", cam, "--validate", "--size", "960x540",
            "--frames", "60", "--capture", image, env=env, timeout=180)
        run(compare, ROOT / "tests/golden" / image.name, image, env=env, timeout=60)
    run(sys.executable, ROOT / "tools/check_invalid_numbers.py", exe, compare, build / "bin/fixtures",
        out / "invalid-numbers", env=env, timeout=300)
    cooker = build / "bin" / ("tatara-cook" + SUFFIX)
    run(sys.executable, ROOT / "tools/check_eye_adapt.py", exe, cooker, compare, ROOT / "tests/assets",
        out / "eye-adapt", env=env, timeout=300)
    if art is not None:
        check_yard_goldens(build, art, env, explicit_art)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", "-j", type=int, default=4)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--frame-check", action="store_true",
                        help="check goldens (thirteen baseline, five materials, plus six yard goldens when art is present), stability and a scale change")
    parser.add_argument("--art", type=Path, default=None,
                        help="private art root holding cooked/ and golden/yard/ (default: ../horimono-art)")
    parser.add_argument("--write-yard-goldens", action="store_true",
                        help="capture and record the six yard goldens into <art>/golden/yard/")
    parser.add_argument("--no-build", action="store_true",
                        help="skip configure/build/ctest and run only frame checks or golden capture")
    parser.add_argument("--package", action="store_true", help="stage and archive the release")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.debug and args.package:
        parser.error("packages use the release build")
    if args.no_build and not (args.frame_check or args.write_yard_goldens):
        parser.error("--no-build requires --frame-check or --write-yard-goldens")
    env = compiler_environment()
    preset = "debug" if args.debug else "release"
    build = ROOT / "build" / preset
    if not args.no_build:
        env["TATARA_TRIPLET"] = "x64-windows-static" if WINDOWS else "x64-linux-desktop"
        env.update(VCPKG_ROOT=str(VCPKG), VCPKG_DISABLE_METRICS="1", VCPKG_MAX_CONCURRENCY=str(args.jobs))
        cache = VCPKG / "archives"
        cache.mkdir(parents=True, exist_ok=True)
        env.setdefault("VCPKG_DEFAULT_BINARY_CACHE", str(cache))
        bootstrap(env)
        run("cmake", "--preset", preset, env=env)
        run("cmake", "--build", build, "--parallel", str(args.jobs), env=env)
        run("ctest", "--test-dir", build, "--output-on-failure", env=env)
    explicit_art = args.art is not None
    art = args.art if explicit_art else (ROOT.parent / "horimono-art")
    if args.write_yard_goldens:
        write_yard_goldens(build, art, env)
    if args.frame_check:
        check_frames(build, env, art=art, explicit_art=explicit_art)
    if args.package:
        stage = build / "package"
        if stage.exists():
            shutil.rmtree(stage)
        run("cmake", "--install", build, "--prefix", stage, env=env)
        run(stage / ("horimono" + SUFFIX), "--version", cwd=ROOT.parent, env=env)
        platform = "windows" if WINDOWS else "linux"
        print(shutil.make_archive(str(ROOT / "build" / ("horimono-" + platform)),
                                  "zip" if WINDOWS else "gztar", stage))


if __name__ == "__main__":
    try:
        main()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        sys.exit(str(error))
