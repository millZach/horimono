# Usage: python tools/perf.py [--art DIR] [--yard-only] [--out DIR] [--budget MS]
"""Measure uncapped camera paths, playground gameplay, and (when art is present) the eight official yard runs."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "perf"
EXE = ROOT / "build" / "release" / "bin" / ("horimono.exe" if os.name == "nt" else "horimono")

DEFAULT_BUDGET_MS = 13.3
MAX_PEAK_BYTES = 6_000_000_000  # 6 GB (item 27 limit)
YARD_WALK_FRAMES = 960
YARD_CLOSE_FRAMES = 600


def distribution(values):
    ordered = sorted(values)
    count = len(ordered)
    return (statistics.fmean(ordered), statistics.median(ordered),
            ordered[math.ceil(.99 * count) - 1], ordered[-1])


def gpu_clients():
    if not shutil.which("nvidia-smi"):
        return "nvidia-smi unavailable"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,name,used_memory", "--format=csv,noheader"],
            text=True, timeout=15,
        ).strip()
        return out if out else "NONE (clean)"
    except (OSError, subprocess.SubprocessError) as err:
        return f"error: {err}"


def measure(width, height, hour, *, out_root=OUT, exe=EXE, budget_check=False,
            gameplay=False, yard_mode=None, art=None, budget_override=None):
    size = f"{width}x{height}"
    warmup = 0 if budget_check else 60
    budget = 8.0 if budget_check else (DEFAULT_BUDGET_MS if budget_override is None else budget_override)
    frame_count = 600

    if yard_mode is not None:
        scene = "yard"
        camera = "follow"
        script = ROOT / "tests" / "scripts" / f"yard-{yard_mode}.json"
        frame_count = YARD_WALK_FRAMES if yard_mode == "walk" else YARD_CLOSE_FRAMES
        tag = f"yard-{yard_mode}-{size}-{hour}"
        label = f"yard {yard_mode} {size} {hour:g}h"
    elif gameplay:
        scene = "playground"
        camera = "follow"
        script = ROOT / "tests" / "scripts" / "walk-jump.json"
        tag = f"{size}-{hour}-playground"
        label = f"playground {size} {hour:g}h"
    else:
        scene = "test"
        camera = "wide" if budget_check else "path"
        script = None
        tag = f"{size}-{hour}" + ("-budget" if budget_check else "")
        label = f"test {camera} {size} {hour:g}h" + (" budget" if budget_check else "")

    folder = out_root / tag
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "timings.json"
    clock = f"{int(hour):02}:{int(round((hour % 1) * 60)):02}"
    print(f"\n[{label}] {size} at {clock}, {camera}, auto ({budget:g} ms), all effects on, "
          f"{warmup} warm-up + {frame_count} measured, no frame cap", flush=True)
    args = [exe, "--scene", scene, "--capture", folder / f"{camera}.png", "--camera", camera,
            "--size", size, "--time", str(hour), "--render-scale", "auto", "--warmup", str(warmup),
            "--frames", str(frame_count), "--timings", log]
    if art is not None and yard_mode is not None:
        args += ["--art", art]
    if budget_check or budget_override is not None:
        args += ["--frame-budget", str(budget)]
    if script is not None:
        args += ["--script", script]
    subprocess.run(args, check=True, timeout=300)

    data = json.loads(log.read_text(encoding="utf-8"))
    frames = data["frames"]
    if (len(frames) != frame_count or data["warmup"] != warmup or data["camera"] != camera
            or (data["width"], data["height"]) != (width, height)
            or abs(data["hours"] - hour) > 1e-3
            or data["render_scale"] != "auto" or abs(data["frame_budget_ms"] - budget) > 1e-3
            or not all(data["effects"][k] for k in ("shadows", "ambient", "reflections", "filter"))
            or not all(0 < s[k] < math.inf for k in ("gpu_ms", "frame_ms", "cpu_ms") for s in frames)):
        sys.exit(f"Incomplete measurement in {log}")

    if budget_check:
        print("Checking frames 301-600 after Auto settles")
        frames = frames[-300:]
    sizes = sorted({(s["render_width"], s["render_height"]) for s in frames})
    peak_bytes = data["peak_graphics_bytes"]
    peak_mib = peak_bytes / 2**20
    print(f'{data["gpu"]} / {data["driver"]} / peak {peak_mib:.1f} MiB')
    print("Render sizes " + ", ".join(f"{w}x{h}" for w, h in sizes))
    print(f'{"ms":<16}{"mean":>9}{"median":>9}{"p99":>9}{"max":>9}')
    for title in ("Frame", "CPU", "GPU"):
        values = distribution(s[title.lower() + "_ms"] for s in frames)
        print(f'{title:<16}' + ''.join(f'{v:9.3f}' for v in values))
    pass_means = []
    for name in sorted({k for s in frames for k in s["gpu_pass_ms"]}):
        avg = statistics.fmean(s["gpu_pass_ms"].get(name, 0) for s in frames)
        pass_means.append((avg, name))
        print(f'  {name:<14}{avg:9.3f}')
    pass_means.sort(reverse=True)
    top5 = [(name, avg) for avg, name in pass_means[:5]]

    average, _, p99, slowest = distribution(s["frame_ms"] for s in frames)
    print(f"{1000 / average:.1f} fps, samples in {log}")
    if budget_check:
        passed = average <= 8.8 and len(sizes) == 1
        rule = "last 300 frame mean <= 8.8 ms, one render size"
    elif yard_mode is not None:
        passed = average <= 13.3 and p99 <= 16.6 and slowest <= 25.0 and peak_bytes <= MAX_PEAK_BYTES
        rule = "frame mean <= 13.3, p99 <= 16.6, max <= 25 ms, peak <= 6 GB"
    else:
        passed = average <= 13.3 and p99 <= 16.6 and slowest <= 25.0
        rule = "frame mean <= 13.3, p99 <= 16.6, max <= 25 ms"
    print(("PASS" if passed else "FAIL") + f" ({rule})", flush=True)
    return {
        "label": label,
        "yard_mode": yard_mode,
        "size": size,
        "hour": hour,
        "mean": average,
        "p99": p99,
        "max": slowest,
        "sizes": [f"{w}x{h}" for w, h in sizes],
        "peak_mib": peak_mib,
        "top5": top5,
        "passed": passed,
        "log": str(log),
    }


def print_yard_table(rows):
    if not rows:
        return
    print("\n## Official yard timing summary\n")
    print("| Run | Output | Hour | Mean ms | p99 ms | Max ms | Render sizes | Peak MiB | Top 5 GPU passes (ms) | Status |")
    print("| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |")
    for r in rows:
        top = ", ".join(f"{n} {v:.2f}" for n, v in r["top5"])
        print(f"| {r['yard_mode']} | {r['size']} | {r['hour']:g} | {r['mean']:.3f} | {r['p99']:.3f} | "
              f"{r['max']:.3f} | {', '.join(r['sizes'])} | {r['peak_mib']:.1f} | {top} | "
              f"{'PASS' if r['passed'] else 'FAIL'} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--art", type=Path, default=None,
                        help="Private art root holding cooked/yard.scene (default: ../horimono-art)")
    parser.add_argument("--yard-only", action="store_true",
                        help="Run only the eight official yard runs (requires cooked art)")
    parser.add_argument("--out", type=Path, default=OUT,
                        help="Output folder for timings and final frames (default: build/perf)")
    parser.add_argument("--exe", type=Path, default=EXE,
                        help="Path to the horimono executable")
    parser.add_argument("--budget", type=float, default=None,
                        help="Override default Auto frame budget in ms (for comparisons)")
    args = parser.parse_args()

    explicit_art = args.art is not None
    art = args.art if explicit_art else (ROOT.parent / "horimono-art")
    has_yard = (art / "cooked" / "yard.scene").is_file()
    if (explicit_art or args.yard_only) and not has_yard:
        sys.exit(f"Missing cooked yard at {art / 'cooked' / 'yard.scene'}. Run tatara-cook first.")

    print(f"GPU compute apps at start: {gpu_clients()}", flush=True)
    failed = []
    yard_rows = []
    if not args.yard_only:
        for width, height in ((1920, 1080), (2560, 1600)):
            for hour in (12, 22):
                r = measure(width, height, hour, out_root=args.out, exe=args.exe, budget_override=args.budget)
                if not r["passed"]:
                    failed.append(r["label"])
        r = measure(1920, 1080, 22, out_root=args.out, exe=args.exe, budget_check=True)
        if not r["passed"]:
            failed.append(r["label"])
        for width, height in ((1920, 1080), (2560, 1600)):
            r = measure(width, height, 7.5, out_root=args.out, exe=args.exe, gameplay=True,
                        budget_override=args.budget)
            if not r["passed"]:
                failed.append(r["label"])
    if has_yard:
        for mode in ("walk", "close"):
            for width, height in ((1920, 1080), (2560, 1600)):
                for hour in (7.5, 22):
                    r = measure(width, height, hour, out_root=args.out, exe=args.exe,
                                yard_mode=mode, art=art, budget_override=args.budget)
                    yard_rows.append(r)
                    if not r["passed"]:
                        failed.append(r["label"])
        print_yard_table(yard_rows)
    print(f"\nGPU compute apps at end: {gpu_clients()}", flush=True)
    if failed:
        sys.exit("Over limit for " + ", ".join(failed))


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        sys.exit(str(error))
