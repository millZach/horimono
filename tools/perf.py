# Usage: python tools/perf.py
"""Measure uncapped camera paths and gameplay, then check Auto against a tighter night budget."""
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "perf"
EXE = ROOT / "build" / "release" / "bin" / ("horimono.exe" if os.name == "nt" else "horimono")


def distribution(values):
    ordered = sorted(values)
    count = len(ordered)
    return (statistics.fmean(ordered), statistics.median(ordered),
            ordered[math.ceil(.99 * count) - 1], ordered[-1])


def measure(width, height, hour, *, budget_check=False, gameplay=False):
    size = f"{width}x{height}"
    camera = "wide" if budget_check else "path"
    if gameplay:
        camera = "follow"
    warmup = 0 if budget_check else 60
    budget = 8 if budget_check else 14
    folder = OUT / (f"{size}-{hour}" + ("-budget" if budget_check else "-playground" if gameplay else ""))
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "timings.json"
    clock = f"{int(hour):02}:{int((hour % 1) * 60):02}"
    print(f"\n{size} at {clock}, {camera}, auto ({budget} ms), all effects on, "
          f"{warmup} warm-up + 600 measured, no frame cap", flush=True)
    args = [EXE, "--scene", "playground" if gameplay else "test", "--capture", folder / f"{camera}.png", "--camera", camera,
            "--size", size, "--time", str(hour), "--render-scale", "auto", "--warmup", str(warmup),
            "--frames", "600", "--timings", log]
    if budget_check:
        args += ["--frame-budget", str(budget)]
    if gameplay:
        args += ["--script", ROOT / "tests/scripts/walk-jump.json"]
    subprocess.run(args, check=True)
    data = json.loads(log.read_text())
    frames = data["frames"]
    if (len(frames) != 600 or data["warmup"] != warmup or data["camera"] != camera
            or (data["width"], data["height"], data["hours"]) != (width, height, hour)
            or data["render_scale"] != "auto" or data["frame_budget_ms"] != budget
            or not all(data["effects"][k] for k in ("shadows", "ambient", "reflections", "filter"))
            or not all(0 < s[k] < math.inf for k in ("gpu_ms", "frame_ms", "cpu_ms") for s in frames)):
        sys.exit("Incomplete measurement")
    if budget_check:
        print("Checking frames 301-600 after Auto settles")
        frames = frames[-300:]
    sizes = sorted({(s["render_width"], s["render_height"]) for s in frames})
    print(f'{data["gpu"]} / {data["driver"]} / peak {data["peak_graphics_bytes"] / 2**20:.1f} MiB')
    print("Render sizes " + ", ".join(f"{w}x{h}" for w, h in sizes))
    print(f'{"ms":<16}{"mean":>9}{"median":>9}{"p99":>9}{"max":>9}')
    for title in ("Frame", "CPU", "GPU"):
        values = distribution(s[title.lower() + "_ms"] for s in frames)
        print(f'{title:<16}' + ''.join(f'{v:9.3f}' for v in values))
    # A frame at native size has no separate tone mapping pass.
    for name in sorted({k for s in frames for k in s["gpu_pass_ms"]}):
        average = statistics.fmean(s["gpu_pass_ms"].get(name, 0) for s in frames)
        print(f'  {name:<14}{average:9.3f}')
    average, _, p99, slowest = distribution(s["frame_ms"] for s in frames)
    print(f"{1000 / average:.1f} fps, samples in {log}")
    if budget_check:
        passed = average <= 8.8 and len(sizes) == 1
        rule = "last 300 frame mean <= 8.8 ms, one render size"
    else:
        passed = average <= 13.3 and p99 <= 16.6 and slowest <= 25
        rule = "frame mean <= 13.3, p99 <= 16.6, max <= 25 ms"
    print(("PASS" if passed else "FAIL") + f" ({rule})")
    return passed


def main():
    failed = []
    for width, height in ((1920, 1080), (2560, 1600)):
        for hour in (12, 22):
            if not measure(width, height, hour):
                failed.append(f"{width}x{height} at {hour}:00")
    if not measure(1920, 1080, 22, budget_check=True):
        failed.append("1920x1080 wide at 22:00 with 8 ms budget")
    for width, height in ((1920, 1080), (2560, 1600)):
        if not measure(width, height, 7.5, gameplay=True):
            failed.append(f"{width}x{height} playground at 07:30")
    if failed:
        sys.exit("Over limit for " + ", ".join(failed))


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
