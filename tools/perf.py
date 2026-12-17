# Usage: python tools/perf.py
"""Measure the uncapped release path at both output sizes by day and night."""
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


def measure(width, height, hour):
    size = f"{width}x{height}"
    folder = OUT / f"{size}-{hour}"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "timings.json"
    print(f"\n{size} at {hour}:00, auto, all effects on, 60 warm-up + 600 measured, no frame cap", flush=True)
    subprocess.run([EXE, "--capture", folder / "path.png", "--camera", "path",
                    "--size", size, "--time", str(hour), "--render-scale", "auto", "--warmup", "60",
                    "--frames", "600", "--timings", log], check=True)
    data = json.loads(log.read_text())
    frames = data["frames"]
    if (len(frames) != 600 or data["warmup"] != 60 or data["camera"] != "path"
            or (data["width"], data["height"], data["hours"]) != (width, height, hour)
            or data["render_scale"] != "auto" or data["frame_budget_ms"] != 14
            or not all(data["effects"][k] for k in ("shadows", "ambient", "reflections", "filter"))
            or not all(0 < s[k] < math.inf for k in ("gpu_ms", "frame_ms", "cpu_ms") for s in frames)):
        sys.exit("Incomplete measurement")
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
    passed = average <= 13.3 and p99 <= 16.6 and slowest <= 25
    print(("PASS" if passed else "FAIL") + " (frame mean <= 13.3, p99 <= 16.6, max <= 25 ms)")
    return passed


def main():
    failed = []
    for width, height in ((1920, 1080), (2560, 1600)):
        for hour in (12, 22):
            if not measure(width, height, hour):
                failed.append(f"{width}x{height} at {hour}:00")
    if failed:
        sys.exit("Over limit for " + ", ".join(failed))


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
