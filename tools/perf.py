# Usage: python tools/perf.py
"""Run the uncapped 1080p path in the release build. Keep the untrimmed samples."""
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "timings.json"
    subprocess.run([EXE, "--capture", OUT / "path.png", "--camera", "path",
                    "--size", "1920x1080", "--time", "12", "--warmup", "60",
                    "--frames", "600", "--timings", log], check=True)
    data = json.loads(log.read_text())
    frames = data["frames"]
    if (len(frames) != 600 or data["warmup"] != 60 or data["camera"] != "path"
            or (data["width"], data["height"]) != (1920, 1080)
            or not all(data["effects"][k] for k in ("shadows", "ambient", "reflections", "filter"))
            or not all(0 < s["gpu_ms"] and 0 < s["frame_ms"] and 0 < s["cpu_ms"] for s in frames)):
        sys.exit("Incomplete measurement")
    print(f'{data["gpu"]} / {data["driver"]} / peak {data["peak_graphics_bytes"] / 2**20:.1f} MiB')
    print("1920x1080, all effects on, 60 warm-up + 600 measured, no frame cap")
    print(f'{"ms":<16}{"mean":>9}{"median":>9}{"p99":>9}{"max":>9}')
    for title in ("Frame", "CPU", "GPU"):
        values = distribution(s[title.lower() + "_ms"] for s in frames)
        print(f'{title:<16}' + ''.join(f'{v:9.3f}' for v in values))
    for name in frames[0]["gpu_pass_ms"]:
        average = statistics.fmean(s["gpu_pass_ms"][name] for s in frames)
        print(f'  {name:<14}{average:9.3f}')
    average, _, p99, slowest = distribution(s["frame_ms"] for s in frames)
    print(f"{1000 / average:.1f} fps, samples in {log}")
    if average > 13.3 or p99 > 16.6 or slowest > 25:
        sys.exit("FAIL (frame mean <= 13.3, p99 <= 16.6, max <= 25 ms)")
    print("PASS (frame mean <= 13.3, p99 <= 16.6, max <= 25 ms)")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
