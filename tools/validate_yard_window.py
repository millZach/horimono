# Usage: python tools/validate_yard_window.py [--art DIR] [--desktop PATH] [--out DIR] [--exe PATH]
"""Run one scripted real-window validation pass in the yard: walk, jump, close look, and live window resizes."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SUFFIX = ".exe" if os.name == "nt" else ""
DEFAULT_EXE = ROOT / "build" / "release" / "bin" / ("horimono" + SUFFIX)
DEFAULT_SCRIPT = ROOT / "tests" / "scripts" / "yard-validate.json"


def run_desktop(desktop: Path, *args, timeout=30, check=True):
    cmd = ["bash", str(desktop), *args]
    print("+", *cmd, flush=True)
    return subprocess.run(cmd, check=check, capture_output=True, text=True, timeout=timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--art", type=Path, default=ROOT.parent / "horimono-art",
                        help="Art root holding cooked/yard.scene (default: ../horimono-art)")
    parser.add_argument("--desktop", type=Path, default=None,
                        help="Path to headless-desktop.sh (default: <art>/tools/headless-desktop.sh)")
    parser.add_argument("--out", type=Path, default=ROOT / "review" / "validate-window",
                        help="Folder for screenshots and log")
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--script", type=Path, default=DEFAULT_SCRIPT)
    parser.add_argument("--frames", type=int, default=420)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    cooked = args.art / "cooked" / "yard.scene"
    if not cooked.is_file():
        sys.exit(f"Missing cooked yard at {cooked}")
    desktop = args.desktop or (args.art / "tools" / "headless-desktop.sh")
    if not desktop.is_file():
        sys.exit(f"Missing headless desktop helper: {desktop}")
    if not args.exe.is_file():
        sys.exit(f"Missing executable: {args.exe}")

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "validate-window.log"

    run_desktop(desktop, "up", "1280x720")
    proc = None
    try:
        cmd = [
            "bash", str(desktop), "run",
            str(args.exe),
            "--art", str(args.art),
            "--scene", "yard",
            "--time", "7.5",
            "--validate",
            "--script", str(args.script),
            "--frames", str(args.frames),
        ]
        print("+", *cmd, flush=True)
        with log_path.open("w", encoding="utf-8") as log_file:
            proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
            # Wait for the window to open and render its first frames (validation layer load takes a few seconds).
            deadline = time.monotonic() + args.timeout
            started = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                text = log_path.read_text(encoding="utf-8", errors="replace")
                if "Swapchain extent" in text:
                    started = True
                    break
                time.sleep(0.25)

            if started and proc.poll() is None:
                run_desktop(desktop, "shot", str(args.out / "01-walk-1280x720.png"), check=False)
                # Resize the live Wayland output & window several times during walk, jump, and close-look.
                for idx, (mode, delay, shot) in enumerate((
                    ("960x540", 1.8, "02-resize-960x540.png"),
                    ("1600x900", 2.0, "03-resize-1600x900.png"),
                    ("1280x720", 2.0, "04-close-1280x720.png"),
                )):
                    if proc.poll() is not None:
                        break
                    time.sleep(delay)
                    if proc.poll() is not None:
                        break
                    run_desktop(desktop, "msg", "output", "HEADLESS-1", "mode", f"{mode}@60Hz", check=False)
                    time.sleep(0.5)
                    if proc.poll() is None:
                        run_desktop(desktop, "shot", str(args.out / shot), check=False)

            remaining = max(1.0, deadline - time.monotonic())
            try:
                rc = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                sys.exit(f"Window validation run timed out after {args.timeout}s. See {log_path}")
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        run_desktop(desktop, "down", check=False)

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    print(log_text, flush=True)
    extents = [line.strip() for line in log_text.splitlines() if line.startswith("Swapchain extent ")]
    unique_extents = sorted(set(extents))
    print(f"Observed swapchain extents: {unique_extents}", flush=True)
    if rc != 0:
        sys.exit(f"Window validation failed with exit {rc}. See {log_path}")
    if f"Presented {args.frames} frames in window" not in log_text:
        sys.exit(f"Window closed before presenting {args.frames} frames. See {log_path}")
    if len(unique_extents) < 2:
        sys.exit(f"Expected live window resize (at least 2 extents), saw {unique_extents}. See {log_path}")
    for bad in ("Validation Error", "Validation Warning", "VUID-", "UNASSIGNED-"):
        if bad in log_text:
            sys.exit(f"Vulkan validation message ({bad}) in {log_path}")
    print(f"PASS: {args.frames} validated frames, {len(unique_extents)} window sizes, 0 validation messages ({log_path})",
          flush=True)


if __name__ == "__main__":
    main()
