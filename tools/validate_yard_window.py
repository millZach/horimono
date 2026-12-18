# Usage: python tools/validate_yard_window.py [--art DIR] [--desktop PATH] [--out DIR] [--exe PATH]
"""Run one scripted real-window validation pass in the yard: walk, jump, close look, and 3 frame-driven live resizes."""
import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SUFFIX = ".exe" if os.name == "nt" else ""
DEFAULT_EXE = ROOT / "build" / "release" / "bin" / ("horimono" + SUFFIX)
DEFAULT_SCRIPT = ROOT / "tests" / "scripts" / "yard-validate.json"
DESKTOP_STATE = Path("/tmp/horimono-headless-desktop")

FRAME_RE = re.compile(r"^Window frame (\d+)$", re.MULTILINE)
EXTENT_RE = re.compile(r"^Swapchain extent (\d+x\d+)$", re.MULTILINE)

# Three live resizes driven by scripted frame counts across walk/jump, turn, and close-look orbit.
RESIZE_PLAN = (
    (100, "960x540", "02-resize-960x540.png"),
    (220, "1600x900", "03-resize-1600x900.png"),
    (320, "1152x648", "04-close-1152x648.png"),
)


def run_desktop(desktop: Path, *args, timeout=30, check=True):
    cmd = ["bash", str(desktop), *args]
    print("+", *cmd, flush=True)
    return subprocess.run(cmd, check=check, capture_output=True, text=True, timeout=timeout)


def desktop_pid(state: Path = DESKTOP_STATE):
    pid_file = state / "pid"
    if not pid_file.is_file():
        return None
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        return pid
    except (ValueError, OSError):
        return None


def wait_for_log(log_path: Path, proc, predicate, deadline: float):
    while time.monotonic() < deadline:
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if predicate(text):
            return True
        if proc.poll() is not None:
            text = log_path.read_text(encoding="utf-8", errors="replace")
            return predicate(text)
        time.sleep(0.05)
    return False


def max_frame(text: str) -> int:
    frames = [int(m.group(1)) for m in FRAME_RE.finditer(text)]
    return max(frames) if frames else -1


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

    # Never shut down a headless desktop we did not start.
    preexisting = desktop_pid()
    started_by_us = False
    if preexisting is None:
        run_desktop(desktop, "up", "1280x720")
        started_by_us = True
    else:
        print(f"Reusing already-running headless desktop (pid {preexisting}); will not shut it down.", flush=True)
        run_desktop(desktop, "msg", "output", "HEADLESS-1", "mode", "1280x720@60Hz", check=False)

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
            deadline = time.monotonic() + args.timeout

            if wait_for_log(log_path, proc, lambda t: "Swapchain extent " in t, deadline) and proc.poll() is None:
                run_desktop(desktop, "shot", str(args.out / "01-walk-1280x720.png"), check=False)
                for target_frame, mode, shot in RESIZE_PLAN:
                    if not wait_for_log(log_path, proc, lambda t, f=target_frame: max_frame(t) >= f, deadline):
                        break
                    if proc.poll() is not None:
                        break
                    run_desktop(desktop, "msg", "output", "HEADLESS-1", "mode", f"{mode}@60Hz", check=False)
                    if wait_for_log(log_path, proc, lambda t, m=mode: f"Swapchain extent {m}" in t, deadline):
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
        if started_by_us:
            run_desktop(desktop, "down", check=False)

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    print(log_text, flush=True)
    extents = [m.group(1) for m in EXTENT_RE.finditer(log_text)]
    transitions = sum(1 for a, b in zip(extents, extents[1:]) if a != b)
    unique_extents = sorted(set(extents))
    print(f"Observed swapchain extents (in order): {extents} ({transitions} resizes, {len(unique_extents)} unique)",
          flush=True)
    if rc != 0:
        sys.exit(f"Window validation failed with exit {rc}. See {log_path}")
    if f"Presented {args.frames} frames in window" not in log_text:
        sys.exit(f"Window closed before presenting {args.frames} frames. See {log_path}")
    if transitions < len(RESIZE_PLAN):
        sys.exit(f"Expected at least {len(RESIZE_PLAN)} live window resizes, saw {transitions} ({extents}). See {log_path}")
    for bad in ("Validation Error", "Validation Warning", "VUID-", "UNASSIGNED-"):
        if bad in log_text:
            sys.exit(f"Vulkan validation message ({bad}) in {log_path}")
    print(f"PASS: {args.frames} validated frames, {transitions} live resizes ({len(unique_extents)} sizes), "
          f"0 validation messages ({log_path})", flush=True)


if __name__ == "__main__":
    main()
