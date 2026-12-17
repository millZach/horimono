# Usage: python tools/check_lighting.py BLENDER_OUTPUT CAPTURES  (requires Pillow)
"""Compare six projected card centres and the sky from the horizon to the top."""
import json
import math
from pathlib import Path
import sys

from PIL import Image, ImageStat


def read(path):
    with Image.open(path) as image:
        if image.size != (640, 360):
            raise ValueError(f"Expected 640x360 in {path}")
        return image.convert("RGB")


def mean(image, x, y, radius):
    area = max(0, x-radius), max(0, y-radius), min(640, x+radius+1), min(360, y+radius+1)
    return ImageStat.Stat(image.crop(area)).mean


def measure(source, captures, name, points, radius, tolerance):
    reference = read(source / f"{name}-blender.png")
    frame = read(captures / f"{name}.png")
    passed = True
    for label, (x, y) in points.items():
        a, b = (mean(im, x, y, radius) for im in (reference, frame))
        diff = max(abs(left - right) for left, right in zip(a, b))
        passed &= diff <= tolerance
        print(f"{label:12} {x:3} {y:3}   " + " ".join(f"{v:6.2f}" for v in a) + "   "
              + " ".join(f"{v:6.2f}" for v in b) + f"   {diff:5.2f} / {tolerance}")
    return passed


def main(source, captures):
    centers = json.loads((source / "centers.json").read_text(encoding="utf-8"))
    if set(centers) != {f"{a}-{b}" for a in ("sun", "flat", "shade") for b in ("grey", "white")}:
        raise ValueError("Expected all six calibration cards")
    camera = json.loads((source / "sky.scene.json").read_text(encoding="utf-8"))["cameras"][0]
    x, y, z, w = camera["rotation"]
    pitch = math.asin(2 * (w*x - y*z))
    horizon = 180 + 180 * math.tan(pitch) / math.tan(math.radians(camera["vertical_fov_degrees"]) / 2)
    sky = {f"sky {i}/4": (320, round(horizon * (4-i) / 4)) for i in range(5)}
    print("Sample         x   y       Cycles RGB            Tatara RGB       max error")
    ok = measure(source, captures, "cards", centers, 4, 8)
    ok &= measure(source, captures, "sky", sky, 1, 12)
    if (captures / "closed.png").exists():
        peak = max(c[1] for c in read(captures / "closed.png").getextrema())
        print(f"Closed box maximum channel {peak}/255")
        ok &= peak == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
