# Usage: python tools/flicker.py <horimono-exe> <art-dir> <camera> <out-dir> [--frames 60:70] [--size 1920x1200] [--extra "..."] [--window x,y,w,h] [--reference ref.png] [--reference-shadow ref-shadow.png]
"""Measure frame-to-frame flicker of a still authored camera and optional penumbra error against a reference."""
import argparse
from pathlib import Path
import shlex
import subprocess
import numpy as np
from PIL import Image


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def srgb_to_linear(x):
    x = x / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def save_crops(frames, x, y, w, h, path):
    out = Image.new("RGB", (w * 4 + 6, h * 4 + 6))
    for i in range(min(4, len(frames))):
        tile = Image.fromarray(frames[i, y:y + h, x:x + w].astype(np.uint8))
        out.paste(tile.resize((w * 2, h * 2), Image.NEAREST), ((i % 2) * (w * 2 + 6), (i // 2) * (h * 2 + 6)))
    out.save(path, quality=92)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("art")
    parser.add_argument("camera")
    parser.add_argument("out", type=Path)
    parser.add_argument("--scene", default="yard")
    parser.add_argument("--frames", default="60:70")
    parser.add_argument("--size", default="1920x1200")
    parser.add_argument("--extra", default="")
    parser.add_argument("--window", default="", help="Optional fixed window x,y,w,h to report alongside worst window")
    parser.add_argument("--reference", default="", help="Optional converged lit reference PNG for frame-diff reporting")
    parser.add_argument("--reference-shadow", default="", help="Optional converged shadow reference PNG for penumbra mask")
    args = parser.parse_args()

    lo, hi = map(int, args.frames.split(":"))
    args.out.mkdir(parents=True, exist_ok=True)
    extra = shlex.split(args.extra)
    for f in range(lo, hi):
        out = args.out / f"{args.camera}-{f}.png"
        subprocess.run(
            [args.binary, "--art", args.art, "--scene", args.scene, "--camera", args.camera,
             "--size", args.size, "--frames", str(f), "--capture", str(out)] + extra,
            check=True, stdout=subprocess.DEVNULL, timeout=180,
        )

    stack = np.stack([load_rgb(args.out / f"{args.camera}-{f}.png") for f in range(lo, hi)])
    luma = stack @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    swing = luma.max(0) - luma.min(0)
    print(f"{args.camera}: frame-to-frame change {np.abs(np.diff(luma, axis=0)).mean():.3f}/255, "
          f"swing over 16: {100.0 * (swing > 16).mean():.2f}%, over 40: {100.0 * (swing > 40).mean():.2f}%")

    over16 = (swing > 16).astype(np.float32)
    prefix = np.pad(over16.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    height, width = over16.shape
    wh, ww = min(190, height), min(300, width)
    best = (-1.0, 0, 0)
    for y in range(0, max(1, height - wh), 20):
        for x in range(0, max(1, width - ww), 20):
            count = prefix[y + wh, x + ww] - prefix[y, x + ww] - prefix[y + wh, x] + prefix[y, x]
            if count > best[0]:
                best = (count, x, y)
    count, bx, by = best
    print(f"worst window at {bx},{by}: {100.0 * count / (wh * ww):.1f}% of its pixels swing over 16")
    Image.fromarray(np.clip(swing * 4.0, 0, 255).astype(np.uint8)).save(args.out / "heat.png")
    save_crops(stack, bx, by, ww, wh, args.out / "crops.jpg")

    if args.window:
        fx, fy, fw, fh = map(int, args.window.split(","))
        sub = swing[fy:fy + fh, fx:fx + fw]
        sub_f2f = np.abs(np.diff(luma[:, fy:fy + fh, fx:fx + fw], axis=0)).mean()
        print(f"fixed window {fx},{fy},{fw}x{fh}: f2f {sub_f2f:.3f}/255, "
              f"swing over 16: {100.0 * (sub > 16).mean():.2f}%, over 40: {100.0 * (sub > 40).mean():.2f}%")
        save_crops(stack, fx, fy, fw, fh, args.out / "window-crops.jpg")

    if args.reference:
        ref = load_rgb(args.reference)
        diff = np.abs(stack[0] - ref)
        msg = (f"vs reference: full mean={diff.mean():.3f}/255, "
               f"p99={np.percentile(diff.mean(axis=-1), 99):.2f}/255, "
               f"over16={100.0 * (diff.max(axis=-1) > 16).mean():.2f}%")
        if args.reference_shadow:
            s = srgb_to_linear(load_rgb(args.reference_shadow)[..., 0])
            mask = (s > 0.02) & (s < 0.98)
            if mask.any():
                pd = diff[mask]
                msg += (f" | penumbra ({100.0 * mask.mean():.2f}% px): mean={pd.mean():.3f}/255, "
                        f"p99={np.percentile(pd.mean(axis=-1), 99):.2f}/255, "
                        f"over16={100.0 * (pd.max(axis=-1) > 16).mean():.2f}%")
        print(msg)


if __name__ == "__main__":
    main()
