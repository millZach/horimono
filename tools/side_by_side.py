# Usage: python tools/side_by_side.py [--art <art>] [--views <file>] [--out <folder>] [--exe <horimono>] [--frames 64] [--validate]
"""Capture each reference view in the game and write it beside its reference painting (full size, quarter size, and one sheet)."""
import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

try:
    from PIL import Image, ImageDraw
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIEWS = ROOT / "tools" / "reference_views.json"
DEFAULT_OUT = ROOT / "review" / "side-by-side"
SUFFIX = ".exe" if os.name == "nt" else ""
DEFAULT_EXE = ROOT / "build" / "release" / "bin" / ("horimono" + SUFFIX)

# Minimal 5x7 uppercase/lowercase/digit bitmap font for stdlib-only environments (no Pillow).
_FONT_5X7 = {
    " ": (0, 0, 0, 0, 0, 0, 0),
    "-": (0, 0, 0, 31, 0, 0, 0),
    ".": (0, 0, 0, 0, 0, 12, 12),
    ":": (0, 12, 12, 0, 12, 12, 0),
    "/": (1, 2, 4, 8, 16, 0, 0),
    "(": (2, 4, 8, 8, 8, 4, 2),
    ")": (8, 4, 2, 2, 2, 4, 8),
    "0": (14, 17, 19, 21, 25, 17, 14),
    "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31),
    "3": (31, 2, 4, 2, 1, 17, 14),
    "4": (2, 6, 10, 18, 31, 2, 2),
    "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14),
    "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14),
    "9": (14, 17, 17, 15, 1, 2, 12),
    "A": (14, 17, 17, 31, 17, 17, 17),
    "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14),
    "D": (28, 18, 17, 17, 17, 18, 28),
    "E": (31, 16, 16, 30, 16, 16, 31),
    "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 15),
    "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14),
    "J": (7, 2, 2, 2, 2, 18, 12),
    "K": (17, 18, 20, 24, 20, 18, 17),
    "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17),
    "N": (17, 25, 21, 19, 17, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14),
    "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13),
    "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30),
    "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14),
    "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 27, 17),
    "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4),
    "Z": (31, 1, 2, 4, 8, 16, 31),
}


class RawImage:
    """Stdlib-only 8-bit RGB image used when Pillow is unavailable (e.g. bare CI runners)."""

    def __init__(self, width, height, data=None, fill=(24, 24, 24)):
        self.width = int(width)
        self.height = int(height)
        if data is None:
            self.data = bytearray(bytes(fill) * (self.width * self.height))
        else:
            self.data = bytearray(data)

    @property
    def size(self):
        return (self.width, self.height)

    def crop(self, box):
        x0, y0, x1, y1 = box
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(self.width, x1), min(self.height, y1)
        w, h = max(1, x1 - x0), max(1, y1 - y0)
        out = bytearray(w * h * 3)
        stride = self.width * 3
        dst_stride = w * 3
        for row in range(h):
            s = (y0 + row) * stride + x0 * 3
            d = row * dst_stride
            out[d:d + dst_stride] = self.data[s:s + dst_stride]
        return RawImage(w, h, out)

    def resize(self, size):
        nw, nh = max(1, int(size[0])), max(1, int(size[1]))
        if (nw, nh) == (self.width, self.height):
            return RawImage(nw, nh, self.data)
        out = bytearray(nw * nh * 3)
        sx = self.width / nw
        sy = self.height / nh
        sw, sh = self.width, self.height
        src = self.data
        for y in range(nh):
            fy = min(sh - 1.0, max(0.0, (y + 0.5) * sy - 0.5))
            y0 = int(fy)
            y1 = min(sh - 1, y0 + 1)
            wy = fy - y0
            row0 = y0 * sw * 3
            row1 = y1 * sw * 3
            dst_row = y * nw * 3
            for x in range(nw):
                fx = min(sw - 1.0, max(0.0, (x + 0.5) * sx - 0.5))
                x0 = int(fx)
                x1 = min(sw - 1, x0 + 1)
                wx = fx - x0
                i00 = row0 + x0 * 3
                i10 = row0 + x1 * 3
                i01 = row1 + x0 * 3
                i11 = row1 + x1 * 3
                d = dst_row + x * 3
                w00 = (1.0 - wx) * (1.0 - wy)
                w10 = wx * (1.0 - wy)
                w01 = (1.0 - wx) * wy
                w11 = wx * wy
                out[d] = int(round(src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11))
                out[d + 1] = int(round(src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11))
                out[d + 2] = int(round(src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11))
        return RawImage(nw, nh, out)

    def paste(self, other, pos):
        ox, oy = pos
        src_stride = other.width * 3
        dst_stride = self.width * 3
        for row in range(other.height):
            dy = oy + row
            if dy < 0 or dy >= self.height:
                continue
            x0 = max(0, ox)
            x1 = min(self.width, ox + other.width)
            if x1 <= x0:
                continue
            sx0 = x0 - ox
            n = (x1 - x0) * 3
            s = row * src_stride + sx0 * 3
            d = dy * dst_stride + x0 * 3
            self.data[d:d + n] = other.data[s:s + n]

    def draw_label(self, text):
        label = text.upper()
        pad_x, pad_y = 6, 4
        box_w = min(self.width, len(label) * 6 + pad_x * 2)
        box_h = min(self.height, 7 + pad_y * 2)
        stride = self.width * 3
        for y in range(box_h):
            start = y * stride
            self.data[start:start + box_w * 3] = b"\x00\x00\x00" * box_w
        for idx, ch in enumerate(label):
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            gx = pad_x + idx * 6
            for gy, bits in enumerate(glyph):
                py = pad_y + gy
                if py >= self.height:
                    break
                for bit in range(5):
                    if bits & (16 >> bit):
                        px = gx + bit
                        if 0 <= px < self.width:
                            off = py * stride + px * 3
                            self.data[off:off + 3] = b"\xff\xff\xff"
        return self


def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _read_png_stdlib(path: Path) -> RawImage:
    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {path}")
    pos, idat = 8, bytearray()
    w = h = depth = color_type = 0
    while pos < len(raw):
        length, tag = struct.unpack_from(">I4s", raw, pos)
        payload = raw[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            w, h, depth, color_type, _, _, interlace = struct.unpack(">2I5B", payload)
            if depth != 8 or color_type not in (2, 6) or interlace != 0:
                raise ValueError(f"Unsupported PNG format in {path} (install Pillow for full image support)")
        elif tag == b"IDAT":
            idat.extend(payload)
        elif tag == b"IEND":
            break
    bpp = 3 if color_type == 2 else 4
    stride = w * bpp
    decomp = zlib.decompress(bytes(idat))
    prev = bytearray(stride)
    rgb = bytearray(w * h * 3)
    in_pos = 0
    for y in range(h):
        ftype = decomp[in_pos]
        in_pos += 1
        row = bytearray(decomp[in_pos:in_pos + stride])
        in_pos += stride
        if ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 255
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 255
        elif ftype == 3:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((a + prev[i]) >> 1)) & 255
        elif ftype == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + _paeth(a, b, c)) & 255
        elif ftype != 0:
            raise ValueError(f"Unknown PNG filter {ftype} in {path}")
        prev = row
        dst = y * w * 3
        if bpp == 3:
            rgb[dst:dst + stride] = row
        else:
            for x in range(w):
                rgb[dst + x * 3:dst + x * 3 + 3] = row[x * 4:x * 4 + 3]
    return RawImage(w, h, rgb)


def _write_png_stdlib(img: RawImage, path: Path):
    def chunk(tag, payload):
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xffffffff))

    rows = bytearray()
    stride = img.width * 3
    for y in range(img.height):
        rows.append(0)
        rows.extend(img.data[y * stride:(y + 1) * stride])
    ihdr = struct.pack(">2I5B", img.width, img.height, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(rows), 4)) + chunk(b"IEND", b"")
    path.write_bytes(data)


def open_rgb(path: Path, use_pil=None):
    pil = HAS_PIL if use_pil is None else use_pil
    if pil:
        with Image.open(path) as im:
            return im.convert("RGB")
    return _read_png_stdlib(path)


def save_rgb(img, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(img, RawImage):
        _write_png_stdlib(img, path)
    else:
        img.save(path)


def crop_image(img, box):
    if not box:
        return img
    if len(box) != 4:
        raise ValueError(f"Expected 4 crop coordinates, got {box}")
    w, h = img.size
    if all(0.0 <= float(v) <= 1.0 for v in box):
        x0, y0, x1, y1 = (round(box[0] * w), round(box[1] * h), round(box[2] * w), round(box[3] * h))
    else:
        x0, y0, x1, y1 = (round(v) for v in box)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"Crop {box} out of range for image size {w}x{h}")
    return img.crop((x0, y0, x1, y1))


def resize_image(img, size):
    nw, nh = max(1, int(size[0])), max(1, int(size[1]))
    if isinstance(img, RawImage):
        return img.resize((nw, nh))
    return img.resize((nw, nh), Image.Resampling.LANCZOS)


def new_canvas(size, color=(24, 24, 24), use_pil=None):
    pil = HAS_PIL if use_pil is None else use_pil
    if pil:
        return Image.new("RGB", size, color)
    return RawImage(size[0], size[1], fill=color)


def add_header(img, text, bar_h=24, use_pil=None):
    """Add a dark label bar above the image so no artwork pixels are ever covered."""
    w, h = img.size
    out = new_canvas((w, h + bar_h), (24, 24, 24), use_pil=use_pil)
    out.paste(img, (0, bar_h))
    if isinstance(out, RawImage):
        label = text.upper()
        pad_x = 6
        pad_y = max(2, (bar_h - 7) // 2)
        stride = out.width * 3
        for idx, ch in enumerate(label):
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            gx = pad_x + idx * 6
            if gx + 5 > out.width:
                break
            for gy, bits in enumerate(glyph):
                py = pad_y + gy
                if py >= bar_h:
                    break
                for bit in range(5):
                    if bits & (16 >> bit):
                        px = gx + bit
                        off = py * stride + px * 3
                        out.data[off:off + 3] = b"\xff\xff\xff"
        return out
    draw = ImageDraw.Draw(out)
    box = draw.textbbox((0, 0), text)
    ty = max(2, (bar_h - (box[3] - box[1])) // 2 - box[1])
    draw.text((8, ty), text, fill=(245, 245, 245))
    return out


def format_hour(hour: float) -> str:
    h = int(hour) % 24
    m = int(round((hour % 1.0) * 60))
    if m == 60:
        h = (h + 1) % 24
        m = 0
    return f"{h:02d}:{m:02d}"


def make_pair(ref_img, game_img, left_label, right_label, gap=16, bar_h=26, use_pil=None):
    """Put reference on the left and game on the right at the same height, labelled in a header bar."""
    target_h = ref_img.size[1]
    gw, gh = game_img.size
    scaled_game = resize_image(game_img, (max(1, round(gw * target_h / gh)), target_h))
    left = add_header(ref_img, left_label, bar_h=bar_h, use_pil=use_pil)
    right = add_header(scaled_game, right_label, bar_h=bar_h, use_pil=use_pil)
    sheet = new_canvas((left.size[0] + gap + right.size[0], target_h + bar_h), (24, 24, 24), use_pil=use_pil)
    sheet.paste(left, (0, 0))
    sheet.paste(right, (left.size[0] + gap, 0))
    return sheet


def make_quarter_pair(ref_img, game_img, left_label, right_label, gap=4, bar_h=18, use_pil=None):
    """Quarter-size pair (1/4 linear scale per panel), labelled cleanly in a header bar above."""
    rw, rh = ref_img.size
    qh = max(1, round(rh / 4))
    qw_ref = max(1, round(rw / 4))
    gw, gh = game_img.size
    qw_game = max(1, round((gw * rh / gh) / 4))
    q_ref = resize_image(ref_img, (qw_ref, qh))
    q_game = resize_image(game_img, (qw_game, qh))
    left = add_header(q_ref, left_label, bar_h=bar_h, use_pil=use_pil)
    right = add_header(q_game, right_label, bar_h=bar_h, use_pil=use_pil)
    sheet = new_canvas((left.size[0] + gap + right.size[0], qh + bar_h), (24, 24, 24), use_pil=use_pil)
    sheet.paste(left, (0, 0))
    sheet.paste(right, (left.size[0] + gap, 0))
    return sheet


def make_sheet(pairs, row_height=540, margin=16, use_pil=None):
    """Stack every pair onto one overview sheet at a consistent row height."""
    scaled = []
    for pair in pairs:
        w, h = pair.size
        rh = min(h, row_height) if row_height else h
        rw = max(1, round(w * rh / h))
        scaled.append(resize_image(pair, (rw, rh)))
    sheet_w = max(im.size[0] for im in scaled) + margin * 2
    sheet_h = sum(im.size[1] for im in scaled) + margin * (len(scaled) + 1)
    canvas = new_canvas((sheet_w, sheet_h), (20, 20, 20), use_pil=use_pil)
    y = margin
    for im in scaled:
        x = (sheet_w - im.size[0]) // 2
        canvas.paste(im, (x, y))
        y += im.size[1] + margin
    return canvas


def load_views(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected a non-empty JSON list of views in {path}")
    for entry in data:
        for key in ("name", "camera", "reference"):
            if key not in entry:
                raise ValueError(f"View missing {key!r} in {path}: {entry}")
    return data


def resolve_reference(art: Path, ref_spec: str) -> Path:
    ref = Path(ref_spec)
    return ref if ref.is_absolute() else (art / ref)


def clear_stale_outputs(out_dir: Path):
    """Remove prior pairs and overview sheet so stale pictures can never look current."""
    if not out_dir.is_dir():
        return
    sheet = out_dir / "sheet.png"
    if sheet.is_file():
        sheet.unlink()
    for pattern in ("*-pair.png", "*-pair-quarter.png"):
        for path in out_dir.glob(pattern):
            if path.is_file():
                path.unlink()


def run_views(art: Path, views_path: Path, out_dir: Path, exe: Path, *,
              frames=64, validate=False, timeout=180, use_pil=None):
    views = load_views(views_path)
    if not art.is_dir():
        print(f"No art folder at {art}; skipping side-by-side capture.")
        return 0
    clear_stale_outputs(out_dir)
    scenes = sorted({v.get("scene", "yard") for v in views})
    for scene in scenes:
        cooked = art / "cooked" / f"{scene}.scene"
        if not cooked.is_file():
            raise FileNotFoundError(f"Missing cooked scene: {cooked} (run tatara-cook first)")
    for v in views:
        ref_path = resolve_reference(art, v["reference"])
        if not ref_path.is_file():
            raise FileNotFoundError(f"Missing reference picture for view {v['name']!r}: {ref_path}")
    if not exe.is_file():
        raise FileNotFoundError(f"Game executable not found: {exe}")

    captures_dir = out_dir / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)
    full_pairs = []
    for v in views:
        name = v["name"]
        scene = v.get("scene", "yard")
        camera = v["camera"]
        hour = v.get("hour")
        ref_path = resolve_reference(art, v["reference"])
        ref_img = crop_image(open_rgb(ref_path, use_pil=use_pil), v.get("crop"))
        size = v.get("size") or list(ref_img.size)
        raw_out = captures_dir / f"{name}.png"
        cmd = [
            str(exe),
            "--art", str(art),
            "--scene", scene,
            "--camera", camera,
            "--size", f"{int(size[0])}x{int(size[1])}",
            "--frames", str(frames),
            "--capture", str(raw_out),
        ]
        if hour is not None:
            cmd.extend(["--time", str(float(hour))])
        if validate:
            cmd.append("--validate")
        print("+", *cmd, flush=True)
        subprocess.run(cmd, check=True, timeout=timeout)

        game_img = open_rgb(raw_out, use_pil=use_pil)
        clock = format_hour(float(hour)) if hour is not None else "default"
        left_tag = f"ref · {name}"
        right_tag = f"game · {camera} {clock}"
        pair = make_pair(ref_img, game_img, left_tag, right_tag, gap=16, use_pil=use_pil)
        quarter = make_quarter_pair(ref_img, game_img, f"ref {name}", f"game {clock}", gap=4, use_pil=use_pil)
        pair_path = out_dir / f"{name}-pair.png"
        quarter_path = out_dir / f"{name}-pair-quarter.png"
        save_rgb(pair, pair_path)
        save_rgb(quarter, quarter_path)
        full_pairs.append(pair)
        print(f"Wrote {pair_path} ({pair.size[0]}x{pair.size[1]}) and {quarter_path} ({quarter.size[0]}x{quarter.size[1]})",
              flush=True)

    sheet = make_sheet(full_pairs, row_height=540, margin=16, use_pil=use_pil)
    sheet_path = out_dir / "sheet.png"
    save_rgb(sheet, sheet_path)
    print(f"Wrote {sheet_path} ({sheet.size[0]}x{sheet.size[1]})", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--art", type=Path, default=ROOT.parent / "horimono-art",
                        help="Art root holding cooked/ and refs/ (default: ../horimono-art)")
    parser.add_argument("--views", type=Path, default=DEFAULT_VIEWS,
                        help="JSON list of views to capture and compare")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="Output folder for pairs, quarter-size pairs, and sheet")
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE,
                        help="Path to the horimono executable")
    parser.add_argument("--frames", type=int, default=64,
                        help="Frames to render per view (default: 64)")
    parser.add_argument("--validate", action="store_true",
                        help="Enable Vulkan validation layers during capture")
    parser.add_argument("--timeout", type=int, default=180,
                        help="Timeout in seconds per capture (default: 180)")
    args = parser.parse_args()
    return run_views(args.art, args.views, args.out, args.exe,
                     frames=args.frames, validate=args.validate, timeout=args.timeout)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        sys.exit(f"side_by_side: {error}")
