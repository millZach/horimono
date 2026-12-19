# Usage: python tools/side_by_side.py [--art <art>] [--views <file>] [--private-views <file>] [--out <folder>] [--exe <horimono>] [--frames 64] [--validate]
#        python tools/side_by_side.py --art <art> --light-sheet <camera> --azimuths 62 --hours 17.02,16.57,16.10 [--out <folder>]
"""Capture reference views beside their paintings, or sweep sun hours and azimuths onto a light comparison sheet."""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

try:
    from PIL import Image, ImageDraw, ImageFont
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
    ",": (0, 0, 0, 0, 12, 4, 8),
    "|": (4, 4, 4, 4, 4, 4, 4),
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


def _pil_font(size: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
              "C:/Windows/Fonts/arial.ttf"):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _draw_text_raw(canvas: RawImage, text: str, pad_x: int, pad_y: int, limit_y: int):
    label = text.upper()
    stride = canvas.width * 3
    for idx, ch in enumerate(label):
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        gx = pad_x + idx * 6
        if gx + 5 > canvas.width:
            break
        for gy, bits in enumerate(glyph):
            py = pad_y + gy
            if py >= limit_y:
                break
            for bit in range(5):
                if bits & (16 >> bit):
                    px = gx + bit
                    off = py * stride + px * 3
                    canvas.data[off:off + 3] = b"\xff\xff\xff"


def add_header(img, text, bar_h=24, use_pil=None):
    """Add a dark label bar above the image so no artwork pixels are ever covered."""
    w, h = img.size
    out = new_canvas((w, h + bar_h), (24, 24, 24), use_pil=use_pil)
    out.paste(img, (0, bar_h))
    if isinstance(out, RawImage):
        _draw_text_raw(out, text, 6, max(2, (bar_h - 7) // 2), bar_h)
        return out
    draw = ImageDraw.Draw(out)
    box = draw.textbbox((0, 0), text)
    ty = max(2, (bar_h - (box[3] - box[1])) // 2 - box[1])
    draw.text((8, ty), text, fill=(245, 245, 245))
    return out


def add_footer(img, text, bar_h=38, font_size=18, use_pil=None):
    """Add a dark caption bar below the image so no artwork pixels are ever covered."""
    w, h = img.size
    out = new_canvas((w, h + bar_h), (20, 20, 20), use_pil=use_pil)
    out.paste(img, (0, 0))
    if isinstance(out, RawImage):
        _draw_text_raw(out, text, 8, h + max(2, (bar_h - 7) // 2), h + bar_h)
        return out
    draw = ImageDraw.Draw(out)
    font = _pil_font(font_size)
    box = draw.textbbox((0, 0), text, font=font)
    ty = h + max(4, (bar_h - (box[3] - box[1])) // 2 - box[1])
    draw.text((12, ty), text, fill=(242, 242, 242), font=font)
    return out


def sun_info_at(hour: float, sun_spec=None):
    """Match engine/src/daylight.hpp and game/sky.cpp to report (elevation_deg, rgb, power) at hour."""
    noon = [-0.73, 0.78, 0.32]
    evening = [0.46, 0.0, -0.91]
    sun_env_color = [1.0, 0.91, 0.775]
    sun_env_irr = 4.55
    sun_full_h = 0.25
    moon_env_color = [0.48, 0.69, 1.0]
    moon_env_irr = 1.14
    moon_full_h = 0.24
    horizon_tint = [1.0, 0.29, 0.072]
    tint_height = 0.75

    def smoothstep(e0, e1, x):
        t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
        return t * t * (3.0 - 2.0 * t)

    def norm(v):
        length = math.sqrt(sum(c * c for c in v))
        return [c / length for c in v] if length > 0 else [0.0, 1.0, 0.0]

    def rot_y(v, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return [c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2]]

    def quat_rot(q, v):
        qx, qy, qz, qw = q
        tx = 2.0 * (qy * v[2] - qz * v[1])
        ty = 2.0 * (qz * v[0] - qx * v[2])
        tz = 2.0 * (qx * v[1] - qy * v[0])
        return [
            v[0] + qw * tx + (qy * tz - qz * ty),
            v[1] + qw * ty + (qz * tx - qx * tz),
            v[2] + qw * tz + (qx * ty - qy * tx),
        ]

    sun_hour = 12.0
    sun_color = None
    sun_strength = None
    if isinstance(sun_spec, dict) and sun_spec.get("direction_to_sun"):
        sun_hour = float(sun_spec.get("hour", 12.0))
        sun_color = sun_spec.get("color")
        sun_strength = sun_spec.get("strength")
        angle0 = (sun_hour - 12.0) * math.pi / 12.0
        at_hour = [evening[i] * math.sin(angle0) + noon[i] * math.cos(angle0) for i in range(3)]
        target = norm(sun_spec["direction_to_sun"])
        horiz = math.hypot(target[0], target[2])
        if sun_strength is not None and sun_strength >= 0 and horiz > 1e-4 and abs(math.cos(angle0)) > 1e-4:
            yaw = math.atan2(target[0], target[2]) - math.atan2(at_hour[0], at_hour[2])
            noon = rot_y(noon, yaw)
            evening = rot_y(evening, yaw)
            noon[1] = target[1] * math.hypot(at_hour[0], at_hour[2]) / (horiz * math.cos(angle0))
        else:
            a = norm(at_hour)
            cx = a[1] * target[2] - a[2] * target[1]
            cy = a[2] * target[0] - a[0] * target[2]
            cz = a[0] * target[1] - a[1] * target[0]
            dot = max(-1.0, min(1.0, sum(a[i] * target[i] for i in range(3))))
            q = [cx, cy, cz, 1.0 + dot]
            ql = math.sqrt(sum(c * c for c in q))
            if ql > 1e-6:
                q = [c / ql for c in q]
                noon = quat_rot(q, noon)
                evening = quat_rot(q, evening)

    ang = (hour - 12.0) * math.pi / 12.0
    alt = math.cos(ang)
    direction = norm([evening[i] * math.sin(ang) + noon[i] * alt for i in range(3)])
    night = abs(hour - 12.0) > 6.0
    if night:
        direction = [-c for c in direction]
    solar = smoothstep(0.0, sun_full_h, alt)
    lunar = smoothstep(0.0, moon_full_h, -alt)
    tint_t = smoothstep(0.0, tint_height, alt)
    tint = [horizon_tint[i] * (1.0 - tint_t) + sun_env_color[i] * tint_t for i in range(3)]
    col = [tint[i] * (1.0 - lunar) + moon_env_color[i] * lunar for i in range(3)]
    pwr = sun_env_irr * solar + moon_env_irr * lunar
    if sun_color is not None or (sun_strength is not None and sun_strength >= 0):
        delta = math.remainder(hour - sun_hour, 24.0)
        phase = math.fmod(sun_hour, 6.0)
        length = phase if (delta < 0 and phase > 0) else (6.0 - phase)
        w = 1.0 - smoothstep(0.0, length, abs(delta))
        if sun_color is not None:
            col = [col[i] * (1.0 - w) + float(sun_color[i]) * w for i in range(3)]
        if sun_strength is not None and sun_strength >= 0:
            pwr = pwr * (1.0 - w) + float(sun_strength) * w
    elev = math.degrees(math.asin(max(-1.0, min(1.0, direction[1]))))
    return elev, tuple(col), pwr


def find_scene_sun(art: Path | None, scene: str, scene_json: Path | None = None):
    candidates = []
    if scene_json is not None:
        candidates.append(scene_json)
    if art is not None and art.is_dir():
        candidates.extend([
            art / "world" / "shiromine" / scene / "export" / f"{scene}.scene.json",
            art / "art-src" / "world" / "shiromine" / scene / "export" / f"{scene}.scene.json",
            art / f"{scene}.scene.json",
        ])
    if scene == "playground":
        candidates.append(ROOT / "tests" / "assets" / "world" / "test" / "playground" / "export" / "playground.scene.json")
    for path in candidates:
        if path.is_file():
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(doc.get("sun"), dict):
                    return doc["sun"]
            except (OSError, ValueError):
                pass
    return None


def parse_float_list(values) -> list[float]:
    out = []
    for item in values:
        for token in str(item).split(","):
            token = token.strip()
            if token:
                out.append(float(token))
    if not out:
        raise ValueError("Expected at least one numeric value")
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


PRIVATE_VIEW_KEYS = frozenset(("hour", "exposure_stops", "subject_position", "subject_yaw_degrees"))


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path}: {error}") from error


def merge_private_views(views, private_path: Path, public_path: Path | None = None):
    """Merge optional per-view overrides (hour, exposure_stops, subject_position, subject_yaw_degrees) by name."""
    raw = _read_json(private_path)
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON list of view overrides in {private_path}")
    by_name = {v["name"]: dict(v) for v in views}
    seen = set()
    allowed = PRIVATE_VIEW_KEYS | {"name"}
    for entry in raw:
        if not isinstance(entry, dict) or "name" not in entry or not isinstance(entry["name"], str):
            raise ValueError(f"Private view override missing string 'name' in {private_path}: {entry}")
        name = entry["name"]
        if name in seen:
            raise ValueError(f"Duplicate view {name!r} in private views file {private_path}")
        seen.add(name)
        if name not in by_name:
            src = f" {public_path}" if public_path is not None else ""
            raise ValueError(f"Private view {name!r} in {private_path} is absent from public views file{src}")
        unknown = sorted(set(entry.keys()) - allowed)
        if unknown:
            raise ValueError(
                f"Unknown key(s) {', '.join(repr(k) for k in unknown)} for view {name!r} in {private_path}; "
                f"allowed override keys: {', '.join(sorted(PRIVATE_VIEW_KEYS))}"
            )
        merged = by_name[name]
        for key in PRIVATE_VIEW_KEYS:
            if key not in entry:
                continue
            val = entry[key]
            if val is None:
                if key == "hour":
                    raise ValueError(f"Expected number for 'hour' on view {name!r} in {private_path} (null is not allowed)")
                merged.pop(key, None)
            elif key == "subject_position":
                if (not isinstance(val, list) or len(val) != 3
                        or any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in val)):
                    raise ValueError(f"Expected 3 numbers for 'subject_position' on view {name!r} in {private_path}")
                merged[key] = [float(c) for c in val]
            else:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"Expected number for {key!r} on view {name!r} in {private_path}")
                merged[key] = float(val)
        by_name[name] = merged
    return [by_name[v["name"]] for v in views]


def resolve_private_views(art: Path | None, private_views: Path | None = None,
                          views_path: Path | None = None) -> Path | None:
    if private_views is not None:
        if not private_views.is_file():
            raise FileNotFoundError(f"Private views file not found: {private_views}")
        return private_views
    candidate = (art / "refs" / "reference_views.json") if art is not None else None
    if views_path is not None and views_path.resolve() != DEFAULT_VIEWS.resolve():
        if candidate is not None and candidate.is_file():
            print(
                f"Note: skipping {candidate} because --views names {views_path}; "
                f"pass --private-views {candidate} to apply it.",
                flush=True,
            )
        return None
    if candidate is not None and candidate.is_file():
        return candidate
    return None


def load_views(path: Path, private_path: Path | None = None):
    data = _read_json(path)
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected a non-empty JSON list of views in {path}")
    for entry in data:
        for key in ("name", "camera", "reference"):
            if key not in entry:
                raise ValueError(f"View missing {key!r} in {path}: {entry}")
    if private_path is not None:
        return merge_private_views(data, private_path, public_path=path)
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
              private_views: Path | None = None,
              frames=64, validate=False, timeout=180, use_pil=None):
    resolved_private = resolve_private_views(art, private_views, views_path)
    views = load_views(views_path, resolved_private)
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
        if v.get("exposure_stops") is not None:
            cmd.extend(["--exposure-stops", str(float(v["exposure_stops"]))])
        if v.get("subject_position") is not None:
            sp = v["subject_position"]
            cmd.extend(["--subject-position", f"{float(sp[0])},{float(sp[1])},{float(sp[2])}"])
        if v.get("subject_yaw_degrees") is not None:
            cmd.extend(["--subject-yaw", str(float(v["subject_yaw_degrees"]))])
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


def clear_stale_light_sheet(out_dir: Path, camera: str):
    if not out_dir.is_dir():
        return
    sheet = out_dir / f"{camera}-light-sheet.png"
    if sheet.is_file():
        sheet.unlink()
    for pattern in (f"{camera}-az*-pair.png", f"{camera}-az*-pair-quarter.png"):
        for path in out_dir.glob(pattern):
            if path.is_file():
                path.unlink()


def run_light_sheet(art: Path | None, views_path: Path, out_dir: Path, exe: Path, *,
                    camera: str, azimuths: list[float], hours: list[float],
                    scene_override: str | None = None, reference_override: Path | None = None,
                    crop_override=None, size_override=None, scene_json: Path | None = None,
                    frames=64, validate=False, timeout=180, use_pil=None):
    view_entry = None
    if views_path.is_file():
        for entry in load_views(views_path):
            if entry["camera"] == camera or entry["name"] == camera:
                view_entry = entry
                break
    if art is not None:
        private_candidate = art / "refs" / "reference_views.json"
        if private_candidate.is_file():
            print(f"Note: --light-sheet does not use {private_candidate}.", flush=True)
    scene = scene_override or (view_entry.get("scene", "yard") if view_entry else "yard")
    using_bundled_scene = scene in ("fixture", "playground", "materials") and (art is None or not (art / "cooked" / f"{scene}.scene").is_file())
    if not using_bundled_scene:
        if art is None or not art.is_dir():
            print(f"No art folder at {art}; skipping light-sheet capture.")
            return 0
    clear_stale_light_sheet(out_dir, camera)
    if not using_bundled_scene:
        cooked = art / "cooked" / f"{scene}.scene"
        if not cooked.is_file():
            raise FileNotFoundError(f"Missing cooked scene: {cooked} (run tatara-cook first)")

    if reference_override is not None:
        ref_path = reference_override
    elif view_entry is not None:
        if art is None:
            raise FileNotFoundError(f"Specify --art or --reference for light-sheet view {camera!r}")
        ref_path = resolve_reference(art, view_entry["reference"])
    else:
        raise ValueError(f"Camera {camera!r} not found in {views_path}; pass --reference <png>")
    if not ref_path.is_file():
        raise FileNotFoundError(f"Missing reference picture for light-sheet {camera!r}: {ref_path}")
    if not exe.is_file():
        raise FileNotFoundError(f"Game executable not found: {exe}")

    crop = crop_override if crop_override is not None else (None if reference_override is not None else (view_entry.get("crop") if view_entry else None))
    ref_img = crop_image(open_rgb(ref_path, use_pil=use_pil), crop)
    if size_override is not None:
        size = size_override
    elif reference_override is not None:
        size = list(ref_img.size)
    else:
        size = (view_entry.get("size") if view_entry else None) or list(ref_img.size)
    sun_spec = find_scene_sun(art, scene, scene_json=scene_json)

    captures_dir = out_dir / "captures"
    captures_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for az in azimuths:
        for hour in hours:
            elev, col, pwr = sun_info_at(hour, sun_spec)
            tag = f"{camera}-az{az:g}-{hour:.2f}h-{int(round(elev))}deg"
            raw_out = captures_dir / f"{tag}.png"
            cmd = [
                str(exe),
                "--scene", scene,
                "--camera", camera,
                "--time", f"{hour:.3f}",
                "--light-azimuth", f"{az:g}",
                "--size", f"{int(size[0])}x{int(size[1])}",
                "--frames", str(frames),
                "--capture", str(raw_out),
            ]
            if not using_bundled_scene and art is not None:
                cmd[1:1] = ["--art", str(art)]
            if validate:
                cmd.append("--validate")
            print("+", *cmd, flush=True)
            subprocess.run(cmd, check=True, timeout=timeout)

            game_img = open_rgb(raw_out, use_pil=use_pil)
            clock = format_hour(hour)
            full_pair = make_pair(
                ref_img, game_img,
                f"ref · {camera}",
                f"game · {camera} {clock} ({hour:.2f}h) az {az:g} deg L, elev {elev:.1f} deg",
                gap=16, bar_h=28, use_pil=use_pil,
            )
            quarter_pair = make_quarter_pair(
                ref_img, game_img,
                "ref 1/4",
                f"game 1/4 {elev:.0f}d",
                gap=4, bar_h=20, use_pil=use_pil,
            )
            caption = (f"{camera} | hour {hour:.2f} ({clock}) | azimuth {az:g} deg left | "
                       f"sun height {elev:.1f} deg | sun RGB ({col[0]:.3f}, {col[1]:.3f}, {col[2]:.3f}) | power {pwr:.2f}")
            q_caption = f"1/4 | {hour:.2f}h | {elev:.1f} deg | RGB ({col[0]:.2f},{col[1]:.2f},{col[2]:.2f})"
            full_captioned = add_footer(full_pair, caption, bar_h=44, font_size=22, use_pil=use_pil)
            quarter_captioned = add_footer(quarter_pair, q_caption, bar_h=26, font_size=13, use_pil=use_pil)

            pair_path = out_dir / f"{tag}-pair.png"
            quarter_path = out_dir / f"{tag}-pair-quarter.png"
            save_rgb(full_captioned, pair_path)
            save_rgb(quarter_captioned, quarter_path)
            print(f"Wrote {pair_path} ({full_captioned.size[0]}x{full_captioned.size[1]}) "
                  f"and {quarter_path} ({quarter_captioned.size[0]}x{quarter_captioned.size[1]})", flush=True)

            gap = 28
            row_w = full_pair.size[0] + gap + quarter_pair.size[0]
            row_h = max(full_pair.size[1], quarter_pair.size[1])
            row_canvas = new_canvas((row_w, row_h), (28, 28, 28), use_pil=use_pil)
            row_canvas.paste(full_pair, (0, 0))
            row_canvas.paste(quarter_pair, (full_pair.size[0] + gap, 0))
            rows.append(add_footer(row_canvas, caption, bar_h=48, font_size=24, use_pil=use_pil))

    margin = 20
    sheet_w = max(r.size[0] for r in rows) + margin * 2
    sheet_h = sum(r.size[1] for r in rows) + margin * (len(rows) + 1)
    sheet = new_canvas((sheet_w, sheet_h), (16, 16, 16), use_pil=use_pil)
    y = margin
    for r in rows:
        sheet.paste(r, (margin, y))
        y += r.size[1] + margin
    sheet_path = out_dir / f"{camera}-light-sheet.png"
    save_rgb(sheet, sheet_path)
    print(f"Wrote {sheet_path} ({sheet.size[0]}x{sheet.size[1]})", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--art", type=Path, default=ROOT.parent / "horimono-art",
                        help="Art root holding cooked/ and refs/ (default: ../horimono-art)")
    parser.add_argument("--views", type=Path, default=DEFAULT_VIEWS,
                        help="JSON list of views to capture and compare")
    parser.add_argument("--private-views", type=Path, default=None,
                        help="Optional JSON overrides merged by name (auto-loaded from <art>/refs/reference_views.json only when --views is the default file; not used by --light-sheet)")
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
    parser.add_argument("--light-sheet", metavar="CAMERA", default=None,
                        help="Sweep --azimuths and --hours for CAMERA and write full/quarter pairs + sheet")
    parser.add_argument("--azimuths", nargs="+", default=None,
                        help="Light azimuth(s) in degrees to viewer's left for --light-sheet (comma or space separated)")
    parser.add_argument("--hours", nargs="+", default=None,
                        help="Time-of-day hour(s) for --light-sheet (comma or space separated)")
    parser.add_argument("--scene", default=None,
                        help="Optional scene override for --light-sheet (e.g. playground)")
    parser.add_argument("--reference", type=Path, default=None,
                        help="Optional reference PNG path override for --light-sheet")
    parser.add_argument("--scene-json", type=Path, default=None,
                        help="Optional scene JSON for sun height/colour calculation in --light-sheet")
    args = parser.parse_args()
    if args.light_sheet:
        if args.private_views is not None:
            parser.error("--private-views cannot be used with --light-sheet")
        if not args.azimuths or not args.hours:
            parser.error("--light-sheet requires both --azimuths and --hours")
        return run_light_sheet(
            args.art, args.views, args.out, args.exe,
            camera=args.light_sheet,
            azimuths=parse_float_list(args.azimuths),
            hours=parse_float_list(args.hours),
            scene_override=args.scene,
            reference_override=args.reference,
            scene_json=args.scene_json,
            frames=args.frames, validate=args.validate, timeout=args.timeout,
        )
    return run_views(args.art, args.views, args.out, args.exe,
                     private_views=args.private_views,
                     frames=args.frames, validate=args.validate, timeout=args.timeout)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        sys.exit(f"side_by_side: {error}")
