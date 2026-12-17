# Usage: python tools/check_invalid_numbers.py <horimono-exe> <compare-exe> <fixtures-dir> <out-dir> [--no-heal]
"""Check that zero tangents, cancelling normals and poisoned histories never black out or leave non-finite pixels."""
import argparse
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import zlib

TIMEOUT = 120


def load_png_rgb(path: Path):
    raw = path.read_bytes()
    pos, idat, w, h, ch = 8, bytearray(), 0, 0, 0
    while pos < len(raw):
        length, tag = struct.unpack_from(">I4s", raw, pos)
        chunk = raw[pos + 8:pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            w, h, _bd, ct = struct.unpack_from(">IIBB", chunk, 0)
            ch = {2: 3, 6: 4}[ct]
        elif tag == b"IDAT":
            idat.extend(chunk)
    decompressed = zlib.decompress(bytes(idat))
    stride = w * ch
    prev = bytearray(stride)
    near_black = 0
    brightness = 0
    for y in range(h):
        flt = decompressed[y * (stride + 1)]
        cur = bytearray(decompressed[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for x in range(stride):
            a = cur[x - ch] if x >= ch else 0
            b = prev[x]
            c = prev[x - ch] if x >= ch else 0
            if flt == 1:
                cur[x] = (cur[x] + a) & 255
            elif flt == 2:
                cur[x] = (cur[x] + b) & 255
            elif flt == 3:
                cur[x] = (cur[x] + ((a + b) >> 1)) & 255
            elif flt == 4:
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                cur[x] = (cur[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        prev = cur
        for x in range(0, stride, ch):
            r, g, b_ = cur[x], cur[x + 1], cur[x + 2]
            if max(r, g, b_) < 6:
                near_black += 1
            brightness += r + g + b_
    total = w * h
    return near_black / total, brightness / (total * 3.0)


def key_hex(high: int, low: int) -> str:
    return f"{high:016x}{low:016x}"


def pack_vertex(pos, normal, tangent, uv, material=0, tint=0xFFFFFFFF, wind=(0.0, 0.0)):
    return struct.pack(
        "<3fI3fI4f2f2f",
        pos[0], pos[1], pos[2], material,
        normal[0], normal[1], normal[2], tint,
        tangent[0], tangent[1], tangent[2], tangent[3],
        uv[0], uv[1], wind[0], wind[1],
    )


def inject_bad_surfaces(fixtures_dir: Path, work_art: Path):
    cooked = work_art / "cooked"
    if work_art.exists():
        shutil.rmtree(work_art)
    shutil.copytree(fixtures_dir, cooked)

    scene_raw = (cooked / "fixture.scene").read_bytes()
    magic, _version, asset_count = struct.unpack_from("<3I", scene_raw, 0)
    if magic != 0x4E435354 or asset_count < 1:
        raise RuntimeError("Unexpected fixture.scene header")
    high, low = struct.unpack_from("<2Q", scene_raw, 12)
    asset_mesh = cooked / (key_hex(high, low) + ".mesh")

    raw = asset_mesh.read_bytes()
    off = 0
    m_magic, _m_ver = struct.unpack_from("<2I", raw, off)
    if m_magic != 0x48534D54:
        raise RuntimeError("Unexpected cooked mesh header")
    off += 8
    tex_n, = struct.unpack_from("<I", raw, off); off += 4 + tex_n * 24
    mat_n, = struct.unpack_from("<I", raw, off); off += 4 + mat_n * 80
    name_n, = struct.unpack_from("<I", raw, off); off += 4
    for _ in range(name_n):
        slen, = struct.unpack_from("<I", raw, off); off += 4 + slen
    prefix = raw[:off]

    vert_n, = struct.unpack_from("<I", raw, off); off += 4
    verts = bytearray(raw[off:off + vert_n * 64]); off += vert_n * 64
    idx_n, = struct.unpack_from("<I", raw, off); off += 4
    indices = list(struct.unpack_from(f"<{idx_n}I", raw, off)); off += idx_n * 4
    suffix = raw[off:]

    base = vert_n
    # Surface 1 (left, direct view of camera wide): zero tangents (0, 0, 0, 1).
    zero_t = (0.0, 0.0, 0.0, 1.0)
    up_n = (0.0, 1.0, 0.0)
    panel_a = [
        ((-5.2, 0.06, 3.2), up_n, zero_t, (0.0, 0.0)),
        ((-2.0, 0.06, 3.2), up_n, zero_t, (1.0, 0.0)),
        ((-2.0, 0.06, 6.2), up_n, zero_t, (1.0, 1.0)),
        ((-5.2, 0.06, 6.2), up_n, zero_t, (0.0, 1.0)),
    ]
    for p, n, t, uv in panel_a:
        verts.extend(pack_vertex(p, n, t, uv))
    indices.extend([base, base + 2, base + 1, base, base + 3, base + 2])
    base += 4

    # Surface 2 (right, direct view of camera wide): cancelling unit normals
    # (three 120-degree unit normals summing to 0, plus opposing unit normals and a zero normal).
    s3 = math.sqrt(3.0) * 0.5
    good_t = (1.0, 0.0, 0.0, 1.0)
    panel_b = [
        ((1.2, 0.06, 3.2), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 1.0), (0.0, 0.0)),
        ((4.4, 0.06, 3.2), (-0.5, s3, 0.0), (0.0, 0.0, 1.0, 1.0), (1.0, 0.0)),
        ((2.8, 0.06, 6.2), (-0.5, -s3, 0.0), (0.0, 0.0, 1.0, 1.0), (0.5, 1.0)),
        ((4.4, 0.06, 3.2), (0.0, 1.0, 0.0), good_t, (0.0, 0.0)),
        ((5.8, 0.06, 3.2), (0.0, -1.0, 0.0), good_t, (1.0, 0.0)),
        ((5.8, 0.06, 6.2), (0.0, 0.0, 0.0), good_t, (1.0, 1.0)),
        ((4.4, 0.06, 6.2), (0.0, 0.0, 0.0), good_t, (0.0, 1.0)),
    ]
    for p, n, t, uv in panel_b:
        verts.extend(pack_vertex(p, n, t, uv))
    indices.extend([base, base + 2, base + 1, base + 3, base + 5, base + 4, base + 3, base + 6, base + 5])

    total_v = vert_n + len(panel_a) + len(panel_b)
    rebuilt = (
        prefix
        + struct.pack("<I", total_v) + bytes(verts)
        + struct.pack("<I", len(indices)) + struct.pack(f"<{len(indices)}I", *indices)
        + suffix
    )
    asset_mesh.write_bytes(rebuilt)


def run_capture(case_name, args, expect_fail=False):
    try:
        res = subprocess.run(args, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        sys.exit(f"FAIL {case_name}: timed out after {TIMEOUT}s")
    if expect_fail:
        if res.returncode == 0:
            sys.exit(f"FAIL {case_name}: expected failure, got exit 0\n{res.stdout}")
    elif res.returncode != 0:
        sys.exit(f"FAIL {case_name}: exit {res.returncode}\n{res.stdout}\n{res.stderr}")
    return res


def parse_non_finite(output: str):
    match = re.search(r"Non-finite pixels:\s*HDR\s+(\d+),\s*Indirect\s+(\d+)", output)
    return (int(match.group(1)), int(match.group(2))) if match else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("compare", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--no-heal", action="store_true", help="skip history-poisoning and tripwire checks")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    bad_art = args.out / "bad-vertex-art"
    inject_bad_surfaces(args.fixtures, bad_art)

    bad_png = args.out / "invalid-vertices.png"
    res = run_capture(
        "invalid-vertices",
        [str(args.exe), "--art", str(bad_art), "--scene", "fixture", "--validate",
         "--camera", "wide", "--time", "12", "--size", "960x540", "--frames", "60",
         "--capture", str(bad_png)],
    )
    black_share, brightness = load_png_rgb(bad_png)
    print(f"invalid-vertices: near-black {black_share:.4f}, mean brightness {brightness:.1f}/255")
    if black_share > 0.05 or brightness < 50.0:
        sys.exit(f"FAIL invalid-vertices: blacked out (near-black {black_share:.4f}, brightness {brightness:.1f}/255)")
    if not args.no_heal:
        counts = parse_non_finite(res.stdout)
        if counts != (0, 0):
            sys.exit(f"FAIL invalid-vertices: unexpected non-finite counts {counts}\n{res.stdout}")

    if args.no_heal:
        print("PASS invalid-vertices (healing check skipped)")
        return

    base_cmd = [str(args.exe), "--scene", "fixture", "--validate", "--camera", "wide",
                "--time", "12", "--size", "960x540"]

    # 1. Verify poisoning at frame 10 writes non-finite values and triggers the tripwire.
    poison_png = args.out / "poison-10.png"
    res = run_capture(
        "poison-tripwire",
        base_cmd + ["--frames", "10", "--poison-history", "10", "--capture", str(poison_png)],
        expect_fail=True,
    )
    counts = parse_non_finite(res.stdout)
    if not counts or counts[0] == 0 or counts[1] == 0:
        sys.exit(f"FAIL poison-tripwire: expected nonzero HDR and Indirect counts, got {counts}\n{res.stdout}\n{res.stderr}")
    print(f"poison-tripwire (frame 10): detected HDR={counts[0]}, Indirect={counts[1]} (failed as expected)")

    # 2. Verify raw half-float bits clear on N+1, N+2, and N+60 (within 1 second at 60 fps).
    for frames in (11, 12, 70):
        out_png = args.out / f"heal-{frames}.png"
        res = run_capture(
            f"heal-{frames}",
            base_cmd + ["--frames", str(frames), "--poison-history", "10", "--capture", str(out_png)],
        )
        counts = parse_non_finite(res.stdout)
        if counts != (0, 0):
            sys.exit(f"FAIL heal-{frames}: expected (0, 0), got {counts}\n{res.stdout}")
        print(f"heal-{frames}: non-finite HDR=0, Indirect=0")

    # 3. Verify visual convergence against unpoisoned frame 70.
    clean_png = args.out / "clean-70.png"
    run_capture("clean-70", base_cmd + ["--frames", "70", "--capture", str(clean_png)])
    run_capture("compare-heal-70", [str(args.compare), str(clean_png), str(args.out / "heal-70.png")])
    print("PASS invalid-numbers and self-healing checks")


if __name__ == "__main__":
    main()
