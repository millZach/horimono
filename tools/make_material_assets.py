# Usage: python3 tools/make_material_assets.py
"""Generate small, public glTF 2.0 material and wind test assets under tests/assets/world/test/materials/export/."""
import json
import math
from pathlib import Path
import struct
import zlib


OUT = Path(__file__).resolve().parents[1] / "tests" / "assets" / "world" / "test" / "materials" / "export"


def make_png(size, pixel_fn, channels=4):
    """Write an 8-bit PNG directly using stdlib zlib (no external dependencies)."""
    def chunk(tag, payload):
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xffffffff))

    rows = bytearray()
    for j in range(size):
        rows.append(0)
        v = (j + 0.5) / size
        for i in range(size):
            u = (i + 0.5) / size
            px = pixel_fn(u, v)
            rows.extend(px[:channels])
    color_type = 6 if channels == 4 else 2
    ihdr = struct.pack(">2I5B", size, size, 8, color_type, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(rows), 9))
            + chunk(b"IEND", b""))


def normalize3(x, y, z):
    n = math.sqrt(x * x + y * y + z * z)
    if n < 1e-8:
        return (0.0, 1.0, 0.0)
    return (x / n, y / n, z / n)


def cross3(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def ortho_tangent(n, t_hint):
    d = dot3(n, t_hint)
    tx, ty, tz = t_hint[0] - n[0] * d, t_hint[1] - n[1] * d, t_hint[2] - n[2] * d
    if tx * tx + ty * ty + tz * tz < 1e-8:
        ref = (0.0, 0.0, 1.0) if abs(n[1]) > 0.9 else (0.0, 1.0, 0.0)
        tx, ty, tz = cross3(ref, n)
    t = normalize3(tx, ty, tz)
    return (t[0], t[1], t[2], 1.0)


def pad4(data, byte=b"\x00"):
    rem = (-len(data)) % 4
    return data + byte * rem


def smoothstep(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def write_glb(path, primitives, materials):
    """Build a valid glTF 2.0 GLB from primitive dicts and material dicts."""
    blob = bytearray()
    buffer_views = []
    accessors = []
    images = []
    textures = []
    gltf_mats = []

    def add_bv(raw_bytes):
        off = len(blob)
        blob.extend(raw_bytes)
        blob.extend(b"\x00" * ((-len(blob)) % 4))
        buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw_bytes)})
        return len(buffer_views) - 1

    def add_acc(raw_bytes, comp_type, count, acc_type, bounds=None):
        bv = add_bv(raw_bytes)
        acc = {"bufferView": bv, "componentType": comp_type, "count": count, "type": acc_type}
        if bounds is not None:
            acc["min"], acc["max"] = bounds
        accessors.append(acc)
        return len(accessors) - 1

    def add_tex(png_bytes):
        bv = add_bv(png_bytes)
        images.append({"bufferView": bv, "mimeType": "image/png"})
        textures.append({"source": len(images) - 1})
        return len(textures) - 1

    for m in materials:
        base_t = add_tex(m["base"])
        norm_t = add_tex(m["normal"])
        orm_t = add_tex(m["orm"])
        gm = {
            "name": m["name"],
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": base_t},
                "metallicRoughnessTexture": {"index": orm_t},
                "roughnessFactor": m.get("roughness", 1.0),
                "metallicFactor": m.get("metallic", 1.0),
            },
            "normalTexture": {"index": norm_t},
            "occlusionTexture": {"index": orm_t},
            "doubleSided": bool(m.get("double_sided", False)),
        }
        if m.get("mask", False):
            gm["alphaMode"] = "MASK"
            gm["alphaCutoff"] = 0.5
        gltf_mats.append(gm)

    gltf_prims = []
    for p in primitives:
        pos = p["pos"]
        nrm = p["nrm"]
        tan = p["tan"]
        uv = p["uv"]
        idx = p["idx"]
        n = len(pos)
        xs = [v[0] for v in pos]
        ys = [v[1] for v in pos]
        zs = [v[2] for v in pos]
        pos_b = struct.pack(f"<{3*n}f", *[c for v in pos for c in v])
        nrm_b = struct.pack(f"<{3*n}f", *[c for v in nrm for c in v])
        tan_b = struct.pack(f"<{4*n}f", *[c for v in tan for c in v])
        uv_b = struct.pack(f"<{2*n}f", *[c for v in uv for c in v])
        idx_b = struct.pack(f"<{len(idx)}I", *idx)
        attrs = {
            "POSITION": add_acc(pos_b, 5126, n, "VEC3",
                                ([min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)])),
            "NORMAL": add_acc(nrm_b, 5126, n, "VEC3"),
            "TANGENT": add_acc(tan_b, 5126, n, "VEC4"),
            "TEXCOORD_0": add_acc(uv_b, 5126, n, "VEC2"),
        }
        if "wind" in p and p["wind"] is not None:
            w_b = struct.pack(f"<{2*n}f", *[c for v in p["wind"] for c in v])
            attrs["_WIND"] = add_acc(w_b, 5126, n, "VEC2")
        gltf_prims.append({
            "attributes": attrs,
            "indices": add_acc(idx_b, 5125, len(idx), "SCALAR"),
            "material": p["material"],
        })

    doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "images": images,
        "textures": textures,
        "materials": gltf_mats,
        "meshes": [{"name": path.stem, "primitives": gltf_prims}],
        "nodes": [{"name": path.stem, "mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    jbytes = pad4(json.dumps(doc, separators=(",", ":")).encode("utf-8"), b" ")
    total = 12 + 8 + len(jbytes) + 8 + len(blob)
    header = struct.pack("<4sII", b"glTF", 2, total)
    path.write_bytes(
        header
        + struct.pack("<I4s", len(jbytes), b"JSON") + jbytes
        + struct.pack("<I4s", len(blob), b"BIN\x00") + bytes(blob)
    )


def uv_sphere(cx, cy, cz, rx, ry, rz, segs=36, rings=22):
    pos, nrm, tan, uv, idx = [], [], [], [], []
    for j in range(rings + 1):
        vf = j / rings
        theta = vf * math.pi
        st, ct = math.sin(theta), math.cos(theta)
        for i in range(segs + 1):
            uf = i / segs
            phi = uf * 2.0 * math.pi
            sp, cp = math.sin(phi), math.cos(phi)
            x, y, z = st * cp, ct, st * sp
            pos.append((cx + rx * x, cy + ry * y, cz + rz * z))
            nx, ny, nz = normalize3(x / rx, y / ry, z / rz)
            nrm.append((nx, ny, nz))
            tan.append(ortho_tangent((nx, ny, nz), (-sp, 0.0, cp)))
            uv.append((uf, vf))
    stride = segs + 1
    for j in range(rings):
        for i in range(segs):
            a = j * stride + i
            b, c, d = a + 1, a + stride, a + stride + 1
            idx.extend([a, c, b, b, c, d])
    return {"pos": pos, "nrm": nrm, "tan": tan, "uv": uv, "idx": idx}


def append_box(prim, cx, cy, cz, sx, sy, sz):
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    faces = [
        ((0, 0, 1), (1, 0, 0), [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ((0, 0, -1), (-1, 0, 0), [(hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz)]),
        ((1, 0, 0), (0, 0, -1), [(hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz)]),
        ((-1, 0, 0), (0, 0, 1), [(-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz)]),
        ((0, 1, 0), (1, 0, 0), [(-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz)]),
        ((0, -1, 0), (1, 0, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
    ]
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for n, t, corners in faces:
        base = len(prim["pos"])
        tt = ortho_tangent(n, t)
        for c, q in zip(corners, uvs):
            prim["pos"].append((cx + c[0], cy + c[1], cz + c[2]))
            prim["nrm"].append(n)
            prim["tan"].append(tt)
            prim["uv"].append(q)
        prim["idx"].extend([base, base + 1, base + 2, base, base + 2, base + 3])


def merge_prim(dst, src):
    base = len(dst["pos"])
    dst["pos"].extend(src["pos"])
    dst["nrm"].extend(src["nrm"])
    dst["tan"].extend(src["tan"])
    dst["uv"].extend(src["uv"])
    dst["idx"].extend([i + base for i in src["idx"]])
    if "wind" in dst and "wind" in src:
        dst["wind"].extend(src["wind"])


def flat_norm(sz=8):
    return make_png(sz, lambda u, v: (128, 128, 255, 255))


def build_skin_head(out_dir):
    """Head-sized skin sphere (r=0.11 m) with a 4 mm ear-thin backlit fin and shadow caster."""
    def skin_albedo(u, v):
        # Smooth warm skin tone with fine anti-aliased freckles to test SSS detail preservation.
        r, g, b = 208.0, 158.0, 134.0
        gx, gy = u * 20.0, v * 12.0
        cx, cy = int(gx), int(gy)
        fx, fy = (gx - cx) - 0.5, (gy - cy) - 0.5
        if ((cx * 7 + cy * 13) % 4) == 0:
            d = math.hypot(fx, fy)
            f = 1.0 - smoothstep(0.06, 0.16, d)
            r = r * (1.0 - f) + 148.0 * f
            g = g * (1.0 - f) + 100.0 * f
            b = b * (1.0 - f) + 78.0 * f
        return (int(r), int(g), int(b), 255)

    def skin_pores(u, v):
        nx = 0.14 * math.sin(48.0 * math.pi * u) * math.cos(32.0 * math.pi * v)
        ny = 0.14 * math.cos(44.0 * math.pi * u) * math.sin(36.0 * math.pi * v)
        nz = math.sqrt(max(0.0, 1.0 - nx * nx - ny * ny))
        return (round(127.5 * (1 + nx)), round(127.5 * (1 + ny)), round(127.5 * (1 + nz)), 255)

    skin_mat = {
        "name": "m.skin-head",
        "base": make_png(256, skin_albedo),
        "normal": make_png(128, skin_pores),
        "orm": make_png(8, lambda u, v: (255, 120, 0, 255)),  # roughness ~0.47
    }
    stand_mat = {
        "name": "m.stand",
        "base": make_png(8, lambda u, v: (58, 54, 52, 255)),
        "normal": flat_norm(),
        "orm": make_png(8, lambda u, v: (255, 210, 0, 255)),
    }

    head = uv_sphere(0.0, 0.22, 0.0, 0.105, 0.125, 0.110, segs=44, rings=26)
    # 4.2 mm thin ear fin protruding on -X side, angled perpendicular to the raking backlight.
    fin = uv_sphere(-0.118, 0.22, -0.008, 0.042, 0.052, 0.0021, segs=24, rings=16)
    merge_prim(head, fin)
    head["material"] = 0

    stand = {"pos": [], "nrm": [], "tan": [], "uv": [], "idx": [], "material": 1}
    append_box(stand, 0.0, 0.055, 0.0, 0.068, 0.11, 0.068)
    # Small shadow bar on the sunward side (out of the camera view) casting a diagonal band across the sphere.
    append_box(stand, -0.14, 0.34, -0.15, 0.018, 0.22, 0.018)

    write_glb(out_dir / "mat-skin.glb", [head, stand], [skin_mat, stand_mat])


def build_eye(out_dir):
    """Real-scale eyeball (m.eye-white) with recessed dark brown iris, clear cornea dome and tear line."""
    def eye_albedo(u, v):
        dx, dy = (u - 0.5) * 2.0, (v - 0.5) * 2.0
        r = math.hypot(dx, dy)
        ang = math.atan2(dy, dx)
        fib = 0.5 + 0.5 * math.sin(ang * 28.0 + r * 18.0) * math.cos(ang * 11.0 - r * 9.0)
        # Smoothly anti-aliased pupil, radial dark brown iris, limbus ring, and warm sclera.
        pupil_t = smoothstep(0.155, 0.185, r)
        limbus_dark = 1.0 - 0.55 * smoothstep(0.36, 0.435, r)
        iris_col = (
            (24.0 + 62.0 * (0.55 + 0.45 * fib)) * limbus_dark,
            (15.0 + 38.0 * (0.55 + 0.45 * fib)) * limbus_dark,
            (10.0 + 21.0 * (0.55 + 0.45 * fib)) * limbus_dark,
        )
        inner = (
            10.0 * (1.0 - pupil_t) + iris_col[0] * pupil_t,
            9.0 * (1.0 - pupil_t) + iris_col[1] * pupil_t,
            9.0 * (1.0 - pupil_t) + iris_col[2] * pupil_t,
        )
        sclera_t = smoothstep(0.425, 0.455, r)
        edge = min(1.0, max(0.0, (r - 0.44) / 0.56))
        sclera = (224.0 - 18.0 * edge, 214.0 - 28.0 * edge, 206.0 - 34.0 * edge)
        rgb = tuple(int(inner[k] * (1.0 - sclera_t) + sclera[k] * sclera_t) for k in range(3))
        return (*rgb, 255)

    globe_mat = {
        "name": "m.eye-white",
        "base": make_png(256, eye_albedo),
        "normal": flat_norm(),
        "orm": make_png(8, lambda u, v: (255, 42, 0, 255)),
    }
    cornea_mat = {
        "name": "m.eye-cornea",
        "base": make_png(8, lambda u, v: (255, 255, 255, 255)),
        "normal": flat_norm(),
        "orm": make_png(8, lambda u, v: (255, 10, 0, 255)),
    }
    wet_mat = {
        "name": "m.eye-wet",
        "base": make_png(8, lambda u, v: (255, 255, 255, 255)),
        "normal": flat_norm(),
        "orm": make_png(8, lambda u, v: (255, 16, 0, 255)),
    }
    lid_mat = {
        "name": "m.skin-head",
        "base": make_png(8, lambda u, v: (196, 148, 126, 255)),
        "normal": flat_norm(),
        "orm": make_png(8, lambda u, v: (255, 126, 0, 255)),
    }

    cy = 0.032
    R = 0.0135

    def make_eye_globe():
        segs, rings = 44, 26
        pos, nrm, tan, uv, idx = [], [], [], [], []
        for j in range(rings + 1):
            theta = (j / rings) * math.pi
            st, ct = math.sin(theta), math.cos(theta)
            recess = 0.0020 * max(0.0, 1.0 - (theta / 0.48) ** 2)
            for i in range(segs + 1):
                phi = (i / segs) * 2.0 * math.pi
                cp, sp = math.cos(phi), math.sin(phi)
                x, y, z = R * st * cp, R * st * sp, R * ct - recess
                pos.append((x, cy + y, z))
                nx, ny, nz = normalize3(st * cp, st * sp, ct)
                nrm.append((nx, ny, nz))
                tan.append(ortho_tangent((nx, ny, nz), (-sp, cp, 0.0)))
                r_uv = min(0.5, (theta / 1.0) * 0.5)
                uv.append((0.5 + r_uv * cp, 0.5 - r_uv * sp))
        stride = segs + 1
        for j in range(rings):
            for i in range(segs):
                a, b, c, d = j * stride + i, j * stride + i + 1, (j + 1) * stride + i, (j + 1) * stride + i + 1
                idx.extend([a, b, c, b, d, c])
        return {"pos": pos, "nrm": nrm, "tan": tan, "uv": uv, "idx": idx, "material": 0}

    def make_cornea_dome():
        segs, rings = 40, 16
        pos, nrm, tan, uv, idx = [], [], [], [], []
        for j in range(rings + 1):
            frac = j / rings
            theta = frac * 0.54
            st, ct = math.sin(theta), math.cos(theta)
            bulge = 0.0014 * (1.0 - frac * frac)
            for i in range(segs + 1):
                phi = (i / segs) * 2.0 * math.pi
                cp, sp = math.cos(phi), math.sin(phi)
                x = (R + 0.0003) * st * cp
                y = (R + 0.0003) * st * sp
                z = (R + 0.0003) * ct + bulge
                pos.append((x, cy + y, z))
                nx, ny, nz = normalize3(st * cp, st * sp, ct + 0.15)
                nrm.append((nx, ny, nz))
                tan.append(ortho_tangent((nx, ny, nz), (-sp, cp, 0.0)))
                uv.append((i / segs, frac))
        stride = segs + 1
        for j in range(rings):
            for i in range(segs):
                a, b, c, d = j * stride + i, j * stride + i + 1, (j + 1) * stride + i, (j + 1) * stride + i + 1
                idx.extend([a, b, c, b, d, c])
        return {"pos": pos, "nrm": nrm, "tan": tan, "uv": uv, "idx": idx, "material": 1}

    def make_tear_meniscus():
        segs = 24
        pos, nrm, tan, uv, idx = [], [], [], [], []
        for i in range(segs + 1):
            u = i / segs
            ang = -0.65 + 1.30 * u
            x = (R + 0.0006) * math.sin(ang)
            z = (R + 0.0006) * math.cos(ang) - 0.0015
            for k, dy in enumerate((-0.0072, -0.0056)):
                pos.append((x, cy + dy, z + (0.0004 if k == 0 else 0.0)))
                n = normalize3(math.sin(ang) * 0.4, 0.35 if k == 0 else 0.1, 0.9)
                nrm.append(n)
                tan.append(ortho_tangent(n, (math.cos(ang), 0.0, -math.sin(ang))))
                uv.append((u, float(k)))
        for i in range(segs):
            a = 2 * i
            idx.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3])
        return {"pos": pos, "nrm": nrm, "tan": tan, "uv": uv, "idx": idx, "material": 2}

    lid = {"pos": [], "nrm": [], "tan": [], "uv": [], "idx": [], "material": 3}
    append_box(lid, 0.0, cy + 0.0115, 0.0065, 0.030, 0.006, 0.017)
    append_box(lid, 0.0, 0.009, -0.004, 0.030, 0.018, 0.022)

    write_glb(out_dir / "mat-eye.glb",
              [make_eye_globe(), make_cornea_dome(), make_tear_meniscus(), lid],
              [globe_mat, cornea_mat, wet_mat, lid_mat])


def build_hair_fan(out_dir):
    """Fan of curved double-sided alpha-MASK hair cards over a sunlit matte receiver."""
    def hair_albedo(u, v):
        strand = 0.5 + 0.5 * math.sin(u * 30.0 * math.pi + 0.35 * math.sin(v * 6.0))
        taper = 1.0 - max(0.0, (v - 0.52) / 0.48) ** 1.5
        edge = 1.0 - abs(u - 0.5) * 1.85
        cov = strand * 0.55 + 0.45 * min(1.0, max(0.0, edge))
        alpha = 255 if (cov * taper > 0.35 and 0.02 < v < 0.98) else 0
        tone = int(16 + 14 * strand)
        return (tone + 4, tone + 1, tone, alpha)

    def hair_norm(u, v):
        nx = 0.25 * math.cos(30.0 * math.pi * u)
        nz = math.sqrt(max(0.0, 1.0 - nx * nx))
        return (round(127.5 * (1 + nx)), 128, round(127.5 * (1 + nz)), 255)

    hair_mat = {
        "name": "m.hair-scalp",
        "base": make_png(128, hair_albedo),
        "normal": make_png(64, hair_norm),
        "orm": make_png(8, lambda u, v: (255, 108, 0, 255)),
        "double_sided": True,
        "mask": True,
    }
    card_mat = {
        "name": "m.plaster-backdrop",
        "base": make_png(8, lambda u, v: (218, 212, 204, 255)),
        "normal": flat_norm(),
        "orm": make_png(8, lambda u, v: (255, 224, 0, 255)),
    }

    fan = {"pos": [], "nrm": [], "tan": [], "uv": [], "idx": [], "material": 0}
    num_cards = 12
    for c in range(num_cards):
        f = (c / (num_cards - 1)) - 0.5
        yaw = f * 1.35
        z_off = -0.02 * abs(f) + 0.008 * (c % 2)
        rows, cols = 14, 4
        base = len(fan["pos"])
        for j in range(rows + 1):
            v = j / rows
            arc_r = 0.28 * v
            y = 0.46 - 0.36 * v - 0.04 * (v * v)
            x_center = math.sin(yaw) * (0.04 + arc_r * 0.90)
            z_center = z_off + 0.095 * math.sin(v * math.pi) + math.cos(yaw) * 0.03
            dy = -0.36 - 0.08 * v
            dz = 0.095 * math.pi * math.cos(v * math.pi)
            dx = math.sin(yaw) * 0.25
            t_v = normalize3(dx, dy, dz)
            side = normalize3(math.cos(yaw), 0.0, -math.sin(yaw))
            n = normalize3(*cross3(side, t_v))
            if n[2] < 0:
                n = (-n[0], -n[1], -n[2])
            width = 0.085 * (0.78 + 0.35 * math.sin(v * math.pi))
            for i in range(cols + 1):
                u = i / cols
                s = (u - 0.5) * width
                fan["pos"].append((x_center + side[0] * s, y, z_center + side[2] * s))
                fan["nrm"].append(n)
                tu = ortho_tangent(n, side)
                b_dir = cross3(n, tu[:3])
                sign = 1.0 if dot3(b_dir, t_v) >= 0 else -1.0
                fan["tan"].append((tu[0], tu[1], tu[2], sign))
                fan["uv"].append((u, v))
        stride = cols + 1
        for j in range(rows):
            for i in range(cols):
                a = base + j * stride + i
                b, c0, d = a + 1, a + stride, a + stride + 1
                fan["idx"].extend([a, c0, b, b, c0, d])

    # Matte light backdrop angled to catch the hair fan's soft fractional shadow.
    back = {"pos": [], "nrm": [], "tan": [], "uv": [], "idx": [], "material": 1}
    append_box(back, 0.16, 0.27, -0.14, 0.68, 0.54, 0.02)

    write_glb(out_dir / "mat-hair.glb", [fan, back], [hair_mat, card_mat])


def build_draped_cloth(out_dir):
    """Straight-hanging vertical indigo cloth (m.cloth-cotton) with woven normal and _WIND."""
    def weave_albedo(u, v):
        w = 0.5 + 0.5 * math.sin(u * 56.0 * math.pi) * math.sin(v * 56.0 * math.pi)
        return (int(28 + 14 * w), int(42 + 16 * w), int(78 + 20 * w), 255)

    def weave_norm(u, v):
        nx = 0.24 * math.cos(56.0 * math.pi * u) * math.sin(56.0 * math.pi * v)
        ny = 0.24 * math.sin(56.0 * math.pi * u) * math.cos(56.0 * math.pi * v)
        nz = math.sqrt(max(0.0, 1.0 - nx * nx - ny * ny))
        return (round(127.5 * (1 + nx)), round(127.5 * (1 + ny)), round(127.5 * (1 + nz)), 255)

    cloth_mat = {
        "name": "m.cloth-cotton",
        "base": make_png(128, weave_albedo),
        "normal": make_png(128, weave_norm),
        "orm": make_png(8, lambda u, v: (255, 214, 0, 255)),
        "double_sided": True,
    }
    rod_mat = {
        "name": "m.wood-rod",
        "base": make_png(8, lambda u, v: (92, 66, 46, 255)),
        "normal": flat_norm(),
        "orm": make_png(8, lambda u, v: (255, 186, 0, 255)),
    }

    cols, rows = 32, 24
    width, height = 0.58, 0.62
    top_y = 0.72
    cloth = {"pos": [], "nrm": [], "tan": [], "uv": [], "wind": [], "idx": [], "material": 0}
    grid = []
    for j in range(rows + 1):
        v = j / rows
        y = top_y - v * height
        pleat_amp = 0.044 * (v ** 0.75)
        row_pts = []
        for i in range(cols + 1):
            u = i / cols
            x = (u - 0.5) * width
            z = pleat_amp * math.sin(u * 5.0 * math.pi)
            row_pts.append((x, y, z))
        grid.append(row_pts)

    for j in range(rows + 1):
        v = j / rows
        w_amp = v ** 1.38
        for i in range(cols + 1):
            u = i / cols
            p = grid[j][i]
            pL, pR = grid[j][max(0, i - 1)], grid[j][min(cols, i + 1)]
            pU, pD = grid[max(0, j - 1)][i], grid[min(rows, j + 1)][i]
            du = (pR[0] - pL[0], pR[1] - pL[1], pR[2] - pL[2])
            dv = (pD[0] - pU[0], pD[1] - pU[1], pD[2] - pU[2])
            n = normalize3(*cross3(dv, du))
            if n[2] < 0:
                n = (-n[0], -n[1], -n[2])
            cloth["pos"].append(p)
            cloth["nrm"].append(n)
            cloth["tan"].append(ortho_tangent(n, du))
            cloth["uv"].append((u, v))
            cloth["wind"].append((w_amp, 0.15 + 0.35 * u))

    stride = cols + 1
    for j in range(rows):
        for i in range(cols):
            a = j * stride + i
            b, c, d = a + 1, a + stride, a + stride + 1
            cloth["idx"].extend([a, c, b, b, c, d])

    rod = {"pos": [], "nrm": [], "tan": [], "uv": [], "wind": [], "idx": [], "material": 1}
    append_box(rod, 0.0, top_y + 0.014, 0.0, width + 0.10, 0.026, 0.026)
    append_box(rod, -width * 0.5 - 0.03, top_y * 0.5, 0.0, 0.028, top_y + 0.02, 0.028)
    append_box(rod, width * 0.5 + 0.03, top_y * 0.5, 0.0, 0.028, top_y + 0.02, 0.028)
    rod["wind"] = [(0.0, 0.0)] * len(rod["pos"])

    write_glb(out_dir / "mat-cloth.glb", [cloth, rod], [cloth_mat, rod_mat])


def build_wind_branch(out_dir):
    """Rigid trunk (_WIND.x <= 0.10) with lush swaying boughs and alpha-MASK needle sprays."""
    def bark_albedo(u, v):
        stripe = 0.5 + 0.5 * math.sin(u * 24.0 * math.pi + 0.5 * math.sin(v * 10.0))
        return (int(66 + 24 * stripe), int(48 + 18 * stripe), int(36 + 12 * stripe), 255)

    def shoot_albedo(u, v):
        dx = abs(u - 0.5)
        twig = dx < 0.045 and 0.04 < v < 0.95
        needle_band = math.sin((v * 20.0 - dx * 14.0) * math.pi)
        envelope = 0.45 * (math.sin(v * math.pi) ** 0.65)
        in_leaf = twig or (dx < envelope and needle_band > -0.22 and 0.06 < v < 0.96)
        if twig:
            return (78, 56, 38, 255)
        tone = 0.5 + 0.5 * needle_band
        return (int(38 + 26 * tone), int(76 + 40 * tone), int(30 + 18 * tone), 255 if in_leaf else 0)

    bark_mat = {
        "name": "m.sugi-bark",
        "base": make_png(64, bark_albedo),
        "normal": flat_norm(),
        "orm": make_png(8, lambda u, v: (255, 224, 0, 255)),
    }
    shoot_mat = {
        "name": "m.sugi-shoots",
        "base": make_png(128, shoot_albedo),
        "normal": flat_norm(),
        "orm": make_png(8, lambda u, v: (255, 198, 0, 255)),
        "double_sided": True,
        "mask": True,
    }

    wood = {"pos": [], "nrm": [], "tan": [], "uv": [], "wind": [], "idx": [], "material": 0}
    foliage = {"pos": [], "nrm": [], "tan": [], "uv": [], "wind": [], "idx": [], "material": 1}

    def add_tapered_limb(dst, p0, p1, r0, r1, w0, w1, phi, segs=8, rings=5):
        axis = normalize3(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        ref = (1.0, 0.0, 0.0) if abs(axis[1]) > 0.9 else (0.0, 1.0, 0.0)
        u_ax = normalize3(*cross3(ref, axis))
        v_ax = cross3(axis, u_ax)
        base = len(dst["pos"])
        for j in range(rings + 1):
            t = j / rings
            r = r0 + (r1 - r0) * t
            w = w0 + (w1 - w0) * t
            cx = p0[0] + (p1[0] - p0[0]) * t
            cy = p0[1] + (p1[1] - p0[1]) * t
            cz = p0[2] + (p1[2] - p0[2]) * t
            for i in range(segs + 1):
                a = (i / segs) * 2.0 * math.pi
                ca, sa = math.cos(a), math.sin(a)
                nx = u_ax[0] * ca + v_ax[0] * sa
                ny = u_ax[1] * ca + v_ax[1] * sa
                nz = u_ax[2] * ca + v_ax[2] * sa
                dst["pos"].append((cx + r * nx, cy + r * ny, cz + r * nz))
                dst["nrm"].append((nx, ny, nz))
                dst["tan"].append(ortho_tangent((nx, ny, nz), axis))
                dst["uv"].append((i / segs, t))
                dst["wind"].append((w, phi))
        stride = segs + 1
        for j in range(rings):
            for i in range(segs):
                a = base + j * stride + i
                b, c, d = a + 1, a + stride, a + stride + 1
                dst["idx"].extend([a, b, c, b, d, c])

    def add_spray_card(dst, origin, dir_v, side_u, length, width, w0, w1, phi):
        n = normalize3(*cross3(side_u, dir_v))
        t = ortho_tangent(n, side_u)
        base = len(dst["pos"])
        corners = [
            (origin[0] - side_u[0] * width * 0.5, origin[1] - side_u[1] * width * 0.5, origin[2] - side_u[2] * width * 0.5, 0.0, 0.0, w0),
            (origin[0] + side_u[0] * width * 0.5, origin[1] + side_u[1] * width * 0.5, origin[2] + side_u[2] * width * 0.5, 1.0, 0.0, w0),
            (origin[0] + dir_v[0] * length + side_u[0] * width * 0.5, origin[1] + dir_v[1] * length + side_u[1] * width * 0.5, origin[2] + dir_v[2] * length + side_u[2] * width * 0.5, 1.0, 1.0, w1),
            (origin[0] + dir_v[0] * length - side_u[0] * width * 0.5, origin[1] + dir_v[1] * length - side_u[1] * width * 0.5, origin[2] + dir_v[2] * length - side_u[2] * width * 0.5, 0.0, 1.0, w1),
        ]
        for x, y, z, u, v, w in corners:
            dst["pos"].append((x, y, z))
            dst["nrm"].append(n)
            dst["tan"].append(t)
            dst["uv"].append((u, v))
            dst["wind"].append((w, phi))
        dst["idx"].extend([base, base + 1, base + 2, base, base + 2, base + 3])

    add_tapered_limb(wood, (0.0, 0.0, 0.0), (0.0, 0.98, 0.0), 0.055, 0.024, 0.0, 0.10, 0.0)
    boughs = [
        ((0.0, 0.44, 0.0), (0.44, 0.56, 0.16), 0.12, 0.78, 0.18),
        ((0.0, 0.58, 0.0), (-0.42, 0.72, 0.18), 0.12, 0.84, 0.53),
        ((0.0, 0.74, 0.0), (0.28, 0.92, -0.20), 0.12, 0.90, 0.81),
        ((0.0, 0.84, 0.0), (-0.18, 1.02, -0.14), 0.12, 0.94, 0.37),
    ]
    for p0, p1, w0, w1, phi in boughs:
        add_tapered_limb(wood, p0, p1, 0.022, 0.008, w0, w1, phi, segs=6, rings=4)
        bdir = normalize3(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        side = normalize3(*cross3((0.0, 1.0, 0.0), bdir))
        up = cross3(bdir, side)
        for k in range(9):
            t = 0.22 + 0.095 * k
            ox = p0[0] + (p1[0] - p0[0]) * t
            oy = p0[1] + (p1[1] - p0[1]) * t
            oz = p0[2] + (p1[2] - p0[2]) * t
            ang = (-1.1 + 0.28 * k) * (1.0 if k % 2 == 0 else -0.75)
            lift = 0.15 + 0.22 * (k % 3)
            cdir = normalize3(bdir[0] * math.cos(ang) + side[0] * math.sin(ang),
                              bdir[1] + lift,
                              bdir[2] * math.cos(ang) + side[2] * math.sin(ang))
            cside = normalize3(*cross3(up, cdir))
            cw0 = min(1.0, w0 + (w1 - w0) * t)
            cw1 = min(1.0, cw0 + 0.24)
            add_spray_card(foliage, (ox, oy, oz), cdir, cside, 0.28, 0.22, cw0, cw1, phi)

    write_glb(out_dir / "mat-branch.glb", [wood, foliage], [bark_mat, shoot_mat])


def build_floor(out_dir):
    """Simple neutral stone ground slab so the material fixtures stand on a lit floor."""
    base = make_png(32, lambda u, v: (
        int(138 + 10 * math.sin(u * 12.0) * math.cos(v * 12.0)),
        int(134 + 9 * math.sin(u * 12.0) * math.cos(v * 12.0)),
        int(126 + 8 * math.sin(u * 12.0) * math.cos(v * 12.0)),
        255,
    ))
    nrm = make_png(8, lambda u, v: (128, 128, 255, 255))
    orm = make_png(8, lambda u, v: (255, 215, 0, 255))
    mat = {"name": "m.stone-floor", "base": base, "normal": nrm, "orm": orm}
    s = 6.0
    slab = {
        "material": 0,
        "pos": [(-s, 0.0, -s), (s, 0.0, -s), (s, 0.0, s), (-s, 0.0, s)],
        "nrm": [(0.0, 1.0, 0.0)] * 4,
        "tan": [(1.0, 0.0, 0.0, 1.0)] * 4,
        "uv": [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)],
        "idx": [0, 3, 2, 0, 2, 1],
    }
    write_glb(out_dir / "mat-floor.glb", [slab], [mat])


def camera_quat(eye, target):
    dx, dy, dz = target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]
    yaw = math.atan2(-dx, -dz)
    pitch = math.atan2(dy, math.hypot(dx, dz))
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    return [cy * sp, sy * cp, -sy * sp, cy * cp]


def make_camera(name, eye, target, fov):
    return {"name": name, "position": eye, "rotation": camera_quat(eye, target), "vertical_fov_degrees": fov}


def main(out_dir=OUT):
    out_dir.mkdir(parents=True, exist_ok=True)
    build_floor(out_dir)
    build_skin_head(out_dir)
    build_eye(out_dir)
    build_hair_fan(out_dir)
    build_draped_cloth(out_dir)
    build_wind_branch(out_dir)

    scene = {
        "name": "materials",
        "assets": {
            "floor": "mat-floor.glb",
            "skin": "mat-skin.glb",
            "eye": "mat-eye.glb",
            "hair": "mat-hair.glb",
            "cloth": "mat-cloth.glb",
            "branch": "mat-branch.glb",
        },
        "placements": [
            {"asset": "floor",  "position": [0.0, 0.0, 0.0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"asset": "skin",   "position": [-2.4, 0.0, 0.0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"asset": "eye",    "position": [-1.2, 0.0, 0.0], "rotation": [0, -0.1736, 0, 0.9848], "scale": [1, 1, 1]},
            {"asset": "hair",   "position": [0.0, 0.0, 0.0],  "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"asset": "cloth",  "position": [1.2, 0.0, 0.0],  "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"asset": "branch", "position": [2.4, 0.0, 0.0],  "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]},
        ],
        "cameras": [
            make_camera("overview", [0.0, 1.35, 4.10], [0.0, 0.35, 0.0], 42.0),
            make_camera("skin",     [-2.26, 0.25, 0.42], [-2.44, 0.22, 0.0], 34.0),
            make_camera("eye",      [-1.182, 0.034, 0.072], [-1.200, 0.032, 0.008], 26.0),
            make_camera("hair",     [0.06, 0.32, 0.72], [0.02, 0.26, -0.02], 40.0),
            make_camera("cloth",    [1.48, 0.44, 0.96], [1.20, 0.38, 0.0], 42.0),
            make_camera("branch",   [2.45, 0.65, 1.65], [2.42, 0.50, 0.02], 44.0),
        ],
        "markers": [{"name": "player-start", "position": [0.0, 0.0, 3.0], "rotation": [0, 0, 0, 1]}],
        "sun": {
            "hour": 7.5,
            "direction_to_sun": [-0.62, 0.42, -0.66],
            "color": [1.0, 0.84, 0.66],
            "strength": 11.0,
            "angle_degrees": 0.52,
        },
        "exposure_stops": 0.6,
    }
    budget = {"triangles": 16000, "texture_megabytes": 4, "largest_texture": 256}
    (out_dir / "materials.scene.json").write_text(json.dumps(scene, indent=2) + "\n", encoding="utf-8")
    (out_dir / "materials.budget.json").write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")
    print(f"Generated 5 material GLBs and materials.scene.json in {out_dir}")


if __name__ == "__main__":
    main()
