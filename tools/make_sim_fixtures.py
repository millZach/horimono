# Usage: python3 tools/make_sim_fixtures.py [--out build/sim-fixtures] [--guides 3000] [--guide-points 16] [--strands 50000] [--cloth-preset standard]
"""Generate deterministic synthetic groom, pleated cloth and body-collider fixtures in Tatara cooked formats.

Requires only the Python 3 standard library. No Blender and no private art repo needed.
Produces:
  - test_groom.groom   (magic TGRM, groomVersion = 1)
  - test_cloth.cloth   (magic TCLT, clothVersion = 1)
  - test_body.json     (summary and joint/collider parameters for benches & tests)
"""
import argparse
import json
import math
from pathlib import Path
import random
import struct

GROOM_MAGIC = 0x4D524754  # TGRM
GROOM_VERSION = 1
CLOTH_MAGIC = 0x544C4354  # TCLT
CLOTH_VERSION = 1

COLLIDER_HAIR = 1 << 0
COLLIDER_CLOTH = 1 << 1
COLLIDER_ALL = 0xFFFFFFFF

GROOM_PINNED_AT_TIE = 1 << 0
GROOM_HERO_WISP = 1 << 1
GROOM_BRUSH_TAIL = 1 << 2

CLOTH_PRESSED_CREASE = 1 << 0
CLOTH_UNILATERAL_FOLD = 1 << 1


def v_add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_len(a):
    return math.sqrt(v_dot(a, a))


def v_norm(a, fallback=(0.0, 1.0, 0.0)):
    l = v_len(a)
    if l < 1e-8:
        return fallback
    return (a[0] / l, a[1] / l, a[2] / l)


def basis_to_quat(x, y, z):
    """Convert orthonormal 3x3 columns (x, y, z) to unit quaternion (qx, qy, qz, qw)."""
    m00, m10, m20 = x
    m01, m11, m21 = y
    m02, m12, m22 = z
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    return (qx / n, qy / n, qz / n, qw / n)


def build_body_capsules():
    """12 tapered/regular body capsules in bind-pose character space (+Y up, +Z forward, metres)."""
    # Joint indices mirror a simplified 12-joint subset (0=root, 1=hips, 2=spine, 3=chest,
    # 4=neck, 5=head, 6=upper_arm.L, 7=upper_arm.R, 8=thigh.L, 9=shin.L, 10=thigh.R, 11=shin.R).
    return [
        # Head, neck, shoulders (hair + cloth)
        dict(name="head", a=(0.0, 1.655, 0.005), rA=0.094, b=(0.0, 1.615, 0.015), rB=0.082, joint=5, layers=COLLIDER_ALL, friction=0.30),
        dict(name="jaw", a=(0.0, 1.565, 0.032), rA=0.062, b=(0.0, 1.545, 0.042), rB=0.048, joint=5, layers=COLLIDER_HAIR, friction=0.30),
        dict(name="neck", a=(0.0, 1.470, -0.010), rA=0.060, b=(0.0, 1.565, 0.000), rB=0.056, joint=4, layers=COLLIDER_ALL, friction=0.32),
        dict(name="chest", a=(0.0, 1.240, 0.000), rA=0.145, b=(0.0, 1.430, -0.005), rB=0.160, joint=3, layers=COLLIDER_ALL, friction=0.35),
        dict(name="shoulder_l", a=(0.095, 1.435, -0.010), rA=0.072, b=(0.195, 1.410, -0.015), rB=0.058, joint=6, layers=COLLIDER_ALL, friction=0.35),
        dict(name="shoulder_r", a=(-0.095, 1.435, -0.010), rA=0.072, b=(-0.195, 1.410, -0.015), rB=0.058, joint=7, layers=COLLIDER_ALL, friction=0.35),
        # Lower torso & legs (cloth)
        dict(name="waist", a=(0.0, 1.030, 0.000), rA=0.135, b=(0.0, 1.220, 0.000), rB=0.142, joint=2, layers=COLLIDER_CLOTH, friction=0.38),
        dict(name="pelvis", a=(0.0, 0.900, 0.000), rA=0.145, b=(0.0, 1.030, 0.000), rB=0.140, joint=1, layers=COLLIDER_CLOTH, friction=0.38),
        dict(name="thigh_l", a=(0.095, 0.900, 0.000), rA=0.092, b=(0.098, 0.500, 0.005), rB=0.065, joint=8, layers=COLLIDER_CLOTH, friction=0.35),
        dict(name="shin_l", a=(0.098, 0.500, 0.005), rA=0.062, b=(0.098, 0.140, -0.010), rB=0.044, joint=9, layers=COLLIDER_CLOTH, friction=0.35),
        dict(name="thigh_r", a=(-0.095, 0.900, 0.000), rA=0.092, b=(-0.098, 0.500, 0.005), rB=0.065, joint=10, layers=COLLIDER_CLOTH, friction=0.35),
        dict(name="shin_r", a=(-0.098, 0.500, 0.005), rA=0.062, b=(-0.098, 0.140, -0.010), rB=0.044, joint=11, layers=COLLIDER_CLOTH, friction=0.35),
    ]


def pack_capsule(c):
    return struct.pack(
        "<3ff3ffIIfI",
        c["a"][0], c["a"][1], c["a"][2], c["rA"],
        c["b"][0], c["b"][1], c["b"][2], c["rB"],
        c["joint"], c["layers"], c["friction"], 0,
    )


def compute_bishop_frames(pts):
    """Compute parallel-transported Bishop frames and signed rest bend vectors b*_i."""
    n = len(pts)
    tangents = []
    lengths = []
    for i in range(n - 1):
        d = v_sub(pts[i + 1], pts[i])
        l = max(1e-5, v_len(d))
        lengths.append(l)
        tangents.append(v_scale(d, 1.0 / l))
    lengths.append(0.0)
    tangents.append(tangents[-1])

    frames = []
    t0 = tangents[0]
    ref = (1.0, 0.0, 0.0) if abs(t0[0]) < 0.85 else (0.0, 1.0, 0.0)
    u = v_norm(v_cross(ref, t0))
    v = v_cross(t0, u)
    frames.append((u, v, t0))

    for i in range(1, n):
        t_prev = tangents[i - 1]
        t_curr = tangents[i]
        axis = v_cross(t_prev, t_curr)
        sin_a = v_len(axis)
        cos_a = max(-1.0, min(1.0, v_dot(t_prev, t_curr)))
        u_prev = frames[i - 1][0]
        if sin_a > 1e-6:
            k = v_scale(axis, 1.0 / sin_a)
            # Rodrigues rotation of u_prev onto t_curr plane
            u_new = v_add(
                v_add(v_scale(u_prev, cos_a), v_scale(v_cross(k, u_prev), sin_a)),
                v_scale(k, v_dot(k, u_prev) * (1.0 - cos_a)),
            )
            u_new = v_norm(v_sub(u_new, v_scale(t_curr, v_dot(u_new, t_curr))), u_prev)
        else:
            u_new = v_norm(v_sub(u_prev, v_scale(t_curr, v_dot(u_prev, t_curr))), u_prev)
        v_new = v_cross(t_curr, u_new)
        frames.append((u_new, v_new, t_curr))

    bends = [(0.0, 0.0, 0.0)]
    for i in range(1, n - 1):
        dt = v_sub(tangents[i], tangents[i - 1])
        u_p, v_p, t_p = frames[i - 1]
        bends.append((v_dot(u_p, dt), v_dot(v_p, dt), v_dot(t_p, dt)))
    bends.append((0.0, 0.0, 0.0))

    quats = [basis_to_quat(f[0], f[1], f[2]) for f in frames]
    return lengths, bends, quats, frames


def generate_groom(num_guides, guide_points, num_strands, strand_points, seed=20261217):
    """Generate a head-sized styled groom (head-local space, +Y up, +Z front, -Z back/nape)."""
    rng = random.Random(seed)
    head_r = 0.098
    tie_pos = (0.0, -0.090, -0.092)  # Head-local low nape tie
    num_clumps = 64

    guides = []
    g_pts = []
    guide_xyz = []
    guide_frames = []
    guide_clump_lists = [[] for _ in range(num_clumps)]

    for g in range(num_guides):
        # Region split: 62% crown sweeps -> nape tie, 18% brush tail, 20% brow/cheek tendrils & wisps.
        # Clump IDs are strictly partitioned by region (0..39 crown, 40..51 tail, 52..63 wisps) so no
        # follower ever blends across tie regions.
        u_reg = g / max(1, num_guides)
        if u_reg < 0.62:
            clump = g % 40
            # Crown sweep starting on upper skull, waving back toward low nape tie
            az = rng.uniform(-math.pi * 0.95, math.pi * 0.95)
            elev = rng.uniform(0.22, 1.38)
            root = (
                head_r * math.cos(elev) * math.sin(az),
                head_r * math.sin(elev) + 0.005,
                head_r * math.cos(elev) * math.cos(az),
            )
            wave_phase = clump * 0.61 + rng.uniform(-0.3, 0.3)
            pts = []
            for k in range(guide_points):
                s = k / (guide_points - 1)
                # Interpolate along scalp envelope toward nape tie with sculpted S-wave
                p_lin = v_add(v_scale(root, 1.0 - s), v_scale(tie_pos, s))
                # Push outside skull sphere + lofted crown volume
                l_dir = v_norm(p_lin)
                loft = 0.008 + 0.016 * math.sin(math.pi * s) + 0.005 * math.sin(3.0 * math.pi * s + wave_phase)
                r_env = max(v_len(p_lin), head_r + loft)
                p = v_scale(l_dir, r_env)
                p = (p[0] + 0.004 * math.cos(4.0 * s + wave_phase) * math.sin(math.pi * s),
                     p[1],
                     p[2])
                pts.append(p)
            flags = GROOM_PINNED_AT_TIE
            omega = 2.0 * math.pi * rng.uniform(7.0, 11.0)
            beta = rng.uniform(0.18, 0.35)
            bend_comp = 1.5e-4
        elif u_reg < 0.80:
            clump = 40 + (g % 12)
            # Hanging brush tail emerging from cord cross-section at nape
            ang = rng.uniform(0.0, 2.0 * math.pi)
            rad = rng.uniform(0.003, 0.012)
            root = (tie_pos[0] + rad * math.cos(ang), tie_pos[1] + rad * math.sin(ang) * 0.6, tie_pos[2] - 0.004)
            tail_len = rng.uniform(0.11, 0.16)
            pts = []
            for k in range(guide_points):
                s = k / (guide_points - 1)
                splay = 1.0 + 1.4 * s
                p = (
                    root[0] + rad * math.cos(ang) * (splay - 1.0) + 0.006 * math.sin(5.0 * s + ang),
                    root[1] - tail_len * s,
                    root[2] - 0.025 * s - 0.010 * math.sin(math.pi * s),
                )
                pts.append(p)
            flags = GROOM_BRUSH_TAIL
            omega = 2.0 * math.pi * rng.uniform(3.5, 8.5)
            beta = rng.uniform(0.55, 0.78)
            bend_comp = 3.5e-4
        else:
            clump = 52 + (g % 12)
            # Front brow curls, cheek tendrils, and outer silhouette wisps
            side = -1.0 if (g % 2 == 0) else 1.0
            az = side * rng.uniform(0.08, 1.25)
            elev = rng.uniform(0.30, 0.95)
            root = (
                head_r * math.cos(elev) * math.sin(az),
                head_r * math.sin(elev),
                head_r * math.cos(elev) * math.cos(az),
            )
            curl_len = rng.uniform(0.10, 0.18)
            pts = []
            for k in range(guide_points):
                s = k / (guide_points - 1)
                p = (
                    root[0] + side * (0.025 * math.sin(math.pi * s) + 0.008 * math.sin(6.0 * s)),
                    root[1] - curl_len * s,
                    root[2] + 0.022 * math.sin(math.pi * s) - 0.015 * s * s,
                )
                # Ensure clearance outside skull
                if v_len(p) < head_r + 0.006:
                    p = v_scale(v_norm(p), head_r + 0.006)
                pts.append(p)
            flags = GROOM_HERO_WISP
            omega = 2.0 * math.pi * rng.uniform(3.5, 6.5)
            beta = rng.uniform(0.45, 0.80)
            bend_comp = 4.0e-4

        lengths, bends, quats, frames = compute_bishop_frames(pts)
        first_pt = len(g_pts)
        for k in range(guide_points):
            s = k / (guide_points - 1)
            inv_m = 0.0 if (k == 0 or ((flags & GROOM_PINNED_AT_TIE) and k == guide_points - 1)) else 1.0
            g_pts.append((
                pts[k][0], pts[k][1], pts[k][2], inv_m,
                bends[k][0], bends[k][1], bends[k][2], lengths[k],
                quats[k][0], quats[k][1], quats[k][2], quats[k][3],
                omega * (1.0 - 0.55 * s), bend_comp, beta, 4.0e-5 * (1.0 - 0.65 * s),
            ))
        guides.append(dict(first=first_pt, count=guide_points, clump=clump, flags=flags, neighbors=[0xFFFFFFFF] * 4))
        guide_xyz.append(pts)
        guide_frames.append(frames)
        guide_clump_lists[clump].append(g)

    # Populate 4 deterministic sibling guide neighbors within each clump
    for clump_list in guide_clump_lists:
        m = len(clump_list)
        for idx, g_id in enumerate(clump_list):
            nbrs = []
            for off in (1, -1, 2, -2):
                if m > 1:
                    cand = clump_list[(idx + off) % m]
                    if cand != g_id and cand not in nbrs:
                        nbrs.append(cand)
            while len(nbrs) < 4:
                nbrs.append(0xFFFFFFFF)
            guides[g_id]["neighbors"] = nbrs[:4]

    # Generate render strands attached to 1-3 guides from the same clump
    strands = []
    s_pts = []
    for st in range(num_strands):
        g0 = st % num_guides
        clump = guides[g0]["clump"]
        flags = guides[g0]["flags"]
        clump_list = guide_clump_lists[clump]
        if (flags & GROOM_HERO_WISP) or len(clump_list) < 3:
            g_ids = (g0, 0xFFFFFFFF, 0xFFFFFFFF)
            weights = (1.0, 0.0, 0.0)
        else:
            pos_in_clump = st // num_guides
            g1 = clump_list[(pos_in_clump + 1) % len(clump_list)]
            g2 = clump_list[(pos_in_clump + 2) % len(clump_list)]
            w0 = rng.uniform(0.50, 0.80)
            w1 = rng.uniform(0.10, 1.0 - w0)
            w2 = max(0.0, 1.0 - w0 - w1)
            g_ids = (g0, g1, g2)
            weights = (w0, w1, w2)

        off_u = rng.gauss(0.0, 0.0055)
        off_v = rng.gauss(0.0, 0.0055)
        f_first = len(s_pts)
        g_pts_0 = guide_xyz[g0]
        g_fr_0 = guide_frames[g0]
        for k in range(strand_points):
            s = k / (strand_points - 1)
            gf = s * (guide_points - 1)
            gi = min(guide_points - 2, int(gf))
            ft = gf - gi
            base_p = v_add(v_scale(g_pts_0[gi], 1.0 - ft), v_scale(g_pts_0[gi + 1], ft))
            fu, fv, _ = g_fr_0[gi]
            spread = 0.6 + 0.8 * s
            p = v_add(base_p, v_add(v_scale(fu, off_u * spread), v_scale(fv, off_v * spread)))
            s_pts.append((p[0], p[1], p[2], s))

        strands.append((
            f_first, strand_points,
            g_ids[0], g_ids[1], g_ids[2],
            weights[0], weights[1], weights[2],
            clump, flags,
            rng.uniform(3.6e-5, 4.4e-5), rng.uniform(1.0e-5, 1.6e-5),
            (st * 2654435761) & 0xFFFFFFFF,
            rng.uniform(-0.04, 0.04),
            math.radians(rng.uniform(1.5, 2.8)),
            0,
        ))

    # Build 8,192-triangle ray-query proxy (6,144 opaque tapered lock tris + 2,048 MASK ribbon tris)
    # 64 locks x 12 intervals x 4 sides x 2 tris = 6,144 opaque tris
    # 128 ribbons x 8 intervals x 2 tris = 2,048 MASK tris
    proxy_bindings = []
    opaque_verts, opaque_idx = [], []
    masked_verts, masked_idx = [], []

    def add_vertex(vlist, pos, nrm, uv):
        vlist.append((
            pos[0], pos[1], pos[2], 0,
            nrm[0], nrm[1], nrm[2], 0xFFFFFFFF,
            1.0, 0.0, 0.0, 1.0,
            uv[0], uv[1], 0.0, 0.0,
        ))

    for lock in range(64):
        g_id = (lock * num_guides) // 64
        g_pts_0 = guide_xyz[g_id]
        g_fr_0 = guide_frames[g_id]
        base_v = len(opaque_verts)
        for seg in range(13):
            s = seg / 12.0
            gf = s * (guide_points - 1)
            gi = min(guide_points - 2, int(gf))
            ft = gf - gi
            c = v_add(v_scale(g_pts_0[gi], 1.0 - ft), v_scale(g_pts_0[gi + 1], ft))
            u, v, _ = g_fr_0[gi]
            rad = 0.009 * (1.0 - 0.65 * s)
            for side in range(4):
                ang = side * (0.5 * math.pi)
                off = v_add(v_scale(u, rad * math.cos(ang)), v_scale(v, rad * math.sin(ang)))
                add_vertex(opaque_verts, v_add(c, off), v_norm(off), (side * 0.25, s))
                proxy_bindings.append((g_id, 0xFFFFFFFF, 0xFFFFFFFF, 1.0, 0.0, 0.0, s, 0, off[0], off[1], off[2], 0))
        for seg in range(12):
            r0 = base_v + seg * 4
            r1 = r0 + 4
            for side in range(4):
                sn = (side + 1) % 4
                opaque_idx.extend([r0 + side, r1 + side, r1 + sn, r0 + side, r1 + sn, r0 + sn])

    for rib in range(128):
        g_id = min(num_guides - 1, int(num_guides * 0.62) + (rib * max(1, int(num_guides * 0.38))) // 128)
        g_pts_0 = guide_xyz[g_id]
        g_fr_0 = guide_frames[g_id]
        base_v = len(masked_verts)
        for seg in range(9):
            s = seg / 8.0
            gf = s * (guide_points - 1)
            gi = min(guide_points - 2, int(gf))
            ft = gf - gi
            c = v_add(v_scale(g_pts_0[gi], 1.0 - ft), v_scale(g_pts_0[gi + 1], ft))
            u, v, _ = g_fr_0[gi]
            hw = 0.006 * (1.0 - 0.55 * s)
            for side, sgn in enumerate((-1.0, 1.0)):
                off = v_scale(u, sgn * hw)
                add_vertex(masked_verts, v_add(c, off), v, (float(side), s))
                proxy_bindings.append((g_id, 0xFFFFFFFF, 0xFFFFFFFF, 1.0, 0.0, 0.0, s, 0, off[0], off[1], off[2], 0))
        for seg in range(8):
            r0 = base_v + seg * 2
            r1 = r0 + 2
            masked_idx.extend([r0, r1, r1 + 1, r0, r1 + 1, r0 + 1])

    # Store hair colliders in head-local coordinates (matching head-local guides; head bind center y = 1.655 m).
    head_y = 1.655
    hair_colliders = []
    for c in build_body_capsules():
        if c["layers"] & COLLIDER_HAIR:
            hc = dict(c)
            hc["a"] = (c["a"][0], c["a"][1] - head_y, c["a"][2])
            hc["b"] = (c["b"][0], c["b"][1] - head_y, c["b"][2])
            hair_colliders.append(hc)

    return dict(
        skeleton_key=0x5441544152413132,
        root_joint=5,
        tie_joint=4,
        fallback_mesh=1,
        bind_gravity=(0.0, -9.81, 0.0),
        guides=guides,
        guide_points=g_pts,
        strands=strands,
        strand_points=s_pts,
        proxy_bindings=proxy_bindings,
        opaque_verts=opaque_verts,
        opaque_idx=opaque_idx,
        masked_verts=masked_verts,
        masked_idx=masked_idx,
        colliders=hair_colliders,
    )


def write_groom(path: Path, data):
    def pack_array(fmt, rows):
        out = bytearray(struct.pack("<I", len(rows)))
        for r in rows:
            out.extend(struct.pack(fmt, *r))
        return out

    def pack_mesh(verts, idxs):
        out = bytearray()
        out.extend(pack_array("<3fI3fI4f2f2f", verts))
        out.extend(struct.pack("<I", len(idxs)))
        if idxs:
            out.extend(struct.pack(f"<{len(idxs)}I", *idxs))
        out.extend(struct.pack("<I", 0))  # influences
        out.extend(struct.pack("<I", 0))  # emitters
        return out

    buf = bytearray()
    buf.extend(struct.pack("<II", GROOM_MAGIC, GROOM_VERSION))
    buf.extend(struct.pack("<QIII3f", data["skeleton_key"], data["root_joint"], data["tie_joint"],
                           data["fallback_mesh"], *data["bind_gravity"]))
    guide_rows = [
        (g["first"], g["count"], g["clump"], g["flags"], *g["neighbors"])
        for g in data["guides"]
    ]
    buf.extend(pack_array("<8I", guide_rows))
    buf.extend(pack_array("<16f", data["guide_points"]))
    buf.extend(pack_array("<5I3f2I2fI2fI", data["strands"]))
    buf.extend(pack_array("<4f", data["strand_points"]))
    buf.extend(pack_array("<3I3ffI3fI", data["proxy_bindings"]))
    buf.extend(pack_mesh(data["opaque_verts"], data["opaque_idx"]))
    buf.extend(pack_mesh(data["masked_verts"], data["masked_idx"]))
    buf.extend(struct.pack("<I", len(data["colliders"])))
    for c in data["colliders"]:
        buf.extend(pack_capsule(c))
    path.write_bytes(buf)


def greedy_color(items, get_verts):
    """Greedy vertex-disjoint graph coloring returning (colors, reordered_items, offsets)."""
    used = {}
    buckets = []
    for item in items:
        vs = get_verts(item)
        forbidden = set()
        for v in vs:
            if v in used:
                forbidden |= used[v]
        c = 0
        while c in forbidden:
            c += 1
        while len(buckets) <= c:
            buckets.append([])
        buckets[c].append(item)
        for v in vs:
            used.setdefault(v, set()).add(c)
    reordered = []
    offsets = [0]
    for cid, b in enumerate(buckets):
        for item in b:
            reordered.append((cid, item))
        offsets.append(len(reordered))
    return reordered, offsets


def generate_cloth(preset="standard"):
    """Generate multi-layer pleated hakama + vented gi + hanging obi tail matching C2 sizes."""
    presets = {
        "small":    ((28, 24), (36, 26), (5, 12)),   # ~2,340 particles
        "standard": ((40, 34), (48, 36), (6, 16)),   # 4,544 particles (2720 + 1728 + 96)
        "large":    ((48, 42), (56, 44), (8, 18)),   # ~6,640 particles
    }
    (hak_cols, hak_rows), (gi_cols, gi_rows), (obi_cols, obi_rows) = presets[preset]

    particles = []
    uvs = []
    raw_tris = []  # (a, b, c, layer)
    crease_edges = set()

    # 1) Hakama trousers: two pleated cylinders (left & right legs), 5 front + 5 back knife pleats each
    for side_idx, sign in enumerate((1.0, -1.0)):
        base = len(particles)
        leg_x = sign * 0.115
        joint_hip = 8 if sign > 0 else 10
        joint_shin = 9 if sign > 0 else 11
        for r in range(hak_rows):
            v = r / (hak_rows - 1)  # 0 = waist (1.03 m), 1 = lower calf cuff (0.31 m)
            y = 1.03 - 0.72 * v
            pleat_fade = max(0.0, min(1.0, (0.72 - v) / 0.20))  # crisp to knee, eases into gather below
            base_rx = 0.125 - 0.045 * (v ** 1.6)
            base_rz = 0.135 - 0.050 * (v ** 1.6)
            for c in range(hak_cols):
                theta = (c / hak_cols) * 2.0 * math.pi
                # 10 sharp sawtooth knife pleats around leg circumference
                pleat_phase = (c % max(1, hak_cols // 10)) / max(1, hak_cols // 10)
                pleat_wave = (1.0 - 2.0 * abs(pleat_phase - 0.5)) * 0.014 * pleat_fade
                px = leg_x + (base_rx + pleat_wave) * math.sin(theta)
                pz = (base_rz + pleat_wave) * math.cos(theta)
                nx, nz = math.sin(theta), math.cos(theta)
                pinned = (r == 0) or (r == hak_rows - 1)
                inv_m = 0.0 if pinned else 1.0 / 0.0025
                max_d = 0.0 if pinned else (0.065 * math.sin(math.pi * v))
                w_shin = max(0.0, min(1.0, (v - 0.45) / 0.35))
                w_hip = 1.0 - w_shin
                j_packed = (joint_hip & 0xFF) | ((joint_shin & 0xFF) << 8)
                particles.append(dict(
                    pos=(px, y, pz), inv_m=inv_m, nrm=(nx, 0.0, nz),
                    max_d=max_d, bs_d=0.004, bs_r=0.045, thick=0.0020, layer=0,
                    joints=j_packed, weights=(w_hip, w_shin, 0.0, 0.0),
                ))
                uvs.append((theta * 0.13, v * 0.72))

        for r in range(hak_rows - 1):
            is_pleat_zone = (r / (hak_rows - 1)) < 0.72
            for c in range(hak_cols):
                cn = (c + 1) % hak_cols
                i00 = base + r * hak_cols + c
                i10 = base + r * hak_cols + cn
                i01 = base + (r + 1) * hak_cols + c
                i11 = base + (r + 1) * hak_cols + cn
                raw_tris.append((i00, i01, i10, 0))
                raw_tris.append((i10, i01, i11, 0))
                if is_pleat_zone and (c % max(1, hak_cols // 20) == 0):
                    crease_edges.add((min(i00, i01), max(i00, i01)))

    # 2) Sleeveless crossed gi torso + vented lower hip panels (layer 1)
    base_gi = len(particles)
    for r in range(gi_rows):
        v = r / (gi_rows - 1)  # 0 = shoulder (1.46 m), 1 = hip hem (0.86 m)
        y = 1.46 - 0.60 * v
        for c in range(gi_cols):
            u = c / (gi_cols - 1)
            theta = (u - 0.5) * 1.92 * math.pi
            rx = 0.185 - 0.015 * math.sin(math.pi * v)
            rz = 0.150 + 0.015 * v
            px = rx * math.sin(theta)
            pz = rz * math.cos(theta)
            nx, nz = math.sin(theta), math.cos(theta)
            pinned = (r <= 1) or (0.62 <= v <= 0.74)  # shoulders/collar and under obi band
            inv_m = 0.0 if pinned else 1.0 / 0.0028
            max_d = 0.0 if pinned else (0.045 if v > 0.74 else 0.015)
            j_idx = 3 if v < 0.45 else (2 if v < 0.75 else 1)
            particles.append(dict(
                pos=(px, y, pz), inv_m=inv_m, nrm=(nx, 0.0, nz),
                max_d=max_d, bs_d=0.003, bs_r=0.040, thick=0.0025, layer=1,
                joints=j_idx, weights=(1.0, 0.0, 0.0, 0.0),
            ))
            uvs.append((u * 1.0, v * 0.60))
    for r in range(gi_rows - 1):
        for c in range(gi_cols - 1):
            i00 = base_gi + r * gi_cols + c
            i10 = i00 + 1
            i01 = i00 + gi_cols
            i11 = i01 + 1
            raw_tris.append((i00, i01, i10, 1))
            raw_tris.append((i10, i01, i11, 1))

    # 3) Obi falling tail (layer 2, 14 cm hanging cotton sash strip over front of hakama)
    base_obi = len(particles)
    for r in range(obi_rows):
        v = r / (obi_rows - 1)
        y = 1.01 - 0.14 * v
        for c in range(obi_cols):
            u = c / (obi_cols - 1)
            px = -0.024 + (u - 0.5) * 0.048
            pz = 0.175 + 0.004 * math.sin(3.0 * v)
            pinned = (r == 0)
            inv_m = 0.0 if pinned else 1.0 / 0.0018
            max_d = 0.0 if pinned else 0.20 * v
            particles.append(dict(
                pos=(px, y, pz), inv_m=inv_m, nrm=(0.0, 0.0, 1.0),
                max_d=max_d, bs_d=0.002, bs_r=0.030, thick=0.0032, layer=2,
                joints=1, weights=(1.0, 0.0, 0.0, 0.0),
            ))
            uvs.append((u * 0.048, v * 0.14))
    for r in range(obi_rows - 1):
        for c in range(obi_cols - 1):
            i00 = base_obi + r * obi_cols + c
            i10 = i00 + 1
            i01 = i00 + obi_cols
            i11 = i01 + 1
            raw_tris.append((i00, i01, i10, 2))
            raw_tris.append((i10, i01, i11, 2))

    # Build triangle strain entries and discover interior dihedral hinges
    tri_records = []
    edge_map = {}
    for ti, (a, b, c, layer) in enumerate(raw_tris):
        ua, ub, uc = uvs[a], uvs[b], uvs[c]
        du1, dv1 = ub[0] - ua[0], ub[1] - ua[1]
        du2, dv2 = uc[0] - ua[0], uc[1] - ua[1]
        det = du1 * dv2 - du2 * dv1
        if abs(det) < 1e-10:
            det = 1e-10 if det >= 0 else -1e-10
        inv_det = 1.0 / det
        dm0 = (dv2 * inv_det, -dv1 * inv_det)
        dm1 = (-du2 * inv_det, du1 * inv_det)
        area = 0.5 * v_len(v_cross(v_sub(particles[b]["pos"], particles[a]["pos"]),
                                   v_sub(particles[c]["pos"], particles[a]["pos"])))
        area = max(area, 1e-7)
        tri_records.append((a, b, c, dm0, dm1, area, 1.0 / (area * 600.0), 1.0 / (area * 600.0), 1.0 / (area * 180.0)))
        for e0, e1, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (min(e0, e1), max(e0, e1))
            edge_map.setdefault(key, []).append((e0, e1, opp, area))

    hinge_records = []
    for key, adj in edge_map.items():
        if len(adj) != 2:
            continue
        (e0, e1, c_v, a0), (_, _, d_v, a1) = adj
        pa, pb = particles[e0]["pos"], particles[e1]["pos"]
        pc, pd = particles[c_v]["pos"], particles[d_v]["pos"]
        e = v_sub(pb, pa)
        el = max(1e-6, v_len(e))
        t = v_scale(e, 1.0 / el)
        nc = v_norm(v_cross(e, v_sub(pc, pa)))
        nd = v_norm(v_cross(v_sub(pd, pa), e))
        phi0 = math.atan2(v_dot(t, v_cross(nc, nd)), max(-1.0, min(1.0, v_dot(nc, nd))))
        pressed = key in crease_edges
        rigidity = (4.0e-4 if pressed else 7.0e-5) * 3.0 * el * el / max(1e-7, a0 + a1)
        comp = 1.0 / max(1e-8, rigidity)
        flags = (CLOTH_PRESSED_CREASE | CLOTH_UNILATERAL_FOLD) if pressed else 0
        hinge_records.append((e0, e1, c_v, d_v, phi0, comp, flags))

    colored_tris, tri_offsets = greedy_color(tri_records, lambda t: (t[0], t[1], t[2]))
    colored_hinges, hinge_offsets = greedy_color(hinge_records, lambda h: (h[0], h[1], h[2], h[3]))

    # Paired-thickness render bindings (~17,128 render verts for the standard layered pleated outfit)
    render_bindings = []
    num_tris = len(colored_tris)
    target_render_verts = 17128 if preset == "standard" else len(particles) * 4
    for rv in range(target_render_verts):
        sim_tri = (rv // 2) % num_tris
        sgn = 1.0 if (rv % 2 == 0) else -1.0
        b1 = 0.3333333
        b2 = 0.3333333
        render_bindings.append((sim_tri, 0, b1, b2, 0.0, 0.0, 0.0, sgn, 0.0, 0.0, 0.0014, rv))

    render_ranges = [
        (0, 0, target_render_verts // 2, 0),
        (0, target_render_verts // 2, target_render_verts - target_render_verts // 2, 1),
    ]
    proxy_contacts = []
    # Minimal one-way proxy contacts for sash tail particles over front trouser triangles.
    for pi in range(base_obi, len(particles)):
        if particles[pi]["inv_m"] > 0.0:
            proxy_contacts.append((pi, 0, 0, 0.004, 0.3333333, 0.3333333, 0, 0))

    return dict(
        skeleton_key=0x5441544152413132,
        particles=particles,
        colored_tris=colored_tris,
        tri_offsets=tri_offsets,
        colored_hinges=colored_hinges,
        hinge_offsets=hinge_offsets,
        render_bindings=render_bindings,
        render_ranges=render_ranges,
        proxy_contacts=proxy_contacts,
        colliders=[c for c in build_body_capsules() if c["layers"] & COLLIDER_CLOTH],
    )


def write_cloth(path: Path, data):
    buf = bytearray()
    buf.extend(struct.pack("<II", CLOTH_MAGIC, CLOTH_VERSION))
    buf.extend(struct.pack("<Q", data["skeleton_key"]))
    buf.extend(struct.pack("<I", len(data["particles"])))
    for p in data["particles"]:
        buf.extend(struct.pack(
            "<3ff3fffffI4fI3I",
            p["pos"][0], p["pos"][1], p["pos"][2], p["inv_m"],
            p["nrm"][0], p["nrm"][1], p["nrm"][2], p["max_d"],
            p["bs_d"], p["bs_r"], p["thick"], p["layer"],
            *p["weights"], p["joints"], 0, 0, 0,
        ))
    buf.extend(struct.pack("<I", len(data["colored_tris"])))
    for cid, (a, b, c, dm0, dm1, area, cw, cwf, cs) in data["colored_tris"]:
        buf.extend(struct.pack("<4I2f2f4f", a, b, c, cid, dm0[0], dm0[1], dm1[0], dm1[1], area, cw, cwf, cs))
    buf.extend(struct.pack("<I", len(data["colored_hinges"])))
    for cid, (a, b, c, d, phi0, comp, flags) in data["colored_hinges"]:
        buf.extend(struct.pack("<4I2f2I", a, b, c, d, phi0, comp, cid, flags))
    buf.extend(struct.pack("<I", len(data["render_bindings"])))
    for rb in data["render_bindings"]:
        buf.extend(struct.pack("<2I2f3ff3fI", *rb))
    buf.extend(struct.pack("<I", len(data["render_ranges"])))
    for rr in data["render_ranges"]:
        buf.extend(struct.pack("<4I", *rr))
    buf.extend(struct.pack("<I", len(data["proxy_contacts"])))
    for pc in data["proxy_contacts"]:
        buf.extend(struct.pack("<3If2f2I", *pc))
    buf.extend(struct.pack("<I", len(data["colliders"])))
    for c in data["colliders"]:
        buf.extend(pack_capsule(c))
    for arr in (data["tri_offsets"], data["hinge_offsets"]):
        buf.extend(struct.pack("<I", len(arr)))
        buf.extend(struct.pack(f"<{len(arr)}I", *arr))
    path.write_bytes(buf)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("build/sim-fixtures"))
    p.add_argument("--guides", type=int, default=3000)
    p.add_argument("--guide-points", type=int, default=16)
    p.add_argument("--strands", type=int, default=50000)
    p.add_argument("--strand-points", type=int, default=16)
    p.add_argument("--cloth-preset", choices=("small", "standard", "large"), default="standard")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    groom = generate_groom(args.guides, args.guide_points, args.strands, args.strand_points)
    groom_path = args.out / "test_groom.groom"
    write_groom(groom_path, groom)

    cloth = generate_cloth(args.cloth_preset)
    cloth_path = args.out / "test_cloth.cloth"
    write_cloth(cloth_path, cloth)

    body = build_body_capsules()
    summary = dict(
        groom=dict(
            file=str(groom_path),
            bytes=groom_path.stat().st_size,
            guides=len(groom["guides"]),
            guide_points=len(groom["guide_points"]),
            strands=len(groom["strands"]),
            strand_points=len(groom["strand_points"]),
            proxy_opaque_tris=len(groom["opaque_idx"]) // 3,
            proxy_masked_tris=len(groom["masked_idx"]) // 3,
            colliders=len(groom["colliders"]),
        ),
        cloth=dict(
            file=str(cloth_path),
            bytes=cloth_path.stat().st_size,
            preset=args.cloth_preset,
            particles=len(cloth["particles"]),
            triangles=len(cloth["colored_tris"]),
            triangle_colors=len(cloth["tri_offsets"]) - 1,
            hinges=len(cloth["colored_hinges"]),
            hinge_colors=len(cloth["hinge_offsets"]) - 1,
            pressed_creases=sum(1 for _, h in cloth["colored_hinges"] if h[6] & CLOTH_PRESSED_CREASE),
            render_bindings=len(cloth["render_bindings"]),
            colliders=len(cloth["colliders"]),
        ),
        body_capsules=body,
    )
    (args.out / "test_body.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {groom_path} ({summary['groom']['bytes']} B): "
          f"{summary['groom']['guides']} guides, {summary['groom']['strands']} strands, "
          f"{summary['groom']['proxy_opaque_tris']}+{summary['groom']['proxy_masked_tris']} proxy tris")
    print(f"Wrote {cloth_path} ({summary['cloth']['bytes']} B): "
          f"{summary['cloth']['particles']} particles, {summary['cloth']['triangles']} tris "
          f"({summary['cloth']['triangle_colors']} colors), {summary['cloth']['hinges']} hinges "
          f"({summary['cloth']['hinge_colors']} colors, {summary['cloth']['pressed_creases']} pressed creases), "
          f"{summary['cloth']['render_bindings']} render bindings")


if __name__ == "__main__":
    main()
