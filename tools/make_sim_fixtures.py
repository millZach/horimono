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

CLOTH_BIND_TRIANGLE = 0
CLOTH_BIND_HEM_EDGE = 1 << 0
CLOTH_HEM_EDGE_SHIFT = 2

MODEL_MAGIC = 0x48534D54  # TMSH
COOKED_VERSION = 7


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


def dsatur_color(items, get_verts):
    """Vertex-disjoint graph coloring with largest-degree-first ordering for compact color counts."""
    n = len(items)
    if n == 0:
        return [], [0]
    vert_lists = [get_verts(it) for it in items]
    vert_deg = {}
    for vs in vert_lists:
        for v in vs:
            vert_deg[v] = vert_deg.get(v, 0) + 1
    order = sorted(range(n), key=lambda i: sum(vert_deg[v] for v in vert_lists[i]), reverse=True)
    used = {}
    buckets = []
    for idx in order:
        vs = vert_lists[idx]
        forbidden = set()
        for v in vs:
            if v in used:
                forbidden |= used[v]
        c = 0
        while c in forbidden:
            c += 1
        while len(buckets) <= c:
            buckets.append([])
        buckets[c].append(items[idx])
        for v in vs:
            used.setdefault(v, set()).add(c)
    reordered = []
    offsets = [0]
    for cid, b in enumerate(buckets):
        for item in b:
            reordered.append((cid, item))
        offsets.append(len(reordered))
    return reordered, offsets


def build_outfit_body_capsules():
    """12 tapered body capsules with anatomically clean pelvis/crotch and thigh clearances for moving-leg tests."""
    return [
        dict(name="head", a=(0.0, 1.655, 0.005), rA=0.094, b=(0.0, 1.615, 0.015), rB=0.082, joint=5, layers=COLLIDER_ALL, friction=0.30),
        dict(name="jaw", a=(0.0, 1.565, 0.032), rA=0.062, b=(0.0, 1.545, 0.042), rB=0.048, joint=5, layers=COLLIDER_HAIR, friction=0.30),
        dict(name="neck", a=(0.0, 1.470, -0.010), rA=0.060, b=(0.0, 1.565, 0.000), rB=0.056, joint=4, layers=COLLIDER_ALL, friction=0.32),
        dict(name="chest", a=(0.0, 1.240, 0.000), rA=0.132, b=(0.0, 1.430, -0.005), rB=0.142, joint=3, layers=COLLIDER_ALL, friction=0.35),
        dict(name="shoulder_l", a=(0.265, 1.410, -0.010), rA=0.044, b=(0.290, 1.150, -0.015), rB=0.038, joint=6, layers=COLLIDER_ALL, friction=0.35),
        dict(name="shoulder_r", a=(-0.265, 1.410, -0.010), rA=0.044, b=(-0.290, 1.150, -0.015), rB=0.038, joint=7, layers=COLLIDER_ALL, friction=0.35),
        dict(name="waist", a=(0.0, 1.045, 0.000), rA=0.122, b=(0.0, 1.220, 0.000), rB=0.130, joint=2, layers=COLLIDER_CLOTH, friction=0.38),
        dict(name="pelvis", a=(0.0, 0.945, 0.000), rA=0.108, b=(0.0, 1.045, 0.000), rB=0.118, joint=1, layers=COLLIDER_CLOTH, friction=0.38),
        dict(name="thigh_l", a=(0.098, 0.900, 0.000), rA=0.068, b=(0.100, 0.500, 0.005), rB=0.054, joint=8, layers=COLLIDER_CLOTH, friction=0.35),
        dict(name="shin_l", a=(0.100, 0.500, 0.005), rA=0.052, b=(0.100, 0.140, -0.010), rB=0.040, joint=9, layers=COLLIDER_CLOTH, friction=0.35),
        dict(name="thigh_r", a=(-0.098, 0.900, 0.000), rA=0.068, b=(-0.100, 0.500, 0.005), rB=0.054, joint=10, layers=COLLIDER_CLOTH, friction=0.35),
        dict(name="shin_r", a=(-0.100, 0.500, 0.005), rA=0.052, b=(-0.100, 0.140, -0.010), rB=0.040, joint=11, layers=COLLIDER_CLOTH, friction=0.35),
    ]


def _tri_frame(p0, p1, p2):
    T = v_norm(v_sub(p1, p0), (1.0, 0.0, 0.0))
    N = v_norm(v_cross(v_sub(p1, p0), v_sub(p2, p0)), (0.0, 0.0, 1.0))
    Bi = v_cross(N, T)
    return T, Bi, N


def _hem_frame(p0, p1, p2, local_edge):
    verts = (p0, p1, p2)
    e0 = verts[local_edge]
    e1 = verts[(local_edge + 1) % 3]
    T = v_norm(v_sub(e1, e0), (1.0, 0.0, 0.0))
    N = v_norm(v_cross(v_sub(p1, p0), v_sub(p2, p0)), (0.0, 0.0, 1.0))
    Bi = v_cross(N, T)
    return T, Bi, N


def _to_frame(vec, frame):
    T, Bi, N = frame
    return (v_dot(vec, T), v_dot(vec, Bi), v_dot(vec, N))


def _closest_point_on_tri(p, a, b, c):
    ab = v_sub(b, a)
    ac = v_sub(c, a)
    ap = v_sub(p, a)
    d1 = v_dot(ab, ap)
    d2 = v_dot(ac, ap)
    if d1 <= 0.0 and d2 <= 0.0:
        return a, 0.0, 0.0
    bp = v_sub(p, b)
    d3 = v_dot(ab, bp)
    d4 = v_dot(ac, bp)
    if d3 >= 0.0 and d4 <= d3:
        return b, 1.0, 0.0
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / max(1e-12, d1 - d3)
        return v_add(a, v_scale(ab, v)), v, 0.0
    cp = v_sub(p, c)
    d5 = v_dot(ab, cp)
    d6 = v_dot(ac, cp)
    if d6 >= 0.0 and d5 <= d6:
        return c, 0.0, 1.0
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / max(1e-12, d2 - d6)
        return v_add(a, v_scale(ac, w)), 0.0, w
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / max(1e-12, (d4 - d3) + (d5 - d6))
        return v_add(b, v_scale(v_sub(c, b), w)), 1.0 - w, w
    denom = 1.0 / max(1e-12, va + vb + vc)
    v = vb * denom
    w = vc * denom
    return v_add(a, v_add(v_scale(ab, v), v_scale(ac, w))), v, w


def generate_outfit_cloth(scale="1x"):
    """Generate a physically non-interpenetrating layered pleated outfit with moving legs, vented jacket,
    hanging sash tail, real ClothProxyContact bindings, and a watertight paired-thickness + rolled-hem render mesh.
    scale="1x": ~4,405 simulation particles and ~17,056 render vertices matching ADR 0015 standard outfit budgets.
    scale="half" (~2,201p) and scale="double" (~8,809p) preserve the same 3-layer pleated topology for size-scaling tests.
    """
    outfit_scales = {
        "half": dict(
            waist_cols=40, waist_rows=7, leg_rows=21, crotch_mid=3,
            pleat_bands=((2, 8), (12, 18), (22, 28), (32, 38)),
            gi_cols=34, gi_upper_rows=13, gi_lower_rows=13,
            front_cols=list(range(26, 34)) + list(range(0, 8)),
            back_cols=list(range(9, 25)),
            sash_cols=4, sash_rows=13, subdiv_budget=1894,
        ),
        "1x": dict(
            waist_cols=56, waist_rows=10, leg_rows=30, crotch_mid=5,
            pleat_bands=((2, 12), (16, 26), (30, 40), (44, 54)),
            gi_cols=48, gi_upper_rows=18, gi_lower_rows=18,
            front_cols=list(range(37, 48)) + list(range(0, 12)),
            back_cols=list(range(13, 36)),
            sash_cols=6, sash_rows=18, subdiv_budget=3787,
        ),
        "double": dict(
            waist_cols=80, waist_rows=14, leg_rows=42, crotch_mid=7,
            pleat_bands=((4, 18), (22, 36), (44, 58), (62, 76)),
            gi_cols=68, gi_upper_rows=25, gi_lower_rows=26,
            front_cols=list(range(52, 68)) + list(range(0, 17)),
            back_cols=list(range(18, 51)),
            sash_cols=9, sash_rows=26, subdiv_budget=7574,
        ),
    }
    sc = outfit_scales[scale]
    particles = []
    uvs = []
    raw_tris = []  # (a, b, c, layer)
    crease_edges = set()

    def add_particle(pos, pinned, max_d, bs_d, bs_r, thick, layer, joints_list, weights_list, uv):
        j_packed = 0
        w4 = [0.0, 0.0, 0.0, 0.0]
        for k, (ji, wi) in enumerate(zip(joints_list, weights_list)):
            j_packed |= (ji & 0xFF) << (8 * k)
            w4[k] = wi
        w_sum = sum(w4)
        if w_sum > 1e-6:
            w4 = [w / w_sum for w in w4]
        else:
            w4 = [1.0, 0.0, 0.0, 0.0]
        idx = len(particles)
        particles.append(dict(
            pos=pos, inv_m=0.0 if pinned else 1.0, nrm=(0.0, 0.0, 1.0),
            max_d=0.0 if pinned else max_d, bs_d=bs_d, bs_r=bs_r, thick=thick, layer=layer,
            joints=j_packed, weights=tuple(w4), pinned=pinned,
        ))
        uvs.append(uv)
        return idx

    # --- Layer 0: Bifurcated wide pleated trousers (knife pleats per leg, free rolled hem) ---
    # Waist/hip ring: waist_cols columns (0=front center, 1..half-1=left half, half=back center, half+1..N-1=right half)
    waist_cols = sc["waist_cols"]
    half_cols = waist_cols // 2
    waist_rows = sc["waist_rows"]
    leg_rows = sc["leg_rows"]
    crotch_mid = sc["crotch_mid"]
    pleat_bands = sc["pleat_bands"]

    def waist_pleat_offset(c):
        for lo, hi in pleat_bands:
            if lo <= c <= hi:
                return 0.015 if ((c - lo) % 2 == 1) else -0.013
        return 0.0

    def is_waist_crease_col(c):
        for lo, hi in pleat_bands:
            if lo <= c <= hi:
                return True
        return False

    waist_grid = []
    for r in range(waist_rows):
        v = r / (waist_rows - 1)  # 0 at y=1.050, 1 at y=0.745
        y = 1.050 - 0.305 * v
        rx = 0.196 + 0.036 * v
        rz = 0.168 + 0.052 * v
        row_ids = []
        for c in range(waist_cols):
            theta = (c / waist_cols) * 2.0 * math.pi  # 0=+Z, pi/2=+X, pi=-Z, 3pi/2=-X
            pleat = waist_pleat_offset(c) * (0.65 + 0.35 * v)
            px = (rx + pleat) * math.sin(theta)
            pz = (rz + pleat) * math.cos(theta)
            pinned = (r == 0)
            if px > 0.02:
                j_l, w_l = [1, 8], [1.0 - 0.4 * v, 0.4 * v]
            elif px < -0.02:
                j_l, w_l = [1, 10], [1.0 - 0.4 * v, 0.4 * v]
            else:
                j_l, w_l = [1], [1.0]
            max_d = 0.30 + 0.20 * v
            idx = add_particle((px, y, pz), pinned, max_d, 0.0, 0.0, 0.0018, 0, j_l, w_l, (c / waist_cols, v * 0.33))
            row_ids.append(idx)
        waist_grid.append(row_ids)

    for r in range(waist_rows - 1):
        for c in range(waist_cols):
            cn = (c + 1) % waist_cols
            i00, i10 = waist_grid[r][c], waist_grid[r][cn]
            i01, i11 = waist_grid[r + 1][c], waist_grid[r + 1][cn]
            raw_tris.append((i00, i01, i10, 0))
            raw_tris.append((i10, i01, i11, 0))
            if is_waist_crease_col(c):
                crease_edges.add((min(i00, i01), max(i00, i01)))

    # Crotch gusset bridge at y = 0.745 (dropped hakama crotch giving >= 30 mm back-rise slack in full 90-deg squat)
    p_front = particles[waist_grid[waist_rows - 1][0]]["pos"]
    p_back = particles[waist_grid[waist_rows - 1][half_cols]]["pos"]
    crotch_ids = []
    for k in range(1, crotch_mid + 1):
        t = k / (crotch_mid + 1)
        pz = p_front[2] * (1.0 - t) + p_back[2] * t
        py = 0.745 - 0.002 * math.sin(math.pi * t)
        idx = add_particle((0.0, py, pz), False, 0.48, 0.0, 0.0, 0.0018, 0, [1], [1.0], (0.5, 0.33 + 0.02 * t))
        crotch_ids.append(idx)

    # Left leg top ring: ring(last, 0..half_cols) then crotch reversed back->front
    # Right leg top ring: ring(last, half_cols..waist_cols-1, 0) then crotch front->back
    left_top = [waist_grid[waist_rows - 1][c] for c in range(0, half_cols + 1)] + list(reversed(crotch_ids))
    right_top = [waist_grid[waist_rows - 1][c % waist_cols] for c in range(half_cols, waist_cols + 1)] + list(crotch_ids)
    leg_cols = len(left_top)

    for side_sign, top_ring, j_hip, j_shin in (
        (1.0, left_top, 8, 9),
        (-1.0, right_top, 10, 11),
    ):
        leg_grid = [top_ring]
        top_pos = [particles[vi]["pos"] for vi in top_ring]
        leg_cx = side_sign * 0.106
        for lr in range(1, leg_rows + 1):
            lv = lr / leg_rows  # 0 at crotch (0.745), 1 at hem (0.280)
            y = 0.745 - 0.465 * lv
            blend = min(1.0, lv / 0.22)  # Smoothly settle from crotch silhouette into wide hakama leg
            row_ids = []
            for lc in range(leg_cols):
                tp = top_pos[lc]
                if lc <= half_cols:
                    if side_sign > 0:
                        local_ang = (lc / float(half_cols)) * math.pi  # 0 (+Z) -> pi/2 (+X) -> pi (-Z)
                        orig_c = lc
                    else:
                        local_ang = math.pi + (lc / float(half_cols)) * math.pi  # pi (-Z) -> 3pi/2 (-X) -> 2pi (+Z)
                        orig_c = (half_cols + lc) % waist_cols
                    pleat = waist_pleat_offset(orig_c) * (1.0 - 0.15 * lv)
                    x_in = side_sign * (0.018 + 0.010 * lv)
                    x_out = side_sign * (0.232 - 0.014 * lv + pleat)
                    rad_z = 0.182 - 0.026 * lv + pleat
                    s_ang = abs(math.sin(local_ang))
                    tx = x_in + (x_out - x_in) * s_ang
                    tz = rad_z * math.cos(local_ang)
                    px = tp[0] * (1.0 - blend) + tx * blend
                    pz = tp[2] * (1.0 - blend) + tz * blend
                else:
                    t_in = (lc - half_cols) / (crotch_mid + 1)
                    if side_sign > 0:
                        tz = p_back[2] * (1.0 - t_in) + p_front[2] * t_in
                    else:
                        tz = p_front[2] * (1.0 - t_in) + p_back[2] * t_in
                    tz *= (0.86 - 0.14 * lv)
                    tx = side_sign * (0.014 + 0.014 * lv)
                    px = tp[0] * (1.0 - blend) + tx * blend
                    pz = tp[2] * (1.0 - blend) + tz * blend
                if lv < 0.30:
                    t_blend = lv / 0.30
                    w_pelvis = 0.60 * (1.0 - t_blend)
                    w_hip = 1.0 - w_pelvis
                    j_list, w_list = [1, j_hip], [w_pelvis, w_hip]
                else:
                    w_shin = max(0.0, min(1.0, (lv - 0.35) / 0.40))
                    w_hip = 1.0 - w_shin
                    j_list, w_list = [j_hip, j_shin], [w_hip, w_shin]
                max_d = 0.44 + 0.24 * lv
                idx = add_particle(
                    (px, y, pz), False, max_d, 0.0, 0.0, 0.0018, 0,
                    j_list, w_list,
                    (lc / leg_cols, 0.33 + 0.67 * lv),
                )
                row_ids.append(idx)
            leg_grid.append(row_ids)

        for lr in range(leg_rows):
            for lc in range(leg_cols):
                lcn = (lc + 1) % leg_cols
                i00, i10 = leg_grid[lr][lc], leg_grid[lr][lcn]
                i01, i11 = leg_grid[lr + 1][lc], leg_grid[lr + 1][lcn]
                raw_tris.append((i00, i01, i10, 0))
                raw_tris.append((i10, i01, i11, 0))
                if lc <= half_cols:
                    orig_c = lc if side_sign > 0 else ((half_cols + lc) % waist_cols)
                    if is_waist_crease_col(orig_c):
                        crease_edges.add((min(i00, i01), max(i00, i01)))

    # --- Layer 1: Sleeveless jacket torso + vented lower hip panels (front & back panels split at side vents) ---
    gi_cols = sc["gi_cols"]
    gi_upper_rows = sc["gi_upper_rows"]
    gi_lower_rows = sc["gi_lower_rows"]

    gi_upper = []
    for r in range(gi_upper_rows):
        v = r / (gi_upper_rows - 1)  # 0 = shoulder (1.46), 1 = sash waist (1.055)
        y = 1.46 - 0.405 * v
        rx = 0.200 + 0.032 * v
        rz = 0.178 + 0.030 * v
        row_ids = []
        for c in range(gi_cols):
            theta = (c / gi_cols) * 2.0 * math.pi  # 0=+Z, pi/2=+X, pi=-Z, 3pi/2=-X
            px = rx * math.sin(theta)
            pz = rz * math.cos(theta)
            pinned = (r <= 1) or (r >= gi_upper_rows - 2)
            j_idx = 3 if v < 0.45 else (2 if v < 0.85 else 1)
            max_d = 0.045
            idx = add_particle((px, y, pz), pinned, max_d, 0.0, 0.0, 0.0022, 1, [j_idx], [1.0], (c / gi_cols, v * 0.55))
            row_ids.append(idx)
        gi_upper.append(row_ids)

    for r in range(gi_upper_rows - 1):
        for c in range(gi_cols):
            cn = (c + 1) % gi_cols
            i00, i10 = gi_upper[r][c], gi_upper[r][cn]
            i01, i11 = gi_upper[r + 1][c], gi_upper[r + 1][cn]
            raw_tris.append((i00, i01, i10, 1))
            raw_tris.append((i10, i01, i11, 1))

    # Vented lower panels: split at left side vent (+X) and right side vent (-X).
    front_cols = sc["front_cols"]
    back_cols = sc["back_cols"]
    for panel_cols in (front_cols, back_cols):
        panel_grid = [[gi_upper[gi_upper_rows - 1][c] for c in panel_cols]]
        for lr in range(1, gi_lower_rows + 1):
            lv = lr / gi_lower_rows  # 0 at 1.055, 1 at 0.760
            y = 1.055 - 0.295 * lv
            rx = 0.232 + 0.048 * lv
            rz = 0.208 + 0.062 * lv
            row_ids = []
            for ci, c in enumerate(panel_cols):
                theta = (c / gi_cols) * 2.0 * math.pi
                px = rx * math.sin(theta)
                pz = rz * math.cos(theta)
                max_d = 0.22 + 0.35 * lv
                idx = add_particle(
                    (px, y, pz), False, max_d, 0.0, 0.0, 0.0022, 1,
                    [1], [1.0], (ci / (len(panel_cols) - 1), 0.55 + 0.45 * lv),
                )
                row_ids.append(idx)
            panel_grid.append(row_ids)
        for lr in range(gi_lower_rows):
            for ci in range(len(panel_cols) - 1):
                i00, i10 = panel_grid[lr][ci], panel_grid[lr][ci + 1]
                i01, i11 = panel_grid[lr + 1][ci], panel_grid[lr + 1][ci + 1]
                raw_tris.append((i00, i01, i10, 1))
                raw_tris.append((i10, i01, i11, 1))

    # --- Layer 2: Hanging sash end (cotton strip over front of jacket/trousers) ---
    base_sash = len(particles)
    sash_cols, sash_rows = sc["sash_cols"], sc["sash_rows"]
    sash_grid = []
    for r in range(sash_rows):
        v = r / (sash_rows - 1)  # 0 at waist knot (1.045), 1 at sash tip (0.765)
        y = 1.045 - 0.280 * v
        row_ids = []
        for c in range(sash_cols):
            u = c / (sash_cols - 1)
            px = -0.020 + (u - 0.5) * 0.068
            pz = 0.246 + 0.058 * v + 0.004 * math.sin(2.5 * v)
            pinned = (r == 0)
            max_d = 0.45 * v
            idx = add_particle((px, y, pz), pinned, max_d, 0.0, 0.0, 0.0024, 2, [1], [1.0], (u, v))
            row_ids.append(idx)
        sash_grid.append(row_ids)
    for r in range(sash_rows - 1):
        for c in range(sash_cols - 1):
            i00, i10 = sash_grid[r][c], sash_grid[r][c + 1]
            i01, i11 = sash_grid[r + 1][c], sash_grid[r + 1][c + 1]
            raw_tris.append((i00, i01, i10, 2))
            raw_tris.append((i10, i01, i11, 2))

    # Compute true area-weighted vertex masses and smooth rest normals.
    v_area = [0.0] * len(particles)
    v_nrm = [[0.0, 0.0, 0.0] for _ in range(len(particles))]
    for a, b, c, _ in raw_tris:
        pa, pb, pc = particles[a]["pos"], particles[b]["pos"], particles[c]["pos"]
        fn = v_cross(v_sub(pb, pa), v_sub(pc, pa))
        area = 0.5 * v_len(fn)
        for vi in (a, b, c):
            v_area[vi] += area / 3.0
            v_nrm[vi][0] += fn[0]
            v_nrm[vi][1] += fn[1]
            v_nrm[vi][2] += fn[2]

    areal_density = {0: 0.26, 1: 0.28, 2: 0.30}
    for i, pt in enumerate(particles):
        pt["nrm"] = v_norm(tuple(v_nrm[i]), (0.0, 0.0, 1.0))
        if pt["pinned"]:
            pt["inv_m"] = 0.0
        else:
            mass = max(1e-4, v_area[i] * areal_density[pt["layer"]])
            pt["inv_m"] = 1.0 / mass

    # Build isometric per-triangle Dm^-1 aligned to fabric grain (vertical weft, horizontal warp) -> 0 rest strain!
    tri_records = []
    edge_map = {}
    for a, b, c, layer in raw_tris:
        pa, pb, pc = particles[a]["pos"], particles[b]["pos"], particles[c]["pos"]
        e1 = v_sub(pb, pa)
        e2 = v_sub(pc, pa)
        fn = v_cross(e1, e2)
        area = max(1e-7, 0.5 * v_len(fn))
        n = v_norm(fn, (0.0, 0.0, 1.0))
        # Project -Y (vertical fabric weft) into triangle plane; fallback to e1 if horizontal.
        down = (0.0, -1.0, 0.0)
        gv = v_sub(down, v_scale(n, v_dot(down, n)))
        if v_len(gv) < 1e-4:
            gv = v_norm(e1, (1.0, 0.0, 0.0))
        else:
            gv = v_norm(gv)
        gu = v_norm(v_cross(gv, n))
        du1, dv1 = v_dot(e1, gu), v_dot(e1, gv)
        du2, dv2 = v_dot(e2, gu), v_dot(e2, gv)
        det = du1 * dv2 - du2 * dv1
        if abs(det) < 1e-10:
            det = 1e-10 if det >= 0 else -1e-10
        inv_det = 1.0 / det
        dm0 = (dv2 * inv_det, -dv1 * inv_det)
        dm1 = (-du2 * inv_det, du1 * inv_det)
        # Woven linen/cotton sheet moduli: crisp warp/weft (1800 N/m -> <1% stretch), natural bias shear (240 N/m).
        tri_records.append((a, b, c, dm0, dm1, area, 1.0 / (area * 1800.0), 1.0 / (area * 1800.0), 1.0 / (area * 240.0)))
        for e0, e1_v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (min(e0, e1_v), max(e0, e1_v))
            edge_map.setdefault(key, []).append((e0, e1_v, opp, area))

    hinge_records = []
    for key, adj in edge_map.items():
        if len(adj) != 2:
            continue
        (e0, e1_v, c_v, a0), (_, _, d_v, a1) = adj
        pa, pb = particles[e0]["pos"], particles[e1_v]["pos"]
        pc, pd = particles[c_v]["pos"], particles[d_v]["pos"]
        e = v_sub(pb, pa)
        el = max(1e-6, v_len(e))
        t = v_scale(e, 1.0 / el)
        nc = v_norm(v_cross(e, v_sub(pc, pa)))
        nd = v_norm(v_cross(v_sub(pd, pa), e))
        phi0 = math.atan2(v_dot(t, v_cross(nc, nd)), max(-1.0, min(1.0, v_dot(nc, nd))))
        pressed = (key in crease_edges) and (abs(phi0) > 0.15)
        # Pressed knife pleats hold ~40x higher bending rigidity than ordinary cloth so creases stay crisp (<5 deg).
        b_rig = 6.0e-3 if pressed else 1.2e-4
        rigidity = b_rig * 3.0 * el * el / max(1e-7, a0 + a1)
        comp = 1.0 / max(1e-8, rigidity)
        flags = (CLOTH_PRESSED_CREASE | CLOTH_UNILATERAL_FOLD) if pressed else 0
        hinge_records.append((e0, e1_v, c_v, d_v, phi0, comp, flags))

    colored_tris, tri_offsets = dsatur_color(tri_records, lambda t: (t[0], t[1], t[2]))
    colored_hinges, hinge_offsets = dsatur_color(hinge_records, lambda h: (h[0], h[1], h[2], h[3]))

    # --- Build one-way ClothProxyContact entries (layer 1 -> layer 0; layer 2 -> layer 1 and layer 0) ---
    tris_by_layer = {0: [], 1: [], 2: []}
    for ti, (_, t) in enumerate(colored_tris):
        lyr = particles[t[0]]["layer"]
        pa, pb, pc = particles[t[0]]["pos"], particles[t[1]]["pos"], particles[t[2]]["pos"]
        cen = ((pa[0] + pb[0] + pc[0]) / 3.0, (pa[1] + pb[1] + pc[1]) / 3.0, (pa[2] + pb[2] + pc[2]) / 3.0)
        tris_by_layer[lyr].append((ti, t[0], t[1], t[2], cen))

    def nearest_tri(pos, candidates, side_filter=None):
        best = None
        best_d2 = 1e30
        best_bary = (0.3333333, 0.3333333)
        for ti, a, b, c, cen in candidates:
            if side_filter is not None and cen[0] * side_filter < -0.02:
                continue
            dx = pos[0] - cen[0]
            dy = pos[1] - cen[1]
            dz = pos[2] - cen[2]
            if dx * dx + dy * dy + dz * dz > best_d2 + 0.04:
                continue
            q, b1, b2 = _closest_point_on_tri(pos, particles[a]["pos"], particles[b]["pos"], particles[c]["pos"])
            d = v_sub(pos, q)
            d2 = v_dot(d, d)
            if d2 < best_d2:
                best_d2 = d2
                best = ti
                best_bary = (b1, b2)
        return best, best_bary

    proxy_contacts = []
    for pi, pt in enumerate(particles):
        if pt["pinned"]:
            continue
        lyr = pt["layer"]
        p = pt["pos"]
        if lyr == 1 and p[1] <= 1.05:
            # Vented jacket panel particle over layer 0 trousers
            t0, b0 = nearest_tri(p, tris_by_layer[0])
            if t0 is not None:
                proxy_contacts.append((pi, t0, 0, 0.006, b0[0], b0[1], 0, 0))
        elif lyr == 2:
            # Sash tail particle over layer 1 jacket AND layer 0 trousers (left & right legs near centerline)
            t1, b1 = nearest_tri(p, tris_by_layer[1])
            if t1 is not None:
                proxy_contacts.append((pi, t1, 1, 0.005, b1[0], b1[1], 0, 0))
            for sf in (1.0, -1.0):
                t0, b0 = nearest_tri(p, tris_by_layer[0], side_filter=sf)
                if t0 is not None:
                    proxy_contacts.append((pi, t0, 0, 0.008, b0[0], b0[1], 0, 0))

    # --- Build watertight paired-thickness + rolled-hem render mesh (~17,128 render vertices) ---
    # Map each sim vertex to one incident colored triangle + barycentric coords.
    vert_inc_tri = {}
    colored_edge_use = {}
    for ti, (_, t) in enumerate(colored_tris):
        a, b, c = t[0], t[1], t[2]
        for vi, bary in ((a, (0.0, 0.0)), (b, (1.0, 0.0)), (c, (0.0, 1.0))):
            if vi not in vert_inc_tri:
                vert_inc_tri[vi] = (ti, bary)
        for le, (e0, e1_v) in enumerate(((a, b), (b, c), (c, a))):
            key = (min(e0, e1_v), max(e0, e1_v))
            colored_edge_use.setdefault(key, []).append((ti, le, e0, e1_v))

    render_verts = []    # Tatara Vertex tuples
    render_indices = []
    render_bindings = []
    render_ranges = []

    thick_by_layer = {0: 0.0015, 1: 0.0018, 2: 0.0020}

    def push_render_vert(pos, nrm, tan, uv, mat_id):
        idx = len(render_verts)
        render_verts.append((
            pos[0], pos[1], pos[2], mat_id,
            nrm[0], nrm[1], nrm[2], 0xFFFFFFFF,
            tan[0], tan[1], tan[2], 1.0,
            uv[0], uv[1], 0.0, 0.0,
        ))
        return idx

    for layer_id in (0, 1, 2):
        first_rv = len(render_verts)
        h_th = thick_by_layer[layer_id]
        outer_id = {}
        lining_id = {}
        layer_sim_verts = [i for i, pt in enumerate(particles) if pt["layer"] == layer_id]

        # 1) Outer & lining paired vertex shells for every simulation vertex in this layer.
        for vi in layer_sim_verts:
            ti, bary = vert_inc_tri[vi]
            t = colored_tris[ti][1]
            pa, pb, pc = particles[t[0]]["pos"], particles[t[1]]["pos"], particles[t[2]]["pos"]
            Q0 = _tri_frame(pa, pb, pc)
            p_base = particles[vi]["pos"]
            n_out = particles[vi]["nrm"]
            d0 = v_scale(n_out, h_th)
            d_local = _to_frame(d0, Q0)
            p_out = v_add(p_base, d0)
            p_in = v_sub(p_base, d0)
            t_dir = v_norm(v_sub(Q0[0], v_scale(n_out, v_dot(Q0[0], n_out))), Q0[0])
            rv_o = push_render_vert(p_out, n_out, t_dir, uvs[vi], layer_id)
            rv_i = push_render_vert(p_in, v_scale(n_out, -1.0), t_dir, uvs[vi], layer_id)
            outer_id[vi] = rv_o
            lining_id[vi] = rv_i
            render_bindings.append((ti, CLOTH_BIND_TRIANGLE, bary[0], bary[1], 0.0, 0.0, 0.0, 1.0, d_local[0], d_local[1], d_local[2], rv_o))
            render_bindings.append((ti, CLOTH_BIND_TRIANGLE, bary[0], bary[1], 0.0, 0.0, 0.0, -1.0, d_local[0], d_local[1], d_local[2], rv_i))

        # 2) Render triangles (outer CCW + lining CW), with conformal 1-to-3 paired centroid subdivision on
        #    layer 0 (up to 3,787 triangles -> ~17,128 render vertices matching ADR 0015 standard outfit).
        subdiv_budget = sc["subdiv_budget"] if layer_id == 0 else 0
        for ti, (_, t) in enumerate(colored_tris):
            a, b, c = t[0], t[1], t[2]
            if particles[a]["layer"] != layer_id:
                continue
            oa, ob, oc = outer_id[a], outer_id[b], outer_id[c]
            ia, ib, ic = lining_id[a], lining_id[b], lining_id[c]
            if subdiv_budget > 0:
                subdiv_budget -= 1
                pa, pb, pc = particles[a]["pos"], particles[b]["pos"], particles[c]["pos"]
                Q0 = _tri_frame(pa, pb, pc)
                B0 = ((pa[0] + pb[0] + pc[0]) / 3.0, (pa[1] + pb[1] + pc[1]) / 3.0, (pa[2] + pb[2] + pc[2]) / 3.0)
                po_a, po_b, po_c = render_verts[oa][:3], render_verts[ob][:3], render_verts[oc][:3]
                pi_a, pi_b, pi_c = render_verts[ia][:3], render_verts[ib][:3], render_verts[ic][:3]
                p_out = ((po_a[0] + po_b[0] + po_c[0]) / 3.0, (po_a[1] + po_b[1] + po_c[1]) / 3.0, (po_a[2] + po_b[2] + po_c[2]) / 3.0)
                p_in = ((pi_a[0] + pi_b[0] + pi_c[0]) / 3.0, (pi_a[1] + pi_b[1] + pi_c[1]) / 3.0, (pi_a[2] + pi_b[2] + pi_c[2]) / 3.0)
                m0 = v_scale(v_add(p_out, p_in), 0.5)
                d0 = v_scale(v_sub(p_out, p_in), 0.5)
                m_loc = _to_frame(v_sub(m0, B0), Q0)
                d_loc = _to_frame(d0, Q0)
                uv_c = ((uvs[a][0] + uvs[b][0] + uvs[c][0]) / 3.0, (uvs[a][1] + uvs[b][1] + uvs[c][1]) / 3.0)
                n_c = Q0[2]
                rv_co = push_render_vert(p_out, n_c, Q0[0], uv_c, layer_id)
                rv_ci = push_render_vert(p_in, v_scale(n_c, -1.0), Q0[0], uv_c, layer_id)
                render_bindings.append((ti, CLOTH_BIND_TRIANGLE, 1.0 / 3.0, 1.0 / 3.0,
                                        m_loc[0], m_loc[1], m_loc[2], 1.0, d_loc[0], d_loc[1], d_loc[2], rv_co))
                render_bindings.append((ti, CLOTH_BIND_TRIANGLE, 1.0 / 3.0, 1.0 / 3.0,
                                        m_loc[0], m_loc[1], m_loc[2], -1.0, d_loc[0], d_loc[1], d_loc[2], rv_ci))
                render_indices.extend([oa, ob, rv_co, ob, oc, rv_co, oc, oa, rv_co])
                render_indices.extend([ib, ia, rv_ci, ic, ib, rv_ci, ia, ic, rv_ci])
            else:
                render_indices.extend([oa, ob, oc])
                render_indices.extend([ib, ia, ic])

        # 3) Watertight rolled-hem bevel strip along every boundary edge using clothBindHemEdge!
        hem_vert = {}
        bnd_edges = []
        for key, uses in colored_edge_use.items():
            if len(uses) != 1:
                continue
            ti, le, e0, e1_v = uses[0]
            if particles[e0]["layer"] != layer_id:
                continue
            bnd_edges.append((ti, le, e0, e1_v))
            if e0 not in hem_vert:
                t = colored_tris[ti][1]
                pa, pb, pc = particles[t[0]]["pos"], particles[t[1]]["pos"], particles[t[2]]["pos"]
                Qh = _hem_frame(pa, pb, pc, le)
                p_hem = v_sub(particles[e0]["pos"], v_scale(Qh[1], h_th))
                n_hem = v_scale(Qh[1], -1.0)
                rv_h = push_render_vert(p_hem, n_hem, Qh[0], uvs[e0], layer_id)
                hem_vert[e0] = rv_h
                flags = CLOTH_BIND_HEM_EDGE | (le << CLOTH_HEM_EDGE_SHIFT)
                render_bindings.append((ti, flags, 0.0, 0.0, 0.0, -h_th, 0.0, 0.0, 0.0, 0.0, 0.0, rv_h))

        for ti, le, e0, e1_v in bnd_edges:
            if e1_v not in hem_vert:
                t = colored_tris[ti][1]
                pa, pb, pc = particles[t[0]]["pos"], particles[t[1]]["pos"], particles[t[2]]["pos"]
                Qh = _hem_frame(pa, pb, pc, le)
                p_hem = v_sub(particles[e1_v]["pos"], v_scale(Qh[1], h_th))
                n_hem = v_scale(Qh[1], -1.0)
                rv_h = push_render_vert(p_hem, n_hem, Qh[0], uvs[e1_v], layer_id)
                hem_vert[e1_v] = rv_h
                flags = CLOTH_BIND_HEM_EDGE | (le << CLOTH_HEM_EDGE_SHIFT)
                render_bindings.append((ti, flags, 1.0, 0.0, 0.0, -h_th, 0.0, 0.0, 0.0, 0.0, 0.0, rv_h))
            # Midpoint hem vertex at u = 0.5 along directed boundary edge
            t = colored_tris[ti][1]
            pa, pb, pc = particles[t[0]]["pos"], particles[t[1]]["pos"], particles[t[2]]["pos"]
            Qh = _hem_frame(pa, pb, pc, le)
            p_mid = v_scale(v_add(particles[e0]["pos"], particles[e1_v]["pos"]), 0.5)
            p_hm = v_sub(p_mid, v_scale(Qh[1], h_th))
            uv_m = (0.5 * (uvs[e0][0] + uvs[e1_v][0]), 0.5 * (uvs[e0][1] + uvs[e1_v][1]))
            rv_hm = push_render_vert(p_hm, v_scale(Qh[1], -1.0), Qh[0], uv_m, layer_id)
            flags = CLOTH_BIND_HEM_EDGE | (le << CLOTH_HEM_EDGE_SHIFT)
            render_bindings.append((ti, flags, 0.5, 0.0, 0.0, -h_th, 0.0, 0.0, 0.0, 0.0, 0.0, rv_hm))

            o0, o1 = outer_id[e0], outer_id[e1_v]
            i0, i1 = lining_id[e0], lining_id[e1_v]
            h0, h1 = hem_vert[e0], hem_vert[e1_v]
            # Outward-facing bevel triangles connecting outer -> hem -> lining
            render_indices.extend([o0, h0, rv_hm, o0, rv_hm, o1, o1, rv_hm, h1])
            render_indices.extend([h0, i0, rv_hm, rv_hm, i0, i1, rv_hm, i1, h1])

        render_ranges.append((0, first_rv, len(render_verts) - first_rv, layer_id))

    body_caps = build_outfit_body_capsules()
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
        colliders=[c for c in body_caps if c["layers"] & COLLIDER_CLOTH],
        body_capsules=body_caps,
        render_verts=render_verts,
        render_indices=render_indices,
    )


def write_render_model(path: Path, verts, indices):
    """Write a cooked TMSH v7 model containing the thickened cloth render mesh (solid mesh only)."""
    def pack_mesh(vs, idxs):
        out = bytearray(struct.pack("<I", len(vs)))
        for v in vs:
            out.extend(struct.pack("<3fI3fI4f2f2f", *v))
        out.extend(struct.pack("<I", len(idxs)))
        if idxs:
            out.extend(struct.pack(f"<{len(idxs)}I", *idxs))
        out.extend(struct.pack("<II", 0, 0))  # influences, emitters
        return out

    buf = bytearray()
    buf.extend(struct.pack("<II", MODEL_MAGIC, COOKED_VERSION))
    buf.extend(struct.pack("<III", 0, 0, 0))  # textures, materials, names
    buf.extend(pack_mesh(verts, indices))     # solid
    buf.extend(pack_mesh([], []))             # masked
    buf.extend(pack_mesh([], []))             # clear
    buf.extend(struct.pack("<II", 0, 0))      # skeleton, hulls
    path.write_bytes(buf)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("build/sim-fixtures"))
    p.add_argument("--guides", type=int, default=3000)
    p.add_argument("--guide-points", type=int, default=16)
    p.add_argument("--strands", type=int, default=50000)
    p.add_argument("--strand-points", type=int, default=16)
    p.add_argument("--cloth-preset",
                   choices=("small", "standard", "large", "outfit", "outfit-half", "outfit-double"),
                   default="standard")
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    groom = generate_groom(args.guides, args.guide_points, args.strands, args.strand_points)
    groom_path = args.out / "test_groom.groom"
    write_groom(groom_path, groom)

    if args.cloth_preset == "outfit":
        cloth = generate_outfit_cloth("1x")
    elif args.cloth_preset == "outfit-half":
        cloth = generate_outfit_cloth("half")
    elif args.cloth_preset == "outfit-double":
        cloth = generate_outfit_cloth("double")
    else:
        cloth = generate_cloth(args.cloth_preset)
    cloth_path = args.out / "test_cloth.cloth"
    write_cloth(cloth_path, cloth)
    if "render_verts" in cloth:
        write_render_model(args.out / "test_cloth_render.model", cloth["render_verts"], cloth["render_indices"])

    body = cloth.get("body_capsules", build_body_capsules())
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
