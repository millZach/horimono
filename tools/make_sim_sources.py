# Usage: python3 tools/make_sim_sources.py --out <art-root> [--character simtest] [--guides 3000] [--guide-points 16] [--strands 50000] [--strand-points 16] [--cloth-preset standard] [--with-proxy] [--auto-bind] [--break MODE]
"""Generate source simulation assets (groom, cloth, colliders, body) in docs/art-export.md format.

Reuses the shapes of tools/make_sim_fixtures.py by importing it directly.
Requires only the Python 3 standard library. No Blender and no private art repo needed.
"""
import argparse
import json
import math
from pathlib import Path
import struct
import sys
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_sim_fixtures as fixtures

GROOM_SRC_MAGIC = b"TGRS"
GROOM_SRC_VERSION = 1

# Exact GroomGuideFlags matching engine/include/tatara/sim.hpp (and docs/art-export.md).
FLAG_PINNED_AT_TIE = 1 << 0
FLAG_BRUSH_TAIL = 1 << 1
FLAG_HERO_WISP = 1 << 2
FLAG_HAS_TIE_PIN = 1 << 3

# Canonical 12-joint skeleton matching tools/make_sim_fixtures.py build_body_capsules().
# Children of each parent are already sorted alphabetically so cook/rig.cpp assigns exact indices 0..11.
SKELETON_JOINTS = [
    ("root",        None,    (0.0,   0.0,   0.0)),
    ("hips",        "root",  (0.0,   0.900, 0.0)),
    ("spine",       "hips",  (0.0,   1.030, 0.0)),
    ("chest",       "spine", (0.0,   1.240, 0.0)),
    ("neck",        "chest", (0.0,   1.470, 0.0)),
    ("head",        "neck",  (0.0,   1.655, 0.0)),
    ("upper_arm.L", "chest", (0.095, 1.435, -0.010)),
    ("upper_arm.R", "chest", (-0.095, 1.435, -0.010)),
    ("thigh.L",     "hips",  (0.095, 0.900, 0.0)),
    ("shin.L",      "thigh.L", (0.098, 0.500, 0.005)),
    ("thigh.R",     "hips",  (-0.095, 0.900, 0.0)),
    ("shin.R",      "thigh.R", (-0.098, 0.500, 0.005)),
]


def make_png(size, rgb, alpha=None):
    """Build a minimal valid 8-bit PNG in memory."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    if alpha is None:
        color_type = 2
        row = b"\x00" + bytes(rgb) * size
    else:
        color_type = 6
        row = b"\x00" + bytes((*rgb, alpha)) * size
    raw = row * size
    ihdr = struct.pack(">2I5B", size, size, 8, color_type, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, 6))
            + chunk(b"IEND", b""))


class GlbBuilder:
    """Minimal self-contained glTF 2.0 binary (.glb) writer using only stdlib."""
    def __init__(self):
        self.blob = bytearray()
        self.buffer_views = []
        self.accessors = []
        self.images = []
        self.textures = []
        self.materials = []
        self.meshes = []
        self.nodes = []
        self.skins = []
        self.scene_roots = []

    def add_view(self, data: bytes, target=None):
        pad = (-len(self.blob)) % 4
        if pad:
            self.blob.extend(b"\x00" * pad)
        offset = len(self.blob)
        self.blob.extend(data)
        view = dict(buffer=0, byteOffset=offset, byteLength=len(data))
        if target is not None:
            view["target"] = target
        self.buffer_views.append(view)
        return len(self.buffer_views) - 1

    def add_accessor(self, data: bytes, component_type: int, acc_type: str, count: int,
                     min_vals=None, max_vals=None, target=None):
        view = self.add_view(data, target=target)
        acc = dict(bufferView=view, componentType=component_type, count=count, type=acc_type)
        if min_vals is not None:
            acc["min"] = list(min_vals)
        if max_vals is not None:
            acc["max"] = list(max_vals)
        self.accessors.append(acc)
        return len(self.accessors) - 1

    def add_png_texture(self, png_bytes: bytes):
        view = self.add_view(png_bytes)
        img_idx = len(self.images)
        self.images.append(dict(bufferView=view, mimeType="image/png"))
        tex_idx = len(self.textures)
        self.textures.append(dict(source=img_idx))
        return tex_idx

    def add_pbr_material(self, name: str, rgb, masked=False):
        albedo = self.add_png_texture(make_png(8, rgb, alpha=255 if masked else None))
        normal = self.add_png_texture(make_png(8, (128, 128, 255)))
        orm = self.add_png_texture(make_png(8, (255, 200, 0)))
        mat = dict(
            name=name,
            pbrMetallicRoughness=dict(
                baseColorFactor=[1.0, 1.0, 1.0, 1.0],
                metallicFactor=0.0,
                roughnessFactor=0.85,
                baseColorTexture=dict(index=albedo),
                metallicRoughnessTexture=dict(index=orm),
            ),
            normalTexture=dict(index=normal, scale=1.0),
            occlusionTexture=dict(index=orm, strength=1.0),
            doubleSided=bool(masked),
        )
        if masked:
            mat["alphaMode"] = "MASK"
            mat["alphaCutoff"] = 0.5
        self.materials.append(mat)
        return len(self.materials) - 1

    def add_skeleton(self, joints_spec=None):
        if joints_spec is None:
            joints_spec = SKELETON_JOINTS
        name_to_node = {}
        world_pos = {}
        first_node = len(self.nodes)
        for name, parent, pos in joints_spec:
            world_pos[name] = pos
            node_idx = len(self.nodes)
            name_to_node[name] = node_idx
            if parent is None:
                local = pos
            else:
                pp = world_pos[parent]
                local = (pos[0] - pp[0], pos[1] - pp[1], pos[2] - pp[2])
            self.nodes.append(dict(name=name, translation=[local[0], local[1], local[2]]))
        for name, parent, _ in joints_spec:
            if parent is None:
                self.scene_roots.append(name_to_node[name])
            else:
                pnode = self.nodes[name_to_node[parent]]
                pnode.setdefault("children", []).append(name_to_node[name])

        # Inverse bind matrices (column-major 4x4 translation by -world_pos).
        ibm_bytes = bytearray()
        for name, _, pos in joints_spec:
            # Column-major mat4: col0=(1,0,0,0), col1=(0,1,0,0), col2=(0,0,1,0), col3=(-x,-y,-z,1)
            ibm_bytes.extend(struct.pack(
                "<16f",
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                -pos[0], -pos[1], -pos[2], 1.0,
            ))
        ibm_acc = self.add_accessor(bytes(ibm_bytes), 5126, "MAT4", len(joints_spec))
        joint_nodes = [first_node + i for i in range(len(joints_spec))]
        skin_idx = len(self.skins)
        self.skins.append(dict(
            name="Skeleton",
            inverseBindMatrices=ibm_acc,
            joints=joint_nodes,
            skeleton=joint_nodes[0],
        ))
        return skin_idx

    def add_mesh_node(self, name: str, positions, indices, skin_idx=None, material_idx=None,
                      normals=None, tangents=None, uvs=None, joints=None, weights=None, custom_attrs=None):
        n = len(positions)
        xs = [p[0] for p in positions]
        ys = [p[1] for p in positions]
        zs = [p[2] for p in positions]
        pos_data = bytearray(n * 12)
        for i, p in enumerate(positions):
            struct.pack_into("<3f", pos_data, i * 12, p[0], p[1], p[2])
        attrs = dict(POSITION=self.add_accessor(
            bytes(pos_data), 5126, "VEC3", n,
            min_vals=[min(xs), min(ys), min(zs)],
            max_vals=[max(xs), max(ys), max(zs)],
            target=34962,
        ))
        if normals is not None:
            buf = bytearray(n * 12)
            for i, v in enumerate(normals):
                struct.pack_into("<3f", buf, i * 12, v[0], v[1], v[2])
            attrs["NORMAL"] = self.add_accessor(bytes(buf), 5126, "VEC3", n, target=34962)
        if tangents is not None:
            buf = bytearray(n * 16)
            for i, v in enumerate(tangents):
                struct.pack_into("<4f", buf, i * 16, v[0], v[1], v[2], v[3])
            attrs["TANGENT"] = self.add_accessor(bytes(buf), 5126, "VEC4", n, target=34962)
        if uvs is not None:
            buf = bytearray(n * 8)
            for i, v in enumerate(uvs):
                struct.pack_into("<2f", buf, i * 8, v[0], v[1])
            attrs["TEXCOORD_0"] = self.add_accessor(bytes(buf), 5126, "VEC2", n, target=34962)
        if joints is not None:
            buf = bytearray(n * 4)
            for i, j in enumerate(joints):
                struct.pack_into("<4B", buf, i * 4, j[0], j[1], j[2], j[3])
            attrs["JOINTS_0"] = self.add_accessor(bytes(buf), 5121, "VEC4", n, target=34962)
        if weights is not None:
            buf = bytearray(n * 16)
            for i, w in enumerate(weights):
                struct.pack_into("<4f", buf, i * 16, w[0], w[1], w[2], w[3])
            attrs["WEIGHTS_0"] = self.add_accessor(bytes(buf), 5126, "VEC4", n, target=34962)
        if custom_attrs:
            for attr_name, (acc_type, values) in custom_attrs.items():
                if acc_type == "SCALAR":
                    buf = bytearray(n * 4)
                    for i, v in enumerate(values):
                        struct.pack_into("<f", buf, i * 4, float(v))
                elif acc_type == "VEC2":
                    buf = bytearray(n * 8)
                    for i, v in enumerate(values):
                        struct.pack_into("<2f", buf, i * 8, float(v[0]), float(v[1]))
                else:
                    raise ValueError(f"Unsupported custom attr type {acc_type}")
                attrs[attr_name] = self.add_accessor(bytes(buf), 5126, acc_type, n, target=34962)

        idx_buf = struct.pack(f"<{len(indices)}I", *indices)
        idx_acc = self.add_accessor(idx_buf, 5125, "SCALAR", len(indices), target=34963)
        prim = dict(attributes=attrs, indices=idx_acc, mode=4)
        if material_idx is not None:
            prim["material"] = material_idx

        mesh_idx = len(self.meshes)
        self.meshes.append(dict(name=name, primitives=[prim]))
        node_idx = len(self.nodes)
        node = dict(name=name, mesh=mesh_idx)
        if skin_idx is not None:
            node["skin"] = skin_idx
        self.nodes.append(node)
        self.scene_roots.append(node_idx)
        return node_idx

    def write(self, path: Path):
        pad = (-len(self.blob)) % 4
        if pad:
            self.blob.extend(b"\x00" * pad)
        doc = dict(
            asset=dict(version="2.0", generator="horimono-make-sim-sources"),
            scene=0,
            scenes=[dict(nodes=self.scene_roots)],
            nodes=self.nodes,
            buffers=[dict(byteLength=len(self.blob))],
            bufferViews=self.buffer_views,
            accessors=self.accessors,
        )
        if self.meshes:
            doc["meshes"] = self.meshes
        if self.skins:
            doc["skins"] = self.skins
        if self.materials:
            doc["materials"] = self.materials
        if self.textures:
            doc["textures"] = self.textures
        if self.images:
            doc["images"] = self.images

        text = json.dumps(doc, separators=(",", ":")).encode("utf-8")
        text += b" " * ((-len(text)) % 4)
        total_len = 12 + 8 + len(text) + 8 + len(self.blob)
        out = (struct.pack("<4sIII4s", b"glTF", 2, total_len, len(text), b"JSON")
               + text
               + struct.pack("<I4s", len(self.blob), b"BIN\0")
               + bytes(self.blob))
        path.write_bytes(out)


def make_tangent(n):
    ref = (1.0, 0.0, 0.0) if abs(n[0]) < 0.85 else (0.0, 1.0, 0.0)
    t = fixtures.v_norm(fixtures.v_cross(n, ref))
    return (t[0], t[1], t[2], 1.0)


def unpack_joints(packed):
    return (packed & 0xFF, (packed >> 8) & 0xFF, (packed >> 16) & 0xFF, (packed >> 24) & 0xFF)


def make_head_quad(z_off: float = -0.08):
    pos = [(-0.08, 1.72, z_off), (0.08, 1.72, z_off), (0.08, 1.56, z_off - 0.01), (-0.08, 1.56, z_off - 0.01)]
    nrm = [(0.0, 0.0, -1.0)] * 4
    tan = [make_tangent((0.0, 0.0, -1.0))] * 4
    uv = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    j = [(5, 0, 0, 0)] * 4
    w = [(1.0, 0.0, 0.0, 0.0)] * 4
    idx = [0, 1, 2, 0, 2, 3]
    return pos, idx, nrm, tan, uv, j, w


def add_torso_prism(b: GlbBuilder, skin_idx: int, mat_idx: int, node_name: str = "Body"):
    pos = [
        (-0.10, 1.10, -0.06), (0.10, 1.10, -0.06), (0.10, 1.45, -0.06), (-0.10, 1.45, -0.06),
        (-0.10, 1.10,  0.06), (0.10, 1.10,  0.06), (0.10, 1.45,  0.06), (-0.10, 1.45,  0.06),
    ]
    faces = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
    ]
    b_pos, b_nrm, b_tan, b_uv, b_j, b_w, b_idx = [], [], [], [], [], [], []
    for a, c, d in faces:
        pa, pc, pd = pos[a], pos[c], pos[d]
        n = fixtures.v_norm(fixtures.v_cross(fixtures.v_sub(pc, pa), fixtures.v_sub(pd, pa)))
        t = make_tangent(n)
        base = len(b_pos)
        for k, p in enumerate((pa, pc, pd)):
            b_pos.append(p)
            b_nrm.append(n)
            b_tan.append(t)
            b_uv.append((0.0 if k == 0 else (1.0 if k == 1 else 0.5), 0.0 if k < 2 else 1.0))
            b_j.append((3, 0, 0, 0))
            b_w.append((1.0, 0.0, 0.0, 0.0))
        b_idx.extend([base, base + 1, base + 2])
    b.add_mesh_node(node_name, b_pos, b_idx, skin_idx=skin_idx, material_idx=mat_idx,
                    normals=b_nrm, tangents=b_tan, uvs=b_uv, joints=b_j, weights=b_w)


def write_skeleton_and_body(export_dir: Path, character: str, layout: str = "default"):
    # 1. Standalone skeleton.glb
    skel_b = GlbBuilder()
    skel_b.add_skeleton()
    skel_b.write(export_dir / "skeleton.glb")

    if layout == "default":
        # 2. Drawable skinned body + fallback hair card mesh (<character>-body.glb).
        b = GlbBuilder()
        skin_idx = b.add_skeleton()
        body_mat = b.add_pbr_material("m.body-skin", (215, 185, 160), masked=False)
        hair_mat = b.add_pbr_material("m.hair-cards", (25, 25, 30), masked=True)
        add_torso_prism(b, skin_idx, body_mat, "Body")
        hc_pos, hc_idx, hc_nrm, hc_tan, hc_uv, hc_j, hc_w = make_head_quad(-0.08)
        b.add_mesh_node("HairCards", hc_pos, hc_idx, skin_idx=skin_idx, material_idx=hair_mat,
                        normals=hc_nrm, tangents=hc_tan, uvs=hc_uv, joints=hc_j, weights=hc_w)
        b.write(export_dir / f"{character}-body.glb")
    elif layout == "assembled":
        # Separate hair-card fallback GLB sorting AFTER <character>.glb ('_' > '.').
        hb = GlbBuilder()
        h_skin = hb.add_skeleton()
        hair_mat = hb.add_pbr_material("m.hair-scalp", (25, 25, 30), masked=True)
        hc_pos, hc_idx, hc_nrm, hc_tan, hc_uv, hc_j, hc_w = make_head_quad(-0.08)
        hb.add_mesh_node("HairCards", hc_pos, hc_idx, skin_idx=h_skin, material_idx=hair_mat,
                         normals=hc_nrm, tangents=hc_tan, uvs=hc_uv, joints=hc_j, weights=hc_w)
        hb.write(export_dir / f"{character}_hair.glb")
    elif layout == "assembled_cards":
        # All meshes live inside <character>.glb (built in write_cloth_sources), including HairCards
        # as its own cards-only glTF mesh alongside separate Brows and HairTie glTF meshes.
        pass
    elif layout == "separate":
        # Separate face GLB (solid skin + masked brows + clear cornea) sorting before hair GLB.
        fb = GlbBuilder()
        f_skin = fb.add_skeleton()
        skin_mat = fb.add_pbr_material("m.skin-head", (215, 185, 160), masked=False)
        brow_mat = fb.add_pbr_material("m.hair-brow", (25, 25, 30), masked=True)
        eye_mat = fb.add_pbr_material("m.eye-cornea", (220, 230, 240), masked=False)
        add_torso_prism(fb, f_skin, skin_mat, "Face")
        q_pos, q_idx, q_nrm, q_tan, q_uv, q_j, q_w = make_head_quad(-0.07)
        fb.add_mesh_node("Brows", q_pos, q_idx, skin_idx=f_skin, material_idx=brow_mat,
                         normals=q_nrm, tangents=q_tan, uvs=q_uv, joints=q_j, weights=q_w)
        e_pos, e_idx, e_nrm, e_tan, e_uv, e_j, e_w = make_head_quad(-0.06)
        fb.add_mesh_node("EyeCornea", e_pos, e_idx, skin_idx=f_skin, material_idx=eye_mat,
                         normals=e_nrm, tangents=e_tan, uvs=e_uv, joints=e_j, weights=e_w)
        fb.write(export_dir / f"{character}-face.glb")

        # Separate hair GLB (opaque tie cord + masked scalp hair cards).
        hb = GlbBuilder()
        h_skin = hb.add_skeleton()
        tie_mat = hb.add_pbr_material("m.hair-tie", (45, 35, 30), masked=False)
        hair_mat = hb.add_pbr_material("m.hair-scalp", (25, 25, 30), masked=True)
        t_pos, t_idx, t_nrm, t_tan, t_uv, t_j, t_w = make_head_quad(0.08)
        hb.add_mesh_node("HairTie", t_pos, t_idx, skin_idx=h_skin, material_idx=tie_mat,
                         normals=t_nrm, tangents=t_tan, uvs=t_uv, joints=t_j, weights=t_w)
        hc_pos, hc_idx, hc_nrm, hc_tan, hc_uv, hc_j, hc_w = make_head_quad(-0.08)
        hb.add_mesh_node("HairCards", hc_pos, hc_idx, skin_idx=h_skin, material_idx=hair_mat,
                         normals=hc_nrm, tangents=hc_tan, uvs=hc_uv, joints=hc_j, weights=hc_w)
        hb.write(export_dir / f"{character}-hair.glb")


def write_colliders(export_dir: Path, character: str, break_mode: str):
    joint_names = [j[0] for j in SKELETON_JOINTS]
    capsules = []
    for c in fixtures.build_body_capsules():
        layers = []
        if c["layers"] & fixtures.COLLIDER_HAIR:
            layers.append("hair")
        if c["layers"] & fixtures.COLLIDER_CLOTH:
            layers.append("cloth")
        capsules.append(dict(
            name=c["name"],
            joint=joint_names[c["joint"]],
            a=list(c["a"]),
            radius_a=c["rA"],
            b=list(c["b"]),
            radius_b=c["rB"],
            layers=layers,
            friction=c["friction"],
        ))
    if break_mode == "collider_bad_joint":
        capsules[0]["joint"] = "nonexistent_tail_bone"
    doc = dict(version=1, capsules=capsules)
    (export_dir / f"{character}.colliders.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def translate_fixture_groom_flags(raw_flags: int) -> int:
    """Fix the swapped GROOM_BRUSH_TAIL / GROOM_HERO_WISP bits in make_sim_fixtures.py."""
    out = 0
    if raw_flags & fixtures.GROOM_PINNED_AT_TIE:
        out |= FLAG_PINNED_AT_TIE
    if raw_flags & fixtures.GROOM_BRUSH_TAIL:
        out |= FLAG_BRUSH_TAIL
    if raw_flags & fixtures.GROOM_HERO_WISP:
        out |= FLAG_HERO_WISP
    return out


def write_groom_sources(export_dir: Path, character: str, num_guides: int, guide_pts: int,
                        num_strands: int, strand_pts: int, auto_bind: bool, with_proxy: bool,
                        break_mode: str, layout: str = "default"):
    fg = fixtures.generate_groom(num_guides, guide_pts, num_strands, strand_pts)

    # Convert guide records and point lists.
    guide_records = []
    guide_points_list = []
    guide_clumps = []
    guide_flags_list = []
    for gi, g in enumerate(fg["guides"]):
        first = g["first"]
        cnt = g["count"]
        pts = [fg["guide_points"][first + k][:3] for k in range(cnt)]
        gp0 = fg["guide_points"][first]
        gp_last = fg["guide_points"][first + cnt - 1]
        flags = translate_fixture_groom_flags(g["flags"])
        freq_hz = gp0[12] / (2.0 * math.pi)
        bend_comp = gp0[13]
        inertia = gp0[14]
        r_root = gp0[15]
        r_tip = gp_last[15]
        tie_pin = (0.0, 0.0, 0.0)
        if flags & FLAG_PINNED_AT_TIE:
            flags |= FLAG_HAS_TIE_PIN
            tie_pin = pts[-1]
        guide_records.append([g["clump"], flags, freq_hz, bend_comp, inertia, r_root, r_tip, tie_pin])
        guide_points_list.append(pts)
        guide_clumps.append(g["clump"])
        guide_flags_list.append(flags & 0x7)

    # Convert render strands. Deliberately group by region (crown, then tail, then wisps) to test cooker stratification.
    strand_items = []
    for si, s in enumerate(fg["strands"]):
        first = s[0]
        cnt = s[1]
        pts = [fg["strand_points"][first + k][:3] for k in range(cnt)]
        if auto_bind:
            g_ids = [0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF]
            ws = [0.0, 0.0, 0.0]
        else:
            # make_sim_fixtures.py can repeat g0 in g1/g2; merge duplicate guide slots cleanly.
            merged = {}
            order = []
            for gid, w in zip(s[2:5], s[5:8]):
                if gid == 0xFFFFFFFF or w <= 0.0:
                    continue
                if gid not in merged:
                    merged[gid] = 0.0
                    order.append(gid)
                merged[gid] += w
            g_ids = [order[j] if j < len(order) else 0xFFFFFFFF for j in range(3)]
            ws = [merged[order[j]] if j < len(order) else 0.0 for j in range(3)]
        flags = translate_fixture_groom_flags(s[9])
        clump = s[8]
        r_root = s[10]
        r_tip = s[11]
        color_seed = s[12]
        rough = s[13]
        tilt_deg = math.degrees(s[14])
        strand_items.append([clump, flags, g_ids, ws, r_root, r_tip, color_seed, rough, tilt_deg, pts])

    # Sort intentionally by region flags so input is completely unstratified.
    strand_items.sort(key=lambda item: (item[1], item[0]))

    # Apply requested refusal mutation.
    if break_mode == "guide_zero_seg":
        guide_points_list[0][2] = guide_points_list[0][1]
    elif break_mode == "guide_nan":
        p = guide_points_list[0][1]
        guide_points_list[0][1] = (float("nan"), p[1], p[2])
    elif break_mode == "strand_zero_seg":
        strand_items[0][9][3] = strand_items[0][9][2]
    elif break_mode == "strand_nan":
        p = strand_items[0][9][2]
        strand_items[0][9][2] = (p[0], float("inf"), p[2])
    elif break_mode == "strand_cross_clump":
        # Pick a guide from a different clump and bind strand 0 to it.
        s0 = strand_items[0]
        other_g = next(i for i, c in enumerate(guide_clumps) if c != s0[0])
        s0[2] = [other_g, 0xFFFFFFFF, 0xFFFFFFFF]
        s0[3] = [1.0, 0.0, 0.0]
    elif break_mode == "strand_cross_tie":
        # Force a brush_tail guide into the same clump as a pinned_at_tie strand, then bind across the tie!
        crown_s = next(it for it in strand_items if it[1] & FLAG_PINNED_AT_TIE)
        tail_g = next(i for i, fl in enumerate(guide_flags_list) if fl & FLAG_BRUSH_TAIL)
        guide_records[tail_g][0] = crown_s[0]  # same clump, opposite side of tie!
        crown_s[2] = [tail_g, 0xFFFFFFFF, 0xFFFFFFFF]
        crown_s[3] = [1.0, 0.0, 0.0]
    elif break_mode == "guide_short_pin":
        # Shorten a doubly-pinned crown guide so its total curve length cannot reach its tie pin.
        crown_g = next(i for i, fl in enumerate(guide_flags_list) if fl & FLAG_PINNED_AT_TIE)
        root = guide_points_list[crown_g][0]
        guide_points_list[crown_g] = [
            (root[0], root[1] - 0.002 * k, root[2]) for k in range(guide_pts)
        ]
        # Keep tie_pin far away at the actual tie position (~0.20 m away vs ~0.03 m curve length).
        guide_records[crown_g][7] = (0.0, -0.090, -0.092)

    # Pack binary groom buffer (<character>-groom.bin).
    buf = bytearray()
    buf.extend(struct.pack("<4s5I", GROOM_SRC_MAGIC, GROOM_SRC_VERSION,
                           num_guides, guide_pts, len(strand_items), strand_pts))
    for rec in guide_records:
        clump, flags, freq_hz, bend_comp, inertia, r_root, r_tip, tie_pin = rec
        buf.extend(struct.pack("<2I8f", clump, flags, freq_hz, bend_comp, inertia,
                               r_root, r_tip, tie_pin[0], tie_pin[1], tie_pin[2]))
    for pts in guide_points_list:
        for p in pts:
            buf.extend(struct.pack("<3f", p[0], p[1], p[2]))
    for item in strand_items:
        clump, flags, g_ids, ws, r_root, r_tip, color_seed, rough, tilt_deg, _ = item
        buf.extend(struct.pack("<5I5fI2f", clump, flags, g_ids[0], g_ids[1], g_ids[2],
                               ws[0], ws[1], ws[2], r_root, r_tip, color_seed, rough, tilt_deg))
    for item in strand_items:
        for p in item[9]:
            buf.extend(struct.pack("<3f", p[0], p[1], p[2]))
    bin_name = f"{character}-groom.bin"
    (export_dir / bin_name).write_bytes(buf)

    proxy_name = None
    if with_proxy:
        proxy_name = f"{character}-hair-proxy.glb"
        pb = GlbBuilder()
        op_mat = pb.add_pbr_material("m.proxy-opaque", (20, 20, 22), masked=False)
        mk_mat = pb.add_pbr_material("m.proxy-masked", (20, 20, 22), masked=True)
        op_pos = [v[:3] for v in fg["opaque_verts"]]
        op_nrm = [v[4:7] for v in fg["opaque_verts"]]
        op_uv = [v[12:14] for v in fg["opaque_verts"]]
        mk_pos = [v[:3] for v in fg["masked_verts"]]
        mk_nrm = [v[4:7] for v in fg["masked_verts"]]
        mk_uv = [v[12:14] for v in fg["masked_verts"]]
        pb.add_mesh_node("ProxyOpaque", op_pos, fg["opaque_idx"], material_idx=op_mat, normals=op_nrm, uvs=op_uv)
        pb.add_mesh_node("ProxyMasked", mk_pos, fg["masked_idx"], material_idx=mk_mat, normals=mk_nrm, uvs=mk_uv)
        pb.write(export_dir / proxy_name)

    joints_manifest = [j[0] for j in SKELETON_JOINTS]
    if break_mode == "groom_bad_skeleton":
        joints_manifest[3] = "wrong_chest_joint"

    if layout == "assembled":
        fallback_part = f"{character}_hair.glb"
    elif layout in ("separate", "assembled_cards"):
        fallback_part = None
    else:
        fallback_part = f"{character}-body.glb"

    groom_doc = dict(
        version=1,
        buffer=bin_name,
        root_joint="head",
        tie_joint="neck" if break_mode == "groom_moving_tie" else "head",
        joints=joints_manifest,
        fallback_part=fallback_part,
        proxy=proxy_name,
        bind_gravity=[0.0, -9.81, 0.0],
        frequency_tip_falloff=0.55,
        tie=dict(position=[0.0, -0.090, -0.092], radius=0.025),
        guide_count=num_guides,
        guide_points_per_strand=guide_pts,
        strand_count=len(strand_items),
        strand_points_per_strand=strand_pts,
    )
    (export_dir / f"{character}-groom.json").write_text(json.dumps(groom_doc, indent=2) + "\n", encoding="utf-8")

    # Region counts for test verification.
    region_counts = {}
    for item in strand_items:
        region_counts[item[1]] = region_counts.get(item[1], 0) + 1
    return dict(
        guide_count=num_guides,
        guide_pts=guide_pts,
        strand_count=len(strand_items),
        strand_pts=strand_pts,
        region_counts=region_counts,
    )


def build_thickened_render_mesh(particles, tris, thickness):
    """Build a watertight thickened render mesh (outer + lining + rolled-hem rims) from one single-sheet garment."""
    # Map used particle indices to local 0..m-1.
    used = sorted({v for tri in tris for v in tri})
    p_to_l = {p: i for i, p in enumerate(used)}
    m = len(used)

    # Compute smooth outward vertex normals from triangle geometry.
    nrm_acc = [(0.0, 0.0, 0.0)] * m
    edge_adj = {}
    for a, b, c in tris:
        la, lb, lc = p_to_l[a], p_to_l[b], p_to_l[c]
        pa, pb, pc = particles[a]["pos"], particles[b]["pos"], particles[c]["pos"]
        fn = fixtures.v_cross(fixtures.v_sub(pb, pa), fixtures.v_sub(pc, pa))
        for lv in (la, lb, lc):
            nrm_acc[lv] = fixtures.v_add(nrm_acc[lv], fn)
        for u, v in ((la, lb), (lb, lc), (lc, la)):
            key = (min(u, v), max(u, v))
            edge_adj.setdefault(key, []).append((u, v, fn))

    smooth_n = [fixtures.v_norm(nrm_acc[i], particles[used[i]]["nrm"]) for i in range(m)]

    # Identify directed boundary edges and accumulate outward in-plane normal per boundary vertex.
    boundary_edges = []
    hem_out_acc = {}
    for adj in edge_adj.values():
        if len(adj) == 1:
            u, v, fn = adj[0]
            tri_n = fixtures.v_norm(fn)
            pu, pv = particles[used[u]]["pos"], particles[used[v]]["pos"]
            e_dir = fixtures.v_norm(fixtures.v_sub(pv, pu))
            out_dir = fixtures.v_norm(fixtures.v_cross(e_dir, tri_n))
            boundary_edges.append((u, v))
            hem_out_acc[u] = fixtures.v_add(hem_out_acc.get(u, (0.0, 0.0, 0.0)), out_dir)
            hem_out_acc[v] = fixtures.v_add(hem_out_acc.get(v, (0.0, 0.0, 0.0)), out_dir)

    positions, normals, tangents, uvs, joints, weights, indices = [], [], [], [], [], [], []

    # Outer shell vertices: 0 .. m-1
    for i, p_idx in enumerate(used):
        p = particles[p_idx]
        n = smooth_n[i]
        positions.append(fixtures.v_add(p["pos"], fixtures.v_scale(n, thickness)))
        normals.append(n)
        tangents.append(make_tangent(n))
        uvs.append((float(i % 16) / 16.0, float(i // 16) / max(1.0, float(m // 16 + 1))))
        joints.append(unpack_joints(p["joints"]))
        weights.append(p["weights"])

    # Lining shell vertices: m .. 2m-1
    for i, p_idx in enumerate(used):
        p = particles[p_idx]
        n = smooth_n[i]
        neg_n = (-n[0], -n[1], -n[2])
        positions.append(fixtures.v_add(p["pos"], fixtures.v_scale(n, -thickness)))
        normals.append(neg_n)
        tangents.append(make_tangent(neg_n))
        uvs.append((float(i % 16) / 16.0, float(i // 16) / max(1.0, float(m // 16 + 1))))
        joints.append(unpack_joints(p["joints"]))
        weights.append(p["weights"])

    # Rolled-hem rim vertices along boundary edges.
    hem_vert = {}
    for lv in sorted(hem_out_acc.keys()):
        p_idx = used[lv]
        p = particles[p_idx]
        out_n = fixtures.v_norm(hem_out_acc[lv])
        hem_vert[lv] = len(positions)
        positions.append(fixtures.v_add(p["pos"], fixtures.v_scale(out_n, 0.85 * thickness)))
        normals.append(out_n)
        tangents.append(make_tangent(out_n))
        uvs.append((0.5, 0.0))
        joints.append(unpack_joints(p["joints"]))
        weights.append(p["weights"])

    # Outer triangles (CCW) + lining triangles (reversed winding).
    for a, b, c in tris:
        la, lb, lc = p_to_l[a], p_to_l[b], p_to_l[c]
        indices.extend([la, lb, lc])
        indices.extend([m + la, m + lc, m + lb])

    # Rolled-hem strips closing outer -> hem -> lining along every boundary edge (u -> v).
    for u, v in boundary_edges:
        hu, hv = hem_vert[u], hem_vert[v]
        indices.extend([u, hu, hv, u, hv, v])
        indices.extend([hu, m + u, m + v, hu, m + v, hv])

    return dict(positions=positions, normals=normals, tangents=tangents, uvs=uvs,
                joints=joints, weights=weights, indices=indices,
                outer_count=m, lining_count=m, hem_count=len(hem_vert))


def grain_uv_for_tri(layer: int, particles, tri):
    """Compute clean per-corner fabric grain UVs with proper UV seam splitting on closed cylinders."""
    a, b, c = tri
    pts = [particles[v]["pos"] for v in (a, b, c)]
    if layer == 0:
        # Left leg centered at x = +0.115, right leg at x = -0.115.
        leg_x = 0.115 if (pts[0][0] + pts[1][0] + pts[2][0]) >= 0.0 else -0.115
        thetas = []
        vs = []
        for p in pts:
            th = math.atan2(p[0] - leg_x, p[2])
            if th < 0.0:
                th += 2.0 * math.pi
            thetas.append(th)
            vs.append(1.03 - p[1])
        if max(thetas) - min(thetas) > math.pi:
            thetas = [t + 2.0 * math.pi if t < math.pi else t for t in thetas]
        return [(thetas[k] * 0.13, vs[k]) for k in range(3)]
    if layer == 1:
        # Open cylinder around Y axis (-0.96*pi .. +0.96*pi).
        return [(math.atan2(p[0], p[2]) * 0.18, 1.46 - p[1]) for p in pts]
    # Layer 2: flat sash strip in X-Y plane.
    return [(p[0] + 0.048, 1.01 - p[1]) for p in pts]


def write_cloth_sources(export_dir: Path, character: str, preset: str, break_mode: str,
                        layout: str = "default"):
    fc = fixtures.generate_cloth(preset)
    particles = fc["particles"]
    all_tris = [(t[0], t[1], t[2]) for _, t in fc["colored_tris"]]
    crease_edges = {
        (min(h[0], h[1]), max(h[0], h[1]))
        for _, h in fc["colored_hinges"]
        if h[6] & fixtures.CLOTH_PRESSED_CREASE
    }

    garment_defs = [
        ("trousers",  "sim.trousers",  "Trousers", 0, 0.0020, 0.0025),
        ("jacket",    "sim.jacket",    "Jacket",   1, 0.0025, 0.0028),
        ("sash-tail", "sim.sash-tail", "SashTail", 2, 0.0032, 0.0018),
    ]

    tris_by_layer = {0: [], 1: [], 2: []}
    for a, b, c in all_tris:
        tris_by_layer[particles[a]["layer"]].append((a, b, c))

    # Apply requested refusal mutations to simulation topology / attributes.
    extra_nonmanifold_tri = None
    zero_area_target = None
    bad_uv_target = False
    crease_branch_edges = set(crease_edges)
    if break_mode == "cloth_nonmanifold":
        # Pick a guaranteed interior edge of trousers (already shared by 2 triangles) and attach a 3rd triangle
        # whose 3rd vertex shares no existing edges with the interior edge's endpoints!
        edge_cnt = {}
        neighbors = {}
        for a, b, c in tris_by_layer[0]:
            for u, v in ((a, b), (b, c), (c, a)):
                ek = (min(u, v), max(u, v))
                edge_cnt[ek] = edge_cnt.get(ek, 0) + 1
                neighbors.setdefault(u, set()).add(v)
                neighbors.setdefault(v, set()).add(u)
        interior_edge = next(ek for ek, cnt in edge_cnt.items() if cnt == 2)
        u0, v0 = interior_edge
        forbidden = {u0, v0} | neighbors.get(u0, set()) | neighbors.get(v0, set())
        other_v = next(v for t in tris_by_layer[0] for v in t if v not in forbidden)
        extra_nonmanifold_tri = (u0, v0, other_v)
    elif break_mode == "cloth_zero_area":
        # Make triangle 0 strictly collinear (3 distinct vertices, non-zero edges, zero area).
        t0 = tris_by_layer[0][0]
        mid = fixtures.v_scale(fixtures.v_add(particles[t0[0]]["pos"], particles[t0[1]]["pos"]), 0.5)
        zero_area_target = (t0[2], mid)
    elif break_mode == "cloth_bad_uv":
        bad_uv_target = True
    elif break_mode == "cloth_crease_branch":
        # Add a diagonal/transverse interior edge sharing a vertex with an existing crease chain -> degree 3!
        edge_count = {}
        for a, b, c in tris_by_layer[0]:
            for u, v in ((a, b), (b, c), (c, a)):
                ek = (min(u, v), max(u, v))
                edge_count[ek] = edge_count.get(ek, 0) + 1
        crease_verts = {v for e in crease_branch_edges for v in e}
        # Pick an interior non-crease edge incident to a degree-2 crease vertex.
        deg = {}
        for u, v in crease_branch_edges:
            deg[u] = deg.get(u, 0) + 1
            deg[v] = deg.get(v, 0) + 1
        deg2_verts = {v for v, d in deg.items() if d == 2}
        branch_edge = next(
            ek for ek, cnt in edge_count.items()
            if cnt == 2 and ek not in crease_branch_edges and (ek[0] in deg2_verts or ek[1] in deg2_verts)
        )
        crease_branch_edges.add(branch_edge)
    elif break_mode == "cloth_crease_isolated":
        # Add a single isolated pressed crease edge on the jacket (which normally has 0 creases).
        edge_count = {}
        for a, b, c in tris_by_layer[1]:
            for u, v in ((a, b), (b, c), (c, a)):
                ek = (min(u, v), max(u, v))
                edge_count[ek] = edge_count.get(ek, 0) + 1
        iso_edge = next(ek for ek, cnt in edge_count.items() if cnt == 2)
        crease_branch_edges.add(iso_edge)

    # 1. Build <character>-cloth.glb (simulation meshes with _CLOTH_* attributes).
    sim_b = GlbBuilder()
    sim_joints_spec = list(SKELETON_JOINTS)
    if break_mode == "cloth_bad_skeleton":
        sim_joints_spec[2] = ("spine_mismatched", "hips", (0.0, 1.030, 0.0))
        sim_joints_spec[3] = ("chest", "spine_mismatched", (0.0, 1.240, 0.0))
    sim_skin = sim_b.add_skeleton(sim_joints_spec)

    # 2. Build render GLB: <character>.glb (assembled, with clear eyes before clothes) or <character>-clothes.glb.
    ren_b = GlbBuilder()
    ren_skin = ren_b.add_skeleton()
    render_glb_name = f"{character}.glb" if layout in ("assembled", "assembled_cards") else f"{character}-clothes.glb"
    if layout in ("assembled", "assembled_cards"):
        skin_mat = ren_b.add_pbr_material("m.skin-head", (215, 185, 160), masked=False)
        brow_mat = ren_b.add_pbr_material("m.hair-brow", (25, 25, 30), masked=True)
        cornea_mat = ren_b.add_pbr_material("m.eye-cornea", (220, 230, 240), masked=False)
        wet_mat = ren_b.add_pbr_material("m.eye-wet", (210, 225, 235), masked=False)
        tie_mat = ren_b.add_pbr_material("m.hair-tie", (45, 35, 30), masked=False)
        add_torso_prism(ren_b, ren_skin, skin_mat, "Body")
        q_pos, q_idx, q_nrm, q_tan, q_uv, q_j, q_w = make_head_quad(-0.07)
        ren_b.add_mesh_node("Brows", q_pos, q_idx, skin_idx=ren_skin, material_idx=brow_mat,
                            normals=q_nrm, tangents=q_tan, uvs=q_uv, joints=q_j, weights=q_w)
        c_pos, c_idx, c_nrm, c_tan, c_uv, c_j, c_w = make_head_quad(-0.06)
        ren_b.add_mesh_node("EyeCornea", c_pos, c_idx, skin_idx=ren_skin, material_idx=cornea_mat,
                            normals=c_nrm, tangents=c_tan, uvs=c_uv, joints=c_j, weights=c_w)
        w_pos, w_idx, w_nrm, w_tan, w_uv, w_j, w_w = make_head_quad(-0.055)
        ren_b.add_mesh_node("EyeWet", w_pos, w_idx, skin_idx=ren_skin, material_idx=wet_mat,
                            normals=w_nrm, tangents=w_tan, uvs=w_uv, joints=w_j, weights=w_w)
        if layout == "assembled_cards":
            hair_mat = ren_b.add_pbr_material("m.hair-scalp", (25, 25, 30), masked=True)
            hc_pos, hc_idx, hc_nrm, hc_tan, hc_uv, hc_j, hc_w = make_head_quad(-0.08)
            ren_b.add_mesh_node("HairCards", hc_pos, hc_idx, skin_idx=ren_skin, material_idx=hair_mat,
                                normals=hc_nrm, tangents=hc_tan, uvs=hc_uv, joints=hc_j, weights=hc_w)
        t_pos, t_idx, t_nrm, t_tan, t_uv, t_j, t_w = make_head_quad(0.08)
        ren_b.add_mesh_node("HairTie", t_pos, t_idx, skin_idx=ren_skin, material_idx=tie_mat,
                            normals=t_nrm, tangents=t_tan, uvs=t_uv, joints=t_j, weights=t_w)
    cloth_mat = ren_b.add_pbr_material("m.cloth-linen", (50, 72, 115), masked=False)

    expected_render_positions = []
    garment_json = []
    total_hem_verts = 0

    for g_name, sim_name, ren_name, layer, thick, p_mass in garment_defs:
        g_tris = list(tris_by_layer[layer])
        if layer == 0 and extra_nonmanifold_tri is not None:
            g_tris.append(extra_nonmanifold_tri)

        # Build glTF corners for sim.<garment> deduplicated by (cloth_id, uv_q, opp_crease).
        # Map global particle index -> garment-local _CLOTH_ID (0..m-1).
        used_p = sorted({v for t in g_tris for v in t})
        p_to_cid = {p: i for i, p in enumerate(used_p)}

        s_pos, s_uv, s_j, s_w = [], [], [], []
        c_id, c_opp, c_pin, c_maxd, c_bs, c_layer, c_thick = [], [], [], [], [], [], []
        s_idx = []
        corner_cache = {}

        for ti, tri in enumerate(g_tris):
            uvs_tri = grain_uv_for_tri(layer, particles, tri)
            if bad_uv_target and layer == 0 and ti == 0:
                uvs_tri = [(0.5, 0.5), (0.5, 0.5), (0.5, 0.5)]
            # Corner k is opposite edge (tri[(k+1)%3], tri[(k+2)%3]).
            opp_flags = [
                1.0 if (min(tri[1], tri[2]), max(tri[1], tri[2])) in crease_branch_edges else 0.0,
                1.0 if (min(tri[2], tri[0]), max(tri[2], tri[0])) in crease_branch_edges else 0.0,
                1.0 if (min(tri[0], tri[1]), max(tri[0], tri[1])) in crease_branch_edges else 0.0,
            ]
            tri_verts = []
            for k in range(3):
                p_idx = tri[k]
                cid = p_to_cid[p_idx]
                uv = uvs_tri[k]
                oc = opp_flags[k]
                pos = particles[p_idx]["pos"]
                if zero_area_target is not None and p_idx == zero_area_target[0]:
                    pos = zero_area_target[1]
                key = (cid, round(uv[0], 6), round(uv[1], 6), int(oc > 0.5))
                if key not in corner_cache:
                    pt = particles[p_idx]
                    v_out = len(s_pos)
                    corner_cache[key] = v_out
                    s_pos.append(pos)
                    s_uv.append(uv)
                    s_j.append(unpack_joints(pt["joints"]))
                    s_w.append(pt["weights"])
                    c_id.append(float(cid))
                    c_opp.append(oc)
                    c_pin.append(1.0 if pt["inv_m"] == 0.0 else 0.0)
                    c_maxd.append(pt["max_d"])
                    c_bs.append((pt["bs_d"], pt["bs_r"]))
                    c_layer.append(float(pt["layer"]))
                    c_thick.append(pt["thick"])
                tri_verts.append(corner_cache[key])
            s_idx.extend(tri_verts)

        sim_b.add_mesh_node(
            sim_name, s_pos, s_idx, skin_idx=sim_skin,
            uvs=s_uv, joints=s_j, weights=s_w,
            custom_attrs={
                "_CLOTH_ID": ("SCALAR", c_id),
                "_CLOTH_OPPOSITE_CREASE": ("SCALAR", c_opp),
                "_CLOTH_PIN": ("SCALAR", c_pin),
                "_CLOTH_MAX_DIST": ("SCALAR", c_maxd),
                "_CLOTH_BACKSTOP": ("VEC2", c_bs),
                "_CLOTH_LAYER": ("SCALAR", c_layer),
                "_CLOTH_THICKNESS": ("SCALAR", c_thick),
            },
        )

        # Build thickened watertight render mesh for this garment.
        rmesh = build_thickened_render_mesh(particles, tris_by_layer[layer], thick * 0.7)
        if break_mode == "cloth_unbound_render" and layer == 0:
            # Move vertex 0 far away (2.0 m) so no simulation triangle can drive it.
            p0 = rmesh["positions"][0]
            rmesh["positions"][0] = (p0[0] + 2.0, p0[1], p0[2])
        ren_b.add_mesh_node(
            ren_name, rmesh["positions"], rmesh["indices"], skin_idx=ren_skin, material_idx=cloth_mat,
            normals=rmesh["normals"], tangents=rmesh["tangents"], uvs=rmesh["uvs"],
            joints=rmesh["joints"], weights=rmesh["weights"],
        )
        expected_render_positions.extend(rmesh["positions"])
        total_hem_verts += rmesh["hem_count"]

        garment_json.append(dict(
            name=g_name,
            sim_mesh=sim_name,
            render_glb=render_glb_name,
            render_meshes=[ren_name],
            layer=layer,
            particle_mass=p_mass,
            thickness=thick,
            warp_stiffness=600.0,
            weft_stiffness=600.0,
            shear_stiffness=180.0,
            bend_rigidity=7.0e-5,
            crease_rigidity=4.0e-4,
            unilateral_creases=True,
            max_bind_distance=0.05,
            hem_distance=0.01,
        ))

    sim_b.write(export_dir / f"{character}-cloth.glb")
    ren_b.write(export_dir / render_glb_name)

    cloth_doc = dict(
        version=1,
        sim_glb=f"{character}-cloth.glb",
        garments=garment_json,
        layer_contacts=[
            dict(outer_garment="jacket", inner_garment="trousers", clearance=0.004, max_distance=0.08),
            dict(outer_garment="sash-tail", inner_garment="trousers", clearance=0.004, max_distance=0.08),
            dict(outer_garment="sash-tail", inner_garment="jacket", clearance=0.004, max_distance=0.08),
        ],
    )
    (export_dir / f"{character}-cloth.json").write_text(json.dumps(cloth_doc, indent=2) + "\n", encoding="utf-8")

    return dict(
        particles=len(particles),
        triangles=len(all_tris),
        hinges=len(fc["colored_hinges"]),
        pressed_creases=len(crease_edges),
        render_positions=expected_render_positions,
        hem_verts=total_hem_verts,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="Art root directory to generate characters/<name>/export/ in")
    p.add_argument("--character", default="simtest")
    p.add_argument("--guides", type=int, default=300)
    p.add_argument("--guide-points", type=int, default=16)
    p.add_argument("--strands", type=int, default=3000)
    p.add_argument("--strand-points", type=int, default=16)
    p.add_argument("--cloth-preset", choices=("small", "standard", "large"), default="small")
    p.add_argument("--with-proxy", action="store_true")
    p.add_argument("--auto-bind", action="store_true")
    p.add_argument("--layout", choices=("default", "assembled", "assembled_cards", "separate"), default="default")
    p.add_argument("--break", dest="break_mode", default="", choices=(
        "",
        "guide_zero_seg", "guide_nan",
        "strand_zero_seg", "strand_nan",
        "strand_cross_clump", "strand_cross_tie",
        "guide_short_pin",
        "cloth_nonmanifold", "cloth_zero_area", "cloth_bad_uv",
        "cloth_crease_branch", "cloth_crease_isolated",
        "cloth_unbound_render",
        "collider_bad_joint",
        "cloth_bad_skeleton", "groom_bad_skeleton", "groom_moving_tie",
    ))
    args = p.parse_args()

    export_dir = args.out / "characters" / args.character / "export"
    export_dir.mkdir(parents=True, exist_ok=True)

    write_skeleton_and_body(export_dir, args.character, args.layout)
    write_colliders(export_dir, args.character, args.break_mode)
    g_info = write_groom_sources(export_dir, args.character, args.guides, args.guide_points,
                                 args.strands, args.strand_points, args.auto_bind, args.with_proxy,
                                 args.break_mode, args.layout)
    c_info = write_cloth_sources(export_dir, args.character, args.cloth_preset, args.break_mode, args.layout)

    # Write flat key=value summary and raw float32 render positions outside export/ for C++ unit tests.
    lines = [
        f"guides={g_info['guide_count']}",
        f"guide_pts={g_info['guide_pts']}",
        f"strands={g_info['strand_count']}",
        f"strand_pts={g_info['strand_pts']}",
        f"region_crown={g_info['region_counts'].get(FLAG_PINNED_AT_TIE, 0)}",
        f"region_tail={g_info['region_counts'].get(FLAG_BRUSH_TAIL, 0)}",
        f"region_wisp={g_info['region_counts'].get(FLAG_HERO_WISP, 0)}",
        f"particles={c_info['particles']}",
        f"triangles={c_info['triangles']}",
        f"hinges={c_info['hinges']}",
        f"pressed_creases={c_info['pressed_creases']}",
        f"render_verts={len(c_info['render_positions'])}",
        f"hem_verts={c_info['hem_verts']}",
    ]
    (args.out / "expected_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    r_buf = bytearray(len(c_info["render_positions"]) * 12)
    for i, pos in enumerate(c_info["render_positions"]):
        struct.pack_into("<3f", r_buf, i * 12, pos[0], pos[1], pos[2])
    (args.out / "expected_render_verts.bin").write_bytes(r_buf)


if __name__ == "__main__":
    main()
