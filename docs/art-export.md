# The art export contract

What Blender hands to the cooker (`docs/adr/0008-art-is-cooked-from-gltf.md`). Art builders export to this, and the cooker fails anything that breaks it. Change it only in a commit that changes the cooker and the exporters together.

## Files

In the art repo, each place or character has an `export/` folder:

| File | Holds |
|---|---|
| `<asset>.glb` | One asset: glTF 2.0 binary with its textures embedded |
| `<scene>.scene.json` | A place: where each asset sits, plus cameras, markers and the sun |
| `<scene>.budget.json` | The triangle and texture limits the cooker enforces for that scene |
| `<clip>.glb` | One animation clip on a character's skeleton, with no mesh |
| `<character>.cameras.json` | *(Draft)* Optional named cameras in a character's local space, with the pose held for each |

## Space and scale

- One unit is one metre. Sizes are real.
- glTF's axes: +Y up, right-handed, a character faces +Z. Blender's exporter converts from Z up when "+Y Up" is on.
- Object scale and rotation are applied before export. An asset's origin is the centre of where it meets the ground.

## Meshes

- Triangles only, with normals, tangents and one UV set.
- Vertex colour (`COLOR_0`) is optional and is a tint: it multiplies the base colour. White changes nothing. Use it for variation no tiling texture can give: damp and dry patches of earth, grime at the foot of a wall, sun-bleached boards.
- Wind is optional and is a custom attribute named `_WIND` with two numbers a vertex: how far it sways (0 none, 1 full) and its phase. Cloth, needles and thin branches use it. Blender's exporter writes it when the mesh has an attribute of that name and "Attributes" is on.
- Repeated pieces share mesh data, so an asset is exported once and placed many times by the scene file.
- **Collision** is separate, simple and convex: mesh objects named `col.<name>` in the same file, 64 triangles or fewer each. They are not drawn.

## Materials and textures

- The glTF metallic-roughness model, with nothing a glTF file cannot carry.
- Three textures per material, PNG, 8 bits a channel, square, a power of two, 2048 at most unless the brief names an asset for 4096:
  - base colour, sRGB, with alpha only for cut-outs;
  - normal, tangent space, glTF's convention (green is up);
  - occlusion in red, roughness in green, metalness in blue, packed in one texture.
- Emissive colour and texture where something gives light, such as a lantern. A strength above 1 is carried by glTF's `KHR_materials_emissive_strength`, in the units Blender's emission strength uses. The cooker makes a light from each emissive surface (`docs/adr/0011-indirect-light-is-one-traced-bounce.md`).
- A material whose name begins `m.lantern-` is a lamp: the game lights it from dusk to dawn and leaves it dark by day. Export it with its night strength.
- **Cut-outs** (needles, hair cards, cloth edges) use alpha mode MASK with a cutoff of 0.5, and are marked double-sided. Alpha blending is not used.
- Material names are stable and say what the surface is: `m.cedar-post`, `m.plaster-white`, `m.roof-tile`. The cooker chooses the engine's shading kind from the material's name prefix (`docs/adr/0020-character-materials-and-wind.md`):

| Prefix or name | Surface kind | Behaviour |
|---|---|---|
| `m.skin-` | Skin | Subsurface scattering, backlit ear/finger transmission, dual-lobe specular (`m.skin-head` uses facial scale; other `m.skin-` uses body scale) |
| `m.eye-` | Eye | `m.eye-cornea` (refractive clear dome) and `m.eye-wet` (clear tear line) render as forward clear layers without casting shadows; other `m.eye-` (`m.eye-white`) is opaque sclera and recessed iris with subtle scattering |
| `m.hair-` | Hair | Anisotropic fiber shading (`hair.hlsli`) and soft fractional-transmission shadows (`m.hair-brow` uses short-fiber parameters; opaque `m.hair-tie` uses cloth shading; `m.hair-brow`, `m.hair-lash`, and `m.hair-tie` are non-card hair materials excluded from hair-card fallback matching) |
| `m.cloth-` | Cloth | Soft grazing sheen with no plastic highlight and weave normal preserved; double-sided single-layer sheets and thin garment edges transmit light against the sun |
| Any other `m.` name | Ordinary surface | Standard metallic-roughness shading |

## Skinned characters

- One skeleton of 128 joints or fewer, with a joint named `root` on the ground under the hips. Movement over the ground is animated on `root`.
- Four weights a vertex at most, normalised.
- A clip file holds the skeleton and one animation, sampled at 30 frames a second. Its name is the clip's name: `walk.glb`, `jump-takeoff.glb`.
- If an assembled `<character>.glb` exists in `characters/<character>/export/`, the cooker loads it plus any separate `.glb` named by `<character>-groom.json`'s `fallback_part` instead of other partial model GLBs in the same folder (mirroring `<place>.scene.json` in place exports), logging each ignored partial `.glb` while still checking against `skeleton.glb` when present. Simulation inputs (`<character>-hair-proxy.glb`, `<character>-cloth.glb`, and any custom `proxy` or `sim_glb` named in simulation JSON) are never loaded as drawn parts and never logged as ignored, whether or not `<character>.glb` exists.

## Character cameras (Draft)

Named views fixed to a character (such as `ref-face`, `ref-front`, `ref-side`, `ref-back`) live beside the character's GLB in `characters/<name>/export/<name>.cameras.json`. The file is optional: a character with no reference views omits it without error. The engine treats it generically as a set of named cameras in a rig's local space.

```json
{
  "poses": {
    "relaxed": {
      "upper_arm.L": { "rotation": [0, 0, 0, 1] }
    },
    "portrait": {
      "head": { "rotation": [0, 0, 0, 1] },
      "eye.L": { "rotation": [0, 0, 0, 1] }
    }
  },
  "cameras": [
    {
      "name": "ref-face",
      "position": [0.0, 1.55, 1.0],
      "rotation": [0.0, 0.0, 0.0, 1.0],
      "vertical_fov_degrees": 24.0,
      "pose": "portrait",
      "hour": 15.5,
      "light_azimuth_degrees": 38.0
    }
  ]
}
```

- **Coordinates.** Camera `position` (metres) and `rotation` (unit `xyzw` quaternion, camera looking along local `-Z` with `+Y` up) are in the rig's glTF space (`+Y` up, character faces `+Z`).
- **Poses.** `"poses"` is an optional map of pose name to joint-local glTF transforms (`translation`, `rotation`, `scale`). Any omitted joint or channel keeps that joint's bind rest transform. A camera without `"pose"` uses the bind rest pose. The cooker validates every joint name against the rig's skeleton and bakes the full pose into `<name>.rig`.
- **Lighting (yard comparisons).** Character reference cameras are lit by the yard's own real light at a stated hour — never a studio lamp, keeping ADR 0012's Khronos PBR Neutral curve intact. Each camera carries optional `"hour"` (used when `--time` is not passed), optional `"light_azimuth_degrees"` (angle to the viewer's left from the camera-to-subject axis), and optional `"exposure_stops"` (per-camera exposure override that leaves the scene's own `exposure_stops` untouched). When `<art>/refs/reference_views.json` exists alongside the private art, `tools/side_by_side.py` (for side-by-side captures using the default views file, not `--light-sheet`) and `tools/build.py` merge its entries by `name` over the public `tools/reference_views.json` (allowing private entries to set `hour`, `exposure_stops`, `subject_position`, and `subject_yaw_degrees` for a place chosen in the private views file, forwarded via `--exposure-stops`, `--subject-position`, and `--subject-yaw`). When that private file is absent, the public file alone is used and the character stands at `player-start` in the scene's own exposure; if `"light_azimuth_degrees"` is present and no explicit `--subject-yaw` overrides it, the game turns the rig and camera together about `+Y` so the active directional light sits at that angle to the viewed side.

## The scene file

```json
{
  "name": "yard",
  "assets": { "hall": "hall.glb", "cedar-post": "cedar-post.glb" },
  "placements": [
    { "asset": "cedar-post", "position": [3.2, 0.0, -1.5], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1] }
  ],
  "cameras": [
    { "name": "ref-yard", "position": [0, 1.6, 0], "rotation": [0, 0, 0, 1], "vertical_fov_degrees": 40.0 }
  ],
  "markers": [
    { "name": "player-start", "position": [0, 0, 0], "rotation": [0, 0, 0, 1] }
  ],
  "sun": { "hour": 7.5, "direction_to_sun": [0.6, 0.45, 0.66] }
}
```

Positions are metres and rotations are quaternions (x, y, z, w), both in glTF's axes. A place the player walks must have a `player-start` marker.

A place's scene file also carries the light its art was checked under (`docs/adr/0012-one-neutral-display-curve-and-one-exposure.md`). These fields are optional, and a scene without them uses the game's own values:

```json
{
  "sun": { "hour": 7.5, "direction_to_sun": [0.6, 0.45, 0.66],
           "color": [1.0, 0.65, 0.4], "strength": 13.2, "angle_degrees": 0.48 },
  "exposure_stops": 0.9,
  "air": { "color": [0.02, 0.103, 0.267], "stops": [[0, 0.0], [850, 0.062], [9500, 0.65]] }
}
```

- `sun.color` and `sun.strength` are Blender's sun colour and strength (watts a square metre: a white matte surface facing a sun of strength 1 gives off 1/π). `angle_degrees` is the sun's width.
- `exposure_stops` is the exposure the place's pictures were approved at.
- `air` is colour by distance: at each distance in metres, that fraction of `color` is mixed into what is seen there, with straight lines between stops.

## The budget file

```json
{ "triangles": 2500000, "texture_megabytes": 2500, "largest_texture": 4096 }
```

`texture_megabytes` counts the cooked, compressed textures with their mip chains.

## Character body colliders (Draft)

Characters with simulated hair or cloth may export a sibling `<character>.colliders.json` inside `characters/<character>/export/` beside their `.glb` files (`docs/adr/0013-shared-simulation-foundation.md`). If absent, both cooked simulation assets receive an empty collider list. If present, every entry is validated against the character's cooked skeleton; any unknown joint name fails the cook.

- **Encoding and space:** UTF-8 JSON. Endpoints `a`, `b` and radii `radius_a`, `radius_b` are in character **bind-pose metres** (glTF axes: +Y up, +Z forward, right-handed), matching `evaluateColliders()` (`root * skinJoints[joint]`).
- **Budget:** Keep collider counts small (about 6 for hair head/neck/shoulders, about 12 for cloth torso/arms/legs).

### Schema (`<character>.colliders.json`)

| Field | Type | Required | Default | Range / Rules |
|---|---|---|---|---|
| `version` | int | no | `1` | Must be `1`. |
| `capsules` | array of objects | yes | — | May be empty `[]`. |
| `capsules[].name` | string | no | `""` | Diagnostic label. |
| `capsules[].joint` | string | yes | — | Exact joint name in the character's skeleton. |
| `capsules[].a` | `[float, float, float]` | yes | — | Bind-pose metres; all components finite. |
| `capsules[].radius_a` | float | yes | — | Metres; finite, `(0.0, 2.0]`. |
| `capsules[].b` | `[float, float, float]` | yes | — | Bind-pose metres; all components finite. May equal `a` for a sphere. |
| `capsules[].radius_b` | float | yes | — | Metres; finite, `(0.0, 2.0]`. When `\|b - a\| > 1e-6`, `\|radius_b - radius_a\| / \|b - a\| < 0.98`; when `\|b - a\| <= 1e-6`, `\|radius_b - radius_a\| <= 1e-5`. |
| `capsules[].layers` | array of strings | yes | — | Non-empty unique subset of `["hair", "cloth"]`. Hair assets keep `"hair"` entries; cloth assets keep `"cloth"` entries. |
| `capsules[].friction` | float | no | `0.35` | Coulomb friction coefficient; finite, `[0.0, 2.0]`. |

### Example (`arata.colliders.json`)

```json
{
  "version": 1,
  "capsules": [
    {
      "name": "head",
      "joint": "head",
      "a": [0.0, 1.655, 0.005],
      "radius_a": 0.094,
      "b": [0.0, 1.615, 0.015],
      "radius_b": 0.082,
      "layers": ["hair", "cloth"],
      "friction": 0.30
    },
    {
      "name": "thigh_l",
      "joint": "thigh.L",
      "a": [0.095, 0.900, 0.000],
      "radius_a": 0.092,
      "b": [0.098, 0.500, 0.005],
      "radius_b": 0.065,
      "layers": ["cloth"],
      "friction": 0.35
    }
  ]
}
```

## Strand grooms (Draft)

Simulated strand hair exports as a JSON descriptor plus a flat little-endian binary curve file inside `characters/<character>/export/`, and an optional ray-query proxy mesh (`docs/adr/0014-simulated-strand-hair.md`). Blender's Python writes both with the standard library (`json`, `struct` / `array`). The cooker writes `<cooked>/<character>.groom` (`TGRM` v1).

### Files

| File | Required | Holds |
|---|---|---|
| `<character>-groom.json` | yes | Groom metadata, joint names, tie region, curve counts, solver falloff and optional proxy/fallback names |
| `<buffer>` (default `<character>-groom.bin`) | yes | Flat little-endian binary curve headers and control points referenced by `buffer` in JSON |
| `<proxy>` (default `<character>-hair-proxy.glb`) | no | Optional custom ray-query proxy mesh in head-local metres (`<= 8,192` triangles). When absent, the cooker builds one from the guide clumps |

### Space, units and rules

- **Space:** All guide points, render strand points, tie coordinates and custom proxy vertices are in **head-local metres** (the bind-pose local frame of `root_joint` using the joint's own bind axes, whichever way they point; for example, on a rig whose `head` bind transform is rotated 180° around Y, local `+Z` points toward the back of the head and local `+X` toward the character's right).
- **Units:** Lengths and radii in metres, frequencies in Hz, angles in degrees, gravity in m/s².
- **Zero-length / non-finite rule:** Every point must be finite and every consecutive segment on every guide and render strand must have length `>= 1e-5` m (`0.01` mm).
- **Tie sides:** Guide and render strand `flags` partition curves into three tie sides: `pinned_at_tie` (bit `0`, value `1`: gathered crown locks anchored to scalp and tie), `brush_tail` (bit `1`, value `2`: tail strands exiting behind the tie), and free/untied (`0` or `hero_wisp` bit `2`, value `4`). Bits `0` and `1` are mutually exclusive. Every render strand must bind exclusively to guides of its own `clump_id` and its own tie side.
- **Doubly-pinned reach:** Any guide with `pinned_at_tie` must have total curve length `>=` the distance between its scalp root and its tie pin (explicit `tie_pin` when bit `3` is set, and `max(0, |tie.position - root| - tie.radius)` when `tie` is given in JSON).
- **Stratified order:** Render strands may be exported in any order; the cooker reorders them into a deterministic nested stratified order so any LOD prefix (e.g. 20k, 35k, 50k) keeps each region within 1% of its share of the whole.
- **Card fallback:** Keep the character's skinned hair-card mesh in a drawable `.glb` (`m.hair-*` cut-outs; regardless of prefix or layout, any `m.hair-` material whose leading word after `m.hair-` is `brow`, `brows`, `lash`, `lashes`, `tie`, or `ties` — such as `m.hair-brow.001` or `m.hair-lash-left` — is never treated as hair cards, while names such as `m.hair-brown`, `m.hair-browncards`, or `m.hair-tied-back` count as hair cards). When an assembled `<character>.glb` cooks with a groom file and no `fallback_part`, if no glTF mesh mixes hair-card and non-hair-card materials and at least one cards-only glTF mesh (all primitives matching `fallback_material_prefix`) sits beside other meshes, the cooker splits those cards-only glTF meshes into one cooked `.mesh` placed **after** the main model's solid, cut-out, and clear meshes in the rig (multiple cards-only glTF meshes of the same kind join into that one hair mesh), and `fallbackMeshIndex` names it; after a split, the cooker refuses if the main model still holds any non-excluded `m.hair-` material that the prefix did not match (rename a non-card material out of `m.hair-` if it should stay drawn under strands). If any glTF mesh mixes hair-card primitives with non-hair-card materials, the cooker does not split and falls back to the unsplit stream-level check below. When there is no groom file, or when cooking separate parts, no split occurs. In every layout, the chosen fallback mesh must hold only hair cards so hiding it never hides a face or brows, hair cards must not appear in both solid and masked meshes or across more than one part when `fallback_part` is omitted, a notice is printed if any non-excluded `m.hair-` or prefix-matching card material sits outside `fallbackMeshIndex` (naming the material and its part, advising to check `fallback_material_prefix` when unmatched or to put the cards in one mesh / rename out of card names when already matched), and a notice is printed if no card mesh is recorded. Exporting hair cards in a separate `fallback_part` `.glb` beside `<character>.glb` places parts in sorted filename order, refuses if `<character>.glb` also holds hair-card materials or if any `m.hair-*` material name (ignoring trailing `.digits` suffixes such as `.001`) appears in both files, prints a notice if a separate `fallback_part` holds any non-hair material (neither `m.hair-` nor matching `fallback_material_prefix`), and accepts `fallback_part` naming `<character>.glb` itself only if its chosen mesh holds only hair cards. Only adding or removing `<character>-groom.json`, or changing `fallback_part` or `fallback_material_prefix`, re-cooks character `.mesh` files (editing curves rebuilds no `.mesh`). Whenever `<character>.rig` changes, the new rig is written to its `.tmp` file first, any previous `<character>.groom` and `<character>.cloth` are removed (failing the cook if removal fails), and the new rig is then renamed into place; removing `<character>-groom.json` or `<character>-cloth.json` removes the stale `.groom` or `.cloth` (failing the cook if removal fails); unreferenced previous `.mesh` files from `<character>.rig` are removed only when this cook wrote a `.groom` or a `.groom` existed before the cook started (with a warning if a mesh cannot be removed, and skipped with a warning if any `.rig` or `.scene` manifest in the cooked folder cannot be read, so characters without a groom keep cached `.mesh` files across quality modes and art updates and shared meshes stay protected).

### JSON schema (`<character>-groom.json`)

| Field | Type | Required | Default | Range / Rules |
|---|---|---|---|---|
| `version` | int | no | `1` | Must be `1`. |
| `buffer` | string | yes | — | Local relative filename of the binary curve file beside this JSON (no `..` or root path). |
| `root_joint` | string | yes | — | Attachment joint name (typically `"head"`). Must exist in the character's skeleton. |
| `tie_joint` | string or `null` | no | `null` | Optional tie joint name. While the strand solver assumes the tie is rigid in `root_joint` (`docs/adr/0014-simulated-strand-hair.md`), `tie_joint` must be `null` or equal to `root_joint`; any other joint is refused. |
| `joints` | array of strings | no | omitted | Optional skeleton joint-name manifest. When present, must match the character's skeleton joint names exactly (order-independent set equality, no duplicates). |
| `fallback_part` | string or `null` | no | `null` | Optional exact, case-sensitive drawable `.glb` filename in this export folder holding the hair-card fallback mesh (empty string `""` is treated as `null`). Loaded alongside `<character>.glb` in sorted filename order when assembled (not a folder path, `skeleton.glb`, or simulation input). In every layout, the chosen mesh must hold only hair cards, hair cards cannot span both solid and masked meshes, and a notice prints any non-excluded `m.hair-` or prefix-matching card material left outside `fallbackMeshIndex`. Beside `<character>.glb`, naming a separate `fallback_part` also refuses if `<character>.glb` holds hair-card materials or shares any `m.hair-*` material name (ignoring trailing `.digits`) with `fallback_part`, and prints a notice for any non-hair material (neither `m.hair-` nor matching `fallback_material_prefix`) in `fallback_part`. When `null` on an assembled `<character>.glb`, cards-only glTF meshes matching `fallback_material_prefix` are split into one cooked hair mesh placed after the main model's meshes whenever no glTF mesh mixes hair cards with other materials (refusing after a split if the main model still holds any non-excluded `m.hair-` material outside the prefix; if any glTF mesh is mixed, no split occurs and the unsplit stream check runs). On separate parts, searches parts unchanged and refuses if more than one part holds hair cards. |
| `fallback_material_prefix` | string or `null` | no | `"m.hair-"` | Material name prefix used to identify hair-card meshes (empty string `""` is treated as `null` and keeps `"m.hair-"`). Regardless of prefix and on both assembled and separate-part exports, `m.hair-` materials whose leading word after `m.hair-` is `brow`, `brows`, `lash`, `lashes`, `tie`, or `ties` are never treated as hair cards. |
| `proxy` | string or `null` | no | `null` | Optional local relative `.glb` filename for a custom ray-query proxy (`<= 8,192` tris, triangles only, opaque or `MASK`, head-local metres). When `null`, uses `<character>-hair-proxy.glb` if present, otherwise builds the proxy from guide clumps. |
| `bind_gravity` | `[float, float, float]` | no | `[0.0, -9.81, 0.0]` | Head-local gravity vector at bind pose (m/s²); all components finite. |
| `frequency_tip_falloff` | float | no | `0.55` | Linear tip reduction for guide global shape frequency: `omega(s) = 2*pi*frequency_hz * (1 - falloff * s)`. Finite, `[0.0, 0.99]`. |
| `tie` | object or `null` | no | `null` | Optional tie ball `{ "position": [x, y, z], "radius": r }` in head-local metres (`radius` optional, default `0.025`, finite `>= 0.0`). Checked against every `pinned_at_tie` guide. |
| `guide_count` | int | yes | — | Number of guide curves; `[1, 16384]` (target `<= 3000`). |
| `guide_points_per_strand` | int | yes | — | Uniform control points per guide; one of `4, 8, 16, 32` (standard `16`). |
| `strand_count` | int | yes | — | Number of render strands; `[0, 200000]` (target `20000–50000`). |
| `strand_points_per_strand` | int | yes | — | Uniform control points per render strand; `[2, 64]` (standard `16`). |

### Binary layout (`<character>-groom.bin`)

All values are little-endian IEEE-754 `float32` (`<f`) or unsigned `uint32` (`<I`). File byte length must equal `24 + guide_count * 40 + guide_count * guide_points_per_strand * 12 + strand_count * 52 + strand_count * strand_points_per_strand * 12`.

1. **Header (24 bytes, `<4s5I>`):**
   - `magic`: ASCII `"TGRS"` (`0x53524754`)
   - `version`: `uint32` = `1`
   - `guide_count`: `uint32` (must match JSON)
   - `guide_points_per_strand`: `uint32` (must match JSON)
   - `strand_count`: `uint32` (must match JSON)
   - `strand_points_per_strand`: `uint32` (must match JSON)
2. **Guide headers (`guide_count` × 40 bytes, `<2I8f>`):**
   - `clump_id` (`uint32`): clump identifier.
   - `flags` (`uint32`): bitmask — `1` `pinned_at_tie`, `2` `brush_tail`, `4` `hero_wisp`, `8` `has_tie_pin` (input-only; stripped from `TGRM`). Unknown bits or `1|2` refused; `8` (`has_tie_pin`) requires `1` (`pinned_at_tie`).
   - `frequency_hz` (`float32`): root global shape frequency in Hz; finite, `[0.0, 100.0]` (typical: crown `7–11`, brush `3.5–8.5`, wisps `3.5–6.5`).
   - `bend_compliance` (`float32`): XPBD curvature compliance `alpha_b`; finite, `>= 0.0` (typical `1.5e-4 .. 4.0e-4`).
   - `inertia_scale` (`float32`): relative head-motion inertia scale `beta`; finite, `[0.0, 1.0]`.
   - `root_radius`, `tip_radius` (`float32`): physical fiber radius in metres; finite, `(0.0, 0.01]` (typical `4.0e-5` root, `1.4e-5` tip). Linearly interpolated along arc length.
   - `tie_pin[3]` (`float32[3]`): explicit head-local tie pin position in metres when `flags & 8` is set, else `[0.0, 0.0, 0.0]`; all finite.
3. **Guide points (`guide_count * guide_points_per_strand` × 12 bytes, `<3f>`):**
   - `x, y, z` (`float32[3]`) in head-local metres, root to tip for each guide in order. Point `0` is always pinned (`invMass = 0`); point `guide_points_per_strand - 1` is also pinned when `flags & 1`.
4. **Render strand headers (`strand_count` × 52 bytes, `<5I5fI2f>`):**
   - `clump_id` (`uint32`): clump identifier matching compatible guides.
   - `flags` (`uint32`): bitmask (`1` `pinned_at_tie`, `2` `brush_tail`, `4` `hero_wisp`). Unknown bits or `1|2` refused.
   - `guides[3]` (`uint32[3]`): optional explicit guide indices in `[0, guide_count)` with unused slots set to `0xFFFFFFFF`. Setting all three to `0xFFFFFFFF` lets the cooker auto-bind to 1 guide (`hero_wisp` or clumps with `< 3` guides) or up to 3 nearest guides in the same clump and tie side.
   - `weights[3]` (`float32[3]`): weights for explicit `guides[3]` (ignored when auto-binding; otherwise finite `>= 0.0`, unused slots `0.0`, positive sum normalized by cooker to `1.0`).
   - `root_radius`, `tip_radius` (`float32`): physical fiber radius in metres; finite, `(0.0, 0.01]` (typical `3.6e-5 .. 4.4e-5` root, `1.0e-5 .. 1.6e-5` tip).
   - `color_seed` (`uint32`): deterministic pigment seed (`0` lets the cooker derive a deterministic hash from strand index).
   - `roughness_shift` (`float32`): additive roughness offset; finite, `[-0.5, 0.5]` (typical `[-0.04, 0.04]`).
   - `cuticle_tilt_degrees` (`float32`): cuticle scale tilt in degrees; finite, `[-15.0, 15.0]` (typical `1.5 .. 2.8`). Converted to radians in `TGRM`.
5. **Render strand points (`strand_count * strand_points_per_strand` × 12 bytes, `<3f>`):**
   - `x, y, z` (`float32[3]`) in head-local metres, root to tip for each render strand in order.

### Example (`arata-groom.json`)

*(Illustrative values for a head joint rotated 180° around Y with no pitch, so local `+Z` points behind the neck while `bind_gravity` stays `[0.0, -9.81, 0.0]`.)*

```json
{
  "version": 1,
  "buffer": "arata-groom.bin",
  "root_joint": "head",
  "tie_joint": "head",
  "fallback_part": "arata-hair.glb",
  "proxy": null,
  "bind_gravity": [0.0, -9.81, 0.0],
  "frequency_tip_falloff": 0.55,
  "tie": {
    "position": [0.0, -0.01, 0.10],
    "radius": 0.02
  },
  "guide_count": 3000,
  "guide_points_per_strand": 16,
  "strand_count": 50000,
  "strand_points_per_strand": 16
}
```

## Simulated cloth (Draft)

Simulated garments export their single-sheet manifold simulation meshes in a dedicated `<character>-cloth.glb` plus a `<character>-cloth.json` descriptor inside `characters/<character>/export/`, referencing the thickened watertight render meshes in the character's drawable `.glb` (`<character>.glb` when an assembled character exists, or a part such as `<character>-clothes.glb` when exporting separate parts without `<character>.glb`) (`docs/adr/0015-simulated-cloth.md`). Keeping simulation meshes in `<character>-cloth.glb` leaves drawable `.glb` files untouched and requires no textures or tangents on simulation meshes. The cooker writes `<cooked>/<character>.cloth` (`TCLT` v1).

### Files

| File | Required | Holds |
|---|---|---|
| `<character>-cloth.json` | yes | Maps each `sim.<garment>` mesh to its render mesh(es), fabric stiffnesses, mass density, thickness and layer contact rules |
| `<sim_glb>` (default `<character>-cloth.glb`) | yes | Single-sheet manifold `sim.<garment>` meshes with skeleton skin and `_CLOTH_*` custom attributes, exported from Blender with `export_attributes=True, export_skins=True, export_yup=True, export_materials='NONE'` |
| `<render_glb>` (`<character>.glb` when assembled, else e.g. `<character>-clothes.glb`) | yes | Normal drawable character `.glb` holding the thickened watertight render meshes (outer shell, lining shell and rolled hems) |

### Simulation mesh contract (`<character>-cloth.glb`)

- **Skeleton:** Must carry one skin matching the character's cooked skeleton (verified by joint names, parents and inverse bind matrices).
- **Mesh naming:** One mesh node per simulated garment named `sim.<garment>` (for example `sim.trousers`, `sim.jacket`, `sim.sash-tail`).
- **Topology:** Triangles only, finite positions, triangle area `>= 1e-8` m², edge length `>= 1e-5` m, consistent outward CCW winding, and strictly manifold after welding by `_CLOTH_ID` (every edge shared by 1 or 2 triangles; edges shared by 3 or more triangles fail the cook). Target `~4,500` welded particles total across a hero's outfit.
- **Grain UVs (`TEXCOORD_0`, required):** Per-corner 2D fabric grain coordinates (`+U` warp, `+V` weft). Every triangle must have non-degenerate UV area (`|du1 * dv2 - du2 * dv1| >= 1e-10`) so its in-plane warp/weft grain frame is well-defined; UV seams are kept split across glTF corners while welded in topology by `_CLOTH_ID`.
- **Skinning (`JOINTS_0`, `WEIGHTS_0`, required):** Four normalized weights per vertex at most, matching the character skeleton.
- **Custom attributes** (Blender's glTF 2.0 exporter skips `EDGE` attributes and writes `INT`, `FLOAT`, and `BOOLEAN` custom attributes as `SCALAR` `FLOAT`, `FLOAT2` as `VEC2` `FLOAT`, and uppercases names starting with `_`):

| Attribute | Blender domain & type | glTF type | Required | Default | Range / Rules |
|---|---|---|---|---|---|
| `_CLOTH_ID` | `POINT`, `INT` (or `FLOAT`) | `SCALAR` | yes | — | Non-negative exact integer `[0, 16777215]`. Split glTF vertices sharing `_CLOTH_ID` inside one `sim.<garment>` weld into one particle and must agree in position within `1e-4` m and in pin/layer values. |
| `_CLOTH_OPPOSITE_CREASE` | `CORNER`, `BOOLEAN` or `FLOAT` | `SCALAR` | no | `0.0` | `>= 0.5` marks the triangle edge opposite that corner as a pressed knife-pleat crease. Author creases as a Blender `EDGE` boolean before triangulation, triangulate, then copy onto opposite triangle corners. Both triangles sharing a creased interior edge must agree; boundary edges cannot be creased; every connected component of pressed creases must be a simple chain or cycle of at least two edges (no vertex with crease degree `> 2`, no isolated single-edge crease). |
| `_CLOTH_PIN` | `POINT`, `FLOAT` | `SCALAR` | no | `0.0` | Finite, `[0.0, 1.0]`. Values `>= 0.5` pin the particle (`invMass = 0`, `maxDistance = 0`). |
| `_CLOTH_MAX_DIST` | `POINT`, `FLOAT` | `SCALAR` | no | garment `default_max_distance` | Maximum travel distance from the skinned reference in metres (`0.0` disables tether on free particles, `0.0` on pinned particles); finite, `>= 0.0`. |
| `_CLOTH_BACKSTOP` | `POINT`, `FLOAT2` | `VEC2` | no | `[0.0, 0.0]` | `[backstop_distance, backstop_radius]` in metres; both finite, `backstop_radius >= 0.0` (`0.0` disables backstop). |
| `_CLOTH_LAYER` | `POINT`, `INT` (or `FLOAT`) | `SCALAR` | no | garment `layer` | Non-negative exact integer `[0, 15]` (`0` innermost over skin, increasing outward). |
| `_CLOTH_THICKNESS` | `POINT`, `FLOAT` | `SCALAR` | no | garment `thickness` | Half-thickness + collision margin in metres; finite, `(0.0, 0.05]`. |

### JSON schema (`<character>-cloth.json`)

| Field | Type | Required | Default | Range / Rules |
|---|---|---|---|---|
| `version` | int | no | `1` | Must be `1`. |
| `sim_glb` | string | yes | — | Local relative filename of the simulation-mesh GLB beside this JSON (e.g. `"arata-cloth.glb"`). |
| `garments` | array of objects | yes | — | Non-empty list of simulated garments. |
| `garments[].name` | string | no | `sim_mesh` | Unique garment name used by `layer_contacts` and diagnostics. |
| `garments[].sim_mesh` | string | yes | — | Node or mesh name inside `sim_glb`; must start with `"sim."`. |
| `garments[].render_glb` | string | yes | — | Drawable `.glb` filename in the same character export folder holding the render mesh(es) (when an assembled `<character>.glb` exists, must name a cooked character part — normally `<character>.glb`, or a groom's `fallback_part` — because other partial `.glb`s are ignored). |
| `garments[].render_meshes` | array of strings | yes | — | Non-empty list of node or mesh names in `render_glb` driven by this garment. No two garments may claim overlapping render vertices. |
| `garments[].layer` | int | no | `0` | Default one-way contact layer `[0, 15]` (`0` inner, increasing outward). |
| `garments[].area_density_kg_m2` | float | no | `0.24` | Fabric areal mass density in kg/m² used for barycentric vertex masses; finite, `> 0.0`. |
| `garments[].particle_mass` | float | no | `0.0` | Optional uniform particle mass override in kg (`0.0` uses `area_density_kg_m2`); finite, `>= 0.0`. |
| `garments[].thickness` | float | no | `0.0020` | Default particle half-thickness + collision margin in metres; finite, `(0.0, 0.05]`. |
| `garments[].warp_stiffness` | float | no | `600.0` | Warp membrane stiffness (N/m); cooked `warpCompliance = 1 / (restArea * warp_stiffness)`. Finite, `> 0.0`. |
| `garments[].weft_stiffness` | float | no | `600.0` | Weft membrane stiffness (N/m); cooked `weftCompliance = 1 / (restArea * weft_stiffness)`. Finite, `> 0.0`. |
| `garments[].shear_stiffness` | float | no | `180.0` | Shear membrane stiffness (N/m); cooked `shearCompliance = 1 / (restArea * shear_stiffness)`. Finite, `> 0.0`. |
| `garments[].bend_rigidity` | float | no | `7.0e-5` | Ordinary dihedral hinge bending rigidity (N·m); finite, `> 0.0`. |
| `garments[].crease_rigidity` | float | no | `4.0e-4` | Pressed knife-pleat dihedral hinge rigidity (N·m); finite, `> 0.0`. |
| `garments[].unilateral_creases` | bool | no | `true` | When `true`, sets `clothUnilateralFold` on pressed-crease hinges. |
| `garments[].max_bind_distance` | float | no | `0.05` | Maximum distance (metres) from a render vertex to its driving simulation triangle; any render vertex farther away fails the cook. Finite, `> 0.0`. |
| `garments[].hem_distance` | float | no | `0.01` | Maximum distance (metres) from a simulation boundary edge for classifying rolled-hem rim vertices (`clothBindHemEdge`). Finite, `>= 0.0`. |
| `garments[].default_max_distance` | float | no | `0.05` | Default `maxDistance` (metres) for free particles when `_CLOTH_MAX_DIST` is omitted. Finite, `>= 0.0`. |
| `layer_contacts` | array of objects | no | auto | Optional explicit list of one-way outer-over-inner contact pairs. When omitted, the cooker generates contacts for every garment pair with `outer.layer > inner.layer` (`clearance = 0.004`, `max_distance = 0.05`). |
| `layer_contacts[].outer_garment` | string | yes | — | Name of the outer garment (`outer.layer > inner.layer`). |
| `layer_contacts[].inner_garment` | string | yes | — | Name of the inner garment. |
| `layer_contacts[].clearance` | float | no | `0.004` | Minimum outward separation along the inner triangle normal in metres; finite, `>= 0.0`. |
| `layer_contacts[].max_distance` | float | no | `0.05` | Overlap-zone search radius in metres; finite, `> 0.0`. |

### Example (`arata-cloth.json`)

```json
{
  "version": 1,
  "sim_glb": "arata-cloth.glb",
  "garments": [
    {
      "name": "trousers",
      "sim_mesh": "sim.trousers",
      "render_glb": "arata.glb",
      "render_meshes": ["Trousers"],
      "layer": 0,
      "area_density_kg_m2": 0.24,
      "thickness": 0.0020,
      "warp_stiffness": 600.0,
      "weft_stiffness": 600.0,
      "shear_stiffness": 180.0,
      "bend_rigidity": 7.0e-5,
      "crease_rigidity": 4.0e-4,
      "unilateral_creases": true,
      "max_bind_distance": 0.05,
      "hem_distance": 0.01
    },
    {
      "name": "sash-tail",
      "sim_mesh": "sim.sash-tail",
      "render_glb": "arata.glb",
      "render_meshes": ["SashTail"],
      "layer": 2,
      "thickness": 0.0032
    }
  ],
  "layer_contacts": [
    {
      "outer_garment": "sash-tail",
      "inner_garment": "trousers",
      "clearance": 0.004,
      "max_distance": 0.05
    }
  ]
}
```
