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
- Material names are stable and say what the surface is: `m.cedar-post`, `m.plaster-white`, `m.roof-tile`.

## Skinned characters

- One skeleton of 128 joints or fewer, with a joint named `root` on the ground under the hips. Movement over the ground is animated on `root`.
- Four weights a vertex at most, normalised.
- A clip file holds the skeleton and one animation, sampled at 30 frames a second. Its name is the clip's name: `walk.glb`, `jump-takeoff.glb`.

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

Characters with simulated hair or cloth export a sibling `<character>.colliders.json` beside `<character>.glb` (`docs/adr/0013-shared-simulation-foundation.md`). Each entry is a linearly tapered capsule bound to a skeleton joint in bind-pose metres:

```json
{
  "capsules": [
    {
      "name": "head",
      "joint": "head",
      "a": [0.0, 1.66, 0.005], "radius_a": 0.094,
      "b": [0.0, 1.62, 0.015], "radius_b": 0.082,
      "layers": ["hair"],
      "friction": 0.30
    }
  ]
}
```

- Joint names must match the character's skeleton. `layers` lists one or both of `"hair"` and `"cloth"`.
- Keep collider counts small (about 6 for head/neck/shoulders, 12 for torso/arms/legs).

## Strand grooms (Draft)

Simulated strand hair exports as `<character>-groom.json` plus binary curve buffers (or a Blender-exported curves container) and an optional `<character>-hair-proxy.glb` (`docs/adr/0014-simulated-strand-hair.md`). The cooker writes a `TGRM` v1 file.

- **Guides:** Up to `3,000` guide curves sampled to `16` points each in head-local metres, naming `root_joint` (typically `head`) and optional `tie_joint` (for low-tied styles). Each guide carries a `clump_id`, region flags (`pinned_at_tie`, `brush_tail`, `hero_wisp`), per-point `inv_mass` (`0` at scalp roots and pinned tie anchors), stiffness frequency, bend compliance and inertial scale.
- **Render strands:** `20,000–50,000` render curves sampled to `16` points each (stored in stratified nested order so LOD prefixes preserve the mix of crown, tail, bangs/tendrils and wisps), carrying `clump_id`, root and tip physical radii in metres (`36–44 μm` root tapering to `10–16 μm` tip), deterministic pigment/roughness/cuticle variation seed, and explicit bindings to 1–3 guide curves from the same clump and tie side.
- **Ray-query proxy (`<character>-hair-proxy.glb`):** Optional custom proxy mesh in head-local metres (target `<= 8,192` triangles: solid tapered core locks plus alpha-MASK silhouette/fringe ribbons). If omitted, the cooker generates the proxy from guide clumps.
- **Card fallback:** Keep the character's skinned hair-card mesh in `<character>.glb` (`m.hair-*` cut-outs); the engine switches to it automatically at distance or when strand hair is disabled.

## Simulated cloth (Draft)

Each simulated garment exports a single-sheet simulation mesh alongside its thickened watertight render mesh inside `<character>-clothes.glb` (`docs/adr/0015-simulated-cloth.md`). The cooker binds them into a `TCLT` v1 file.

- **Naming:** The single-sheet mesh is named `sim.<garment>` (for example `sim.trousers`, `sim.jacket`, `sim.sash-tail`) and is not drawn directly. The matching render mesh keeps its normal name and `m.cloth-*` material.
- **Mesh topology:** Triangles only on `sim.<garment>`, clean manifold edges (every interior edge shared by exactly two triangles after welding by `_CLOTH_ID`) with per-corner UV coordinates aligned to fabric warp (+U) and weft (+V) grain in metres. Pressed knife pleats must have continuous edge chains along both mountain and valley fold lines. Target `~4,500` simulation vertices total across a hero's outfit.
- **Authoring creases cleanly through glTF:** Blender's glTF exporter skips `EDGE` domain attributes, and painting creases on vertices creates false diagonal creases between adjacent crease vertices. Author creases as a Blender `EDGE` boolean attribute before triangulation, triangulate `sim.<garment>`, and export two attributes on the triangulated mesh:
  - `_CLOTH_ID` (POINT integer: unique simulation-particle ID preserved across UV seam splits so the cooker reconstructs exact manifold topology while retaining per-corner grain UVs);
  - `_CLOTH_OPPOSITE_CREASE` (CORNER float/bool: `1.0` on the triangle corner opposite a pressed crease edge, `0.0` otherwise — unambiguously naming the exact opposite edge across glTF round-trips).
- **Painted vertex attributes** (exported with glTF "Attributes" enabled):
  - `_CLOTH_PIN` (float, `0` free to `1` pinned; `>= 0.5` sets `inv_mass = 0` at waists, cuffs, collars and under-sash bands);
  - `_CLOTH_MAX_DIST` (float, metres of allowed travel from the skinned reference);
  - `_CLOTH_BACKSTOP` (vec2: allowed inward travel and backstop sphere radius in metres);
  - `_CLOTH_LAYER` (int/float: `0` innermost garment over skin, `1` middle layer, `2` outermost layer).
- **Skinned fallback:** Both `sim.<garment>` and the render mesh carry valid 4-weight skeleton influences so pinned vertices follow animation cleanly and distant characters fall back to ordinary skinning without a second mesh.
