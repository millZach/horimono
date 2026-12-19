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
| `m.hair-` | Hair | Anisotropic fiber shading (`hair.hlsli`) and soft fractional-transmission shadows (`m.hair-brow` uses short-fiber parameters; opaque `m.hair-tie` uses cloth shading) |
| `m.cloth-` | Cloth | Soft grazing sheen with no plastic highlight and weave normal preserved; double-sided single-layer sheets and thin garment edges transmit light against the sun |
| Any other `m.` name | Ordinary surface | Standard metallic-roughness shading |

## Skinned characters

- One skeleton of 128 joints or fewer, with a joint named `root` on the ground under the hips. Movement over the ground is animated on `root`.
- Four weights a vertex at most, normalised.
- A clip file holds the skeleton and one animation, sampled at 30 frames a second. Its name is the clip's name: `walk.glb`, `jump-takeoff.glb`.
- If an assembled `<character>.glb` exists in `characters/<character>/export/`, the cooker uses it instead of partial model GLBs in the same folder (mirroring `<place>.scene.json` in place exports), while still checking against `skeleton.glb` when present.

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
- **Lighting (yard comparisons).** Character reference cameras are lit by the yard's own real light at a stated hour — never a studio lamp, keeping ADR 0012's Khronos PBR Neutral curve intact. Each camera carries optional `"hour"` (used when `--time` is not passed), optional `"light_azimuth_degrees"` (angle to the viewer's left from the camera-to-subject axis), and optional `"exposure_stops"` (per-camera exposure override so open-shade character comparisons can lift exposure beside bright look references without changing the yard scene's own `exposure_stops`). Putting `"exposure_stops"` directly on `<character>.cameras.json` (with `--exposure-stops`, `--subject-position`, and `--subject-yaw` CLI flags forwarded from `tools/reference_views.json`) keeps the yard's own exposure untouched while leaving any camera that omits these fields byte-identical to the scene's default exposure (verified by SHA-256 `9987cfc0c1fa951c` with the field absent vs pre-change binary). For milestone 2, `ref-face`, `ref-front`, `ref-side`, and `ref-back` share one open-shade place and light recorded in `tools/reference_views.json`: **`07:30`, standing under the hall eave at `[13.5, 0.7, -20.15]` (with per-view turntable yaws `0°`, `0°`, `-90°`, `180°` so all four cameras view Arata from the open `+Z` court against the neutral shaded hall plaster wall), at `+2.40 EV` (`exposure_stops: 2.4`) on those four cameras only** (`ref-yard` and gameplay remain at the yard's authored `+0.90 EV`). When `"light_azimuth_degrees"` is present and no explicit `--subject-yaw` overrides it, the game stands the character at `player-start` and turns the rig and camera together about `+Y` so the active directional light sits at that angle to the viewed side.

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
