# Character materials and wind in the hybrid renderer

Milestone 1 and stage 3 of milestone 2 shaded every solid and cut-out surface with one metallic-roughness model and left vertex wind weights unused. That holds up for stone, timber and plaster, but fails on a human character viewed at arm's length and leaves foliage and hanging fabric frozen. Skin turns flat and grey across shadow edges, a clear cornea hides the iris behind an opaque white dome, black hair cards show a plastic highlight with hard rectangular shadows, woven cloth looks glossy or dead, and the court's cedar shadows stand still.

Tatara keeps its single Vulkan 1.3 hybrid lighting path (`docs/adr/0003-vulkan-with-ray-tracing-required.md`), one traced diffuse bounce (`docs/adr/0011-indirect-light-is-one-traced-bounce.md`), and fixed +0.9 EV Khronos PBR Neutral display curve (`docs/adr/0012-one-neutral-display-curve-and-one-exposure.md`). No second renderer, baked lightmap or constant ambient fill is added.

## Surface kinds by contract name

The cooker (`tools/cook/`) assigns each material a generic surface kind and parameter profile from its glTF material name and stores them in the cooked material table. Engine code names no character or game concept (`docs/adr/0001-tatara-is-a-library-the-game-depends-on.md`), and the game is never asked what a material is.

- **`m.skin-`** — subsurface scattering skin (`m.skin-head` uses facial scale; other `m.skin-` uses body scale).
- **`m.eye-`** — ocular surfaces: `m.eye-cornea` (refractive clear dome, IOR 1.376) and `m.eye-wet` (clear tear meniscus, IOR 1.334) are partitioned out of the opaque draw and acceleration structure into a forward optical pass; other `m.eye-` (`m.eye-white`) stays opaque with subtle tissue scattering and iris lens-focusing gain.
- **`m.hair-`** — anisotropic fiber shading (`m.hair-scalp` uses long-fiber parameters; `m.hair-brow` uses broader short-fiber parameters; opaque `m.hair-tie` uses cloth shading).
- **`m.cloth-`** — woven fabric with grazing microfacet sheen, muted dielectric specular and thin backlit transmission. For compatibility with pre-contract frozen yard banners (`m.aizome-cotton`), the cooker also treats `-cotton` double-sided fabrics as thin cloth until those exports are renamed to `m.cloth-`.
- **Everything else (`m.*`)** — ordinary Cook-Torrance GGX.

In cooked mode, negative exact integer codes in the unused `Motion.w` scalar emission slot identify these surface profiles across deferred passes without adding new G-buffer render targets. Uncooked scenes leave `Motion.w` nonnegative and stay bit-compatible with existing checks.

## Skin

Skin uses a hybrid of screen-space diffuse scattering, ray-queried geometric transmission and dual-lobe specular, keeping all three in linear HDR before temporal anti-aliasing:

- **Demodulated separable diffusion.** A `Skin light` pass splits incident diffuse illumination (sun with filtered visibility, reconstructed `indirectAt` irradiance and shadowed local lights) from specular and emission. Two separable 13-tap passes (`Skin X`, and `Skin Y` folded into `Lighting` to keep one writer of `HDR`) convolve diffuse irradiance with a tabulated 1D marginal approximation of Christensen–Burley normalized diffusion (`d = (0.750, 0.216, 0.093)` mm facial, `(1.235, 0.354, 0.146)` mm body; weights `0.127` and `0.245`), gated by skin profile, tangent-plane depth and geometric normal packed octahedrally into skin's unused `Base.a` and `Optics.x`. Multiplying linear albedo after scattering preserves freckles and pores at full sharpness.
- **Ray-queried chord backlighting.** On backlit skin (`G·L < -0.025`), a short ray query along `L` (up to 22 mm) finds the nearest exit through the posed BLAS, validates that it is outward-facing skin belonging to the skinned character (single-actor milestone 2 scope; extensible to multi-actor owner slots in `Motion.w` later), and checks exterior visibility from that exit against the whole scene. Blocked chords (such as thick cheeks or shadowed ears) contribute zero; clear thin chords (ears, fingers) transmit light through an albedo- and anisotropy-fitted planar transport curve matched to Cycles Random Walk.
- **Dual-lobe specular.** A convex mixture of two height-correlated Smith GGX lobes (`0.65` primary + `0.35` broad, `r1 = max(0.26, 0.9 r)`, `r2 = min(1, sqrt(r^2 + 0.24))`) evaluates on the untouched BC5 pore normal with dielectric `F0` matched to `IOR 1.425` and Cycles specular level (`0.03612` facial, `0.03096` body). Skin reuses the existing reflection pass for the narrow lobe (never entering the polished-mirror path) and `indirectAt` for the broad lobe.

## Eyes

- **Opaque globe (`m.eye-white`).** Stays in the G-buffer and opaque BLAS so eyelids and lashes shadow it naturally, using `F0 = 0.0192`, `7.2%` sclera-gated diffusion at `0.56` mm scale (never bleeding across lids or into the dark pupil/iris), and the authored corneal-focus diffuse gain on illuminated lower-iris slopes. Both `scleraMask` (`Base.a`) and `irisFocusMask` (`Optics.x`) are encoded in `surfacePS` because eyeball `metallic` (`0`) and `F0` (`0.0192`) are fixed.
- **Forward optical pass (`m.eye-cornea`, `m.eye-wet`).** Both clear meshes stay in the skinned vertex buffer, while their indices are partitioned after the opaque prefix so neither writes opaque depth nor casts shadows onto the iris. After `Lighting`, a forward graphics pass draws the cornea then the tear meniscus double-sided against read-only reversed-Z depth using fragment-stage `VK_KHR_ray_query`.
- **Render-graph and Vulkan synchronization.** Because the existing render graph forbids multiple writers of `Depth` and `SHADER_READ_ONLY_OPTIMAL` is invalid for a depth attachment, the frame graph adds a read-only `Access::depthRead` state (`VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL`, early/late depth test + shader sampled read, `LOAD`, `STORE_OP_NONE`, depth writes disabled in `Programs::graphics`). `Access::query` and `Access::buffer` add `VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT` so acceleration-structure and posed-geometry writes are visible to fragment ray queries, and batched BLAS refits keep an explicit barrier before the TLAS build.
- **Refraction, reflection, lash stability and bounded consumers.** At close range, the cornea traces a short refracted ray (`T = refract(-V, N, 1/1.376)`, `TMin = 0`, `TMax = 10` mm) directly from the excluded shell into the opaque globe, reusing validated projected `HDR` or reconstructing hidden iris hits, and falling back to Fresnel over-blend at distance. One reflected ray (`sky` without explicit sun on miss) and Tokuyoshi half-vector-filtered direct GGX specular supply the moving catchlight with effective Fresnel gains (`1.43 × F(1.376)` cornea, `1.24 × F(1.334)` meniscus). Transmitted iris light (`O`) is composited into **every** TAA neighborhood and disocclusion tap (not just the center pixel) so refracted history is clamped against refracted colors; unjittered sharp reflection and catchlight (`G`) stay in a separate layer added after TAA before bloom and display without polluting `Resolved` history or triggering display smoothing. To avoid catchlight blinking behind eyelashes, `m.hair-brow` uses deterministic coverage-preserved alpha rather than stochastic per-frame discard. Consumers (`temporalCS`, `bloomCS`, `displayPS`) guard `O`/`G` reads with a CPU-computed conservative eye screen bounding rectangle (`clearBounds`) so non-eye pixels perform zero optical texture reads.

## Hair cards, brows and lashes

- **Reusable fiber BSDF (`engine/shaders/hair.hlsli`).** Exposes `hairLobes(T, V, L, p)`, `hairDirect(T, V, L, p)` and `hairIndirect(T, V, incidentOverPi, ao, p)` taking an explicit root-to-tip unit tangent `T` with no card, UV or geometry assumptions, so future simulated strand rendering reuses the exact same shading code. It implements a far-field Marschner model with Chiang albedo-to-absorption (`sigmaA`), scaled-Bessel normalized longitudinal scattering `M` (`alpha = 3.5°`, lobe shifts `(-2, +1, +4) alpha`), neutral primary `R`, warm double-pass `TRT`, forward-scatter `TT`, and broad ambient multiple scattering from `indirectAt` with no constant floor and no GGX mirror pass.
- **G-buffer and card orientation.** Hair keeps a gently perturbed, face-oriented card normal `Nf` in `Normal.xyz` for `indirectCS` and `reconstructCS`, while packing signed octahedral root-to-tip `T` and derivative angular variance into non-emissive hair's `Emission.rgb` (cleared before lighting). The cooker records each hair chart's root-to-tip flow direction so mirrored/inverted UV bitangents never invert the cuticle tilt shift.
- **Alpha stability, two-hemisphere visibility and soft shadows.** The export contract keeps `MASK` cutoff `0.5`. For scalp hair textures, the cooker builds filtered sub-texel coverage mip chains (keyed in the texture cache by mip policy and quality mode alongside format and PNG hash, and bumping cooked mesh version) and `maskedPS` blends into a deterministic 16-frame scrambled stochastic threshold under minification, paired with hair-aware velocity/composite history handling in `temporalCS` so card edges neither sparkle nor flash against skin. Short facial hair (`m.hair-brow`) stays on deterministic coverage-preserved alpha so lashes over the cornea never blink the catchlight. Hair receivers bypass planar `N·L <= 0` rejection in both `shadowCS` and `localLights` so backlit strands receive their `TT` lobe from the sun and lanterns. In `shadowCS`, ray queries accumulate deterministic fractional transmittance (`vis *= 1 - P * (1 - leak)`) across hair candidates using footprint-filtered coverage and `VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR`, while `filteredSun` uses continuous `4 s (1 - s)` partial-coverage weights.

## Cloth

Woven cloth replaces sharp plastic specular with muted dielectric reflectance (`F0 = 0.0192`) and an Estevez–Kulla Charlie microfacet sheen lobe (`D_Charlie` + Neubelt visibility) evaluated on the full weave normal map, with soft grazing sheen for both direct lights and reconstructed indirect irradiance. Single-layer double-sided cloths (`m.cloth-` / `-cotton` with `doubleSided`) transmit a diffuse backlit fraction (`s.transmission`) when `N·L < 0`. Closed-shell garments (`m.cloth-gi`) remain opaque on thick backed regions and run a short ray-queried thin-edge transmission check (<= 6 mm) on backlit pixels so only free hems, collars and armholes let sunlight through.

## Wind and acceleration structures

- **Shared deterministic wind field (`engine/include/tatara/wind.h`).** One C++/HLSL header defines a band-limited travelling gust field `wind(P, t)` (base direction, strength `S`, two advecting 4 m/s gust waves) driven by a repeatable script/simulation clock with a 6,000-tick (100 s at 60 Hz) exact period. Game code sets direction, strength and origin; scenes that leave strength zero pay zero wind cost and keep all existing frame checks unchanged.
- **Asset-aware response.** Tree branches and sprays pin `_WIND.x` through `0.15` (so trunks stay strictly rigid) with a one-time cook/load Lipschitz weight bound (`0.40 / m`) to keep triangle strain under ~4%, adding low-frequency sway plus pixel-footprint-faded high-frequency needle flutter (`F = smoothstep(0.5, 1.5, featureWidth / mpp)`). Hanging cloths use linear `_WIND.x` with a travelling billow ripple.
- **Per-placement compute deformation and batched BLAS refits.** Near-yard wind-bearing placements (hanging cloths and near shadow-casting cedars; benchmarked at 28 active placements / ~345k–421k triangles and compared against wider near sets and unique-mesh refit on the RTX 4060) get per-placement posed vertex slices, saved `previousPositions` and updatable BLASes refitted in parallel batches with disjoint aligned scratch slices before the single TLAS update. Distant valley foliage stays static in both raster and rays.
- **Motion and needle anti-aliasing.** Wind scenery separates `hasPreviousPositions` from `isCharacterHistory` across `surface.hlsl`, `indirect.hlsli`, `reflection.hlsl`, `lighting.hlsl` and `temporal.hlsl` (encoding `isCharacter` separately from the previous-position base index in `ObjectData`), keeping positive linear depth in `temporalCS` with exact motion vectors so thin needles keep temporal history without 4×4 silhouette rejection. Standard `MASK` foliage textures preserve mip coverage using DirectXTex `ScaleMipMapsAlphaForCoverage` (with mip policy included in the texture cache key) so distant needles do not vanish or crawl.

## Frame placement and budget

Passes run inside the existing render graph, with optional passes omitted whenever a scene lacks that surface kind:

```text
Deform (Skin + Wind) → Instances (Batched BLAS refit + TLAS)
  → Surfaces → Sun shadows / Indirect→Reconstruct / Reflections
  → Skin light → Skin X → Lighting (Skin Y + Hair + Cloth + Ordinary)
  → Clear eyes → Temporal AA → Bloom → Display (+ Clear glint)
```

Target incremental budget on the RTX 4060 (verified across all eight milestone yard runs — close-look and follow × 1920×1080 and 2560×1600 Auto × hours 7.5 and 22 — keeping total frame <= 13.3 ms mean, <= 16.6 ms p99, <= 25 ms max, <= 6 GB VRAM; measured figures are recorded in the milestone 2 materials result and updated once timed):

- Skin SSS, chord backlighting and dual-lobe GGX: `0.5–1.0 ms`, `~32–48 MiB` scratch (omitted on scenes without skin).
- Clear eyes forward optical pass: `<= 0.1 ms` (consumers gated by `clearBounds`), `~32 MiB` optical attachments (omitted on scenes without clear layers).
- Hair BSDF + fractional shadow transmittance: `<= 0.4 ms`, `0 MiB` extra G-buffer.
- Cloth sheen + thin-edge transmission: `<= 0.1 ms`, `0 MiB`.
- Wind deformation + batched BLAS refits (28 near placements): measured directly on RTX 4060; expected `~68–84 MiB` pose+BLAS and bounded within remaining budget, with narrower active caster tier (`20` placements) or unique-mesh/static-shadow fallback measured side-by-side if total frame time exceeds item 27 limits.

## Considered options

- **Pre-integrated skin lookup without screen-space diffusion.** Rejected: cannot soften arbitrary cast shadows from hair, eaves or foliage arriving through the two-ray shadow map.
- **Blurring post-albedo radiance or `sqrt(albedo)` split for skin.** Rejected: blurs fine freckles and pore contrast on close-ups.
- **Fixed-thickness map or inverted front-shadow glow for ears and fingers.** Rejected: leaks false orange glow on thick or occluded cheeks and requires custom art maps outside the glTF contract.
- **Alpha-blended cornea baked into glTF or screen-space-only corneal offset.** Rejected: breaks the export contract's no-BLEND rule, casts cornea shadows unless excluded, and screen-space offsets stretch or leak eyelids at 45°–70° orbit angles.
- **Dedicated deep shadow map or extra G-buffer render target for hair.** Rejected: adds render passes and VRAM when fractional `RayQuery` transmittance and non-emissive `Emission.rgb` packing reuse existing hardware and buffers.
- **Vertex-shader-only wind with static BLAS.** Rejected for near-yard foliage and banners: 5–25 cm sway against a 1.25 mm ray bias produces severe self-shadowing acne, light leaks and frozen bough shadows on the court.
- **Unique-mesh wind BLAS refit shared across all placements.** Rejected as primary: forces identical local sway across every copy of a cedar instead of travelling gusts across the yard; kept as a benchmarked fallback only if per-placement refit exceeds frame budget.
