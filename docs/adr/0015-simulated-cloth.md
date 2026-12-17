# Cloth is simulated on the graphics card as single-sheet XPBD with signed pleats and paired-thickness transfer

Skinned garments move like painted shells when a character sprints, squats, jumps or stands in wind. Tatara adds real-time cloth simulation as an engine feature for layered pleated garments (such as wide pleated trousers, a sleeveless jacket with vented lower panels and a hanging sash tail) inside the same 60 Hz RTX 4060 budget.

## The asset

- **Blender export and cooked format (`TCLT` v1).** Each simulated garment exports a **single-sheet manifold simulation mesh** (`sim.<garment>`, e.g. the cut pattern before solidification) alongside its **thickened watertight render mesh** (`docs/art-export.md`). Because Blender's glTF exporter skips `EDGE` attributes and vertex-painted crease masks invent false diagonal creases across adjacent crease vertices (verified to create 1,904 false creases on a 952-crease fixture), Blender authors creases on edges, triangulates, and exports `_CLOTH_ID` per vertex (to stitch UV seams cleanly while keeping per-corner grain UVs) plus `_CLOTH_OPPOSITE_CREASE` per triangle corner (unambiguously identifying the opposite edge). `tatara-cook` reconstructs manifold connectivity by `_CLOTH_ID`, validates every crease chain and writes `ClothAsset`:
  - **Compatibility & ownership headers:** 64-bit `skeletonKey` (`docs/adr/0013-shared-simulation-foundation.md`) and `ClothSubmeshRange` table naming each garment's render mesh index and vertex slice so `skinCS` skips vertices owned by cloth transfer.
  - **Simulation particle budget:** **`4,544` particles** for a full layered outfit (`2,720` wide pleated trousers with 5 front + 5 back knife pleats per leg, `1,728` vented upper jacket, `96` hanging sash tail), producing `8,720` triangles (`8` graph colors), `12,898` interior dihedral hinges (`960` marked `clothPressedCrease`) and `17,128` paired render-vertex bindings.
  - **`ClothParticle` (80 B, Vulkan 1.3 `std430` aligned):** Bind-pose position, inverse mass (`0` = pinned to skinned pose at waist, cuffs, shoulders and under-sash band), rest normal, max travel distance, backstop distance and radius, half-thickness, one-way layer index (`0` inner trousers, `1` middle jacket, `2` outer sash tail), 16-byte-aligned 4-joint `skinWeights` (offset 48) and packed `skinJoints` (offset 64).
  - **`ClothTriangle` (48 B):** Indices (consistent outward CCW winding), graph-color batch ID, inverse `2×2` rest material-coordinate matrix `Dm^-1` from per-corner grain UVs, rest area and separate warp, weft and shear XPBD compliances.
  - **`ClothHinge` (32 B):** Four vertices `(a, b, c, d)` for adjacent faces `(a, b, c)` and `(b, a, d)`, cooked signed rest dihedral angle `phi_0`, bending compliance, graph-color batch ID and flags (`clothPressedCrease`, `clothUnilateralFold`).
  - **`ClothRenderBinding` (48 B):** Binds paired outer (`thicknessSign = +1`) and lining (`-1`) render vertices to the same simulation triangle (`clothBindTriangle`) or rolled-hem vertices (`0`) to a simulation triangle's local directed boundary edge (`clothBindHemEdge`, with local edge index `0, 1, 2` encoded in `flags` bits `2..3`, requiring no separate boundary-edge array). Stores barycentric coordinates and rest midpoint (`m_0 - B_0`) and half-thickness (`d_0`) offsets expressed in the canonical rest triangle/edge frame `Q_0`.
  - **`ClothProxyContact` (32 B) & `BodyCapsule`s:** Pre-bound one-way overlap proxy entries pushing outer-layer particles outside inner-layer triangles, plus `11–12` linearly tapered body capsules (pelvis, spine, chest, arms, thighs, shins).

## The solver

- **GPU compute XPBD Small Steps (`4×1` Full Colored Gauss-Seidel at `1/240 s`).** Ship one clean solver path first—`4×1` full colored GS—rather than maintaining a second fixed-point damped-Jacobi path whose incident-hinge degree (`10–12` hinges per interior vertex, since each hinge touches 4 vertices) complicates stability tuning for only `0.073 ms` savings. Each 60 Hz tick runs 4 substeps of `1/240 s`, resetting multipliers every substep:
  1. **Prediction:** Pinned particles (`invMass == 0`) follow exact rig-tick skinned joint transforms (`root * skinJoints`); free particles integrate gravity, exponential damping and aerodynamic drag against `WindField` (sampled once per garment region per tick, subtracting particle world velocity).
  2. **Anisotropic membrane strain:** One sweep over `8` graph-colored triangle batches enforcing separate warp, weft and shear XPBD constraints (Müller et al. 2014) so woven cotton/linen holds crisp grain stiffness with natural diagonal drape.
  3. **Signed dihedral hinges:** Evaluates `C_b = wrap(phi - phi_0)` with `phi = atan2(t · (n_c × n_d), n_c · n_d)` and exact translation/rotation-invariant gradients `g_j = -(L / ||N_j||^2) N_j` (`j in {c, d}`), `g_a = -(1 - s_c) g_c - (1 - s_d) g_d`, `g_b = -s_c g_c - s_d g_d` across all graph-colored hinge batches (`16` colors on the test outfit), preserving mountain and valley knife pleats without flat-rest bias.
  4. **Collision, tethers and layering:** Tests free particles against swept linearly tapered body capsules (conservative advancement preserving entry-side contact plane + position-level Coulomb friction), plus barycentric knee/crotch interior samples, painted max-distance spheres and backstop spheres. Layered garments solve strictly inside-out (`body -> layer 0 trousers -> layer 1 jacket -> layer 2 sash tail`) using `ClothProxyContact` one-way separation in overlap zones, reserving predictive vertex-triangle / edge-edge contacts only for specific fold zones if needed.
- **Paired-thickness watertight render transfer:** Executed once per displayed frame (including zero-tick display frames, using `alpha`-interpolated simulation positions) on its exclusively owned `ClothSubmeshRange` vertices: evaluates `r^± = B + Q(m_local ± d_local)` (proper deformed triangle frame `Q`, directed edge frame for rolled hems), preserves `previousPositions` once for motion vectors, recomputes deformed smooth normals and tangents, and feeds Tatara's existing per-frame BLAS refit so cloth shadows and reflections match the simulated silhouette with zero lag.
- **Teleport and CPU reference:** Teleports and animation cuts reset particles and `previousPositions` via `FixedStepDriver`. A deterministic C++ reference solver (already verified against finite-difference hinge gradients, rest-pose reconstruction and rigid-rotation equivariance) runs in CI tests without a GPU.

## Scaling

As distance grows or GPU load nears budget, cloth sheds cost in order:

1. **Substeps:** `4×1` close/follow -> `3×1` mid-distance -> `2×1` far.
2. **Garment layers:** Pin upper-torso jacket panels to skinned pose first, keeping pleated trousers and sash tail live; then blend all garments smoothly (`0.25 s`) back to their skinned render meshes.
3. **Secondary characters:** Non-hero characters stay skinned beyond `10 m` or when total active cloth particles exceed `12,000`.

## The budget (RTX 4060, clean idle GPU)

Cloth cost is resolution-independent (identical at 1080p and 2560 × 1600).

| Configuration (measured in `tools/sim_bench`, clean idle GPU) | Particles | Render verts | Dispatches / tick | Mean | p99 | VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Small preset (`4×1` full colored GS) | 2,340 | 9,360 | 104 | 0.235 ms | 0.236 ms | 2.8 MiB |
| **Standard outfit (`4×1` full colored GS — chosen)** | **4,544** | **17,128** | **104** | **0.242 ms** | **0.252 ms** | **5.2 MiB** |
| Standard outfit (`3×1` full colored GS — mid-LOD) | 4,544 | 17,128 | 78 | 0.183 ms | 0.197 ms | 5.2 MiB |
| Standard outfit (`6×1` full colored GS — high-stress) | 4,544 | 17,128 | 156 | 0.360 ms | 0.368 ms | 5.2 MiB |
| Large outfit (`4×1` full colored GS) | 6,640 | 26,560 | 104 | 0.248 ms | 0.250 ms | 7.6 MiB |
| *Deferred alternative:* Standard (`4×1` hybrid GS+Jacobi) | 4,544 | 17,128 | 64 | 0.169 ms | 0.181 ms | 5.2 MiB |

**Honest scope caveat on the `0.242 ms` measurement:** `tools/sim_bench` measured the core GPU pipeline (anisotropic triangle strain + signed dihedral hinges + discrete projection against 11 cloth capsules + layer margins + triangle-normal paired transfer, `0.003 ms` transfer). It did **not** yet run full swept conservative advancement, dynamic inter-layer `ClothProxyContact` search, rolled-hem edge transfer or deformed tangent reconstruction. Reserving `~0.20–0.25 ms` headroom for those integrated passes gives a realistic full-cloth budget of **`~0.45–0.50 ms` mean** (and `~5.5 MiB` VRAM). Per-frame BLAS refit of cloth vertices (`~0.11 ms`) replaces the existing skinned-cloth BLAS refit already paid by skinned characters (`docs/adr/0009-tatara-plays-clips-with-its-own-runtime.md`), so net incremental cloth cost stays well under `0.50 ms`.

## Rejected

- **Vertex-painted `_CLOTH_CREASE` attribute:** Reproduced on the small fixture to invent 1,904 false diagonal creases atop 952 intended ones; corner-opposite `_CLOTH_OPPOSITE_CREASE` + `_CLOTH_ID` recovers 100% exact crease chains across Blender glTF export.
- **Hybrid GS + fixed-point damped Jacobi as the initial shipping solver:** Interior vertices participate in 10–12 hinges (4 vertices per hinge), making fixed-degree Jacobi tuning fragile while full colored GS already runs in `0.242 ms` with one codepath and straightforward CPU parity (Hybrid remains a documented fallback only if integrated profiling ever needs the `0.073 ms`).
- **Bergou et al. (2006) quadratic isometric bending:** Assumes flat rest curvature and actively pulls sharp knife pleats flat.
- **Opposite-vertex distance bending springs:** Cannot distinguish mountain from valley folds and couples bending stiffness into in-plane membrane stretch.
- **CPU-only cloth solve:** Synthetic C++ material solve exceeded the 1 ms cloth budget before collision or transfer.
- **Single-step multi-iteration PBD:** Needs far more iterations for inextensible cotton/linen and tunnels through moving legs worse than `4×1` Small Steps (`Macklin et al. 2019`).
- **Double-sided / tetrahedral simulated shells or naive vertex-normal extrusion:** Doubles particle count and self-intersects across knife-pleat valleys, whereas single-sheet simulation + paired-thickness transfer keeps outer and lining surfaces parallel.

## Unknowns

- **Integrated cost of swept capsule CA, layer proxies and smooth tangent rebuild:** Bench-measured `0.242 ms` covers discrete capsule contact and triangle normals; full integrated solver could reach `0.45–0.55 ms`. *Experiment:* timestamp swept CA, `ClothProxyContact` pass and deformed vertex-normal/tangent rebuild separately in Stage 2C on the RTX 4060 and verify total cloth `<= 0.50 ms`.
- **Deep squat and high kick knee/crotch clearance:** Tapered capsules plus vertex collision can miss triangle interiors over sharply bent knees. *Experiment:* run deep-squat and jump-landing strips on the real pleated trousers and add barycentric interior collision samples wherever skin pokes through.
- **Overlap separation between vented jacket panels and pleated trousers:** One-sided proxy contacts assume outer panels do not start behind the inner layer. *Experiment:* inspect run-stop and fast torso-twist strips for hip-vent clipping.
- **Through-thickness inversion at extreme pleat compression:** Paired-thickness transfer can invert locally if a simulation triangle folds back near 180°. *Experiment:* run the through-thickness Jacobian check on the deep-squat strip and engage `clothUnilateralFold` angle floors where needed.
