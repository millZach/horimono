# Render scale keeps one backing allocation (Draft)

*Status: Draft — extends `docs/adr/0007-the-picture-has-its-own-resolution.md`; pending review with verification evidence.*

Decision record 0007 decouples internal render resolution from display resolution so automatic scaling can hold frame time under load. Until now, every render-scale step destroyed and rebuilt the `FrameGraph`, all transient render targets, all double-buffered temporal history images (`History`, `Indirect`, `Shadow history`, `Shadow guide`), and the timestamp query pool. On an RTX 4060, each reallocation stalls the CPU for `4.8–5.9 ms` (`8–10` times per run), pushing frame time spikes past `16.6 ms` and contributing directly to the two failing official night close-look runs (`18.343–18.501 ms` p99 at `1920×1080` and `18.489–18.594 ms` p99 at `2560×1600` against the `16.6 ms` limit).

Tatara allocates render-sized transients and history pairs **once** at the maximum internal resolution for the current display extent and scale mode, and renders each frame into the active top-left corner `[0, renderWidth) × [0, renderHeight)`. A render-scale step changes only uniforms, viewports, scissors, and compute dispatch sizes — zero image allocations, zero descriptor rebuilds, and zero graph recompilations.

## Backing extent and memory cost

- **Automatic scaling:** `Resolution::maximum(output, scale)` caps the backing allocation to the 1080p pixel ceiling (`sqrt(2,073,600 / area)`): `1920×1080` at `1920×1080` output, and `1821×1138` at `2560×1600` output. `Picture` (`rgba8`, `~8 MiB`) is included in the compiled Auto graph so stepping between `100%` and `< 100%` never rebuilds the graph; at `100%`, `Tone map` is a no-op and `Display` draws `displayPass` directly.
- **Fixed scaling:** `Resolution::maximum(output, scale)` returns `max(output, fixedExtent)`, so fixed-scale runs at `scale == 1.0` allocate zero extra bytes and keep the exact pass list (`Picture` omitted when `scale == 1.0`), while fixed-scale runs below `1.0` (e.g. `0.75` or `0.60`) render into the active top-left corner of the `output`-sized backing allocation, exercising the exact same active-corner path as Auto scaling.
- **Memory trade-off below scale 1.0:** Retaining the `~2.07 MP` backing allocation at the lowest Auto step (`60%` linear, `36%` pixel area) keeps roughly `~210 MiB` of render targets that the old path freed and reallocated on each step (`~330 MiB` total render targets vs `~120 MiB` at `60%`). At both `1920×1080` and `2560×1600`, peak graphics memory stays near `~2.1 GiB` against the `6,000 MB` budget. Reallocation occurs only when the display extent, swapchain format, or scale mode changes.

## Rule for all passes (current and future)

Every render pass and shader — including future history-bearing passes such as strand hair — must obey four invariants:

1. **Never query a render target's own extent.** Do not call `Texture.GetDimensions()` on any render-sized transient or history image. Read active extents strictly from uniforms:
   - Current active extent: `frame.size.xy` (reciprocals `frame.size.zw`); half-res `(uint2(frame.size.xy) + 1u) / 2u`; quarter-res `(uint2(frame.size.xy) + 3u) / 4u`.
   - Previous active extent: `frame.prevSize.xy` (reciprocals `frame.prevSize.zw`), and `shadowState.prevSizeJitter.xy` in the shadow resolve pass.
   - Backing allocation extent: `frame.allocSize.xy` (reciprocals `frame.allocSize.zw`) for current-frame targets and `frame.prevAllocSize.xy` (reciprocals `frame.prevAllocSize.zw`) for previous-frame history targets (which differ from `allocSize` on the single frame after a backing-size graph rebuild, such as an Auto/Fixed mode switch above 1080p); half-res `(uint2(extent) + 1u) / 2u`; quarter-res `(uint2(extent) + 3u) / 4u`.
2. **Scale and clamp all sampled coordinates to the active corner.** Normalized `0..1` coordinates address the full backing image, not the active corner. Every bilinear `.SampleLevel` or 2×2 `.Gather*` on a render-sized or history image must map logical UV `u` in `[0, 1]` to pixel coordinates in the active corner, clamp inward by slightly more than half a texel (`0.51` texels whenever `active < alloc` so float32 rounding and 8-bit hardware sub-texel quantization in bilinear/gather taps never touch column `active.x` or row `active.y`), and divide by the backing allocation extent.
3. **Clamp integer loads and bound dispatches.** Integer loads `tex[p]` must clamp `p` to `[0, activeExtent - 1]`. Graphics passes set viewport and scissor to `renderSize` (or a sub-rect clamped to `renderSize`); compute passes dispatch over `renderSize` (or its ceiling half/quarter extent) and early-out outside `activeExtent`.
4. **Readbacks copy only the active corner.** `vkCmdCopyImageToBuffer` copies `imageExtent = renderSize` (or `(renderSize + 1) / 2` for half-res), never the full backing image.

## Sites updated

| Site | Change |
|---|---|
| `engine/shaders/scene.hlsli`, `engine/src/renderer.cpp` (`FrameData`) | Added `prevSize`, `allocSize`, and `prevAllocSize` (`xy` = extent, `zw` = reciprocal) and active-corner UV helpers. |
| `engine/shaders/temporal.hlsl` (`historyColor`, `shrinkHistory`, `temporalCS`) | Replaced `lastFrame.GetDimensions` with `frame.prevSize`; scaled and clamped all `lastFrame` `.SampleLevel`/`.GatherAlpha` to `frame.prevAllocSize` and `hdr.SampleLevel` to `frame.allocSize`. |
| `engine/shaders/reconstruct.hlsl` | Replaced `previousIndirect.GetDimensions` with `(uint2(frame.prevSize.xy) + 1u) / 2u`. |
| `engine/shaders/indirect.hlsli` (`previousLight`) | Replaced `previousIndirect.GetDimensions` with active previous half-res size; scaled and clamped `SampleLevel` UV by previous backing half-res size (`frame.prevAllocSize`). |
| `engine/shaders/display.hlsl` | Scaled and clamped `resolved.SampleLevel` and `bloom.SampleLevel` UVs from active extents into backing `allocSize` and backing quarter-res bloom extent. |
| `engine/shaders/shadow_resolve.hlsl` (lines 268, 287) | Replaced both `previousShadowHistoryMap.GetDimensions` calls with `uint2(shadowState.prevSizeJitter.xy)` (no change to any shadow weight, clamp, or decision). |
| `engine/src/resolution.hpp/.cpp` | Added `Resolution::maximum(output, scale)` returning the backing allocation extent. |
| `engine/src/frame_graph.hpp/.cpp` | Added `finalAccess()`, `setInitialAccess()`, `transients()`, and optional `extraTransientUsage` on `compile()` so history layouts are tracked directly from the compiled plan and every render-sized transient can be poisoned in test captures. |
| `engine/src/renderer.hpp/.cpp` | Separated active `renderSize` from backing `graph->size()`; reallocate only on display/format/max-size/mode change; carry over previous history images, their tracked `Access` states, and `prevAllocSize` across every non-display graph rebuild; keep `Picture` in Auto graphs and skip `Tone map` when `renderSize == outputSize`. |

*(Verified unchanged: `bloom.hlsl` and `scale.hlsl` already use integer loads clamped to `frame.size.xy - 1` and `vkCmdCopyImageToBuffer` already copies `hdrExtent`/`indirectExtent`.)*

## Verification

- Scale 1.0: all existing goldens hold and day/night captures match exact PNG hashes against the pre-change base.
- Fixed scale below 1.0 (`0.75` and `0.60`): pixel-level comparison against the exact-size allocation path across both whole frame and the rightmost 4 columns / bottommost 4 rows.
- Multi-step Auto / scale-change sequence (`scale-change` golden + multi-step script) frame by frame.
- Margin-poison test (`--poison-margin nan` and `--poison-margin magenta`, capture-only): runs before every frame's `FrameGraph::record()` and fills every texel outside the active corner in **every** render-sized transient owned by the compiled `FrameGraph` (`Base`, `Normal`, `Motion`, `Optics`, `Depth`, `Shadow`, `Shadow raw`, `Bounce`, `Reflection`, `Mirror`, `HDR`, `Bloom`, `Picture`, plus `Emission`, `Skin D`, `Skin X`, `Skin sharp`, `Optics trans`, and `Optics glint` when present) and in both current-write and previous-read history images (`Resolved`, `History`, `Indirect`, `Previous indirect`, `Shadow history`, `Previous shadow history`, `Shadow guide`, `Previous shadow guide`). Each poisoned image is left in `VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL` and registered with `FrameGraph::setInitialAccess(name, Access::copyTo)` so the first pass barrier transitions from `TRANSFER_DST_OPTIMAL` rather than `UNDEFINED` (preserving poisoned margins across first use) while active-corner render areas leave margins untouched. Verified byte-identical to unpoisoned `0.75`-scale captures with `--validate` on both `test` and `materials` scenes, and verified to fail when a clamp is removed.
- Mode-switch test (`--switch-scale`): switches Auto -> Fixed 100% -> Auto mid-run at both `1280×720` and `2560×1600` with `--validate`, verifying zero validation errors and output within tolerance of an unswitched run.
- Clean-GPU timings and peak VRAM at `1920×1080` and `2560×1600`, scale `1.0` and `0.60`, plus the eight official yard runs.

## Considered options

- **Background pre-allocation and swap of exact-size images.** Avoids changing shader UV math, but adds async allocation lifecycle complexity, double-peaks VRAM during transitions (`2×` targets alive simultaneously), and still requires descriptor rewrites and graph swaps on every step. Allocating once at the capped maximum extent touches fewer than twenty sites with zero per-step work and deterministic memory usage.
