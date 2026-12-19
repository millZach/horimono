# The eye adapts its exposure behind a switch (Draft)

*Status: Draft — amends `docs/adr/0012-one-neutral-display-curve-and-one-exposure.md` behind an explicit opt-in switch (off by default); waiting on the owner's decision on turning it on and the specialist's review of the metering values.*

Decision record 0012 fixed the picture to Khronos PBR Neutral at one exposure (+0.9 stops) so that every frame check is repeatable and a game frame matches a Blender render of the same surface under the same light. That holds in sunlit exteriors, but under deep cover (where more than 90% of pixels fall below 6 of 255) and in shadowed interiors or night scenes, one fixed exposure leaves truly dark regions unreadable while direct morning sun sits near the display shoulder. A human eye adapts across several stops as it moves between sun and deep shade, while still allowing shade to read as shade and night to read as night.

Tatara adds single-exposure eye adaptation using the standard log-luminance histogram method, gated strictly behind a switch that is **off by default**. No local tone mapping and no per-region exposure are used.

## Metering

- **Input:** Linear HDR radiance in `Resolved` after `Temporal AA` and before exposure, bloom, or display mapping, metered on a fixed eighth-resolution grid (`eyeMeterStride = 8`, 32,400 samples at `1920×1080`). Full-resolution metering measured `0.110 ms` at `1920×1080` due to 2D texture tile bandwidth; eighth-resolution striding keeps metered $\overline{\log_2 Y}$ within `0.003` EV of full resolution while cutting the combined pass time to `0.038 ms` (`<= 0.05 ms`). Because metering reads unexposed radiance, there is no closed-loop feedback from adapted exposure back into the meter, so exposure cannot oscillate or pump on a still camera.
- **Luminance and sky/highlight rejection:** A compute pass builds a 256-bin histogram of $\log_2(Y)$ over Rec. 709 luminance $Y = 0.2126 R + 0.7152 G + 0.0722 B$, clamped to `[minLogLum, maxLogLum]`.
  - Pixels with non-finite radiance are ignored.
  - Sky pixels (`depthMap == 0`) carry a small fixed metering weight (`skyWeight = 0.05`, first value) rather than full weight so bright sunlit sky or black night sky cannot drag ground exposure, while tilting straight up into the sky remains continuous with no hard threshold jump.
  - A gentle radial center weight (`1.0` at center tapering to `0.5` at corners) biases metering slightly toward what the player is looking at without acting as a hard spot meter.
  - **Percentile trim:** A single-workgroup reduction discards the darkest `lowPercent` and brightest `highPercent` of weighted histogram mass (first values: bottom 10% and top 10%) and computes the weighted mean $\overline{\log_2 Y}$ across the middle 80%. This keeps pitch-black crevices from dragging exposure up and keeps the sun disc, lantern emitters, bright sky slivers seen from under cover, and sharp specular highlights from dragging exposure down.
- **Anchored target exposure with partial adaptation:** To keep an already approved sunlit reference view unchanged when the switch goes on, and to keep night reading as night and shade reading as shade, target exposure anchors on the scene's authored `baseStops = scene.exposureStops` with partial compensation `adaptStrength` (first value `0.65`):
  $$\text{targetStops} = \operatorname{clamp}\!\bigl(\text{baseStops} + \text{adaptStrength} \cdot (\text{anchorLog2} - \overline{\log_2 Y}),\;\text{baseStops} + \text{minOffsetStops},\;\text{baseStops} + \text{maxOffsetStops}\bigr)$$
  where `anchorLog2` is the metered $\overline{\log_2 Y}$ at which the scene's authored `baseStops` is correct. A scene may supply `"eye_anchor_log2"` in its scene file; when omitted, `anchorLog2` defaults to $\log_2(\text{keyGrey}) - \text{baseStops}$.
- **Highlight protection (evaluated and omitted):** Tested deep under cover looking out into bright sunlight (nearly three stops of lift): the `10%` upper histogram trim, `0.05` sky weight, `0.65` partial adaptation, exposure-normalized bloom, and Khronos PBR Neutral highlight roll-off keep only `1.1%` of pixels at or above `250/255`, leaving sunlit ground, walls, and shadows distinct without clipping to flat white. An extra histogram highlight cap is therefore omitted.

## Range and speeds (first values)

All tuning numbers live as named constants in one engine header, marked as first values to be tuned later during look review:

| Constant | First value | Role |
|---|---:|---|
| `keyGrey` | `0.18` | Fallback mid-grey anchor when a scene omits `eye_anchor_log2` |
| `adaptStrength` | `0.65` | Partial compensation factor so shade still reads as shade and night as night |
| `minLogLum` / `maxLogLum` | `-10.0` / `+4.0` EV | Histogram metering bounds ($\approx 0.001$ to $16.0$ linear) |
| `lowPercent` / `highPercent` | `0.10` / `0.90` | Dark and bright histogram mass trimmed before averaging |
| `skyWeight` | `0.05` | Metering weight of sky pixels (`depthMap == 0`) |
| `minOffsetStops` / `maxOffsetStops` | `-1.5` / `+4.0` stops | Allowed offset around the scene's authored `exposureStops` |
| `tauDarken` | `0.25` s | Exponential time constant when moving to a darker exposure (shade -> sun) |
| `tauBrighten` | `1.20` s | Exponential time constant when moving to a brighter exposure (sun -> shade) |

- **Fixed-step asymmetric smoothing (deterministic):** Each frame updates adapted stops in log space using the engine's fixed simulation step (`dt = 1/60 s` during scripted/fixed-step runs, matching the deterministic wind/animation clock) so repeated runs of the same script with `--eye-adapt` produce byte-for-byte identical frames:
  $$e_t = e_{\text{target}} + (e_{t-1} - e_{\text{target}})\,\exp\!\left(-\frac{\Delta t}{\tau}\right)$$
  with $\tau = \tau_{\text{darken}}$ when $e_{\text{target}} < e_{t-1}$ and $\tau = \tau_{\text{brighten}}$ when $e_{\text{target}} \ge e_{t-1}$. Fast darkening prevents sunlit blowout when stepping out from under cover; slower brightening avoids jarring pops when glancing past a dark post.
- **One shared camera-cut signal:** Tatara computes one camera-cut signal per frame in the renderer (first frame, an explicit camera cut flagged by the game such as a fly-camera toggle or teleport, a time jump `>= 0.125 h`, camera displacement above `5.0 m` in one frame, or view direction turn above `120°` in one frame). That single signal drives both dropping colour temporal history across the whole frame (sky included, preventing pre-cut ghosting in the sky) and snapping eye adaptation immediately to $e_{\text{target}}$ on that same frame before `Display` so a cut, first frame, or teleport never flashes black or white. Toggling a renderer debug setting invalidates temporal colour history without snapping adapted eye exposure; non-lit debug views hold the last lit exposure without metering the debug picture, and any cut or first-frame snap that arrives while held is remembered and applied on the next lit frame.

## Frame placement, cost and zero-cost off path

```text
Temporal AA -> [Eye histogram -> Eye adapt] -> Bloom -> Display (+ Clear glint)
```

- **Applied before Khronos PBR Neutral:** `Eye histogram` and `Eye adapt` run right after `Temporal AA` on the current frame's `Resolved` image and write a 1-element device exposure buffer (`adaptedExposure = exp2(adaptedStops)`, plus the metered $\overline{\log_2 Y}$ and `adaptedStops` for logging and `--timings`). Because they run before `Bloom` and `Display` on the same frame, frame 0 and camera cuts adapt with zero frame lag and no GPU-to-CPU readback stall. `Bloom` evaluates its highlight threshold and clamp on exposure-normalized radiance (`c * (adaptedExposure / baseExposure)`) so a sunlit opening viewed from deep shade cannot produce a multiplied bloom blowout, and `Display` applies `adaptedExposure` to `(resolved + glint)` plus `0.13 * bloom * baseExposure` right before `pbrNeutral()` — the exact slot where `frame.jitter.w` (`baseExposure = exp2(scene.exposureStops)`) already sits. The Khronos PBR Neutral curve itself is unchanged.
- **Budget when on:** Measured cost of `Eye histogram` + `Eye adapt` at `1920×1080` on an RTX 4060 is **`0.0384 ms`** by day (`0.0215 + 0.0171 ms`) and **`0.0383 ms`** at night (`0.0215 + 0.0170 ms`), inside the `<= 0.05 ms` budget.
- **Off by default:** When eye adaptation is off, the two adaptation passes are omitted from the render graph (zero GPU work, identical pass list in `--timings`), and `Bloom` and `Display` take the unmodified fixed-exposure path (`frame.jitter.w`), keeping every existing golden picture bit-identical and frame time unchanged. The renderer still creates the two descriptor bindings (60 and 61), two compute pipelines, and three small buffers (`eyeHistogram`, `eyeExposure`, `eyeExposureReadback`) at startup so switching adaptation on requires no layout rebuild.

## Controls and what a scene may pin

- **CLI switch:** `--eye-adapt` turns adaptation on for the run (off by default).
- **Scene file (`<scene>.scene.json`):** Optional `"eye_adaptation": true` (default `false`) enables adaptation for a place; optional `"eye_anchor_log2": <float>` sets the metered log2 luminance that maps to `exposure_stops` with zero offset; optional `"exposure_range_stops": [min, max]` lets a scene pin or narrow the relative stop range around `exposure_stops` (e.g. `[0, 0]` pins fixed exposure even when enabled, preserving exact calibration scenes). Any scene that omits these fields keeps ADR 0012's fixed `exposure_stops`.

## Verification

- Engine logs and `--timings` print metered $\overline{\log_2 Y}$ and `adaptedStops` when enabled.
- Automated checks assert: (1) exact adapted stops on a known-luminance view, (2) a dark fixture golden with `--eye-adapt` on where exposure offset is nonzero, (3) identical pass list and zero regression when `--eye-adapt` is off, and (4) byte-for-byte repeatability across two scripted `--eye-adapt` runs.

## Considered options

- **CPU readback of downsampled luminance.** Rejected: adds a 1-frame stall or async readback delay, causing a 1-frame black/white flash on camera cuts and first frames.
- **Unanchored `log2(keyGrey) - mean` with full `1.0` compensation.** Rejected: shifts already approved sunlit views whenever the sunlit scene's mean differs from `log2(keyGrey) - baseStops`, and lifts deep shade and night scenes to daytime grey.
- **Unclipped full-frame average luminance.** Rejected: bright sky, sun discs, or bright sunlit slivers seen from under cover dominate the mean and suppress adaptation when looking out from shade.
- **Local tone mapping / per-region exposure.** Rejected: breaks the single neutral display curve contract of ADR 0012 and alters local surface contrast relative to approved reference renders.
- **Metering the tone-mapped or exposed image.** Rejected: creates a closed feedback loop that can oscillate on a still camera.
