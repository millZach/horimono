# Far local-light shadow reach cap (Draft)

*Status: Draft — milestone 2 yard cost measure, not a general shadow rule; waiting on the specialist's review of the reach value.*

## Context

After moving render scale to one backing allocation (`docs/adr/0023-render-scale-uses-one-allocation.md`) and adding conservative view-frustum culling to `Surfaces`, six of the eight official yard performance runs pass `<= 16.6 ms` p99 on an RTX 4060 with zero CPU spikes (`CPU max 0.721 ms`). The remaining two runs — night close-look at `1920×1080` (`17.389 ms` p99, down from `18.501 ms`) and `2560×1600` (`17.487 ms` p99, down from `18.489 ms`) — exceed `16.6 ms` solely on the 9 frames (`f11..f19` of 600) while the camera zooms onto the character before automatic render scale's 16-frame window fires on `f20`.

On those peak frames, `Lighting` takes `5.11 ms` (plus `3.29 ms` in `Reflections` and `0.55 ms` in `Skin light`), of which a single distant emissive source (an emitter many kilometres away, boosted at night) accounts for **`3.76 ms` in `Lighting` + `0.38 ms` in `Reflections`**, while the nearby local lanterns combined cost `~0.50 ms`. Every shaded pixel traces two shadow rays (`reach = distance - radius`, spanning many kilometres) through the full outer-terrain and distant-scenery acceleration structures.

## Decision

For any local light whose distance from the shaded point exceeds `farLocalLightDistance` (`1000.0 m`), cap its shadow-ray reach to `farLocalLightShadowReach` (`500.0 m`), defined in one place (`engine/shaders/light.hlsli`, helper `localLightShadowReach`, shared with `engine/shaders/skin_light.hlsl` and `engine/shaders/eye_optics.hlsl`):

- Local architecture, roofs, walls, characters, trees, and near terrain within `500 m` continue to cast exact two-sample soft shadows from the distant emitter.
- **Explicit limitation:** Terrain or structures farther than `500 m` from a shaded point can no longer hide a `> 1 km` emitter from that point (observable only on distant terrain beyond `500 m`, never inside the playable yard).
- This is a milestone 2 yard cost measure, not a general rule for future open-world vistas; a proper far-emitter shadow mechanism (such as a ray mask or dedicated distant-shadow pass) remains a future design item.

## Clean-GPU verification (`tools/perf.py --yard-only`, RTX 4060, 8/8 PASS)

- `close 1920×1080 22:00` p99: `18.501 ms` (base) -> `17.389 ms` (ADR 0023 alone) -> **`16.357 ms`** (`max 17.168 ms`, **PASS <= 16.6 ms**).
- `close 2560×1600 22:00` p99: `18.489 ms` (base) -> `17.487 ms` (ADR 0023 alone) -> **`16.506 ms`** (`max 17.520 ms`, **PASS <= 16.6 ms**).
- All 6 other official runs (`walk` 1080p/1600p day & night, `close` 1080p/1600p day) remain **PASS** (`p99 13.117–15.157 ms`, `peak 2118.8–2119.2 MiB`).

## Measured alternatives (RTX 4060, clean card, night close-look peak `f14..f19` at `1920×1080` scale 1.0)

| Variant | Peak GPU ms | Delta | Close diff (mean / max / px>0) | Wide night vista diff | Decision |
|---|---:|---:|---|---|---|
| Base (ADR 0023 + frustum cull) | `17.350` | `0.000` | `0 / 0 / 0` | `0 / 0 / 0` | Fails night close p99 (`17.39 / 17.49 ms`) |
| Stop `5%` short of emitter (`0.95 * d`) | `17.345` | `-0.005` | `0 / 0 / 0` | `0 / 0 / 0` | Rejected — cost comes from distant outer-terrain TLAS nodes beyond `500 m`, not only the emitter's own mesh |
| Stop `10%` short of emitter (`0.90 * d`) | `17.344` | `-0.006` | `0 / 0 / 0` | `0 / 0 / 0` | Rejected — same as `5%` short |
| **Cap reach at `500 m` for `d > 1000 m` (`F`)** | **`16.319`** | **`-1.031`** | **`0.0000 / 0 / 0`** | `mean 0.00022`, distant terrain only (`0` playable-area px) | **Adopted for milestone 2** |
| Skip local lights in `Reflections` (`C`) | `~16.44` | `-0.91` | `mean 0.138, p99 2` | `mean 0.021, p99 1` | Rejected — drops local lights from night glossy/wet reflections |
| 1 shadow ray for `d > 1000 m` (`H`) | `~15.15` | `-2.20` | `mean 1.197, p99 18` | `mean 0.06, p99 1` | Rejected — visible shadow noise change |
| 1 shadow ray for all local lights (`B`) | `~14.93` | `-2.42` | `mean 0.625, p99 18` | `mean 0.25, p99 6` | Rejected — degrades soft lantern penumbrae |
| `FORCE_OPAQUE` in `occluded()` (`D`) | `~15.29` | `-2.06` | `mean 1.327, p99 25` | `mean 0.41, p99 10` | Rejected — solidifies alpha-tested foliage shadows |
