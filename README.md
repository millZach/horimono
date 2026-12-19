# Horimono

A single-player, open-world action game set on a far-future world settled from Japan.

You are a blank-skinned recruit of a warrior order whose power comes from living ink tattooed into the skin. The ink is the last of a lost technology, and it is running out. Draw too hard on a tattoo and it burns into a scar that never heals. One order swears never to pay that price. The other pays it every day.

A horimono is a tattoo. It is also the engraving cut into a sword blade.

## Status

[Milestone 2](docs/milestones/02-arata-in-the-training-yard.md) is in progress. You can walk, run and jump in a cooked scene, orbit the character and inspect the ray-traced lighting. The [game bible](docs/bible/README.md) describes the planned two-hour slice.

**Tatara** is the C++20 and Vulkan engine in `engine/`. The executable in `game/` links it as a static library.

## Run the game

Use a Windows or Linux x64 desktop with a current Vulkan 1.3 driver and a GPU supporting `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, BC textures, non-uniform indexing of runtime texture arrays and `shaderDemoteToHelperInvocation`. The performance target is 1080p on an RTX 4060.

Unpack **horimono-windows.zip** or **horimono-linux.tar.gz** from the Desktop workflow. Keep `shaders/` and `fixtures/` beside `horimono.exe` or `horimono`. Launch the executable from any directory. On Linux use an X11 or Wayland desktop with a recent C++ runtime.

At startup the game looks for `horimono-art/cooked/yard.scene` beside the source checkout or unpacked game folder. Without a cooked yard it opens the bundled movement playground. The private game art is distributed separately.

| Action | Keyboard and mouse | Gamepad |
| --- | --- | --- |
| Move relative to the camera | W A S D to walk | Left stick, from walk to jog |
| Run | Hold Shift | Hold right trigger |
| Jump | Space | South face button |
| Orbit or aim the fly camera | Move the mouse | Right stick |
| Look closely and orbit the face | Hold right mouse button | Hold left trigger |
| Switch between follow and fly | F2 | |
| Fly and strafe | W A S D | Left stick |
| Descend and climb in flight | Q and E | Left and right triggers |
| Fly faster | Hold Shift | Hold right shoulder |
| Move time back and forward | Tap or hold `[` and `]` | |
| Inspect lighting and release the pointer | F1, then F1 to resume mouse look | |
| Toggle borderless fullscreen | F11 | |
| Quit | Esc | |

### Render size

The window starts in **Auto**. It keeps the display's shape and renders up to 2,073,600 pixels. When GPU time stays above 13.3 ms it reduces the scene resolution, down to 60% of that starting width and height. It increases resolution again with sustained headroom. The final image is scaled to the display with a cubic filter. Text stays at native resolution.

Press F1 to see the render size, graphics memory in use, object and triangle counts, and the number and compressed size of cooked textures. Choose **Fixed** to set a percentage of the window from 50% to 100%, or **Auto** to resume tracking GPU time.

Captures default to the requested size. Pass `--render-scale auto` for adaptive resolution or `--render-scale 0.75` for 75% of each axis. A positive `--frame-budget` in milliseconds selects Auto unless a fixed scale is explicitly set.

## Build from source

Install Git, Python 3, CMake 3.24 or later and Ninja. The first build needs network access. The build script checks out the pinned vcpkg revision, bootstraps it, installs the [dependencies](THIRD_PARTY.md) including DXC, compiles HLSL and C++20, cooks the bundled [test assets](tests/assets/) and runs the CPU tests. Building and testing the cooker and loader requires neither a GPU nor Blender.

- On Windows install Visual Studio with Desktop development with C++ and the Windows SDK. A normal terminal works.
- On Linux use GCC or Clang. On Ubuntu 24.04 the build prerequisites are available with `sudo apt install build-essential git python3 cmake ninja-build curl zip unzip tar pkg-config libwayland-dev libxkbcommon-dev libegl-dev libx11-dev libxft-dev libxext-dev libxi-dev`.

From the repository root run the same command on both systems. Use `python3` if that is the name of your Python executable.

```sh
python tools/build.py
```

The release executable is in `build/release/bin/`. The default is four parallel jobs. Use `--jobs N` to change it, `--debug` for `build/debug/bin/` or `--package` for the release archive in `build/`. The **Windows (MSVC)** and **Linux (GCC)** jobs run the build, CPU tests and packaging on every push.

## Cook and load art

The [export contract](docs/art-export.md) describes the GLB assets, scene file and budget file. From the source checkout, with the art checkout beside it, run

```sh
build/release/bin/tatara-cook --jobs 4 ../horimono-art ../horimono-art/cooked
build/release/bin/horimono --art ../horimono-art --scene yard
```

The first path can be the whole art checkout or one scene export folder. In a checkout, the cooker reads `world/<region>/<place>/export/`, `characters/<name>/export/` and `anim/<source>/`. If a place has an assembled `<place>.scene.json`, it takes precedence over group fragments. Models may be in subfolders of the export. The cooker checks budgets, shares repeated meshes, writes BC7 and BC5 mip chains and samples joint poses and separate root movement at 30 Hz. Run it again after an edit. It reuses unchanged meshes, textures and clips. The game reads only the cooked files. Pass the parent of `cooked/` to `--art` and the scene name without an extension to `--scene`. An explicit folder or scene that cannot be loaded reports an error.

The cooker processes models and compresses their textures on four workers by default. Its own `--jobs N` controls the worker count independently of the build. Lower it to save memory. Changing the count leaves the output bytes unchanged. Rerun the cooker after a format change, including the addition of surface emitters. Unchanged BC textures can be reused across mesh revisions.

The yard and playground start at `player-start` with the follow camera. Use `--camera NAME` for an authored view and `--time HOURS` to override the scene's sun hour. Without an animated character the game uses the test figure. A partial clip set reports the missing source filename on startup. The required GLBs are `idle`, `walk`, `jog`, `run`, `start`, `stop`, `turn-left`, `turn-right`, `jump-takeoff`, `jump-air` and `jump-land`.

Use `--scene playground` for the jointed test figure, `--scene fixture` for the original cooked scene or `--scene test` for the procedural [milestone 1](docs/milestones/01-a-lit-scene.md) renderer checks. To regenerate the fixtures with Blender 5.2, run both scripts and rebuild.

```sh
blender -b --factory-startup --python-exit-code 1 -P tools/make_test_assets.py
blender -b -t 1 --factory-startup --python-exit-code 1 -P tools/make_playground.py
```

## Inspect the light

Open the yard at its reference hour or inspect the indirect light alone.

```sh
build/release/bin/horimono --scene yard --camera ref-yard --time 7.5
build/release/bin/horimono --scene yard --view indirect
build/release/bin/horimono --scene yard --camera ref-yard --time 22 --size 1920x1080 --frames 60 --capture build/night.png
```

The scene supplies the reference sun, distance colours and a fixed exposure (default +0.9 stops). The display applies exposure to the HDR picture with bloom, then [Khronos PBR Neutral](docs/adr/0012-one-neutral-display-curve-and-one-exposure.md) and sRGB encoding. Reversed floating-point depth keeps the mountains and orbital ring in view.

[One diffuse bounce](docs/adr/0011-indirect-light-is-one-traced-bounce.md) gathers light from the sky and illuminated surfaces, including in reflections. Look under the roof in **Indirect** to see light from the court without the direct sun. The cooker measures each emissive primitive. The game fades in the paper lanterns and brightens the ring’s windows between 17:30 and 18:30. The lights return to their daytime state between 05:30 and 06:30. The renderer fades between the twelve most important sources as the camera moves. The old `--view ambient` spelling still selects `indirect`.

### Compare with Blender

This optional check needs the art checkout with its yard light setup, Blender 5.2 and Pillow for the comparison. Use a separate output folder for the cards and enclosure.

```sh
blender -b --factory-startup --python-exit-code 1 -P tools/lighting_cards.py -- ../horimono-art build/cards
build/release/bin/tatara-cook build/cards build/cards/cooked
build/release/bin/horimono --art build/cards --scene cards --time 7.5 --size 640x360 --frames 120 --capture build/cards/cards.png
build/release/bin/horimono --art build/cards --scene sky --time 7.5 --size 640x360 --frames 120 --capture build/cards/sky.png
build/release/bin/horimono --art build/cards --scene closed --time 7.5 --size 640x360 --frames 120 --capture build/cards/closed.png
python tools/check_lighting.py build/cards build/cards
```

The script compares a 9 × 9 patch at the centre of each of the six cards with Cycles (8/255 per channel), samples five sky heights (12/255) and checks that every pixel inside the sealed box is black. The shaded cards face open sky and a sunlit floor. Keep their roof and floor in place.

## Replay input

From the repository root, capture a jump at 60 simulation steps per second.

```sh
build/release/bin/horimono --scene playground --script tests/scripts/jump.json --capture build/jump.png --frames 73 --size 960x540 --validate
```

A [script](tests/scripts/) is a JSON array in increasing frame order. Frame zero follows any warm-up. Each entry replaces the held inputs until the next entry. An entry with just a frame number releases everything.

```json
[
  {"frame": 0, "hold": ["W"]},
  {"frame": 36, "hold": ["W", "Space"]},
  {"frame": 38, "hold": ["W"]},
  {"frame": 120, "look": [30, -5]}
]
```

Use `W`, `A`, `S`, `D`, `Shift`, `Space`, `RMB`, `F2`, `Q` and `E` in `hold`. For analog movement use `"move": [right, forward]` with each axis from −1 to 1. The `look` pair applies degrees right and down once on that frame. F2 also acts once. For a fixed view while the character moves, capture the playground with `--camera stride` or `--camera side`.

## Check the renderer

Debug builds, `--validate` and frame checks require `VK_LAYER_KHRONOS_validation`. Install the Vulkan SDK on Windows or `vulkan-validationlayers` on Ubuntu. A validation warning or error fails the run. In a release build, `./horimono --selftest window` also works on machines without the layer.

```sh
python tools/build.py --frame-check
python tools/perf.py
python tools/side_by_side.py --art ../horimono-art
```

- **Frame check** renders eighteen public views without a desktop (seven milestone 1 checks, two fixture checks, four playground checks and five material checks). When cooked private art and `<art>/golden/yard/` are present, it also checks the five reference cameras (`ref-yard`, `ref-face`, `ref-front`, `ref-side`, `ref-back`) and a yard night view (`--time 22`, `--night`) at the same tolerances. Capture new private yard goldens explicitly with `python tools/build.py --write-yard-goldens --art ../horimono-art`. Each frame must match its [reference](tests/golden/) within 2/255 mean absolute RGB error, with at most 0.5% of pixels exceeding 16/255 in any channel. Night must average at least 40/255. Midday frames 60 and 61 must differ by less than 1/255 on average.
- **Render size change** runs within the frame check. A 0.5 ms budget forces Auto from 1920 × 1080 to 1152 × 648 on frame 17 at night. The first frame at that size must be within 1/255 mean absolute RGB error of a capture with 60 more frames of history. The extra frames run as warm-up so the drum and its reflection reach the same pose. Inspect the captures and render sizes in `build/release/frames/`.
- **Performance** measures four uncapped camera paths in Auto at 1920 × 1080 and 2560 × 1600, at noon and 22:00, plus the [walk and jump](tests/scripts/walk-jump.json) through the playground at 07:30. When cooked private art is present it also runs the eight official yard runs ([yard-walk.json](tests/scripts/yard-walk.json) and [yard-close.json](tests/scripts/yard-close.json) at 1920 × 1080 and 2560 × 1600, hours 7.5 and 22; pass `--yard-only` to rerun just those eight). Each warms up for 60 frames with every effect enabled and must meet 13.3 ms mean, 16.6 ms at the 99th percentile, 25 ms maximum and (for the yard) 6 GB peak graphics memory.
- **Budget** is the fifth performance run. It holds the wide camera at 22:00 for 600 frames at 1920 × 1080 with an 8 ms budget. The last 300 frames must average at most 8.8 ms and hold one render size. All runs save their raw timings and last frame in separate folders under `build/perf/`.
- **Side-by-side** (`tools/side_by_side.py`) captures the five reference views defined in [reference_views.json](tools/reference_views.json), pairs each beside its reference crop at full and quarter height, and writes one combined sheet. With no art present it exits cleanly.

Run these examples from the package or build output directory. The first needs a desktop. The second works headless.

```sh
./horimono --scene fixture --selftest window --validate
./horimono --art ../horimono-art --scene yard --strand-hair --selftest hair-sync --validate
./horimono --scene fixture --capture card.png --frames 60 --size 960x540 --camera cutout --timings card.json --dump-graph graph.json
```

Run `--selftest hair-sync --validate` by hand on a ray-tracing GPU with a cooked groom after any change to `Player::update`, `Scene::advance`, or the strand-hair controller (`SceneHairController`) to check 45/90/144 Hz head and `previousHeadTransform()` sync, confirm the GPU strand-root buffer holds a sane value for the drawn frame, and exercise the far-limit card/strand round-trip.

The fixture has `wide` and `cutout` cameras. With `--scene test` choose `wide`, `spheres`, `basin`, `gate`, `blade`, `drum` or `path`. Set `--time` in decimal hours from 0 to 24. Capture advances the scene in fixed 1/60 second steps and holds the chosen hour. The path takes ten seconds and loops. Use `--help` for intermediate views. The graph dump lists live passes, reads, writes, transitions and transient images.

Frame time is elapsed time through GPU completion. CPU time covers preparation, recording and submission. GPU time comes from Vulkan timestamps. The timings JSON includes each frame's `render_width` and `render_height`, per-pass CPU and GPU measurements, the driver and the peak device-local bytes allocated through Vulkan Memory Allocator.

## What is in this repo

Code, tools and design documents, under the [MIT licence](LICENSE).

The game's art (models, textures, animation and audio) is kept in a separate private repository and is not covered by that licence. The public build and its checks use only original test assets and the procedural renderer test.

## How it is built

The code is written by AI coding agents working from the bible, overseen and reviewed, and judged milestone by milestone. [AGENTS.md](AGENTS.md) is the brief those agents read.
