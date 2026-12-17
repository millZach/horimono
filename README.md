# Horimono

A single-player, open-world action game set on a far-future world settled from Japan.

You are a blank-skinned recruit of a warrior order whose power comes from living ink tattooed into the skin. The ink is the last of a lost technology, and it is running out. Draw too hard on a tattoo and it burns into a scar that never heals. One order swears never to pay that price. The other pays it every day.

A horimono is a tattoo. It is also the engraving cut into a sword blade.

## Status

[Milestone 1](docs/milestones/01-a-lit-scene.md) opens on a training yard. Fly around it, change the hour and inspect the ray-traced lighting. The game generates the scene and textures at startup. The [game bible](docs/bible/README.md) describes the planned two-hour slice.

**Tatara** is the C++20 and Vulkan engine in `engine/`. The executable in `game/` links it as a static library.

![The midday frame from the automated check](tests/golden/wide.png)

## Run the yard

Use a Windows or Linux x64 desktop with a current Vulkan 1.3 driver and a GPU supporting `VK_KHR_acceleration_structure` and `VK_KHR_ray_query`. The performance target is 1080p on an RTX 4060.

Unpack **horimono-windows.zip** or **horimono-linux.tar.gz** from the Desktop workflow. Keep `shaders/` beside `horimono.exe` or `horimono`. Launch the executable from any directory. On Linux use an X11 or Wayland desktop with a recent C++ runtime.

| Action | Keyboard and mouse | Gamepad |
| --- | --- | --- |
| Fly and strafe | W A S D | Left stick |
| Look | Move the mouse | Right stick |
| Descend and climb | Q and E | Left and right triggers |
| Fly faster | Hold Shift | Hold right shoulder |
| Move time back and forward | Tap or hold `[` and `]` | |
| Inspect lighting and release the pointer | F1, then F1 to resume mouse look | |
| Toggle borderless fullscreen | F11 | |
| Quit | Esc | |

### Render size

The window starts in **Auto**. It keeps the display's shape and renders up to 2,073,600 pixels. When GPU time stays above 14 ms it reduces the scene resolution, down to 60% of that starting width and height. It increases resolution again with sustained headroom. The final image is scaled to the display with a cubic filter. Text stays at native resolution.

Press F1 to see the render size. Choose **Fixed** to set a percentage of the window from 50% to 100%, or **Auto** to resume tracking GPU time.

Captures default to the requested size. Pass `--render-scale auto` for adaptive resolution or `--render-scale 0.75` for 75% of each axis. A positive `--frame-budget` in milliseconds selects Auto unless a fixed scale is explicitly set.

## Build from source

Install Git, Python 3, CMake 3.24 or later and Ninja. The first build needs network access. The build script checks out the pinned vcpkg revision, bootstraps it, installs the [dependencies](THIRD_PARTY.md) including DXC, compiles HLSL and C++20, and runs the CPU tests.

- On Windows install Visual Studio with Desktop development with C++ and the Windows SDK. A normal terminal works.
- On Linux use GCC or Clang. On Ubuntu 24.04 the build prerequisites are available with `sudo apt install build-essential git python3 cmake ninja-build curl zip unzip tar pkg-config libwayland-dev libxkbcommon-dev libegl-dev libx11-dev libxft-dev libxext-dev libxi-dev`.

From the repository root run the same command on both systems. Use `python3` if that is the name of your Python executable.

```sh
python tools/build.py
```

The release executable is in `build/release/bin/`. The default is four parallel jobs. Use `--jobs N` to change it, `--debug` for `build/debug/bin/` or `--package` for the release archive in `build/`. The **Windows (MSVC)** and **Linux (GCC)** jobs run the build, CPU tests and packaging on every push.

## Check the renderer

Debug builds, `--validate` and frame checks require `VK_LAYER_KHRONOS_validation`. Install the Vulkan SDK on Windows or `vulkan-validationlayers` on Ubuntu. A validation warning or error fails the run. In a release build, `./horimono --selftest window` also works on machines without the layer.

```sh
python tools/build.py --frame-check
python tools/perf.py
```

- **Frame check** renders six views at 960 × 540 and a seventh at 1440 × 810 scaled to 1920 × 1080 without a desktop. Each frame must match its [reference](tests/golden/) within 2/255 mean absolute RGB error, with at most 0.5% of pixels exceeding 16/255 in any channel. Night must average at least 40/255. Midday frames 60 and 61 must differ by less than 1/255 on average.
- **Render size change** runs within the frame check. A 0.5 ms budget forces Auto from 1920 × 1080 to 1152 × 648 on frame 17 at night. The first frame at that size must be within 1/255 mean absolute RGB error of a capture with 60 more frames of history. The extra frames run as warm-up so the drum and its reflection reach the same pose. Inspect the captures and render sizes in `build/release/frames/`.
- **Performance** measures four uncapped camera paths in Auto at 1920 × 1080 and 2560 × 1600, at noon and 22:00. Each warms up for 60 frames and measures 600 frames with every effect enabled. Each must meet 13.3 ms mean, 16.6 ms at the 99th percentile and 25 ms maximum.
- **Budget** is the fifth performance run. It holds the wide camera at 22:00 for 600 frames at 1920 × 1080 with an 8 ms budget. The last 300 frames must average at most 8.8 ms and hold one render size. All five runs save their raw timings and last frame in separate folders under `build/perf/`.

Run these examples from the package or build output directory. The first needs a desktop. The second works headless.

```sh
./horimono --selftest window --validate
./horimono --capture yard.png --frames 60 --size 960x540 --camera wide --time 17.9 --timings yard.json --dump-graph graph.json
```

Choose `wide`, `spheres`, `basin`, `gate`, `blade`, `drum` or `path`. Set `--time` in decimal hours from 0 to 24. Capture advances the scene in fixed 1/60 second steps and holds the chosen hour. The path takes ten seconds and loops. Use `--help` for intermediate views. The graph dump lists live passes, reads, writes, transitions and transient images.

Frame time is elapsed time through GPU completion. CPU time covers preparation, recording and submission. GPU time comes from Vulkan timestamps. The timings JSON includes each frame's `render_width` and `render_height`, per-pass CPU and GPU measurements, the driver and the peak device-local bytes allocated through Vulkan Memory Allocator.

## What is in this repo

Code, tools and design documents, under the [MIT licence](LICENSE).

The game's art (models, textures, animation and audio) is kept in a separate private repository and is not covered by that licence. This build and its checks use only the public procedural scene.

## How it is built

The code is written by AI coding agents working from the bible, overseen and reviewed, and judged milestone by milestone. [AGENTS.md](AGENTS.md) is the brief those agents read.
