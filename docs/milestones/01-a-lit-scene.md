# Milestone 1: a lit scene on screen

From the bible (`docs/bible/07-slice.md`): the engine opens a window on Windows and on Linux and shows a ray-traced test scene at 60 frames a second on the RTX 4060. The build, the shader build and the checks all run from one command.

This file is the acceptance list for the milestone and the rubric its judges use. It builds on decision records `docs/adr/0001` to `0007`.

## What must be true

Every item is checked on the running build. An item is done when its check has been run and its output kept.

### Build and checks

1. **One command.** On a clean clone, `python tools/build.py` fetches the pinned dependencies, compiles the shaders, builds everything and runs the unit tests, on Windows with MSVC and on Linux with GCC or Clang. It exits non-zero when any step fails, including a single shader. Our own code compiles without warnings at `/W4` and at `-Wall -Wextra`, with warnings treated as errors.
2. **Pinned dependencies.** Libraries come from vcpkg in manifest mode, with the vcpkg commit and the baseline pinned in the repo. The shader compiler (DXC) comes the same way. `THIRD_PARTY.md` lists every library with its version, licence and source.
3. **Engine and game are separate.** `engine/` builds the static library `tatara` and names no game concept. `game/` builds the executable `horimono`, which links it and holds the test scene.
4. **CI.** `.github/workflows/ci.yml` runs the one command on Windows and on Linux for every push, caches the dependencies so a warm run takes ten minutes or less per job, and uploads a Windows package and a Linux package. A package runs from any folder on a machine with a current graphics driver. `AGENTS.md` names the two jobs as the merge bar.

### Window and device

5. **Window.** `horimono` opens a resizable window, switches to borderless full screen and back with F11, keeps drawing through resize, minimise and restore, and closes cleanly from the window's close button and from Esc.
6. **Device.** It creates a Vulkan 1.3 device with `VK_KHR_acceleration_structure` and `VK_KHR_ray_query`, preferring a discrete card. On a machine without them it prints which are missing and exits non-zero. The selection logic has unit tests that run with no graphics card.
7. **Input.** Keyboard and mouse fly the camera, and so does a gamepad, whether it was connected at start or plugged in later.
8. **No validation messages.** With the Vulkan validation layer on (`--validate`, and always in debug builds), a run from start to exit that includes a resize prints no validation message. A message fails every check that sees one.

### Renderer

9. **Render graph.** Every pass declares what it reads and writes. The graph orders the passes, drops any pass whose output nothing reads, creates the transient images and inserts the layout transitions. Unit tests cover ordering, dropping, a reported cycle and the transitions, and run with no graphics card. `--dump-graph <file>` writes the compiled graph as JSON.
10. **Materials are data.** A material is a row of parameters and texture indices in a table the engine fills. Shaders sample base colour, normal and roughness-metallic textures through that table, and no shader branches on a material's identity. For this milestone the textures are generated in code at start-up, with mipmaps.
11. **Ray-traced light.** Shading is physically based. The sun's shadows, the sky's ambient light and the reflections are each traced with ray queries against acceleration structures. Reflections show the lit and shadowed scene. An object that moves updates the structures every frame, and its shadow and its reflection move with it.
12. **A clean picture.** The frame is rendered in high dynamic range, tone mapped and anti-aliased. With a still camera there is no visible noise or flicker: after 60 frames of settling, two consecutive frames differ by less than 1/255 on average. A moving camera leaves no ghost trails behind objects.
13. **Time of day.** `--time <hours>` and two keys move the sun. The sky changes with it, and the lanterns light at dusk. At night the ground and the objects stay readable: the night capture's average brightness is at least 40/255.

### The test scene

14. **The yard.** A stone-paved training yard about 40 metres across, built in code, that shows each lighting feature and is pleasant to look at:
    - a plaster wall with a dark tiled cap along two sides, and green hills behind it for a horizon;
    - a red lacquer gate of two round pillars and two beams;
    - a rack of at least five spheres that sweep roughness and metalness;
    - a polished steel blade on a stand, and a shallow basin of still water, both showing clear reflections;
    - at least four stone lanterns with warm light inside;
    - a drum that turns slowly, as the moving object;
    - stones, steps and posts to fill the yard.

    It has at least 60 objects, 250,000 triangles and eight materials. Colour follows `docs/bible/08-look-and-sound.md`: saturated the way real places are in good light, never graded toward grey.

### Tools for builders and judges

15. **Debug overlay.** F1 shows an overlay with frames a second, CPU and GPU time for the frame and for each pass, triangle and object counts and graphics memory in use. It has switches for shadows, ambient light, reflections and the noise filter, a time-of-day slider, and views of the intermediate images (base colour, normals, roughness, shadow, ambient, reflection, motion).
16. **Capture mode.** `horimono --capture <png> --frames <n> --size <w>x<h> --camera <name> --time <hours> --timings <json>` renders with no window and no desktop session, with a fixed time step, and writes the last frame and the timings. Two runs of the same command match within the frame check's tolerance. The timings file holds per-frame CPU and GPU time, GPU time per pass, the average, median and 99th percentile, the graphics card and driver, and peak graphics memory.
17. **Frame check.** `python tools/build.py --frame-check` also captures six views at 960 x 540 and compares each to a golden image in `tests/golden/`: the wide view at midday, dusk and night, and close views of the spheres, the basin and the gate. A view passes when its mean absolute difference is at most 2/255 and at most 0.5 percent of its pixels differ by more than 16/255. The command fails with no ray-tracing card, on any validation message, and when the night view is under its brightness floor.
18. **Performance.** `python tools/perf.py` captures 600 frames along a set camera path with every effect on and no frame cap, after 60 warm-up frames, and prints a summary for each run. It makes four runs: 1920 x 1080 and 2560 x 1600, each at midday (hour 12) and at night (hour 22), with `--render-scale auto`. On the RTX 4060 every run must have an average frame time of at most 13.3 ms, a 99th percentile of at most 16.6 ms, and no frame over 25 ms.
19. **Render resolution.** The scene is rendered at a render resolution separate from the window's (`docs/adr/0007`), and the finished picture is scaled to the window with a filter that keeps edges clean. The overlay is drawn at the window's resolution.
    - By default the engine chooses: at most 2,073,600 pixels (what 1920 x 1080 holds) at the window's shape, lowered when the measured GPU frame time runs over the budget and raised again when there is room, never below 60 percent of that size on each axis. On a still view it settles: it does not keep changing.
    - `--render-scale auto` names that default mode, and a window uses it unless told otherwise. `--render-scale <0.5 to 1>` fixes the render size as a fraction of the window's on each axis. `--frame-budget <ms>` sets the budget the default mode holds (13.3 unless given). Capture mode uses `--render-scale 1` unless told otherwise, so the six golden images are unchanged.
    - The overlay shows the render resolution and has a control for the mode and the fixed scale. The timings file records the render size of every frame.
    - Checks: the frame check gains a seventh view, the wide view at 1920 x 1080 with `--render-scale 0.75`, with its own golden image. With `--frame-budget 8 --camera wide` at 1920 x 1080 and hour 22 on the RTX 4060, the average frame time over the last 300 of 600 frames is at most 8.8 ms, and the render size does not change during those frames.

## Out of scope

These belong to later milestones. Work on them now is work taken from the list above.

- Loading models or textures from files, texture compression and streaming.
- Animation, skinning, physics and audio.
- A temporal or vendor upscaler (item 19's scaling is a plain filter), and bounced light beyond what item 11 names.
- World streaming, gameplay, saving, menus and any interface beyond the debug overlay.
- Graphics cards without ray tracing, and platforms other than Windows and Linux desktops.

## Rubric

Two judges score the build, each on their own, before it goes to Zach. Each scored category is out of ten. The build goes to Zach when both judges give every scored category 8 or more.

Two standing rules: vivid, true-to-life colour is correct and is never marked down as too bright, and how good it looks matters more than small faults.

| Category | What the judge does | A 10 looks like |
|---|---|---|
| Look | Studies the six captures and a fly-through at midday, dusk and night. | Light, shadow and reflection read as real. Materials are told apart at a glance. Colour is vivid. Nothing shimmers, crawls or smears. |
| Feel | Flies the camera with mouse and keys, and with a gamepad. | The camera answers at once and moves smoothly, with no hitching on resize or full screen. |
| Performance | Runs `python tools/perf.py` and reads its summary. | Every number in item 18 is met with room to spare. |
| Stability | Runs the checks, resizes, minimises, toggles full screen, unplugs the gamepad, closes and reopens. | No crash, no hang, no validation message, no leak reported at exit. |
| Foundation | Reads the code against the decision records and builds from a clean clone. | One command builds it on both systems. The engine and the game are cleanly apart. The next milestone can build on the render graph and the material table without rewriting them. |
| Promise | Asks whether this picture makes them want to see the hero in it. | Yes, without reservation. |

Not scored at this milestone, because there is nothing to judge yet: Clarity and Sound. Foundation is scored only at engine milestones.
