# Horimono

Horimono is a single-player, open-world action game: far-future samurai whose power comes from living ink tattooed into the skin. It runs on Tatara, a C++20 and Vulkan engine built in this repo. The design is finished and milestone 1, the engine's first lit scene, is merged. The current target is milestone 2 of the first slice: `docs/milestones/02-arata-in-the-training-yard.md`.

Gemini 4 Neon agents write the engine and game code and consult Astra 6.3 on the difficult ideas behind it. Astra 6.3 builders make the art. Claude oversees and reviews. Zach, the owner, plays each milestone build before the next one starts.

## Expensive to get wrong

- **This repo is public and the art is private.** Models, textures, animation clips, audio, and anything taken from Mixamo or another licensed source go in the private art repo, checked out beside this one as `../horimono-art`. This repo holds code, tools, docs and small placeholder assets that are ours to publish. It builds and passes its checks with the placeholders alone.
- **Settled design is Zach's.** In `docs/bible/`, a section marked Settled changes only on his word. A section marked Draft can be revised: say which in the pull request.
- **Zach views real art only.** A test scene, placeholder geometry or a tech demo is checked by the overseer and is never sent to him. Art is built from the look references in the art repo's `refs/`, which every art and scene brief names by path, and it is judged beside them. Nobody invents a palette.
- **What Zach sees or plays goes to him before it is built.** Engine-level choices (libraries, renderer design, physics, file formats) are the overseer's: each gets a decision record in `docs/adr/` before anything is built on it.
- **Tatara is a library that the game depends on.** Engine code lives in `engine/` and names no game concept. Game code lives in `game/`.
- **Every outside asset and library is logged** with its source and licence, in the repo where it lands.
- **Machine names, addresses and account details stay out of this repo.** They belong in the private art repo or in local notes.

## Read first

- `docs/bible/README.md`: the pitch, the five pillars and the glossary. Use the glossary's words in code, issues and tests.
- The bible file for your area:
  - `05-systems.md` and `06-combat.md` for anything the player does;
  - `07-slice.md` for the current target, its missions and its six milestones;
  - `08-look-and-sound.md` for anything visible or audible;
  - `09-production.md` for the engine plan, what Tatara takes from Undertow, and the risks.
- `docs/adr/` for decisions that touch your area.
- `docs/art-export.md` for anything that crosses from Blender into the engine.

## Run, test, prove

- `python3 tools/render_bible.py` renders the bible to web pages in `review/bible/`.
- `python tools/build.py` installs pinned dependencies, builds the engine, game and cooker, cooks `tests/assets/` and runs the CPU tests. Use `--package` for the standalone archive. The merge bar in `.github/workflows/ci.yml` is **Windows (MSVC)** and **Linux (GCC)**.
- Cook the yard, character and clips together with `build/release/bin/tatara-cook --jobs 4 ../horimono-art ../horimono-art/cooked`. Four workers and `--quick` BC7 compression are the default (pass `--high` for full DirectXTex BC7 quality on final bakes, or `--thorough` for 3-subset BC7; each mode keeps separate cache keys). Repeat after changing exports or the cooked format. Run `build/release/bin/horimono --art ../horimono-art --scene yard`. Without arguments it opens the cooked yard if available, otherwise the bundled playground.
- Inspect `--scene yard --camera ref-yard --time 7.5` and repeat at `--time 22`. Use `--view indirect` under the eaves and on the covered walk. After lighting changes, repeat the [Blender card, sky and closed-box check](README.md#compare-with-blender). Keep the scene exposure fixed through the day and night.
- On a ray-tracing GPU run `python tools/build.py --frame-check` for the seven `--scene test`, two `--scene fixture` and four `--scene playground` views. Run `python tools/perf.py` for five milestone 1 timing checks and two scripted gameplay runs. Use `build/release/bin/horimono --scene playground --selftest window --validate` for window and resize validation.
- Test movement in a window with `--validate`. Check foot contact, shadow and reflection through a whole stride. To replay a frame, use `--scene playground --camera stride --script tests/scripts/walk.json --frames 52 --size 960x540 --capture build/stride.png`. The [README](README.md) lists controls and the recording format.
- Prove a change on what Zach will play: the desktop build on Windows and on Linux, with ray tracing, at 60 frames a second on an RTX 4060.
- Scripts that agents or judges run go in `tools/`, each starting with a usage comment. Put multi-line shell logic in a script file there and run the file.
- `review/` is local output for review pages and proof screenshots, and git ignores it.

## Agent skills

### Issue tracker

Issues and specs are GitHub issues on this repo, through the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default triage labels, unchanged. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context. The glossary is in `docs/bible/README.md` and decisions are in `docs/adr/`. See `docs/agents/domain.md`.
