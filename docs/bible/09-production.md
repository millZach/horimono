# 09. Production

This file records how Horimono is built. It is the least permanent part of the bible: once the repo exists, engine decisions move into decision records there.

## Settled

**The game**

- Single-player only. No multiplayer.
- A custom engine in C++, using Vulkan.
- Astra 6.3 writes the code. Claude oversees.

**The engine**

- A new engine, built as its own library in the game's repo, named **Tatara**.
- It borrows the best of Undertow, the engine inside Hunters Wake, and leaves the rest.
- It runs on Windows and Linux, both with a real window, sound and controller.
- Ray tracing is required. There is one lighting path.
- Engine-level choices such as libraries, renderer design, physics and file formats are Claude's to make. Each is written down as a short decision record, and Zach can overturn any of them. Anything that changes what Zach sees or plays goes to him first.

**Repos and licence**

- The code is public on GitHub under the MIT licence.
- The bible lives in the public repo's docs.
- The art is private, in a self-hosted repo.
- A nightly job copies the art to off-machine storage. Superseded versions of art files move to that copy and are deleted from the server, so the server keeps only the current art.

**Animation**

- Fast combo combat needs several hundred clips. They come from open libraries, from Adobe's Mixamo, and from hand-keying in Blender.
- Meshy is not used.

**Process**

- The slice is built in about six milestones. Each is judged by one Fable 5.2 judge and one Astra 6.3 judge against a written rubric. Nothing moves on until Zach has played that build on his laptop. No fixed dates.
- ElevenLabs and image generation may be used, each under a spending cap Zach sets per milestone.
- Colab GPU time is never spent without asking Zach first.

Everything below this line is Claude's call or a draft.

## What Tatara takes from Undertow

Found by a survey of the Hunters Wake repo on 2026-12-16.

| Keep | Why |
|---|---|
| The pinned, hash-checked build script | Builds are the same on every machine and every run |
| Shaders compiled at build time | Shader errors fail the build, not the game |
| A headless build agents can run | Builders can render and capture without a desktop |
| The inspector and capture tools | Judges and builders can look at exactly what the game drew |
| Blender scripts feeding a cooker that checks named markers | Art errors are caught when assets are cooked |

| Change | Undertow | Tatara |
|---|---|---|
| Engine and game | One project, with game names inside engine code | The engine is its own library. The game depends on it, never the reverse. |
| Platforms | Windows client; Linux headless through a separate script | One build for both desktops |
| Renderer | Forward, hand-ordered passes, hard-coded material IDs | A render graph, a real material system, ray-traced lighting |
| World | One small map | Streaming, built for country scale |
| Animation | Procedural only; no clips are read | Clip-based, blended, with root motion |
| Physics | Ray tests only | Full rigid bodies, character collision, ragdolls |
| Saving | Settings only | A real save format with chapter rewind |
| Large files | Plain git files; about 590 MB after three days | Kept out of git history, in the private art repo |
| Checks | No pixels compared; desktop client and C++ tests not run | Rendered frames compared; all tests run |
| Licence | None | MIT from the first commit |

## Repo layout (Claude's call)

| Repo | Where | Holds |
|---|---|---|
| `millZach/horimono` | GitHub, public | Tatara, the game's code, tools, the bible, decision records, small placeholder assets |
| `horimono-art` | Self-hosted, private | Blender sources, textures, cooked models, animation clips, audio |

- The public repo must build and pass its checks with the placeholder assets alone, so that anyone can build the engine and GitHub can run the checks.
- Checks that need the real art, or a graphics card with ray tracing, run on the owner's own build machine.
- Every outside asset is logged with its source and licence, in case the art is ever published.

## Initial technical picks (Claude's call)

These are starting points. Each is confirmed in a decision record before it is used.

| Area | Pick |
|---|---|
| Language and build | C++20, CMake with presets, vcpkg pinned to a baseline |
| Window and input | SDL3 |
| Graphics | Vulkan 1.3 with hardware ray tracing |
| Shaders | HLSL compiled with DXC, as in Undertow |
| Physics | Jolt, used in full |
| Models in | glTF from Blender, cooked to a binary format |
| Textures | Block-compressed, streamed |
| Debug tools | An in-engine overlay for builders and judges |
| Frame rate | 60 a second on an RTX 4060, using an upscaler |

Still to choose, each by decision record: the animation runtime, the upscaler, the way the world is cut into streamed pieces, the save format and whether game logic gets a scripting language.

## The hero pipeline (Claude's call)

- Reference images first, approved by Zach.
- The body is built in Blender from an open-licensed human base, then sculpted, textured and rigged by builders.
- Every tattoo is made once as artwork and applied as a layer on the skin, with the three states: bare, living, scarred.
- The hero is judged at milestone 2 before any other character is started.

## Risks

Listed worst first.

| # | Risk | What is being done |
|---|---|---|
| 1 | **Animation.** Fast combos, four weapon styles, aerial battles and beasts are all animation. No openly licensed sword motion-capture library exists, and how much katana work Mixamo holds has not been checked. | The slice uses the katana alone and one beast. Milestone 3 exists to answer whether the animation can be made good enough. |
| 2 | **Hyper-real on a custom engine.** Skin, hair, cloth and a streamed open world are each hard, and Undertow has none of them. | Milestones 1, 2 and 4 take them one at a time, and each is judged before the next. |
| 3 | **Scope.** The full game is country scale and 40 hours. The slice is 2 x 2 km and 2 hours. | Only the slice is planned. The full game is decided after the slice is judged. |
| 4 | **The build machine's disk is nearly full.** | Space must be cleared before art starts. |
| 5 | **The on-body display may not be readable in a fight.** | Mocked up for Zach before coding, and tested at milestone 5. |
| 6 | **The overdraw may be something nobody uses.** | The slice's sixth mission is built around it and both branches are complete. |

## Before engine work starts

- Zach approved this bible on 2026-12-16.
- Spending caps for ElevenLabs and image generation are set per milestone, by Zach.
- Setup steps that involve the owner's machines and accounts are tracked in the private art repo, in its `SETUP.md`.

## Open items

- A native speaker has not checked any Japanese word or name in this bible.
- The names Arata and Towa, and every name in the draft sections, are proposals.
- "Tatara" was checked against existing engines and software on 2026-12-16. Nothing of note uses it.
- "Horimono" was checked against existing games on 2026-12-16. No game uses it. PlayStation's own store search could not be read.
- Whether the art is ever made public is undecided. The asset log keeps that possible.
