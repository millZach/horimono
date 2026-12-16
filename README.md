# Horimono

A single-player, open-world action game set on a far-future world settled from Japan.

You are a blank-skinned recruit of a warrior order whose power comes from living ink tattooed into the skin. The ink is the last of a lost technology, and it is running out. Draw too hard on a tattoo and it burns into a scar that never heals. One order swears never to pay that price. The other pays it every day.

A horimono is a tattoo. It is also the engraving cut into a sword blade.

## Status

The design is written and the code has not started. The first target is a two-hour slice: one valley, one hero, one sword.

- [The game bible](docs/bible/README.md) is the full design: world, orders, story, systems, combat and the plan for the first slice.
- The engine, **Tatara**, will be built in this repo: C++20 and Vulkan, ray tracing required, Windows and Linux.

## What is in this repo

Code, tools and design documents, under the [MIT licence](LICENSE).

The game's art (models, textures, animation and audio) is kept in a separate private repository and is not covered by that licence. This repo is meant to build and pass its checks with small placeholder assets.

## How it is built

The code is written by AI coding agents working from the bible, overseen and reviewed, and judged milestone by milestone. [AGENTS.md](AGENTS.md) is the brief those agents read.
