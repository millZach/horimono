# Tatara is a library the game depends on

Undertow, the engine this one learns from, was one build target with Hunters Wake's game names inside engine code, so nothing in it could be reused or tested apart from that game. Tatara is built as its own static library in `engine/`, and Horimono's code in `game/` links it. The dependency runs one way: `game/` includes `engine/`, and `engine/` names no game concept (no order, tattoo or character names). Both live in this one repo and one CMake project, because splitting repos before the engine has a second user would cost more than it saves.
