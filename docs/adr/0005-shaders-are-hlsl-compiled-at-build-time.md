# Shaders are HLSL, compiled at build time

Shaders are written in HLSL and compiled to SPIR-V with DXC during the build, as Undertow did. A shader that fails to compile fails the build, so a broken shader never reaches a running game. DXC comes from the pinned dependencies, not from whatever the machine has installed, so every machine compiles with the same compiler.

Materials are data. A shader reads material parameters from a table that the engine fills, and no shader branches on a hard-coded material ID, which was the thing that kept Undertow from growing a material library.
