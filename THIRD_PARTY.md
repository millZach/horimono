# Third-party code

The [vcpkg manifest](vcpkg.json) pins the port tree and bootstrap scripts to
[2026.10.16](https://github.com/microsoft/vcpkg/tree/9eec002df1cd109f8f104cd966a763daf9751489).
Package archives include the port notices under `licenses/`.

| Dependency | Version | Licence |
| --- | --- | --- |
| [SDL3](https://github.com/libsdl-org/SDL) | 3.4.18 | zlib, MIT, Apache-2.0 and BSD-3-Clause |
| [volk](https://github.com/zeux/volk) | 1.4.363.0 | MIT |
| [Vulkan headers](https://github.com/KhronosGroup/Vulkan-Headers) | 1.4.363.0 | Apache-2.0 or MIT |
| [Vulkan Memory Allocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator) | 3.4.0 | MIT |
| [GLM](https://github.com/g-truc/glm) | 1.0.3 | MIT |
| [DirectX Shader Compiler](https://github.com/microsoft/DirectXShaderCompiler/releases/tag/v1.9.2602.24) (build only) | 2026-05-27 | LLVM NCSA and bundled component notices |
| [Dear ImGui](https://github.com/ocornut/imgui) | 1.92.9 (v1.92.9b) | MIT |
| [ProggyForever](https://github.com/ocornut/proggyforever) and [ProggyClean](https://github.com/bluescan/proggyfonts) | embedded in Dear ImGui v1.92.9b | MIT, same terms as `licenses/imgui/copyright` |
| [doctest](https://github.com/doctest/doctest) (tests) | 2.5.3 | MIT |
| [stb](https://github.com/nothings/stb/tree/2c980bb59875b0d32144a71867fbdebb2f77cd20) | 2026-08-02 | MIT or public domain |
| [JSON for Modern C++](https://github.com/nlohmann/json) | 3.12.0#2 | MIT |
| [cgltf](https://github.com/jkuhlmann/cgltf/tree/v1.15) (cooker) | 1.15 | MIT |
| [DirectXTex](https://github.com/microsoft/DirectXTex/tree/may2026) (CPU texture compression) | 2026-05-07 | MIT |
| [DirectXMath](https://github.com/microsoft/DirectXMath/tree/jun2026) (DirectXTex) | 2026-06-12 | MIT |
| [DirectX headers](https://github.com/microsoft/DirectX-Headers/tree/v1.619.5) (Linux, DirectXTex) | 1.619.5 | MIT |
| [xxHash](https://github.com/Cyan4973/xxHash/tree/v0.8.4) (cooker cache keys) | 0.8.4 | BSD-2-Clause |
| [vcpkg](https://github.com/microsoft/vcpkg) (build only) | 2026.10.16, tool 2026-09-26, vcpkg-cmake 2025-08-07, vcpkg-cmake-config 2026-07-21 | MIT |

ProggyForever Regular minimal is Copyright (c) 2026 Disco Hello and Copyright (c) 2019, 2023 Tristan Grimmer.
ProggyClean is Copyright (c) 2004, 2005 Tristan Grimmer.

The scene uses original procedural geometry and textures. No private art is required.
