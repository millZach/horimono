#pragma once
#include <tatara/scene.hpp>
#include <filesystem>

namespace tatara {
// Both BC5 and BC7 use 16 bytes for each 4x4 block, even at 2x2 and 1x1.
constexpr size_t mipBytes(uint32_t side) {
    size_t blocks = (side + 3u) / 4u;
    return blocks * blocks * 16;
}

constexpr size_t textureBytes(uint32_t side) {
    size_t bytes = 0;
    for (; side; side >>= 1) bytes += mipBytes(side);
    return bytes;
}

// Loads only the versioned binary cache. The application chooses a camera
// and supplies its lighting model before calling run().
Scene loadScene(const std::filesystem::path& path);
} // namespace tatara
