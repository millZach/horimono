#pragma once
#include "cooked.hpp"

namespace cook {
using namespace tatara;
using namespace tatara::cooked;
using Bytes = std::span<const uint8_t>;

inline void require(bool condition, const std::string& rule) {
    if (!condition) throw std::runtime_error(rule);
}

struct Cache {
    fs::path folder;
    uint32_t largest{};
    size_t newModels{}, newTextures{}, newClips{};

    Key hash(Bytes input, uint32_t kind) const;
    void save(const fs::path& path, Bytes bytes) const;
    TextureRef texture(Bytes png, TextureFormat format);
    Model importModel(Bytes glb);
    Key asset(const fs::path& path, Model& data);
    void character(const fs::path& path, const std::vector<fs::path>& clips);
    void scene(const fs::path& path);
    void folderTree(const fs::path& path);
};
void saveScene(const Cache& cache, const std::string& name, Manifest& data);
} // namespace cook
