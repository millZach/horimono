#pragma once
#include "cooked.hpp"
#include <array>
#include <atomic>
#include <mutex>

namespace cook {
using namespace tatara;
using namespace tatara::cooked;
using Bytes = std::span<const uint8_t>;

inline void require(bool condition, const std::string& rule) {
    if (!condition) throw std::runtime_error(rule);
}

enum class MipPolicy : uint32_t {
    standard = 0,
    maskCoverage = 1,
    hairCoverage = 2,
};

enum class TextureQuality : uint32_t {
    quick = 0,
    standard = 1,
    thorough = 2,
};

struct AlphaImage {
    uint32_t width{}, height{};
    std::vector<uint8_t> alpha;
};
AlphaImage decodeAlpha(Bytes png);

struct Cache {
    explicit Cache(fs::path output) : folder(std::move(output)) {}
    fs::path folder;
    size_t jobs = 4;
    TextureQuality quality = TextureQuality::quick;
    uint32_t largest{};
    std::atomic<size_t> newModels{}, newTextures{};
    size_t newClips{};
    // One writer per content key, including on cache repair. A model can
    // request textures while locked, so the two sets must be disjoint.
    std::array<std::mutex, 256> modelLocks, textureLocks;
    std::mutex logLock;

    Key hash(Bytes input, uint32_t kind, uint32_t revision = version) const;
    void save(const fs::path& path, Bytes bytes) const;
    TextureRef texture(Bytes png, TextureFormat format, glm::vec3* mean = nullptr,
                       MipPolicy mipPolicy = MipPolicy::standard, float alphaRef = .5f);
    Model importModel(Bytes glb, std::string_view label = {});
    Key asset(const fs::path& path, Model& data);
    void character(const fs::path& path, const std::vector<fs::path>& clips);
    void scene(const fs::path& path);
    void folderTree(const fs::path& path);
};
void saveScene(const Cache& cache, const std::string& name, Manifest& data);
std::vector<RigCamera> loadRigCameras(const fs::path& file, const Skeleton& skeleton);
} // namespace cook
