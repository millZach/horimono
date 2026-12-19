#pragma once
#include "cooked.hpp"
#include <array>
#include <atomic>
#include <cctype>
#include <mutex>
#include <string_view>

namespace cook {
using namespace tatara;
using namespace tatara::cooked;
using Bytes = std::span<const uint8_t>;

inline void require(bool condition, const std::string& rule) {
    if (!condition) throw std::runtime_error(rule);
}

enum class MeshStream : uint8_t {
    solid = 0,
    masked = 1,
    clear = 2,
};

// Shared clear-layer classification used by both the mesh cooker (gltf.cpp)
// and the cloth render-slice mapper (cloth.cpp) so vertex indices stay aligned.
inline bool isClearLayerMaterial(std::string_view name) {
    return name == "m.eye-cornea" || name == "m.eye-wet";
}

inline MeshStream materialMeshStream(std::string_view name, bool masked) {
    if (isClearLayerMaterial(name)) return MeshStream::clear;
    return masked ? MeshStream::masked : MeshStream::solid;
}

// Shared hair-card material classification used by gltf.cpp, groom.cpp, and cloth.cpp.
// Excludes only whole leading words after "m.hair-" (brow/brows/lash/lashes/tie/ties)
// so names such as m.hair-brown, m.hair-browncards, and m.hair-tied-back count as cards.
inline bool isNonCardHairMaterial(std::string_view matName) {
    constexpr std::string_view kHairPrefix = "m.hair-";
    if (!matName.starts_with(kHairPrefix)) return false;
    const std::string_view tail = matName.substr(kHairPrefix.size());
    size_t n = 0;
    while (n < tail.size() && std::isalpha(static_cast<unsigned char>(tail[n]))) ++n;
    const std::string_view word = tail.substr(0, n);
    return word == "brow" || word == "brows" ||
           word == "lash" || word == "lashes" ||
           word == "tie"  || word == "ties";
}

inline bool isHairCardMaterial(std::string_view matName, std::string_view prefix) {
    if (prefix.empty() || !matName.starts_with(prefix)) return false;
    return !isNonCardHairMaterial(matName);
}

enum class HairCardFilter : uint8_t {
    all = 0,
    excludeCards = 1,
    onlyCards = 2,
};

enum class HairCardMeshKind : uint8_t {
    other = 0,
    cardsOnly = 1,
    mixed = 2,
};

// Shared glTF mesh hair-card classifier used by gltf.cpp (inspection + filtering) and cloth.cpp (L6).
template <class GltfMesh>
inline HairCardMeshKind classifyHairCardMesh(const GltfMesh& mesh, std::string_view prefix) {
    bool hasCard = false;
    bool hasOther = false;
    for (size_t i = 0; i < mesh.primitives_count; ++i) {
        const auto& prim = mesh.primitives[i];
        const std::string_view mn = (prim.material && prim.material->name)
            ? std::string_view(prim.material->name) : std::string_view{};
        if (isHairCardMaterial(mn, prefix)) hasCard = true;
        else hasOther = true;
        if (hasCard && hasOther) return HairCardMeshKind::mixed;
    }
    return hasCard ? HairCardMeshKind::cardsOnly : HairCardMeshKind::other;
}

struct HairCardMeshCounts {
    size_t cardsMeshes{};
    size_t otherMeshes{};
    size_t mixedMeshes{};
};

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
    struct PendingModel {
        fs::path file;
        Model data;
        std::vector<uint8_t> bytes;
    };

    // Serializes concurrent mesh cache reads/imports per content key during
    // parallel scene cooking (and texture cache writes on a disjoint lock set).
    // Character cooks run sequentially after scenes finish and defer mesh writes
    // into a local PendingModel list until groom, cloth, and clips pass.
    std::array<std::mutex, 256> modelLocks, textureLocks;
    std::mutex logLock;

    Key hash(Bytes input, uint32_t kind, uint32_t revision = version) const;
    Key assetKey(Bytes source) const { return hash(source, 13u + static_cast<uint32_t>(quality)); }
    void save(const fs::path& path, Bytes bytes) const;
    TextureRef texture(Bytes png, TextureFormat format, glm::vec3* mean = nullptr,
                       MipPolicy mipPolicy = MipPolicy::standard, float alphaRef = .5f);
    Model importModel(Bytes glb, std::string_view label = {},
                      HairCardFilter filter = HairCardFilter::all, std::string_view hairPrefix = {});
    HairCardMeshCounts inspectHairCardMeshes(Bytes glb, std::string_view hairPrefix) const;
    Key asset(const fs::path& path, Model& data);
    Key asset(Bytes source, std::string_view label, const Key& key, Model& data,
              HairCardFilter filter = HairCardFilter::all, std::string_view hairPrefix = {},
              std::vector<PendingModel>* pending = nullptr);
    void character(const fs::path& path, const std::vector<fs::path>& clips);
    void scene(const fs::path& path);
    void folderTree(const fs::path& path);
};
void saveScene(const Cache& cache, const std::string& name, Manifest& data);
std::vector<RigCamera> loadRigCameras(const fs::path& file, const Skeleton& skeleton);
} // namespace cook
