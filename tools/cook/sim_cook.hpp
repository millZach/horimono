#pragma once
#include "rig.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cook {
struct CharacterPartInfo {
    std::string filename;
    fs::path path;
    bool isAssembled = false;
    uint32_t solidMeshIndex = UINT32_MAX;
    uint32_t maskedMeshIndex = UINT32_MAX;
    uint32_t clearMeshIndex = UINT32_MAX;
    uint32_t solidVertexCount = 0u;
    uint32_t maskedVertexCount = 0u;
    uint32_t clearVertexCount = 0u;
    std::vector<std::string> solidMaterialNames;
    std::vector<std::string> maskedMaterialNames;
    std::vector<std::string> clearMaterialNames;
    std::string splitHairPrefix; // Non-empty when cards-only glTF meshes were split into their own Model.
};

inline bool isFinite(float v) {
    return std::isfinite(v);
}

inline bool isFinite(glm::vec2 v) {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

inline bool isFinite(glm::vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool isFinite(glm::vec4 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
}

inline std::vector<uint8_t> readBinaryFile(const fs::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(file && file.tellg() > 0, path.string() + ": Missing or empty file");
    std::vector<uint8_t> bytes(static_cast<size_t>(file.tellg()));
    file.seekg(0);
    require(bool(file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))),
            path.string() + ": Cannot read file");
    return bytes;
}

inline nlohmann::json readJsonFile(const fs::path& path) {
    std::ifstream input(path);
    require(bool(input), path.string() + ": Missing JSON file");
    try {
        return nlohmann::json::parse(input);
    } catch (const std::exception& e) {
        throw std::runtime_error(path.string() + ": Invalid JSON: " + e.what());
    }
}

inline fs::path localExportFile(const fs::path& exportDir, const std::string& relName, const std::string& context) {
    require(!relName.empty(), context + ": Empty local filename");
    fs::path input(relName);
    require(!input.has_root_path() && std::ranges::find(input, "..") == input.end(),
            context + ": Path must be local to the export folder: " + relName);
    const fs::path root = fs::weakly_canonical(exportDir);
    const fs::path resolved = fs::weakly_canonical(root / input);
    const fs::path relative = resolved.lexically_relative(root);
    require(!relative.empty() && *relative.begin() != "..",
            context + ": Path leaves the export folder: " + relName);
    return exportDir / input;
}

// Verify a relative path inside exportDir matches its exact case-sensitive on-disk
// entry names on every OS (including case-insensitive Windows filesystems).
inline bool exactFileExists(const fs::path& exportDir, const fs::path& relPath) {
    fs::path cur = exportDir;
    for (const auto& comp : relPath) {
        const std::string want = comp.string();
        if (want.empty() || want == ".") continue;
        if (!fs::is_directory(cur)) return false;
        bool matched = false;
        for (const auto& entry : fs::directory_iterator(cur)) {
            if (entry.path().filename().string() == want) {
                cur = entry.path();
                matched = true;
                break;
            }
        }
        if (!matched) return false;
    }
    return fs::is_regular_file(cur);
}

inline glm::vec3 readJsonVec3(const nlohmann::json& v, const std::string& context) {
    require(v.is_array() && v.size() == 3, context + ": Expected a three-component vector");
    glm::vec3 out{v.at(0).get<float>(), v.at(1).get<float>(), v.at(2).get<float>()};
    require(isFinite(out), context + ": Vector contains non-finite value");
    return out;
}

inline uint32_t findJointIndex(const Skeleton& skeleton, const std::string& name, const std::string& context) {
    auto it = std::ranges::find(skeleton, name, &Joint::name);
    require(it != skeleton.end(), context + ": Unknown skeleton joint '" + name + "'");
    return static_cast<uint32_t>(it - skeleton.begin());
}

// Copied from tools/cook/gltf.cpp (left untouched due to concurrent branch edits) with context tagging.
inline void readPrimitiveIndices(const cgltf_primitive& prim, size_t vertexCount, size_t baseVertex,
                                 std::vector<uint32_t>& dst, const std::string& context) {
    const size_t n = prim.indices ? prim.indices->count : vertexCount;
    require(n > 0 && n % 3 == 0 && baseVertex + vertexCount <= UINT32_MAX,
            context + ": Expected non-empty triangle geometry");
    require(!prim.indices || !prim.indices->is_sparse, context + ": Sparse indices are unsupported");
    dst.reserve(dst.size() + n);
    for (size_t i = 0; i < n; ++i) {
        const size_t idx = prim.indices ? cgltf_accessor_read_index(prim.indices, i) : i;
        require(idx < vertexCount, context + ": Triangle index " + std::to_string(i) + " out of bounds");
        dst.push_back(static_cast<uint32_t>(baseVertex + idx));
    }
}

// Copied/adapted from tools/cook/gltf.cpp with per-element context diagnostics.
inline void readPrimitiveInfluences(const cgltf_primitive& prim, size_t vertexCount,
                                    const std::vector<uint32_t>& palette, std::vector<Influences>& dst,
                                    const std::string& context) {
    struct Set {
        const cgltf_accessor* weights;
        const cgltf_accessor* joints;
    };
    std::vector<Set> sets;
    for (const auto& attr : std::span(prim.attributes, prim.attributes_count)) {
        if (attr.type == cgltf_attribute_type_weights) {
            const cgltf_accessor* joints = cgltf_find_accessor(&prim, cgltf_attribute_type_joints, attr.index);
            require(attr.data && attr.data->type == cgltf_type_vec4 && joints && joints->type == cgltf_type_vec4,
                    context + ": Expected VEC4 JOINTS/WEIGHTS accessors");
            require(attr.data->count == vertexCount && joints->count == vertexCount,
                    context + ": Skinning accessor count mismatch");
            sets.push_back({attr.data, joints});
        }
    }
    require(!sets.empty(), context + ": Missing skinning JOINTS_0/WEIGHTS_0 attributes");
    dst.reserve(dst.size() + vertexCount);
    for (size_t i = 0; i < vertexCount; ++i) {
        Influences skin{};
        int slots = 0;
        float sum = 0.f;
        for (const auto& [weights, joints] : sets) {
            const glm::vec4 w = read(*weights, i);
            const glm::vec4 ids = read(*joints, i);
            for (int k = 0; k < 4; ++k) {
                if (w[k] == 0.f) continue;
                require(slots < 4, context + ": More than four weights on vertex " + std::to_string(i));
                require(w[k] > 0.f && isFinite(w[k]), context + ": Invalid joint weight on vertex " + std::to_string(i));
                require(ids[k] >= 0.f && ids[k] < static_cast<float>(palette.size()) && std::floor(ids[k]) == ids[k],
                        context + ": Joint index outside skeleton on vertex " + std::to_string(i));
                const uint32_t mapped = palette[static_cast<size_t>(ids[k])];
                require(mapped < 256u, context + ": Mapped joint index exceeds 8-bit slot");
                skin.joints |= mapped << (8 * slots);
                skin.weights[slots++] = w[k];
                sum += w[k];
            }
        }
        require(sum > 0.f && std::abs(sum - 1.f) <= 0.001f,
                context + ": Vertex " + std::to_string(i) + " skin weights must be normalized");
        skin.weights /= sum;
        dst.push_back(skin);
    }
}

std::vector<BodyCapsule> loadCharacterColliders(const fs::path& path, const Skeleton& skeleton);
std::set<std::string> simExcludedGlbs(const fs::path& exportDir, const std::string& characterName);
std::optional<std::string> groomFallbackPart(const fs::path& exportDir, const std::string& characterName);
std::optional<std::string> groomAutoSplitPrefix(const fs::path& exportDir, const std::string& characterName);

GroomAsset cookGroom(const fs::path& groomJsonPath, const std::string& characterName, const Skeleton& skeleton,
                     std::span<const CharacterPartInfo> parts, std::span<const BodyCapsule> allColliders);

ClothAsset cookCloth(const fs::path& clothJsonPath, const Skeleton& skeleton,
                     std::span<const CharacterPartInfo> parts, std::span<const BodyCapsule> allColliders);
} // namespace cook
