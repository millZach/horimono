#pragma once
#include "buffer.hpp"
#include "image.hpp"
#include <tatara/scene.hpp>
#include <memory>

namespace tatara {
struct JointBound {
    uint32_t joint{}; // Index into scene.joints; UINT32_MAX for rigid mesh.
    glm::vec3 center{};
    float radius{};
};

struct WindPlacement {
    glm::mat4 toWorld;
    glm::mat4 invLinear;
    glm::vec4 anchorFade;
    glm::uvec4 layout;
};
static_assert(sizeof(WindPlacement) == 160);

struct WindTemplate {
    uint32_t staticCrownMesh{};
    uint32_t restBase{};
    uint32_t firstSlot{};
    uint32_t slotCount{};
    uint32_t triCount{};
    float maxWeight{};
    bool isCloth{};
};

struct WindCandidate {
    uint32_t objectIndex{};
    uint32_t templateIndex{};
    glm::mat4 toWorld{1};
    glm::mat4 invLinear{1};
    glm::vec3 worldCenter{};
    int32_t slot = -1;
};

struct WindSlot {
    uint32_t templateIndex{};
    uint32_t dynMeshIndex{};
    uint32_t vertexCount{};
    uint32_t restBase{};
    uint32_t outputBase{};
    uint32_t prevBase{};
    int32_t candidate = -1;
    float lastFade = 0.f;
    bool atRest = true;
};

struct MeshRange {
    uint32_t firstIndex{}, indexCount{}, firstVertex{}, vertexCount{};
    // Rigid vertices omitted from the compact previous-position buffer.
    uint32_t staticBefore = UINT32_MAX;
    bool masked{};
    bool clear{};
    bool skinned{};
    bool wind{};
    bool windCloth{};
    int32_t windSlot = -1;
    float windFade{};
    bool hasSkin{};
    std::vector<JointBound> clearBounds;
    glm::vec3 minBounds{0}, maxBounds{0};
};

struct ObjectData {
    glm::mat4 transform{1};
    glm::mat4 previous{1};
    uint32_t firstIndex{}, indexCount{}, mesh{}, staticBefore{};
    uint32_t meshIndex() const { return mesh & 0x7fffffffu; }
};

class World {
public:
    explicit World(Gpu& gpu) : gpu_(gpu) {}
    ~World();
    World(const World&) = delete;
    World& operator=(const World&) = delete;
    void load(Scene& scene);
    void updateWind(Scene& scene, glm::vec3 focus);
    bool isDynamicActive(size_t rangeIndex) const {
        const int32_t slot = ranges[rangeIndex].windSlot;
        return slot < 0 || windSlotActive[static_cast<size_t>(slot)] != 0;
    }
    // Nonzero when the instance buffer grew and descriptors must be rebound.
    uint32_t update(const Scene& scene);

    Buffer vertices, indices, materials, instances, sky;
    Buffer bindPose, palette, previousPositions;
    Buffer windRest, windPlacements;
    std::vector<uint32_t> windDispatchCounts;
    std::vector<uint8_t> windSlotActive;
    std::vector<WindPlacement> windPlacementsCpu;
    std::vector<WindTemplate> windTemplates;
    std::vector<WindCandidate> windCandidates;
    std::vector<WindSlot> windSlots;
    uint32_t windMaxActiveRanges{}, windMaxActiveTris{};
    uint32_t skinCount{}, windCount{};
    bool hasSkin{}, hasClear{}, hasHair{};
    std::vector<MeshRange> ranges;
    std::vector<ObjectData> draws;
    std::vector<std::unique_ptr<Image>> textures;
    uint32_t textureCount{};
    size_t compressedBytes{};
    VkSampler sampler{};
    uint32_t objects{}, triangles{};

private:
    void uploadTextures(Scene& scene);
    Gpu& gpu_;
};
} // namespace tatara
