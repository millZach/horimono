#pragma once
#include "buffer.hpp"
#include "image.hpp"
#include "wind_pool.hpp"
#include <tatara/scene.hpp>
#include <memory>

namespace tatara {
struct JointBound {
    uint32_t joint{}; // Index into scene.joints; UINT32_MAX for rigid mesh.
    glm::vec3 center{};
    float radius{};
};

struct MeshRange {
    uint32_t firstIndex{}, indexCount{}, firstVertex{}, vertexCount{};
    uint32_t maskedIndexCount{}, shortHairIndexCount{};
    uint32_t firstJoint{}, jointCount{};
    // Rigid vertices omitted from the compact previous-position buffer.
    uint32_t staticBefore = UINT32_MAX;
    bool masked{};
    bool clear{};
    bool skinned{};
    bool wind{};
    bool windCloth{};
    int32_t windSlot = -1;
    float windFade{};
    float windFadeStep{};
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
    void updateWind(const Scene& scene, glm::vec3 focus, float dt);
    bool isDynamicActive(size_t rangeIndex) const {
        const int32_t slot = ranges[rangeIndex].windSlot;
        return slot < 0 || windPool.slotActive[static_cast<size_t>(slot)] != 0;
    }
    // Nonzero when the instance buffer grew and descriptors must be rebound.
    uint32_t update(const Scene& scene);

    Buffer vertices, indices, materials, instances, sky;
    Buffer bindPose, palette, previousPositions;
    Buffer windRest, windPlacements;
    std::vector<uint32_t> windDispatchCounts;
    WindPool windPool;
    uint32_t skinCount{}, windCount{};
    bool hasSkin{}, hasClear{}, hasShortHair{}, hasHair{};
    std::vector<MeshRange> ranges;
    std::vector<ObjectData> draws;
    std::vector<uint32_t> drawSeeds;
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
