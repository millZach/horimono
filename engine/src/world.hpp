#pragma once
#include "buffer.hpp"
#include "image.hpp"
#include <tatara/scene.hpp>
#include <memory>

namespace tatara {
struct MeshRange {
    uint32_t firstIndex{}, indexCount{}, firstVertex{}, vertexCount{};
    bool masked{};
};

struct ObjectData {
    glm::mat4 transform{1};
    glm::mat4 previous{1};
    uint32_t firstIndex{}, indexCount{}, mesh{}, padding{};
};

class World {
public:
    explicit World(Gpu& gpu) : gpu_(gpu) {}
    ~World();
    World(const World&) = delete;
    World& operator=(const World&) = delete;
    void load(Scene& scene);
    // Nonzero when the instance buffer grew and descriptors must be rebound.
    uint32_t update(const Scene& scene);

    Buffer vertices, indices, materials, instances, sky;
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
