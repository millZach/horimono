#pragma once
#include "buffer.hpp"
#include "image.hpp"
#include <tatara/scene.hpp>

namespace tatara {
struct ObjectData {
    glm::mat4 transform{1};
    glm::mat4 previous{1};
    uint32_t firstIndex{}, indexCount{}, firstVertex{}, vertexCount{};
};

class World {
public:
    explicit World(Gpu& gpu) : textures(gpu), gpu_(gpu) {}
    ~World();
    World(const World&) = delete;
    World& operator=(const World&) = delete;
    void load(const Scene& scene);
    void update(const Scene& scene, float seconds);

    Buffer vertices, indices, materials, instances;
    std::vector<ObjectData> draws;
    Image textures;
    VkSampler sampler{};
    uint32_t objects{}, triangles{};

private:
    void uploadTextures(const Scene& scene);
    Gpu& gpu_;
};
} // namespace tatara
