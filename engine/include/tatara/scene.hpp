#pragma once
#include <tatara/camera.hpp>
#include <cstdint>
#include <functional>
#include <vector>

namespace tatara {
// Linear material factors. The three texture indices address independent
// layers for albedo, tangent-space normals and roughness/metalness.
struct Material {
    glm::vec3 color{1};
    float reflectance = .04f;
    float roughness = .5f, metallic = 0, normalScale = 1, emission = 0;
    uint32_t albedoMap{}, normalMap{}, surfaceMap{};
    float transmission = 0;
};

struct Vertex {
    glm::vec3 position{};
    uint32_t material{};
    glm::vec3 normal{};
    uint32_t tint = 0xffffffffu;
    glm::vec4 tangent{};
    glm::vec2 uv{};
    glm::vec2 padding{};
};

// Objects that share one rigid transform can share a mesh and draw call.
struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    uint32_t objectCount{};
    glm::mat4 transform{1};
    float spinRadiansPerSecond{};
};

struct Light {
    glm::vec3 position;
    float range;
    glm::vec3 intensity;
    float radius{};
};

struct Scene {
    std::vector<Mesh> meshes;
    std::vector<Material> materials;
    uint32_t textureSize{};
    std::vector<uint32_t> texturePixels;
    std::vector<Light> lights;
    // XYZ is the plane normal on a sky shell. W is its half width, zero disables it.
    glm::vec4 orbitalBand{};
    std::function<Camera(float)> camera;
};
} // namespace tatara
