#pragma once
#include <tatara/camera.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace tatara {
// Values at either end of the scene's daylight transition. Equal endpoints
// keep an emitter at constant power regardless of the hour.
struct Brightness {
    float night{}, day{};
};

// Linear material factors. The three texture indices address independent
// layers for albedo, tangent-space normals and roughness/metalness.
struct Material {
    glm::vec3 color{1};
    float reflectance = .04f;
    float roughness = .5f, metallic = 0, normalScale = 1, transmission = 0;
    uint32_t albedoMap{}, normalMap{}, surfaceMap{}, padding{};
    Brightness emission{};
    glm::vec2 reserved{};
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
};

// A placement references immutable mesh data. Keeping its history here lets
// objects move in the list without inheriting another object's motion.
struct Object {
    uint32_t mesh{};
    glm::mat4 transform{1};
    glm::mat4 previous = transform;
};

struct Frame {
    float dt, seconds;
    std::vector<Object>& objects;
    std::span<Material> materials;
};

struct Light {
    glm::vec3 position;
    float range;
    glm::vec3 intensity;
    float radius{};
    Brightness gain{1, 1};
    float minimumGain{};
};

// Direction follows the cosine/sine basis over a 24-hour cycle. Heights are
// the cosine of the hour angle, measured from noon. Radii are in radians.
struct DirectionalLight {
    glm::vec3 color{1};
    float irradiance{}, fullHeight{1}, radius{};
};

struct Environment {
    glm::vec3 noon{0, 1, 0}, evening{1, 0, 0};
    glm::vec2 daylight{0, 1};
    DirectionalLight sun, moon;
    glm::vec3 horizonTint{1};
    float tintHeight{1};
    glm::vec3 skyNight{}, skyDay{}, groundNight{}, groundDay{};
};

struct Scene {
    std::vector<Mesh> meshes;
    std::vector<Object> objects;
    std::vector<Material> materials;
    uint32_t textureSize{};
    std::vector<uint32_t> texturePixels;
    std::vector<Light> lights;
    Environment environment;
    // Empty uses the default sky. Supply a custom constant buffer and sky shaders together.
    std::vector<std::byte> sky;
    std::function<Camera(float)> camera;
    std::function<void(Frame)> update;

    void advance(float dt, float seconds) {
        if (!update) return;
        for (auto& object : objects) object.previous = object.transform;
        update({dt, seconds, objects, materials});
    }
};
} // namespace tatara
