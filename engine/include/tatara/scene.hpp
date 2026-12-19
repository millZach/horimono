#pragma once
#include <tatara/camera.hpp>
#include <tatara/eye_adapt.h>
#include <tatara/input.hpp>
#include <glm/gtc/quaternion.hpp>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace tatara {
// Values at either end of the scene's daylight transition. Equal endpoints
// keep an emitter at constant power regardless of the hour.
struct Brightness {
    float night{}, day{};
};

enum class TextureFormat : uint32_t { bc7Srgb, bc5, bc7 };
struct Texture {
    TextureFormat format{};
    uint32_t size{};
    std::vector<std::byte> blocks; // Complete mip chain, largest level first.
};

inline constexpr uint32_t noTexture = UINT32_MAX;

// Linear factors. The surface texture packs occlusion, roughness and metalness.
struct Material {
    glm::vec3 color{1};
    float reflectance = .04f;
    float roughness = .5f, metallic = 0, normalScale = 1, transmission = 0;
    uint32_t albedoMap{}, normalMap{}, surfaceMap{}, emissiveMap = noTexture;
    Brightness emission{};
    float opacity = 1, occlusionStrength = 1;
    glm::vec3 emissiveColor{};
    uint32_t doubleSided{};
    uint32_t flags{};
    float scatterWeight{}, scatterScale{}, aux{};
};

struct Vertex {
    glm::vec3 position{};
    uint32_t material{};
    glm::vec3 normal{};
    uint32_t tint = 0xffffffffu;
    glm::vec4 tangent{};
    glm::vec2 uv{};
    glm::vec2 wind{};
};

struct Influences {
    uint32_t joints{}; // Four palette indices, low byte first.
    glm::vec4 weights{};
};

// One isotropic source per emissive primitive in model space. Multiplying
// the linear texture mean by the live material gives its radiance.
struct Emitter {
    glm::vec3 center{};
    float radius{};
    glm::vec3 mean{1};
    float area{};
    uint32_t material{};
};

// Placements of a mesh also share its pose. An empty influence array
// leaves rigid geometry on the static path.
struct Mesh {
    std::vector<Vertex> vertices;
    std::vector<uint32_t> indices;
    uint32_t objectCount{};
    bool masked{};
    bool clear{};
    std::vector<Influences> influences;
    uint32_t firstJoint{};
    std::vector<Emitter> emitters;
};

// A placement references immutable mesh data. Keeping its history here lets
// objects move in the list without inheriting another object's motion.
struct Object {
    uint32_t mesh{};
    glm::mat4 transform{1};
    glm::mat4 previous = transform;
    // Engine-assigned tag tying a loaded placement to its dynamic wind candidate
    // across list reorders and erasures without writing out of bounds or touching
    // other objects' meshes. Limits: erasing a tree object removes only that mesh
    // part (wood and needles can be separate objects, and any load-split static
    // trunk object remains behind), a tree added after World::load never sways,
    // and a copied tree shares the original's slot and distance rather than
    // tracking its own. UINT32_MAX for non-wind objects.
    uint32_t windTag = UINT32_MAX;
    // Hidden placements stay in Scene::objects (keeping Scene::objects indices and
    // skinning intact, while raster draws, ray queries, and emitter instance IDs
    // pack visible objects only).
    bool hidden = false;
};

// One fixed-step simulation pose captured by the scene's outer clock (no game concepts).
struct SimulationTickPose {
    glm::mat4 root{1};
    std::vector<glm::mat4> skinJoints; // Subject rig joint palette at this tick
};

// Fixed-step tick stream produced by a scene's update callback for downstream GPU solvers.
struct SimulationStepStream {
    bool active = false;                    // True when the scene drives its own fixed-step clock
    float displayAlpha = 1.f;               // Display interpolation alpha [0, 1] matching drawn pose
    std::vector<SimulationTickPose> ticks;  // Fixed ticks executed this frame, in order
};

struct Frame {
    float dt, seconds;
    std::vector<Object>& objects;
    std::span<Material> materials;
    std::span<glm::mat4> joints;
    Input input;
    float hours = 12;
    std::optional<glm::vec3>* windFocus = nullptr;
    SimulationStepStream* simSteps = nullptr;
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

struct CollisionMesh {
    std::string name;
    std::vector<glm::vec3> vertices;
    std::vector<uint32_t> indices;
};

struct Pose {
    std::string name;
    glm::vec3 position{};
    glm::quat rotation{1, 0, 0, 0};
};

struct NamedCamera {
    Pose pose;
    float verticalFov{};
};

struct Sun {
    float hour{};
    glm::vec3 direction{};
    // Negative fields are absent. An authored zero is significant.
    glm::vec3 color{-1};
    float strength = -1, angleDegrees = -1;
};

struct Air {
    glm::vec3 color{};
    std::vector<glm::vec2> stops; // Metres, fraction of air colour
};

struct Wind {
    glm::vec3 direction{0.8f, 0.f, 0.6f};
    float strength = 0.f;
    glm::vec3 origin{};
    float activeRadius = 43.f;
    float fadeStart = 36.f;
    float fadeEnd = 46.f;
    float time = 0.f;
    std::optional<glm::vec3> focus = std::nullopt;
    glm::vec3 focusPoint() const { return focus.value_or(origin); }
};

struct StrandHairAttachment {
    std::filesystem::path groomPath;
    size_t firstObject{};
    size_t objectCount{};
    size_t firstJoint{};
    uint64_t skeletonKey{};
    std::vector<glm::mat4> bindMatrices; // inverse(joint.inverseBind) per skeleton joint
};

struct Scene {
    std::vector<Mesh> meshes;
    std::vector<Object> objects;
    std::vector<Material> materials;
    std::vector<glm::mat4> joints;
    std::vector<std::string> materialNames;
    std::vector<Texture> textures;
    std::vector<CollisionMesh> collisionMeshes;
    std::vector<Object> colliders;
    std::vector<NamedCamera> cameras;
    std::vector<Pose> markers;
    Sun sun;
    float exposureStops = .9f;
    bool eyeAdaptation = false;
    bool hasEyeAnchor = false;
    float eyeAnchorLog2 = 0.f;
    glm::vec2 exposureRangeStops{eyeMinOffsetStops, eyeMaxOffsetStops};
    Air air;
    Wind wind;
    // Generated textures can still be supplied as an uncompressed layer array.
    uint32_t textureSize{};
    std::vector<uint32_t> texturePixels;
    std::vector<Light> lights;
    Environment environment;
    // Empty uses the default sky. Supply a custom constant buffer and sky shaders together.
    std::vector<std::byte> sky;
    std::function<Camera(float)> camera;
    bool followCamera{};
    std::function<void(Frame)> update;
    std::function<glm::vec3()> subjectPosition;
    std::optional<StrandHairAttachment> strandHair;
    // Set by any simulated attachment (hair, cloth, etc.) that steps on the character's fixed clock.
    bool wantsSimSteps = false;
    SimulationStepStream simSteps;

    void advance(float dt, float seconds, Input input = {}, float hours = 12) {
        wind.time = seconds;
        simSteps.active = false;
        simSteps.displayAlpha = 1.f;
        simSteps.ticks.clear();
        if (!update) return;
        for (auto& object : objects) object.previous = object.transform;
        const bool recordSimSteps = wantsSimSteps || strandHair.has_value();
        update({dt, seconds, objects, materials, joints, input, hours, &wind.focus,
                recordSimSteps ? &simSteps : nullptr});
    }
};

// Normalized direction to the active directional light (sun or moon) at hours.
glm::vec3 lightDirection(const Scene& scene, float hours);
} // namespace tatara
