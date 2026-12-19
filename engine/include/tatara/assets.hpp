#pragma once
#include <tatara/animation.hpp>
#include <tatara/scene.hpp>
#include <filesystem>
#include <map>

namespace tatara {
// Both BC5 and BC7 use 16 bytes for each 4x4 block, even at 2x2 and 1x1.
constexpr size_t mipBytes(uint32_t side) {
    size_t blocks = (side + 3u) / 4u;
    return blocks * blocks * 16;
}

constexpr size_t textureBytes(uint32_t side) {
    size_t bytes = 0;
    for (; side; side >>= 1) bytes += mipBytes(side);
    return bytes;
}

// Loads only the versioned binary cache. The application chooses a camera
// and supplies its lighting model before calling run().
Scene loadScene(const std::filesystem::path& path);

// A named view in a rig's local space, with an optional static pose and
// comparison lighting hint. Engine code names no game concept.
struct RigCamera {
    NamedCamera view;
    LocalPose pose; // Empty uses the skeleton's bind rest pose.
    float hour = -1.f; // Negative uses the scene's own default hour.
    bool alignLight{};
    float lightAzimuth{}; // Radians to viewer's left of the camera axis.
    bool hasExposure{};
    float exposureStops{}; // Overrides scene exposure_stops for this camera when hasExposure is true.
};

// A rig can consist of several skinned meshes sharing one palette.
struct Rig {
    Skeleton skeleton;
    std::map<std::string, Clip> clips;
    std::vector<RigCamera> cameras;
    size_t firstObject{}, objectCount{}, firstJoint{};
    void pose(Frame frame, glm::mat4 transform, std::span<const Transform> local) const;
};
// Inspect available motions without appending the rig to the scene.
std::vector<std::string> clipNames(const std::filesystem::path& path);
// Load only root trajectories from a cooked rig, without appending its meshes.
std::map<std::string, std::vector<Motion>> loadTrajectories(const std::filesystem::path& path);
Rig loadRig(Scene& scene, const std::filesystem::path& path);
} // namespace tatara
