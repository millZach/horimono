#pragma once
#include <glm/gtc/quaternion.hpp>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace tatara {
inline constexpr uint32_t maxJoints = 128;
inline constexpr uint32_t samplesPerSecond = 30;

struct Transform {
    glm::vec3 translation{};
    glm::quat rotation{1, 0, 0, 0};
    glm::vec3 scale{1};
    glm::mat4 matrix() const;
};

struct Joint {
    std::string name;
    uint32_t parent = UINT32_MAX; // Parents precede children.
    Transform rest;
    glm::mat4 inverseBind{1};
};
using Skeleton = std::vector<Joint>;
using LocalPose = std::vector<Transform>;

struct Motion {
    glm::vec3 translation{};
    glm::quat rotation{1, 0, 0, 0};
};

struct Clip {
    // Both arrays include the last key. Poses are frame-major with root
    // movement removed. The separate trajectory starts at the identity.
    LocalPose poses;
    std::vector<Motion> trajectory;
    float duration() const { return static_cast<float>(trajectory.size() - 1) / samplesPerSecond; }
};

void sample(const Clip& clip, float seconds, bool loop, std::span<Transform> pose);
Motion movement(const Clip& clip, float from, float to, bool loop);

struct WeightedClip {
    const Clip& clip;
    float weight;
};
// Sample in phase, so corresponding keys stay together across different
// durations. One cycle is [0,1]. Returns the blended delta in local space.
Motion blend(std::span<const WeightedClip> clips, float fromPhase, float toPhase, std::span<Transform> pose);
void crossFade(std::span<const Transform> from, std::span<Transform> to, float progress);
void modelMatrices(const Skeleton& skeleton, std::span<const Transform> pose, std::span<glm::mat4> output);
} // namespace tatara
