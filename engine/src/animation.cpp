#include <tatara/animation.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace tatara {
namespace {
Transform mix(const Transform& a, const Transform& b, float f) {
    return {glm::mix(a.translation, b.translation, f), glm::normalize(glm::slerp(a.rotation, b.rotation, f)),
            glm::mix(a.scale, b.scale, f)};
}

struct Keys {
    size_t a, b;
    float fraction;
};

Keys keys(const Clip& clip, float seconds, bool loop) {
    if (clip.trajectory.size() < 2) throw std::invalid_argument("A clip needs at least two keys");
    float end = clip.duration();
    float t = loop ? seconds - end * std::floor(seconds / end) : seconds;
    float frame = std::clamp(t, 0.f, end) * samplesPerSecond;
    auto first = std::min(static_cast<size_t>(frame), clip.trajectory.size() - 2);
    return {first, first + 1, std::min(frame - static_cast<float>(first), 1.f)};
}

Motion compose(const Motion& a, const Motion& b) {
    return {a.translation + a.rotation * b.translation, glm::normalize(a.rotation * b.rotation)};
}

Motion inverse(const Motion& m) {
    auto q = glm::conjugate(m.rotation);
    return {q * -m.translation, q};
}

Motion trajectory(const Clip& clip, float seconds, bool loop) {
    auto [i, j, f] = keys(clip, seconds, loop);
    const auto& a = clip.trajectory[i];
    const auto& b = clip.trajectory[j];
    Motion result{glm::mix(a.translation, b.translation, f), glm::normalize(glm::slerp(a.rotation, b.rotation, f))};
    if (loop) {
        // Accumulate completed cycles, including a change of heading.
        int cycles = static_cast<int>(std::floor(seconds / clip.duration()));
        auto stride = cycles < 0 ? inverse(clip.trajectory.back()) : clip.trajectory.back();
        for (auto n = std::abs(cycles); n; n >>= 1) {
            if (n & 1) result = compose(stride, result);
            stride = compose(stride, stride);
        }
    }
    return result;
}
} // namespace

glm::mat4 Transform::matrix() const {
    auto result = glm::scale(glm::mat4_cast(rotation), scale);
    result[3] = glm::vec4(translation, 1);
    return result;
}

void sample(const Clip& clip, float seconds, bool loop, std::span<Transform> pose) {
    auto [i, j, f] = keys(clip, seconds, loop);
    if (clip.poses.size() != pose.size() * clip.trajectory.size())
        throw std::invalid_argument("Clip does not match pose size");
    for (size_t k = 0; k < pose.size(); ++k)
        pose[k] = mix(clip.poses[i * pose.size() + k], clip.poses[j * pose.size() + k], f);
}

Motion movement(const Clip& clip, float from, float to, bool loop) {
    return compose(inverse(trajectory(clip, from, loop)), trajectory(clip, to, loop));
}

Motion blend(std::span<const WeightedClip> clips, float fromPhase, float toPhase, std::span<Transform> pose) {
    if (pose.size() > maxJoints) throw std::invalid_argument("Too many joints to blend");
    std::array<Transform, maxJoints> scratch;
    Motion result;
    float total = 0;
    for (const auto& [clip, weight] : clips) {
        if (weight <= 0) continue;
        const float start = fromPhase * clip.duration(), end = toPhase * clip.duration();
        auto part = total == 0 ? pose : std::span(scratch).first(pose.size());
        sample(clip, end, true, part);
        auto delta = movement(clip, start, end, true);
        total += weight;
        float f = weight / total;
        if (part.data() != pose.data())
            for (size_t k = 0; k < pose.size(); ++k) pose[k] = mix(pose[k], part[k], f);
        result.translation = glm::mix(result.translation, delta.translation, f);
        result.rotation = glm::normalize(glm::slerp(result.rotation, delta.rotation, f));
    }
    if (total == 0) throw std::invalid_argument("No positive clip weights");
    return result;
}

void crossFade(std::span<const Transform> from, std::span<Transform> to, float progress) {
    if (from.size() != to.size()) throw std::invalid_argument("Cannot cross-fade different pose sizes");
    for (size_t i = 0; i < to.size(); ++i) to[i] = mix(from[i], to[i], std::clamp(progress, 0.f, 1.f));
}

void modelMatrices(const Skeleton& skeleton, std::span<const Transform> pose, std::span<glm::mat4> output) {
    if (skeleton.size() != pose.size() || output.size() != pose.size())
        throw std::invalid_argument("Pose does not match skeleton");
    for (size_t i = 0; i < skeleton.size(); ++i) {
        auto parent = skeleton[i].parent;
        output[i] = pose[i].matrix();
        if (parent != UINT32_MAX) {
            if (parent >= i) throw std::invalid_argument("Parent must precede child");
            output[i] = output[parent] * output[i];
        }
    }
}
} // namespace tatara
