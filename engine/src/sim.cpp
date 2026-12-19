#include <tatara/sim.hpp>
#include <glm/gtc/quaternion.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace tatara {
namespace {
float uniformScaleEstimate(const glm::mat4& m) {
    float sx = glm::length(glm::vec3(m[0]));
    float sy = glm::length(glm::vec3(m[1]));
    float sz = glm::length(glm::vec3(m[2]));
    return (sx + sy + sz) / 3.f;
}

glm::quat extractRotation(const glm::mat4& m) {
    glm::vec3 c0 = glm::vec3(m[0]);
    glm::vec3 c1 = glm::vec3(m[1]);
    glm::vec3 c2 = glm::vec3(m[2]);
    float l0 = glm::length(c0), l1 = glm::length(c1), l2 = glm::length(c2);
    if (l0 > 1e-6f) c0 /= l0; else c0 = {1, 0, 0};
    if (l1 > 1e-6f) c1 /= l1; else c1 = {0, 1, 0};
    if (l2 > 1e-6f) c2 /= l2; else c2 = {0, 0, 1};
    // Gram-Schmidt orthonormalization to guard against slight shear in blended matrices.
    c1 = c1 - c0 * glm::dot(c0, c1);
    float nl1 = glm::length(c1);
    c1 = nl1 > 1e-6f ? c1 / nl1 : glm::vec3(0, 1, 0);
    c2 = glm::cross(c0, c1);
    return glm::normalize(glm::quat_cast(glm::mat3(c0, c1, c2)));
}

void fnv1a(uint64_t& h, const void* data, size_t n) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= bytes[i];
        h *= 1099511628211ULL;
    }
}
} // namespace

uint64_t skeletonCompatibilityKey(std::span<const Joint> skeleton) {
    uint64_t h = 14695981039346656037ULL;
    uint32_t count = static_cast<uint32_t>(skeleton.size());
    fnv1a(h, &count, sizeof(count));
    for (const auto& j : skeleton) {
        fnv1a(h, &j.parent, sizeof(j.parent));
        uint32_t len = static_cast<uint32_t>(j.name.size());
        fnv1a(h, &len, sizeof(len));
        if (len) fnv1a(h, j.name.data(), len);
    }
    return h;
}

void evaluateColliders(std::span<const BodyCapsule> bind, std::span<const glm::mat4> skinJoints,
                       const glm::mat4& root, std::vector<WorldCapsule>& out, bool resetPrevious,
                       uint32_t firstJoint) {
    const bool keepHistory = !resetPrevious && out.size() == bind.size();
    out.resize(bind.size());
    for (size_t i = 0; i < bind.size(); ++i) {
        const auto& src = bind[i];
        const size_t jointSlot = static_cast<size_t>(firstJoint) + src.joint;
        if (jointSlot >= skinJoints.size())
            throw std::out_of_range("BodyCapsule joint index exceeds skeleton size");
        const glm::mat4 m = root * skinJoints[jointSlot];
        const float scale = std::max(1e-4f, uniformScaleEstimate(m));
        const glm::vec3 curA = glm::vec3(m * glm::vec4(src.a, 1.f));
        const glm::vec3 curB = glm::vec3(m * glm::vec4(src.b, 1.f));
        const float curRA = src.radiusA * scale;
        const float curRB = src.radiusB * scale;

        auto& dst = out[i];
        if (keepHistory) {
            dst.prevA = dst.a;
            dst.prevRadiusA = dst.radiusA;
            dst.prevB = dst.b;
            dst.prevRadiusB = dst.radiusB;
        } else {
            dst.prevA = curA;
            dst.prevRadiusA = curRA;
            dst.prevB = curB;
            dst.prevRadiusB = curRB;
        }
        dst.a = curA;
        dst.radiusA = curRA;
        dst.b = curB;
        dst.radiusB = curRB;
        dst.layers = src.layers;
        dst.friction = src.friction;
        dst.padding[0] = dst.padding[1] = 0;
    }
}

glm::vec3 projectTaperedCapsule(glm::vec3 point, const WorldCapsule& c, float margin,
                                bool* hit, glm::vec3* normal) {
    const glm::vec3 ab = c.b - c.a;
    const float len = glm::length(ab);
    glm::vec3 center = c.a;
    float radius = c.radiusA;
    glm::vec3 axis{0.f, 1.f, 0.f};
    float k = 0.f;

    if (len > 1e-6f) {
        axis = ab / len;
        // Cone slope k = (rB - rA) / len clamped to strictly non-degenerate range (-0.98, 0.98).
        k = std::clamp((c.radiusB - c.radiusA) / len, -0.98f, 0.98f);
        const glm::vec3 ap = point - c.a;
        const float z = glm::dot(ap, axis);
        const glm::vec3 perp = ap - z * axis;
        const float rho = glm::length(perp);
        // Closest medial-sphere station s* along the tapered cone axis.
        const float s = std::clamp(z + k * rho / std::sqrt(std::max(1e-6f, 1.f - k * k)), 0.f, len);
        center = c.a + s * axis;
        radius = c.radiusA + k * s;
    }

    const glm::vec3 y = point - center;
    const float dist = glm::length(y);
    const float target = radius + margin;
    // Allow 1e-6 m tolerance so a point already projected onto the surface does not re-trigger due to FP32 rounding.
    if (dist >= target - 1e-6f) {
        if (hit) *hit = false;
        if (normal) *normal = dist > 1e-6f ? y / dist : glm::vec3(0.f, 1.f, 0.f);
        return point;
    }

    glm::vec3 n;
    if (dist > 1e-6f) {
        n = y / dist;
    } else {
        // Taper-aware cone normal for exact on-axis points: sqrt(1 - k^2) * radial - k * axis.
        glm::vec3 ref = std::abs(axis.x) < 0.9f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 0.f, 1.f);
        glm::vec3 radial = glm::normalize(glm::cross(axis, ref));
        n = glm::normalize(std::sqrt(std::max(0.f, 1.f - k * k)) * radial - k * axis);
    }

    if (hit) *hit = true;
    if (normal) *normal = n;
    return center + n * target;
}

glm::mat4 interpolateTransform(const glm::mat4& a, const glm::mat4& b, float t) {
    t = std::clamp(t, 0.f, 1.f);
    glm::quat qa = extractRotation(a);
    glm::quat qb = extractRotation(b);
    if (glm::dot(qa, qb) < 0.f) qb = -qb;
    glm::mat4 out = glm::mat4_cast(glm::normalize(glm::slerp(qa, qb, t)));
    const float scale = glm::mix(uniformScaleEstimate(a), uniformScaleEstimate(b), t);
    out[0] *= scale;
    out[1] *= scale;
    out[2] *= scale;
    out[3] = glm::vec4(glm::mix(glm::vec3(a[3]), glm::vec3(b[3]), t), 1.f);
    return out;
}

FixedStepDriver::FixedStepDriver(FixedStepConfig config) : config_(config) {
    if (config_.stepSeconds <= 0.f) throw std::invalid_argument("FixedStepConfig::stepSeconds must be positive");
    if (config_.maxStepsPerFrame == 0) config_.maxStepsPerFrame = 1;
}

bool FixedStepDriver::needsReset(const SimPose& pose) const {
    if (!initialized_ || resetPending_) return true;
    if (pose.skinJoints.size() != prevSkinJoints_.size()) return true;
    if (pose.modelJoints.size() != prevModelJoints_.size()) return true;
    if (pose.firstJoint != prevFirstJoint_) return true;
    const float jump = glm::length(glm::vec3(pose.root[3]) - glm::vec3(prevTickRoot_[3]));
    return jump > config_.teleportDistance;
}

void FixedStepDriver::capturePose(const SimPose& pose) {
    prevTickRoot_ = pose.root;
    prevFrameRoot_ = pose.root;
    prevFrameSeconds_ = pose.seconds;
    simSeconds_ = pose.seconds;
    prevSkinJoints_.assign(pose.skinJoints.begin(), pose.skinJoints.end());
    prevModelJoints_.assign(pose.modelJoints.begin(), pose.modelJoints.end());
    prevFirstJoint_ = pose.firstJoint;
    initialized_ = true;
    resetPending_ = false;
}

bool FixedStepDriver::stepTick(const SimPose& tickPose, const WindField& wind, SimSolver& solver) {
    if (needsReset(tickPose)) {
        capturePose(tickPose);
        accumulator_ = 0.f;
        solver.reset(tickPose);
        return true;
    }

    const SimPose start{prevTickRoot_, prevSkinJoints_, prevModelJoints_, prevFirstJoint_, simSeconds_};
    const float nextSeconds = std::isfinite(tickPose.seconds) ? tickPose.seconds : (simSeconds_ + config_.stepSeconds);
    const SimPose end{tickPose.root, tickPose.skinJoints, tickPose.modelJoints, tickPose.firstJoint, nextSeconds};
    solver.step(config_.stepSeconds, start, end, wind);
    capturePose(end);
    return false;
}

StepResult FixedStepDriver::advance(float frameDt, const SimPose& framePose, const WindField& wind, SimSolver& solver) {
    if (needsReset(framePose)) {
        capturePose(framePose);
        accumulator_ = 0.f;
        solver.reset(framePose);
        return {0u, 0.f, true};
    }

    const float clampedDt = std::max(0.f, frameDt);
    const float maxFrameAccum = config_.stepSeconds * static_cast<float>(config_.maxStepsPerFrame);
    // On excessive frame backlog beyond maxStepsPerFrame + 1 tick, resync cleanly via reset instead of warping velocity.
    if (accumulator_ + clampedDt > maxFrameAccum + config_.stepSeconds) {
        capturePose(framePose);
        accumulator_ = 0.f;
        solver.reset(framePose);
        return {0u, 0.f, true};
    }

    const float segStartSeconds = prevFrameSeconds_;
    const glm::mat4 segStartRoot = prevFrameRoot_;
    const float segEndSeconds = segStartSeconds + clampedDt;

    accumulator_ += clampedDt;
    uint32_t steps = 0;
    while (accumulator_ >= config_.stepSeconds - 1e-6f && steps < config_.maxStepsPerFrame) {
        const float nextSimSeconds = simSeconds_ + config_.stepSeconds;
        const float uEnd = clampedDt > 1e-6f
            ? std::clamp((nextSimSeconds - segStartSeconds) / clampedDt, 0.f, 1.f)
            : 1.f;
        const glm::mat4 endRoot = interpolateTransform(segStartRoot, framePose.root, uEnd);

        // Pass exact tick start/end roots without interpolating skinning matrices (model * inverseBind).
        const SimPose start{prevTickRoot_, prevSkinJoints_, prevModelJoints_, prevFirstJoint_, simSeconds_};
        const SimPose end{endRoot, framePose.skinJoints, framePose.modelJoints, framePose.firstJoint, nextSimSeconds};
        solver.step(config_.stepSeconds, start, end, wind);

        prevTickRoot_ = endRoot;
        simSeconds_ = nextSimSeconds;
        prevSkinJoints_.assign(framePose.skinJoints.begin(), framePose.skinJoints.end());
        prevModelJoints_.assign(framePose.modelJoints.begin(), framePose.modelJoints.end());
        prevFirstJoint_ = framePose.firstJoint;

        accumulator_ = std::max(0.f, accumulator_ - config_.stepSeconds);
        ++steps;
    }

    prevFrameRoot_ = framePose.root;
    prevFrameSeconds_ = segEndSeconds;
    return {steps, std::clamp(accumulator_ / config_.stepSeconds, 0.f, 1.f), false};
}
} // namespace tatara
