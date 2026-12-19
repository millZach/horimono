#include "hair_sim.hpp"
#include "buffer.hpp"
#include "gpu.hpp"
#include <tatara/application.hpp>
#include <glm/gtc/quaternion.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace tatara {
namespace {
constexpr uint32_t kSolveFlagReset = 1u << 0;
constexpr uint32_t kSolveFlagEnableVolume = 1u << 1;
constexpr uint32_t kMaxSubsteps = 8u;
constexpr float kTwoPi = 6.2831853071795864769f;

struct HeadCapsuleGpu {
    glm::vec3 a{};
    float radiusA{};
    glm::vec3 b{};
    float radiusB{};
    float friction{};
    float padding[3]{};
};
static_assert(sizeof(HeadCapsuleGpu) == 48);

struct SubstepDataGpu {
    glm::vec4 qCol0{};         // xyz = col0 of Q = R_{s+1}^T * R_{s-1}, w = h
    glm::vec4 qCol1{};         // xyz = col1 of Q, w = h * h
    glm::vec4 qCol2{};         // xyz = col2 of Q, w = dragCoeff
    glm::vec4 mdCol0{};        // xyz = col0 of R_{s+1}^T * (R_{s+1} - 2 R_s + R_{s-1}) / h^2
    glm::vec4 mdCol1{};        // xyz = col1
    glm::vec4 mdCol2{};        // xyz = col2
    glm::vec4 linInertial{};   // xyz = R_{s+1}^T * (c_{s+1} - 2 c_s + c_{s-1}) / h^2
    glm::vec4 gDelta{};        // xyz = R_{s+1}^T * gWorld - bindGravity
    glm::vec4 windMinusHead{}; // xyz = R_{s+1}^T * (windWorld - headLinVelWorld)
    glm::vec4 headAngVel{};    // xyz = local head angular velocity (rad/s)
};
static_assert(sizeof(SubstepDataGpu) == 160);

struct SolveParamsGpu {
    uint32_t guideCount{};
    uint32_t slotStride{};
    uint32_t capsuleCount{};
    uint32_t substeps{};
    uint32_t flags{};
    float dampingZeta{};
    float dftlDamping{};
    float accelCap{};
    float velCap{};
    float contactMargin{};
    float volumeEta{};
    float volumeOmega2{};
    SubstepDataGpu sub[kMaxSubsteps]{};
};
static_assert(sizeof(SolveParamsGpu) == 48 + 160 * kMaxSubsteps);

struct PinnedPrecompGpu {
    glm::vec4 edgeTanL{};  // xyz = unit rest tangent t_i, w = LDL^T subdiagonal L_i
    glm::vec4 edgeBInvD{}; // x = strain budget B_i, y = 1 / D_i, z = 0.75 * guideOmega0, w = 0
};
static_assert(sizeof(PinnedPrecompGpu) == 32);

struct DisplayGuidePointGpu {
    glm::vec4 dispPosOk{};
    glm::vec4 restPosPad{};
    glm::vec4 qDelta{};
};
static_assert(sizeof(DisplayGuidePointGpu) == 48);

struct DisplayParamsGpu {
    uint32_t guideCount{};
    uint32_t strandCount{};
    uint32_t pointsPerStrand{};
    uint32_t proxyVertexCount{};
    float displayAlpha{};
    uint32_t resetHistoryFromStrand{};
    uint32_t totalRenderPoints{};
    uint32_t slotStride{};
};
static_assert(sizeof(DisplayParamsGpu) == 32);

bool isFiniteVec3(glm::vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool isValidVec3(glm::vec3 v, glm::vec3 rest, float maxDist) {
    if (!isFiniteVec3(v)) return false;
    glm::vec3 d = v - rest;
    float d2 = glm::dot(d, d);
    return std::isfinite(d2) && d2 <= maxDist * maxDist;
}

bool isValidQuat(glm::vec4 q) {
    if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w)) return false;
    float l2 = glm::dot(q, q);
    return std::isfinite(l2) && l2 > 0.25f && l2 < 4.0f;
}

glm::vec3 mulCols(glm::vec3 c0, glm::vec3 c1, glm::vec3 c2, glm::vec3 v) {
    return c0 * v.x + c1 * v.y + c2 * v.z;
}

glm::vec3 clipVec(glm::vec3 v, float maxLen) {
    float l2 = glm::dot(v, v);
    if (l2 > maxLen * maxLen) return v * (maxLen / std::sqrt(l2));
    return v;
}

glm::vec3 safeNormalize(glm::vec3 v, glm::vec3 fallback) {
    float l2 = glm::dot(v, v);
    if (l2 > 1e-12f) return v / std::sqrt(l2);
    return fallback;
}

glm::vec3 quatRotate(glm::vec4 q, glm::vec3 v) {
    glm::vec3 qv{q.x, q.y, q.z};
    glm::vec3 t = 2.0f * glm::cross(qv, v);
    return v + q.w * t + glm::cross(qv, t);
}

glm::vec4 quatMul(glm::vec4 a, glm::vec4 b) {
    glm::vec3 av{a.x, a.y, a.z};
    glm::vec3 bv{b.x, b.y, b.z};
    return {a.w * bv + b.w * av + glm::cross(av, bv), a.w * b.w - glm::dot(av, bv)};
}

glm::vec4 quatDelta(glm::vec4 qCurr, glm::vec4 qRest) {
    glm::vec4 q = quatMul(qCurr, {-qRest.x, -qRest.y, -qRest.z, qRest.w});
    float l2 = glm::dot(q, q);
    return l2 > 1e-12f ? (q / std::sqrt(l2)) : glm::vec4(0.f, 0.f, 0.f, 1.f);
}

glm::vec4 nlerpHemisphere(glm::vec4 a, glm::vec4 b, float t) {
    if (glm::dot(a, b) < 0.0f) b = -b;
    glm::vec4 r = glm::mix(a, b, t);
    float l2 = glm::dot(r, r);
    return l2 > 1e-12f ? (r / std::sqrt(l2)) : glm::vec4(0.f, 0.f, 0.f, 1.f);
}

glm::vec4 quatFromBasis(glm::vec3 x, glm::vec3 y, glm::vec3 z) {
    float tr = x.x + y.y + z.z;
    glm::vec4 q;
    if (tr > 0.0f) {
        float s = std::sqrt(tr + 1.0f) * 2.0f;
        q = {(y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, 0.25f * s};
    } else if (x.x > y.y && x.x > z.z) {
        float s = std::sqrt(1.0f + x.x - y.y - z.z) * 2.0f;
        q = {0.25f * s, (x.y + y.x) / s, (z.x + x.z) / s, (y.z - z.y) / s};
    } else if (y.y > z.z) {
        float s = std::sqrt(1.0f + y.y - x.x - z.z) * 2.0f;
        q = {(x.y + y.x) / s, 0.25f * s, (y.z + z.y) / s, (z.x - x.z) / s};
    } else {
        float s = std::sqrt(1.0f + z.z - x.x - y.y) * 2.0f;
        q = {(z.x + x.z) / s, (y.z + z.y) / s, 0.25f * s, (x.y - y.x) / s};
    }
    float l2 = glm::dot(q, q);
    return l2 > 1e-12f ? (q / std::sqrt(l2)) : glm::vec4(0.f, 0.f, 0.f, 1.f);
}

glm::vec3 transportNormal(glm::vec3 uPrev, glm::vec3 tPrev, glm::vec3 tCurr) {
    glm::vec3 axis = glm::cross(tPrev, tCurr);
    float sinA = glm::length(axis);
    float cosA = std::clamp(glm::dot(tPrev, tCurr), -1.0f, 1.0f);
    glm::vec3 ui = uPrev;
    if (sinA > 1e-5f) {
        glm::vec3 ax = axis / sinA;
        ui = ui * cosA + glm::cross(ax, ui) * sinA + ax * (glm::dot(ax, ui) * (1.0f - cosA));
    } else if (cosA < 0.0f) {
        ui = -uPrev;
    }
    ui = ui - tCurr * glm::dot(ui, tCurr);
    float ul2 = glm::dot(ui, ui);
    if (ul2 > 1e-12f) return ui / std::sqrt(ul2);
    glm::vec3 ref = std::abs(tCurr.x) < 0.85f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 1.f, 0.f);
    return safeNormalize(glm::cross(ref, tCurr), {0.f, 0.f, 1.f});
}

bool evalCapsuleContact(glm::vec3 cand, const HeadCapsuleGpu& c, float margin,
                        glm::vec3& outNormal, float& outTarget, glm::vec3& outCenter) {
    glm::vec3 ab = c.b - c.a;
    float len = glm::length(ab);
    glm::vec3 center = c.a;
    float rad = c.radiusA;
    glm::vec3 axis{0.f, 1.f, 0.f};
    float k = 0.0f;
    if (len > 1e-6f) {
        axis = ab / len;
        k = std::clamp((c.radiusB - c.radiusA) / len, -0.98f, 0.98f);
        glm::vec3 ap = cand - c.a;
        float z = glm::dot(ap, axis);
        float rho = glm::length(ap - z * axis);
        float s = std::clamp(z + k * rho / std::sqrt(std::max(1e-6f, 1.0f - k * k)), 0.0f, len);
        center = c.a + s * axis;
        rad = c.radiusA + k * s;
    }
    glm::vec3 y = cand - center;
    float dist = glm::length(y);
    float target = rad + margin;
    outCenter = center;
    outTarget = target;
    if (dist >= target - 1e-6f) {
        outNormal = dist > 1e-6f ? (y / dist) : glm::vec3(0.f, 1.f, 0.f);
        return false;
    }
    if (dist > 1e-6f) {
        outNormal = y / dist;
    } else {
        glm::vec3 ref = std::abs(axis.x) < 0.9f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 0.f, 1.f);
        glm::vec3 radial = safeNormalize(glm::cross(axis, ref), {0.f, 1.f, 0.f});
        outNormal = safeNormalize(std::sqrt(std::max(0.0f, 1.0f - k * k)) * radial - k * axis, {0.f, 1.f, 0.f});
    }
    return true;
}

bool projectDirectionCapsule(glm::vec3 parentPos, glm::vec3& u, float segLen, const HeadCapsuleGpu& c, float margin,
                             glm::vec3& hitNormal) {
    glm::vec3 cand = parentPos + u * segLen;
    glm::vec3 n{}, center{};
    float target = 0.0f;
    if (!evalCapsuleContact(cand, c, margin, n, target, center)) {
        hitNormal = {0.f, 1.f, 0.f};
        return false;
    }
    hitNormal = n;
    float bPlane = glm::dot(n, center) + target;
    float req = std::clamp((bPlane - glm::dot(n, parentPos)) / std::max(segLen, 1e-5f), -1.0f, 1.0f);
    float nu = glm::dot(n, u);
    if (nu >= req) return true;
    if (req >= 0.9999f) {
        u = n;
        return true;
    }
    glm::vec3 tang = u - nu * n;
    float tLen = glm::length(tang);
    if (tLen < 1e-6f) {
        glm::vec3 ref = std::abs(n.y) < 0.9f ? glm::vec3(0.f, 1.f, 0.f) : glm::vec3(1.f, 0.f, 0.f);
        tang = safeNormalize(glm::cross(n, ref), {1.f, 0.f, 0.f});
    } else {
        tang /= tLen;
    }
    u = safeNormalize(req * n + std::sqrt(std::max(0.0f, 1.0f - req * req)) * tang, n);
    return true;
}

void extractTransform(const glm::mat4& m, glm::mat3& rot, glm::vec3& pos, float& scale) {
    glm::vec3 c0 = glm::vec3(m[0]);
    glm::vec3 c1 = glm::vec3(m[1]);
    glm::vec3 c2 = glm::vec3(m[2]);
    float l0 = glm::length(c0), l1 = glm::length(c1), l2 = glm::length(c2);
    scale = std::max(1e-4f, (l0 + l1 + l2) / 3.0f);
    c0 = l0 > 1e-6f ? c0 / l0 : glm::vec3(1.f, 0.f, 0.f);
    c1 = l1 > 1e-6f ? c1 / l1 : glm::vec3(0.f, 1.f, 0.f);
    c1 = c1 - c0 * glm::dot(c0, c1);
    float nl1 = glm::length(c1);
    c1 = nl1 > 1e-6f ? c1 / nl1 : glm::vec3(0.f, 1.f, 0.f);
    c2 = glm::cross(c0, c1);
    rot = glm::mat3(c0, c1, c2);
    pos = glm::vec3(m[3]);
}

glm::vec3 quatLog(glm::quat q) {
    q = glm::normalize(q);
    if (q.w < 0.0f) q = -q;
    glm::vec3 v{q.x, q.y, q.z};
    float sinHalf = glm::length(v);
    if (sinHalf < 1e-6f) return 2.0f * v;
    float halfAngle = std::atan2(sinHalf, std::clamp(q.w, -1.0f, 1.0f));
    return (2.0f * halfAngle / sinHalf) * v;
}

glm::quat quatExp(glm::vec3 theta) {
    float angle = glm::length(theta);
    if (angle < 1e-6f) return glm::normalize(glm::quat(1.0f, 0.5f * theta.x, 0.5f * theta.y, 0.5f * theta.z));
    float half = 0.5f * angle;
    float s = std::sin(half) / angle;
    return glm::quat(std::cos(half), theta.x * s, theta.y * s, theta.z * s);
}

glm::mat4 headWorldTransform(const SimPose& pose, const GroomAsset& asset) {
    if (pose.modelJoints.empty()) return pose.root;
    const size_t slot = static_cast<size_t>(pose.firstJoint) + asset.rootJoint;
    if (slot >= pose.modelJoints.size())
        throw std::out_of_range("GroomAsset::rootJoint exceeds SimPose::modelJoints size");
    return pose.root * pose.modelJoints[slot];
}

std::vector<float> computeGuideTravelBounds(const GroomAsset& asset) {
    std::vector<float> bounds(asset.guides.size(), 0.5f);
    for (size_t gi = 0; gi < asset.guides.size(); ++gi) {
        const auto& g = asset.guides[gi];
        float totalLen = 0.0f;
        for (uint32_t k = 0; k + 1u < g.pointCount; ++k) {
            totalLen += std::max(0.0f, asset.guidePoints[g.firstPoint + k].restLength);
        }
        // Triangle inequality guarantees ||x_k - r_k|| <= 2 * totalLen for any inextensible chain.
        bounds[gi] = std::max(0.05f, 2.0f * totalLen + 0.05f);
    }
    return bounds;
}

// Precompute float64 LDL^T factors for the fixed tridiagonal tangent-stretch matrix M = J J^T + eps I
// and exact quadratic strain budgets B_i = (2*tau - tau^2)*l_i^2 - |dot(e,e) - l_i^2| (tau = 0.00085)
// once at asset load so CPU and GPU share identical precomputed factors for doubly-pinned guides.
std::vector<PinnedPrecompGpu> computePinnedPrecomp(const GroomAsset& asset) {
    constexpr double kEps = 1e-5;
    constexpr double kTau = 0.00085;
    constexpr double kTauQuad = 2.0 * kTau - kTau * kTau; // 0.0016992775

    std::vector<PinnedPrecompGpu> out(asset.guidePoints.size());
    for (const auto& g : asset.guides) {
        const uint32_t n = std::min(g.pointCount, 32u);
        if (n == 0u || g.firstPoint + n > asset.guidePoints.size()) continue;
        const float omegaAvg = 0.75f * asset.guidePoints[g.firstPoint].globalOmega;
        std::array<glm::dvec3, 32> tang{};
        std::array<double, 32> diag{};

        for (uint32_t i = 0u; i + 1u < n; ++i) {
            const uint32_t pt = g.firstPoint + i;
            const auto& gp0 = asset.guidePoints[pt];
            const auto& gp1 = asset.guidePoints[pt + 1u];
            const glm::dvec3 e = glm::dvec3(gp1.restPosition) - glm::dvec3(gp0.restPosition);
            const double eLen = glm::length(e);
            tang[i] = eLen > 1e-12 ? (e / eLen) : glm::dvec3(0.0, -1.0, 0.0);

            const double restL = std::max(1e-4, static_cast<double>(gp0.restLength));
            const double l2 = restL * restL;
            const double B = std::max(0.0, kTauQuad * l2 - std::abs(glm::dot(e, e) - l2));

            const double w0 = std::max(0.0, static_cast<double>(gp0.invMass));
            const double w1 = std::max(0.0, static_cast<double>(gp1.invMass));
            const double a = (i == 0u) ? 0.0 : (-w0 * glm::dot(tang[i - 1u], tang[i]));
            const double b = w0 + w1 + kEps;
            const double L = (i == 0u) ? 0.0 : (a / diag[i - 1u]);
            const double D = std::max(1e-6, b - L * a);
            diag[i] = D;

            out[pt].edgeTanL = {static_cast<float>(tang[i].x), static_cast<float>(tang[i].y),
                                static_cast<float>(tang[i].z), static_cast<float>(L)};
            out[pt].edgeBInvD = {static_cast<float>(B), static_cast<float>(1.0 / D), omegaAvg, 0.0f};
        }
        out[g.firstPoint + n - 1u].edgeTanL = {0.f, 0.f, 0.f, 0.f};
        out[g.firstPoint + n - 1u].edgeBInvD = {0.f, 0.f, omegaAvg, 0.f};
    }
    return out;
}

void buildProxyBuffers(const GroomAsset& asset, std::vector<Vertex>& restVerts, std::vector<uint32_t>& indices,
                       uint32_t& opaqueIndexCount, uint32_t& maskedIndexCount) {
    const uint32_t opVerts = static_cast<uint32_t>(asset.proxyOpaque.vertices.size());
    const uint32_t mkVerts = static_cast<uint32_t>(asset.proxyMasked.vertices.size());
    restVerts.clear();
    restVerts.reserve(static_cast<size_t>(opVerts) + mkVerts);
    restVerts.insert(restVerts.end(), asset.proxyOpaque.vertices.begin(), asset.proxyOpaque.vertices.end());
    restVerts.insert(restVerts.end(), asset.proxyMasked.vertices.begin(), asset.proxyMasked.vertices.end());

    opaqueIndexCount = static_cast<uint32_t>(asset.proxyOpaque.indices.size());
    maskedIndexCount = static_cast<uint32_t>(asset.proxyMasked.indices.size());
    indices.clear();
    indices.reserve(static_cast<size_t>(opaqueIndexCount) + maskedIndexCount);
    indices.insert(indices.end(), asset.proxyOpaque.indices.begin(), asset.proxyOpaque.indices.end());
    for (uint32_t idx : asset.proxyMasked.indices) indices.push_back(idx + opVerts);

    if (!restVerts.empty() && asset.proxyBindings.size() != restVerts.size()) {
        throw std::invalid_argument("GroomAsset::proxyBindings count must match proxyOpaque + proxyMasked vertex count");
    }
}

uint32_t chooseSlotStride(const GroomAsset& asset) {
    uint32_t maxPts = 0;
    for (const auto& g : asset.guides) maxPts = std::max(maxPts, g.pointCount);
    if (maxPts > 32u) throw std::invalid_argument("HairSim supports at most 32 points per guide strand");
    return maxPts > 16u ? 32u : 16u;
}

void prepareTickParams(float dt, const SimPose& start, const SimPose& end, const glm::mat4& prevTickHead,
                       const WindField& wind, const GroomAsset& asset, const HairSimConfig& config,
                       std::vector<WorldCapsule>& worldCapsules, bool resetPrevCapsules,
                       SolveParamsGpu& outParams, std::vector<HeadCapsuleGpu>& outCapsules,
                       glm::mat4& outHeadStart, glm::mat4& outHeadEnd) {
    outHeadStart = headWorldTransform(start, asset);
    outHeadEnd = headWorldTransform(end, asset);

    if (!asset.colliders.empty()) {
        evaluateColliders(asset.colliders, end.skinJoints, end.root, worldCapsules, resetPrevCapsules, end.firstJoint);
    } else {
        worldCapsules.clear();
    }

    glm::mat3 rPrev{}, rStart{}, rEnd{};
    glm::vec3 cPrev{}, cStart{}, cEnd{};
    float sPrev = 1.f, sStart = 1.f, sEnd = 1.f;
    extractTransform(prevTickHead, rPrev, cPrev, sPrev);
    extractTransform(outHeadStart, rStart, cStart, sStart);
    extractTransform(outHeadEnd, rEnd, cEnd, sEnd);

    const uint32_t substeps = std::clamp(config.substeps, 1u, kMaxSubsteps);
    const float safeDt = std::max(dt, 1e-5f);
    const float h = safeDt / static_cast<float>(substeps);
    const float h2 = h * h;

    // Sample the scene wind field once per 60 Hz tick at the head world position (ADR 0013 / 0014).
    const WindSample ws = wind.sample(cEnd, end.seconds);
    const float dragCoeff = config.dragRate * (std::max(0.0f, ws.airDensity) / 1.225f);
    const float gMag = glm::length(asset.bindGravity);
    const glm::vec3 gWorld{0.0f, -gMag, 0.0f};

    // Smooth quadratic trajectory passing through T(-1)=prevTick, T(0)=start, T(1)=end so constant
    // or step-change accelerations distribute evenly across all substeps without a substep-0 spike.
    const glm::quat qPrev = glm::normalize(glm::quat_cast(rPrev));
    const glm::quat qStart = glm::normalize(glm::quat_cast(rStart));
    const glm::quat qEnd = glm::normalize(glm::quat_cast(rEnd));
    const glm::vec3 thetaPrev = -quatLog(glm::inverse(qStart) * qPrev);
    const glm::vec3 thetaCurr = quatLog(glm::inverse(qStart) * qEnd);

    const glm::vec3 thVelHalf = 0.5f * (thetaCurr + thetaPrev);
    const glm::vec3 thAccHalf = 0.5f * (thetaCurr - thetaPrev);

    const glm::vec3 headLinVelTick = (cEnd - cStart) / safeDt;
    const glm::vec3 headAngVelLocal = thetaCurr / safeDt;

    auto evalRotAt = [&](float u) -> glm::mat3 {
        glm::vec3 th = thVelHalf * u + thAccHalf * (u * u);
        return glm::mat3_cast(glm::normalize(qStart * quatExp(th)));
    };

    struct HairCapEntry {
        const WorldCapsule* wc;
        uint32_t joint;
    };
    std::vector<HairCapEntry> hairCaps;
    hairCaps.reserve(worldCapsules.size());
    for (size_t i = 0; i < worldCapsules.size(); ++i) {
        if ((worldCapsules[i].layers & colliderHair) != 0u) {
            hairCaps.push_back({&worldCapsules[i], asset.colliders[i].joint});
        }
    }

    outParams = {};
    outParams.guideCount = static_cast<uint32_t>(asset.guides.size());
    outParams.slotStride = chooseSlotStride(asset);
    outParams.capsuleCount = static_cast<uint32_t>(hairCaps.size());
    outParams.substeps = substeps;
    outParams.flags = config.enableVolume ? kSolveFlagEnableVolume : 0u;
    outParams.dampingZeta = config.dampingZeta;
    outParams.dftlDamping = config.dftlDamping;
    outParams.accelCap = config.accelCap;
    outParams.velCap = config.velCap;
    outParams.contactMargin = config.contactMargin;
    outParams.volumeEta = config.volumeEta;
    const float volOmega = kTwoPi * config.volumeFreqHz;
    outParams.volumeOmega2 = volOmega * volOmega;

    outCapsules.clear();
    outCapsules.reserve(static_cast<size_t>(substeps) * hairCaps.size());

    const glm::mat3 rEndT = glm::transpose(rEnd);
    const float invEndScale = 1.0f / std::max(1e-4f, sEnd);
    const glm::vec3 worldLinAccel = (cEnd - 2.0f * cStart + cPrev) / (safeDt * safeDt);
    (void)sPrev;

    for (uint32_t s = 0; s < substeps; ++s) {
        const float uPrev = (static_cast<float>(s) - 1.0f) / static_cast<float>(substeps);
        const float uCurr = static_cast<float>(s) / static_cast<float>(substeps);
        const float uNext = (static_cast<float>(s) + 1.0f) / static_cast<float>(substeps);

        const glm::mat3 rM = evalRotAt(uPrev);
        const glm::mat3 r0 = evalRotAt(uCurr);
        const glm::mat3 rP = evalRotAt(uNext);

        // Actual monotonic head pose along [start, end] for gravity and world-to-head capsule projection.
        const glm::mat3 rLin = glm::mat3_cast(glm::normalize(qStart * quatExp(uNext * thetaCurr)));
        const glm::mat3 rLinT = glm::transpose(rLin);
        const glm::vec3 cLin = glm::mix(cStart, cEnd, uNext);
        const float scLin = std::max(1e-4f, glm::mix(sStart, sEnd, uNext));

        const glm::mat3 rPT = glm::transpose(rP);
        const glm::mat3 Q = rPT * rM;
        const glm::mat3 dR = rP - 2.0f * r0 + rM;
        const glm::mat3 MD = (rPT * dR) / h2;
        const glm::vec3 linInertial = rLinT * worldLinAccel;
        const glm::vec3 gDelta = (rLinT * gWorld) - asset.bindGravity;
        const glm::vec3 windMinusHead = rLinT * (ws.velocity - headLinVelTick);

        auto& sd = outParams.sub[s];
        sd.qCol0 = {Q[0], h};
        sd.qCol1 = {Q[1], h2};
        sd.qCol2 = {Q[2], dragCoeff};
        sd.mdCol0 = {MD[0], 0.0f};
        sd.mdCol1 = {MD[1], 0.0f};
        sd.mdCol2 = {MD[2], 0.0f};
        sd.linInertial = {linInertial, 0.0f};
        sd.gDelta = {gDelta, 0.0f};
        sd.windMinusHead = {windMinusHead, 0.0f};
        sd.headAngVel = {headAngVelLocal, 0.0f};

        const float invScale = 1.0f / scLin;
        for (const auto& entry : hairCaps) {
            const WorldCapsule* wc = entry.wc;
            HeadCapsuleGpu hc{};
            if (entry.joint == asset.rootJoint) {
                // Capsules rigidly attached to the head joint stay exact in head-local space with zero chord error.
                hc.a = (rEndT * (wc->a - cEnd)) * invEndScale;
                hc.radiusA = wc->radiusA * invEndScale;
                hc.b = (rEndT * (wc->b - cEnd)) * invEndScale;
                hc.radiusB = wc->radiusB * invEndScale;
            } else {
                const glm::vec3 wA = glm::mix(wc->prevA, wc->a, uNext);
                const glm::vec3 wB = glm::mix(wc->prevB, wc->b, uNext);
                const float rA = glm::mix(wc->prevRadiusA, wc->radiusA, uNext);
                const float rB = glm::mix(wc->prevRadiusB, wc->radiusB, uNext);
                hc.a = (rLinT * (wA - cLin)) * invScale;
                hc.radiusA = rA * invScale;
                hc.b = (rLinT * (wB - cLin)) * invScale;
                hc.radiusB = rB * invScale;
            }
            hc.friction = wc->friction;
            outCapsules.push_back(hc);
        }
    }
}

void computeMemoryBarrier(VkCommandBuffer cmd,
                          VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                          VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    auto b = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
    b.srcStageMask = srcStage;
    b.srcAccessMask = srcAccess;
    b.dstStageMask = dstStage;
    b.dstAccessMask = dstAccess;
    auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

VkShaderModule loadHairShader(Gpu& gpu, const char* entry) {
    namespace fs = std::filesystem;
    const fs::path base = executableDirectory() / "shaders";
    fs::path path = base / (std::string(entry) + ".spv");
    if (!fs::exists(path)) path = base / "cooked" / (std::string(entry) + ".spv");
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    auto len = static_cast<std::streamoff>(file.tellg());
    if (len <= 0 || len % 4 != 0) throw std::runtime_error("Missing hair simulation shader: " + path.string());
    std::vector<uint32_t> words(static_cast<size_t>(len) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(words.data()), len))
        throw std::runtime_error("Cannot read hair simulation shader: " + path.string());
    auto info = vkInfo<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    info.codeSize = static_cast<size_t>(len);
    info.pCode = words.data();
    VkShaderModule mod{};
    VK_CHECK(vkCreateShaderModule(gpu.device, &info, nullptr, &mod));
    return mod;
}
} // namespace

// --- HairSimCpu ---

HairSimCpu::HairSimCpu(const GroomAsset& asset, HairSimConfig config) : asset_(asset), config_(config) {
    (void)chooseSlotStride(asset_);
    guideTravelBound_ = computeGuideTravelBounds(asset_);
    const auto precomp = computePinnedPrecomp(asset_);
    pinnedEdgeTanL_.resize(precomp.size());
    pinnedEdgeBInvD_.resize(precomp.size());
    for (size_t i = 0; i < precomp.size(); ++i) {
        pinnedEdgeTanL_[i] = precomp[i].edgeTanL;
        pinnedEdgeBInvD_[i] = precomp[i].edgeBInvD;
    }
    const size_t nGuidePts = asset_.guidePoints.size();
    prevPos_.resize(nGuidePts);
    currPos_.resize(nGuidePts);
    vel_.assign(nGuidePts, glm::vec4(0.f));
    prevFrames_.resize(nGuidePts);
    currFrames_.resize(nGuidePts);
    guideFaults_.assign(asset_.guides.size(), 0u);

    for (size_t i = 0; i < nGuidePts; ++i) {
        const auto& gp = asset_.guidePoints[i];
        prevPos_[i] = currPos_[i] = {gp.restPosition, gp.invMass};
        glm::vec4 q = isValidQuat(gp.restFrame) ? gp.restFrame : glm::vec4(0.f, 0.f, 0.f, 1.f);
        prevFrames_[i] = currFrames_[i] = q;
    }

    const size_t nRenderPts = asset_.strandPoints.size();
    renderPos_[0].resize(nRenderPts);
    renderPos_[1].resize(nRenderPts);
    for (const auto& rs : asset_.strands) {
        for (uint32_t k = 0; k < rs.pointCount; ++k) {
            const uint32_t idx = rs.firstPoint + k;
            if (idx >= nRenderPts) continue;
            const auto& rp = asset_.strandPoints[idx];
            float r = glm::mix(rs.rootRadius, rs.tipRadius, std::clamp(rp.arcS, 0.f, 1.f));
            glm::vec4 v{rp.restPosition, (std::isfinite(r) && r > 0.f) ? r : 4e-5f};
            renderPos_[0][idx] = renderPos_[1][idx] = v;
        }
    }

    buildProxyBuffers(asset_, proxyRestVerts_, proxyIndices_, proxyOpaqueIndexCount_, proxyMaskedIndexCount_);
    proxyVerts_ = proxyRestVerts_;
}

void HairSimCpu::reset(const SimPose& pose) {
    const glm::mat4 head = headWorldTransform(pose, asset_);
    prevTickHead_ = currTickHead_ = prevDisplayHead_ = displayHead_ = head;
    initialized_ = true;
    resetRenderHistory_ = true;
    prevActiveStrandCount_ = 0u;

    if (!asset_.colliders.empty()) {
        evaluateColliders(asset_.colliders, pose.skinJoints, pose.root, worldCapsules_, true, pose.firstJoint);
    } else {
        worldCapsules_.clear();
    }

    for (size_t i = 0; i < asset_.guidePoints.size(); ++i) {
        const auto& gp = asset_.guidePoints[i];
        prevPos_[i] = currPos_[i] = {gp.restPosition, gp.invMass};
        vel_[i] = glm::vec4(0.f);
        glm::vec4 q = isValidQuat(gp.restFrame) ? gp.restFrame : glm::vec4(0.f, 0.f, 0.f, 1.f);
        prevFrames_[i] = currFrames_[i] = q;
    }
    std::fill(guideFaults_.begin(), guideFaults_.end(), 0u);
    for (const auto& rs : asset_.strands) {
        for (uint32_t k = 0; k < rs.pointCount; ++k) {
            const uint32_t idx = rs.firstPoint + k;
            if (idx >= renderPos_[0].size()) continue;
            const auto& rp = asset_.strandPoints[idx];
            float r = glm::mix(rs.rootRadius, rs.tipRadius, std::clamp(rp.arcS, 0.f, 1.f));
            glm::vec4 v{rp.restPosition, (std::isfinite(r) && r > 0.f) ? r : 4e-5f};
            renderPos_[0][idx] = renderPos_[1][idx] = v;
        }
    }
    proxyVerts_ = proxyRestVerts_;
}

void HairSimCpu::poisonGuidePoint(uint32_t pointIndex, glm::vec3 badPosition) {
    if (pointIndex < currPos_.size()) {
        currPos_[pointIndex] = {badPosition, currPos_[pointIndex].w};
    }
}

void HairSimCpu::step(float dt, const SimPose& start, const SimPose& end, const WindField& wind) {
    if (!initialized_) reset(start);

    SolveParamsGpu sp{};
    std::vector<HeadCapsuleGpu> capsules;
    glm::mat4 headStart{}, headEnd{};
    prepareTickParams(dt, start, end, prevTickHead_, wind, asset_, config_,
                      worldCapsules_, false, sp, capsules, headStart, headEnd);
    prevTickHead_ = headStart;
    currTickHead_ = headEnd;

    // Snapshot previous tick state (immutable during the solve, exact match to GPU ping-pong).
    prevPos_ = currPos_;
    prevFrames_ = currFrames_;

    const uint32_t guideCount = static_cast<uint32_t>(asset_.guides.size());
    std::array<glm::vec3, 32> p{}, x{}, v{}, volA{}, dLen{}, bu{}, bv{}, bt{};
    std::array<glm::vec4, 32> contactN{};
    std::array<float, 32> invMass{}, restLen{};

    for (uint32_t gIdx = 0; gIdx < guideCount; ++gIdx) {
        const auto& g = asset_.guides[gIdx];
        const uint32_t n = std::min(g.pointCount, 32u);
        if (n == 0u) continue;
        const float travelBound = guideTravelBound_[gIdx];

        bool faultedIn = (guideFaults_[gIdx] != 0u);
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t pt = g.firstPoint + k;
            const auto& gp = asset_.guidePoints[pt];
            x[k] = glm::vec3(prevPos_[pt]);
            v[k] = glm::vec3(vel_[pt]);
            invMass[k] = gp.invMass;
            restLen[k] = gp.restLength;
            if (!isValidVec3(x[k], gp.restPosition, travelBound) || !isFiniteVec3(v[k])) {
                faultedIn = true;
            }
        }

        if (faultedIn) {
            ++totalFaults_;
            for (uint32_t k = 0; k < n; ++k) {
                const uint32_t pt = g.firstPoint + k;
                const auto& gp = asset_.guidePoints[pt];
                currPos_[pt] = {gp.restPosition, gp.invMass};
                vel_[pt] = glm::vec4(0.f);
                currFrames_[pt] = isValidQuat(gp.restFrame) ? gp.restFrame : glm::vec4(0.f, 0.f, 0.f, 1.f);
            }
            guideFaults_[gIdx] = 0u;
            continue;
        }

        // Race-free 4-neighbor clump volume repulsion from immutable prevPos_.
        for (uint32_t k = 0; k < n; ++k) {
            volA[k] = glm::vec3(0.f);
            if ((sp.flags & kSolveFlagEnableVolume) != 0u && k > 0u && invMass[k] > 0.0f) {
                const auto& gp = asset_.guidePoints[g.firstPoint + k];
                glm::vec3 sumA{0.f};
                float cnt = 0.0f;
                for (uint32_t ni = 0; ni < 4u; ++ni) {
                    const uint32_t nb = g.neighbors[ni];
                    if (nb < guideCount) {
                        const auto& ng = asset_.guides[nb];
                        const uint32_t nbIdx = ng.firstPoint + std::min(k, ng.pointCount - 1u);
                        const glm::vec3 xj = glm::vec3(prevPos_[nbIdx]);
                        const glm::vec3 rj = asset_.guidePoints[nbIdx].restPosition;
                        if (isValidVec3(xj, rj, guideTravelBound_[nb])) {
                            const float dRest = glm::length(gp.restPosition - rj);
                            const glm::vec3 diff = x[k] - xj;
                            const float dNow = glm::length(diff);
                            const float pen = sp.volumeEta * dRest - dNow;
                            if (pen > 0.0f && dNow > 1e-5f) sumA += (pen / dNow) * diff;
                            cnt += 1.0f;
                        }
                    }
                }
                if (cnt > 0.0f) volA[k] = (sp.volumeOmega2 / cnt) * sumA;
            }
        }

        const glm::vec4 restFrame0 = asset_.guidePoints[g.firstPoint].restFrame;
        const glm::vec3 restTan0 = (n >= 2u)
            ? safeNormalize(asset_.guidePoints[g.firstPoint + 1u].restPosition -
                            asset_.guidePoints[g.firstPoint].restPosition, {0.f, -1.f, 0.f})
            : glm::vec3(0.f, -1.f, 0.f);

        auto buildFrames = [&](bool includeTip) {
            if (n < 2u) return;
            glm::vec3 tPrev = safeNormalize(p[1] - p[0], {0.f, -1.f, 0.f});
            glm::vec3 uPrev{};
            if (isValidQuat(restFrame0)) {
                glm::vec3 tRest0 = quatRotate(restFrame0, {0.f, 0.f, 1.f});
                glm::vec3 uRest0 = quatRotate(restFrame0, {1.f, 0.f, 0.f});
                uPrev = transportNormal(uRest0, tRest0, tPrev);
            } else {
                glm::vec3 ref0 = std::abs(tPrev.x) < 0.85f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 1.f, 0.f);
                uPrev = safeNormalize(glm::cross(ref0, tPrev), {0.f, 0.f, 1.f});
            }
            bu[0] = uPrev;
            bv[0] = glm::cross(tPrev, uPrev);
            bt[0] = tPrev;
            const uint32_t limit = includeTip ? n : (n - 1u);
            for (uint32_t i = 1u; i < limit; ++i) {
                glm::vec3 ti = (i + 1u < n) ? safeNormalize(p[i + 1u] - p[i], tPrev) : tPrev;
                glm::vec3 ui = transportNormal(uPrev, tPrev, ti);
                bu[i] = ui;
                bv[i] = glm::cross(ti, ui);
                bt[i] = ti;
                tPrev = ti;
                uPrev = ui;
            }
        };

        for (uint32_t sub = 0u; sub < sp.substeps; ++sub) {
            const auto& st = sp.sub[sub];
            const float h = st.qCol0.w;
            const float h2 = st.qCol1.w;
            const float dragCoeff = st.qCol2.w;
            const bool tipPinned = (n >= 2u && invMass[n - 1u] <= 0.0f);

            if (tipPinned) {
                // Bounded-strain doubly-pinned crown solver (C1):
                // Fixed-rest-frame simultaneous Jacobi signed bend, precomputed tridiagonal LDL^T stretch projection,
                // and a single shared scalar s <= 1 guaranteeing exact strain <= 0.085% and exact capsule support clearance.
                std::array<glm::vec3, 32> uOff{}, dlBend{}, zOff{}, dOff{}, vCand{};
                std::array<float, 32> gain{}, lam{};
                const float omegaAvg = pinnedEdgeBInvD_[g.firstPoint].z;
                const float damp = std::exp(-2.0f * sp.dampingZeta * omegaAvg * h);

                // 1. Offset prediction from authored rest.
                for (uint32_t k = 0; k < n; ++k) {
                    const auto& gp = asset_.guidePoints[g.firstPoint + k];
                    if (k == 0u || gp.invMass <= 0.0f) {
                        gain[k] = 0.0f;
                        uOff[k] = glm::vec3(0.f);
                    } else {
                        const float gk = gp.invMass / (1.0f + h2 * gp.globalOmega * gp.globalOmega);
                        gain[k] = gk;
                        const glm::vec3 rotInertial = mulCols(glm::vec3(st.mdCol0), glm::vec3(st.mdCol1), glm::vec3(st.mdCol2), x[k]);
                        const glm::vec3 inertial = glm::vec3(st.linInertial) + rotInertial;
                        const glm::vec3 vRel = glm::vec3(st.windMinusHead) - glm::cross(glm::vec3(st.headAngVel), x[k]) - v[k];
                        const glm::vec3 drag = dragCoeff * vRel;
                        const glm::vec3 acc = clipVec(glm::vec3(st.gDelta) + drag + volA[k] - gp.inertiaScale * inertial, sp.accelCap);
                        const glm::vec3 vRot = mulCols(glm::vec3(st.qCol0), glm::vec3(st.qCol1), glm::vec3(st.qCol2), v[k]);
                        uOff[k] = gk * ((x[k] - gp.restPosition) + (h * damp) * vRot + h2 * acc);
                    }
                }

                // 2. Simultaneous signed bend sweep (1/3 relaxation -> provably contractive with global pull).
                dlBend[0] = glm::vec3(0.f);
                dlBend[n - 1u] = glm::vec3(0.f);
                for (uint32_t k = 1u; k + 1u < n; ++k) {
                    const auto& gp = asset_.guidePoints[g.firstPoint + k];
                    const float j0 = 1.0f / std::max(restLen[k - 1u], 1e-4f);
                    const float j2 = 1.0f / std::max(restLen[k], 1e-4f);
                    const float j1 = -(j0 + j2);
                    const float S = gain[k - 1u] * j0 * j0 + gain[k] * j1 * j1 + gain[k + 1u] * j2 * j2;
                    const glm::vec3 C = j0 * uOff[k - 1u] + j1 * uOff[k] + j2 * uOff[k + 1u];
                    const float denom = 3.0f * (S + gp.bendCompliance / h2);
                    dlBend[k] = (denom > 1e-8f) ? (-C / denom) : glm::vec3(0.f);
                }
                for (uint32_t k = 0u; k < n; ++k) {
                    glm::vec3 sumD{0.f};
                    if (k >= 2u) {
                        const float j2Prev = 1.0f / std::max(restLen[k - 1u], 1e-4f);
                        sumD += j2Prev * dlBend[k - 1u];
                    }
                    if (k >= 1u && k + 1u < n) {
                        const float j1Cur = -(1.0f / std::max(restLen[k - 1u], 1e-4f) + 1.0f / std::max(restLen[k], 1e-4f));
                        sumD += j1Cur * dlBend[k];
                    }
                    if (k + 2u < n) {
                        const float j0Next = 1.0f / std::max(restLen[k], 1e-4f);
                        sumD += j0Next * dlBend[k + 1u];
                    }
                    zOff[k] = uOff[k] + gain[k] * sumD;
                }

                // 3. Precomputed tridiagonal LDL^T tangent-inextensibility projection across all edges.
                for (uint32_t i = 0u; i + 1u < n; ++i) {
                    const glm::vec4 tl = pinnedEdgeTanL_[g.firstPoint + i];
                    const float c = glm::dot(glm::vec3(tl), zOff[i + 1u] - zOff[i]);
                    lam[i] = (i == 0u) ? c : (c - tl.w * lam[i - 1u]);
                }
                for (int i = static_cast<int>(n) - 2; i >= 0; --i) {
                    const uint32_t ui = static_cast<uint32_t>(i);
                    const float invD = pinnedEdgeBInvD_[g.firstPoint + ui].y;
                    const float nextL = (ui + 2u < n) ? pinnedEdgeTanL_[g.firstPoint + ui + 1u].w : 0.0f;
                    const float nextLam = (ui + 2u < n) ? lam[ui + 1u] : 0.0f;
                    lam[ui] = lam[ui] * invD - nextL * nextLam;
                }
                dOff[0] = glm::vec3(0.f);
                dOff[n - 1u] = glm::vec3(0.f);
                for (uint32_t k = 1u; k + 1u < n; ++k) {
                    const glm::vec3 tCurr = glm::vec3(pinnedEdgeTanL_[g.firstPoint + k]);
                    const glm::vec3 tPrev = glm::vec3(pinnedEdgeTanL_[g.firstPoint + k - 1u]);
                    dOff[k] = zOff[k] + invMass[k] * (tCurr * lam[k] - tPrev * lam[k - 1u]);
                }

                // 4. Shared scalar bound s <= 1 for quadratic edge strain (tau = 0.00085) and capsule support planes.
                float s = 1.0f;
                const uint32_t capBase = sub * sp.capsuleCount;
                for (uint32_t k = 0u; k < n; ++k) {
                    const uint32_t pt = g.firstPoint + k;
                    const glm::vec3 rk = asset_.guidePoints[pt].restPosition;
                    if (k + 1u < n) {
                        const glm::vec3 e = asset_.guidePoints[pt + 1u].restPosition - rk;
                        const glm::vec3 dy = dOff[k + 1u] - dOff[k];
                        const float B = pinnedEdgeBInvD_[pt].x;
                        const float nu = std::abs(glm::dot(e, dy));
                        const float rho = glm::dot(dy, dy);
                        if (2.0f * nu + rho > B) {
                            if (B <= 0.0f) {
                                s = 0.0f;
                            } else {
                                const float den = nu + std::sqrt(std::max(0.0f, nu * nu + rho * B));
                                s = std::min(s, den > 1e-20f ? (B / den) : 0.0f);
                            }
                        }
                    }
                    if (k > 0u && k + 1u < n && invMass[k] > 0.0f) {
                        for (uint32_t ci = 0u; ci < sp.capsuleCount; ++ci) {
                            const auto& co = capsules[capBase + ci];
                            glm::vec3 normal{}, center{};
                            float target = 0.0f;
                            (void)evalCapsuleContact(rk, co, sp.contactMargin, normal, target, center);
                            const float gap = std::min(glm::dot(normal, rk - co.a) - co.radiusA,
                                                       glm::dot(normal, rk - co.b) - co.radiusB) - sp.contactMargin;
                            const float approach = -glm::dot(normal, dOff[k]);
                            if (approach > gap) {
                                s = std::min(s, std::max(gap, 0.0f) / std::max(approach, 1e-15f));
                            }
                        }
                    }
                }

                // 5. Publish accepted displacement and velocity with uniform per-guide speed cap.
                float maxV2 = sp.velCap * sp.velCap;
                for (uint32_t k = 0u; k < n; ++k) {
                    const auto& gp = asset_.guidePoints[g.firstPoint + k];
                    if (k == 0u || gp.invMass <= 0.0f) {
                        p[k] = gp.restPosition;
                        vCand[k] = glm::vec3(0.f);
                    } else {
                        p[k] = gp.restPosition + s * dOff[k];
                        vCand[k] = (p[k] - x[k]) / h;
                        maxV2 = std::max(maxV2, glm::dot(vCand[k], vCand[k]));
                    }
                    x[k] = p[k];
                }
                const float vScale = sp.velCap / std::sqrt(maxV2);
                for (uint32_t k = 0u; k < n; ++k) {
                    v[k] = (k == 0u || invMass[k] <= 0.0f) ? glm::vec3(0.f) : (vCand[k] * vScale);
                }
                continue;
            }

            // Free-tip path (brush/tail and hero wisps): unchanged ADR 0014 XPBD + DFTL.
            // 1. Attachment-frame prediction, gravity precompensation, wind drag & global shape pull.
            for (uint32_t k = 0; k < n; ++k) {
                const auto& gp = asset_.guidePoints[g.firstPoint + k];
                if (k == 0u || gp.invMass <= 0.0f) {
                    p[k] = gp.restPosition;
                } else {
                    const glm::vec3 rotInertial = mulCols(glm::vec3(st.mdCol0), glm::vec3(st.mdCol1), glm::vec3(st.mdCol2), x[k]);
                    const glm::vec3 inertial = glm::vec3(st.linInertial) + rotInertial;
                    const glm::vec3 vRel = glm::vec3(st.windMinusHead) - glm::cross(glm::vec3(st.headAngVel), x[k]) - v[k];
                    const glm::vec3 drag = dragCoeff * vRel;
                    const glm::vec3 acc = clipVec(glm::vec3(st.gDelta) + drag + volA[k] - gp.inertiaScale * inertial, sp.accelCap);
                    const float damp = std::exp(-2.0f * sp.dampingZeta * gp.globalOmega * h);
                    const glm::vec3 vRot = mulCols(glm::vec3(st.qCol0), glm::vec3(st.qCol1), glm::vec3(st.qCol2), v[k]);
                    glm::vec3 pk = x[k] + (h * damp) * vRot + h2 * acc;
                    const float invPull = 1.0f / (1.0f + h2 * gp.globalOmega * gp.globalOmega);
                    p[k] = gp.restPosition + (pk - gp.restPosition) * invPull;
                }
            }

            // 2. Parallel-transported Bishop frames along predicted strand.
            buildFrames(false);

            // 2b. Brush/tail root exit-tangent constraint.
            if (n >= 2u && (g.flags & groomBrushTail) != 0u && invMass[1] > 0.0f) {
                const auto& gp1 = asset_.guidePoints[g.firstPoint + 1u];
                const float l0 = std::max(restLen[0], 1e-4f);
                const glm::vec3 C = (p[1] - p[0]) / l0 - restTan0;
                const float j1 = 1.0f / l0;
                const float S = gp1.invMass * j1 * j1;
                const float denom = S + gp1.bendCompliance / h2;
                if (denom > 1e-8f) {
                    p[1] = p[1] - ((gp1.invMass * j1) / denom) * C;
                }
            }

            // 3. 3-color Gauss-Seidel XPBD signed rest-curvature constraints.
            for (uint32_t color = 0u; color < 3u; ++color) {
                for (uint32_t k = 1u + color; k + 1u < n; k += 3u) {
                    const auto& gp = asset_.guidePoints[g.firstPoint + k];
                    const float l0 = std::max(restLen[k - 1u], 1e-4f);
                    const float l1 = std::max(restLen[k], 1e-4f);
                    const glm::vec3 targetDt = bu[k - 1u] * gp.restBend.x + bv[k - 1u] * gp.restBend.y + bt[k - 1u] * gp.restBend.z;
                    const glm::vec3 C = (p[k + 1u] - p[k]) / l1 - (p[k] - p[k - 1u]) / l0 - targetDt;
                    const float j0 = 1.0f / l0;
                    const float j1 = -(1.0f / l0 + 1.0f / l1);
                    const float j2 = 1.0f / l1;
                    const float S = invMass[k - 1u] * j0 * j0 + invMass[k] * j1 * j1 + invMass[k + 1u] * j2 * j2;
                    const float denom = S + gp.bendCompliance / h2;
                    if (denom > 1e-8f) {
                        const glm::vec3 dl = -C / denom;
                        p[k - 1u] += (invMass[k - 1u] * j0) * dl;
                        p[k]      += (invMass[k] * j1) * dl;
                        p[k + 1u] += (invMass[k + 1u] * j2) * dl;
                    }
                }
            }

            // 4. Root-to-tip DFTL inextensibility + capsule contact (free-tip guides).
            if (n >= 2u) {
                glm::vec3 parent = p[0];
                dLen[0] = glm::vec3(0.f);
                contactN[0] = glm::vec4(0.f);
                const uint32_t capBase = sub * sp.capsuleCount;

                for (uint32_t i = 1u; i < n; ++i) {
                    const float segLen = std::max(restLen[i - 1u], 1e-4f);
                    const glm::vec3 cand = p[i];
                    glm::vec3 u = safeNormalize(cand - parent, bt[i - 1u]);
                    const glm::vec3 ftlPos = parent + u * segLen;
                    dLen[i] = ftlPos - cand;

                    bool anyHit = false;
                    glm::vec3 lastN{0.f, 1.f, 0.f};
                    float maxFric = 0.0f;
                    for (uint32_t ci = 0u; ci < sp.capsuleCount; ++ci) {
                        glm::vec3 hn{};
                        if (projectDirectionCapsule(parent, u, segLen, capsules[capBase + ci], sp.contactMargin, hn)) {
                            anyHit = true;
                            lastN = hn;
                            maxFric = std::max(maxFric, capsules[capBase + ci].friction);
                        }
                    }
                    if (anyHit && sp.capsuleCount > 1u) {
                        for (uint32_t ci = 0u; ci < sp.capsuleCount; ++ci) {
                            glm::vec3 hn{};
                            if (projectDirectionCapsule(parent, u, segLen, capsules[capBase + ci], sp.contactMargin, hn)) {
                                lastN = hn;
                                maxFric = std::max(maxFric, capsules[capBase + ci].friction);
                            }
                        }
                    }

                    contactN[i] = anyHit ? glm::vec4(lastN, maxFric) : glm::vec4(0.f);
                    parent = parent + u * segLen;
                    p[i] = parent;
                }
            }

            // 5. DFTL velocity history correction + tangential contact friction.
            for (uint32_t k = 0u; k < n; ++k) {
                const auto& gp = asset_.guidePoints[g.firstPoint + k];
                if (k == 0u || gp.invMass <= 0.0f) {
                    v[k] = glm::vec3(0.f);
                    x[k] = gp.restPosition;
                } else {
                    const glm::vec3 dNext = (k + 1u < n) ? dLen[k + 1u] : glm::vec3(0.f);
                    glm::vec3 vCand = (p[k] - x[k] - sp.dftlDamping * dNext) / h;
                    const glm::vec4 cInfo = contactN[k];
                    if (cInfo.w > 0.0f) {
                        const glm::vec3 cn = glm::vec3(cInfo);
                        const float vn = glm::dot(vCand, cn);
                        glm::vec3 vt = vCand - vn * cn;
                        vt *= std::max(0.0f, 1.0f - 0.15f * cInfo.w);
                        vCand = std::max(0.0f, vn) * cn + vt;
                    }
                    v[k] = clipVec(vCand, sp.velCap);
                    x[k] = p[k];
                }
            }
        }

        // Reconstruct final Bishop frames and apply ADR 0013 bad-position check.
        for (uint32_t k = 0u; k < n; ++k) p[k] = x[k];
        buildFrames(true);

        std::array<glm::vec4, 32> qOut{};
        bool outOk = true;
        for (uint32_t k = 0u; k < n; ++k) {
            const auto& gp = asset_.guidePoints[g.firstPoint + k];
            qOut[k] = quatFromBasis(bu[k], bv[k], bt[k]);
            if (!isValidVec3(x[k], gp.restPosition, travelBound) || !isFiniteVec3(v[k]) || !isValidQuat(qOut[k])) {
                outOk = false;
            }
        }
        if (!outOk) ++totalFaults_;

        for (uint32_t k = 0u; k < n; ++k) {
            const uint32_t pt = g.firstPoint + k;
            const auto& gp = asset_.guidePoints[pt];
            const glm::vec4 safeRestQ = isValidQuat(gp.restFrame) ? gp.restFrame : glm::vec4(0.f, 0.f, 0.f, 1.f);
            currPos_[pt] = {outOk ? x[k] : gp.restPosition, gp.invMass};
            vel_[pt] = {outOk ? v[k] : glm::vec3(0.f), 0.f};
            currFrames_[pt] = outOk ? qOut[k] : safeRestQ;
        }
        guideFaults_[gIdx] = outOk ? 0u : 1u;
    }
}

void HairSimCpu::expand(float displayAlpha, uint32_t activeStrandCount) {
    const float alpha = std::clamp(displayAlpha, 0.0f, 1.0f);
    renderSlot_ = 1u - renderSlot_;
    const glm::mat4 nextHead = interpolateTransform(prevTickHead_, currTickHead_, alpha);
    prevDisplayHead_ = resetRenderHistory_ ? nextHead : displayHead_;
    displayHead_ = nextHead;

    const uint32_t guideCount = static_cast<uint32_t>(asset_.guides.size());
    const uint32_t activeStrands = std::min(activeStrandCount, static_cast<uint32_t>(asset_.strands.size()));
    const uint32_t resetHistoryFromStrand = resetRenderHistory_ ? 0u : prevActiveStrandCount_;
    auto& dstCurr = renderPos_[renderSlot_];
    auto& dstPrev = renderPos_[1u - renderSlot_];

    auto sampleGuide = [&](uint32_t gid, float arcS, glm::vec3& outPos, glm::vec3& outRest,
                           glm::vec4& outQDelta, float& outBound) -> bool {
        if (gid >= guideCount) return false;
        const auto& gs = asset_.guides[gid];
        if (gs.pointCount < 2u) return false;
        const float bound = guideTravelBound_[gid];
        outBound = bound;

        const float gf = std::clamp(arcS, 0.0f, 1.0f) * static_cast<float>(gs.pointCount - 1u);
        const uint32_t gi = std::min(gs.pointCount - 2u, static_cast<uint32_t>(gf));
        const float ft = gf - static_cast<float>(gi);
        const uint32_t idx0 = gs.firstPoint + gi;

        auto evalPoint = [&](uint32_t pt, glm::vec3& pDisp, glm::vec3& rPos, glm::vec4& qDel) -> bool {
            const auto& rp = asset_.guidePoints[pt];
            const glm::vec3 pPrev = glm::vec3(prevPos_[pt]);
            const glm::vec3 pCurr = glm::vec3(currPos_[pt]);
            const glm::vec4 qPrev = prevFrames_[pt];
            const glm::vec4 qCurr = currFrames_[pt];
            const bool currOk = isValidVec3(pCurr, rp.restPosition, bound)
                             && isValidQuat(qCurr) && isValidQuat(rp.restFrame);
            if (!currOk) {
                if (guideFaults_[gid] == 0u) ++totalFaults_;
                guideFaults_[gid] = 1u;
                return false;
            }
            const bool prevOk = isValidVec3(pPrev, rp.restPosition, bound) && isValidQuat(qPrev);
            const glm::vec3 safePrev = prevOk ? pPrev : pCurr;
            const glm::vec4 safeQPrev = prevOk ? qPrev : qCurr;
            pDisp = glm::mix(safePrev, pCurr, alpha);
            const glm::vec4 qDisp = nlerpHemisphere(safeQPrev, qCurr, alpha);
            qDel = quatDelta(qDisp, rp.restFrame);
            rPos = rp.restPosition;
            if (!isValidVec3(pDisp, rp.restPosition, bound) || !isValidQuat(qDel)) {
                if (guideFaults_[gid] == 0u) ++totalFaults_;
                guideFaults_[gid] = 1u;
                return false;
            }
            return true;
        };

        if (ft < 1e-5f || ft > (1.0f - 1e-5f)) {
            const uint32_t idx = (ft > 0.5f) ? (idx0 + 1u) : idx0;
            return evalPoint(idx, outPos, outRest, outQDelta);
        }
        glm::vec3 p0{}, p1{}, r0{}, r1{};
        glm::vec4 q0{}, q1{};
        if (!evalPoint(idx0, p0, r0, q0) || !evalPoint(idx0 + 1u, p1, r1, q1)) return false;
        outPos = glm::mix(p0, p1, ft);
        outRest = glm::mix(r0, r1, ft);
        outQDelta = nlerpHemisphere(q0, q1, ft);
        return true;
    };

    for (uint32_t sIdx = 0u; sIdx < activeStrands; ++sIdx) {
        const auto& rs = asset_.strands[sIdx];
        for (uint32_t k = 0u; k < rs.pointCount; ++k) {
            const uint32_t outIdx = rs.firstPoint + k;
            if (outIdx >= dstCurr.size()) continue;
            const auto& rp = asset_.strandPoints[outIdx];
            glm::vec3 outPos{0.f};
            float wSum = 0.0f;
            float maxBound = 0.05f;
            bool ok = true;

            for (uint32_t j = 0u; j < 3u; ++j) {
                const uint32_t gid = rs.guides[j];
                const float w = rs.weights[j];
                if (!(w > 0.0f) || gid >= guideCount) continue;
                glm::vec3 gx{}, gr{};
                glm::vec4 qDel{};
                float gBound = 0.05f;
                if (sampleGuide(gid, rp.arcS, gx, gr, qDel, gBound)) {
                    outPos += w * (gx + quatRotate(qDel, rp.restPosition - gr));
                    wSum += w;
                    maxBound = std::max(maxBound, gBound);
                } else {
                    ok = false;
                }
            }

            bool valid = ok && (wSum > 1e-6f);
            glm::vec3 cand = valid ? (outPos / std::max(wSum, 1e-6f)) : rp.restPosition;
            valid = valid && isValidVec3(cand, rp.restPosition, maxBound + 0.05f);
            glm::vec3 safePos = valid ? cand : rp.restPosition;

            float radius = glm::mix(rs.rootRadius, rs.tipRadius, std::clamp(rp.arcS, 0.0f, 1.0f));
            float safeRadius = (std::isfinite(radius) && radius > 0.0f) ? radius : 4e-5f;
            glm::vec4 outVal{safePos, safeRadius};
            dstCurr[outIdx] = outVal;
            if (sIdx >= resetHistoryFromStrand) dstPrev[outIdx] = outVal;
        }
    }
    resetRenderHistory_ = false;
    prevActiveStrandCount_ = activeStrands;
}

void HairSimCpu::deformProxy(float displayAlpha) {
    const float alpha = std::clamp(displayAlpha, 0.0f, 1.0f);
    const uint32_t guideCount = static_cast<uint32_t>(asset_.guides.size());
    const size_t vCount = proxyRestVerts_.size();

    for (size_t vi = 0; vi < vCount; ++vi) {
        const Vertex& rv = proxyRestVerts_[vi];
        const GroomProxyBinding& b = asset_.proxyBindings[vi];
        glm::vec3 outPos{0.f}, outNrm{0.f}, outTan{0.f};
        float wSum = 0.0f;
        float maxBound = 0.05f;
        bool ok = true;

        for (uint32_t j = 0u; j < 3u; ++j) {
            const uint32_t gid = b.guides[j];
            const float w = b.weights[j];
            if (!(w > 0.0f) || gid >= guideCount) continue;
            const auto& gs = asset_.guides[gid];
            if (gs.pointCount < 2u) {
                ok = false;
                continue;
            }
            const float bound = guideTravelBound_[gid];
            const float gf = std::clamp(b.arcS, 0.0f, 1.0f) * static_cast<float>(gs.pointCount - 1u);
            const uint32_t gi = std::min(gs.pointCount - 2u, static_cast<uint32_t>(gf));
            const float ft = gf - static_cast<float>(gi);
            const uint32_t idx0 = gs.firstPoint + gi;

            auto evalPoint = [&](uint32_t pt, glm::vec3& pDisp, glm::vec3& rPos, glm::vec4& qDel) -> bool {
                const auto& rp = asset_.guidePoints[pt];
                const glm::vec3 pPrev = glm::vec3(prevPos_[pt]);
                const glm::vec3 pCurr = glm::vec3(currPos_[pt]);
                const glm::vec4 qPrev = prevFrames_[pt];
                const glm::vec4 qCurr = currFrames_[pt];
                const bool currOk = isValidVec3(pCurr, rp.restPosition, bound)
                                 && isValidQuat(qCurr) && isValidQuat(rp.restFrame);
                if (!currOk) {
                    if (guideFaults_[gid] == 0u) ++totalFaults_;
                    guideFaults_[gid] = 1u;
                    return false;
                }
                const bool prevOk = isValidVec3(pPrev, rp.restPosition, bound) && isValidQuat(qPrev);
                const glm::vec3 safePrev = prevOk ? pPrev : pCurr;
                const glm::vec4 safeQPrev = prevOk ? qPrev : qCurr;
                pDisp = glm::mix(safePrev, pCurr, alpha);
                const glm::vec4 qDisp = nlerpHemisphere(safeQPrev, qCurr, alpha);
                qDel = quatDelta(qDisp, rp.restFrame);
                rPos = rp.restPosition;
                if (!isValidVec3(pDisp, rp.restPosition, bound) || !isValidQuat(qDel)) {
                    if (guideFaults_[gid] == 0u) ++totalFaults_;
                    guideFaults_[gid] = 1u;
                    return false;
                }
                return true;
            };

            glm::vec3 gx{}, gr{};
            glm::vec4 qDel{};
            bool ptOk = false;
            if (ft < 1e-5f || ft > (1.0f - 1e-5f)) {
                ptOk = evalPoint((ft > 0.5f) ? (idx0 + 1u) : idx0, gx, gr, qDel);
            } else {
                glm::vec3 p0{}, p1{}, r0{}, r1{};
                glm::vec4 q0{}, q1{};
                ptOk = evalPoint(idx0, p0, r0, q0) && evalPoint(idx0 + 1u, p1, r1, q1);
                if (ptOk) {
                    gx = glm::mix(p0, p1, ft);
                    gr = glm::mix(r0, r1, ft);
                    qDel = nlerpHemisphere(q0, q1, ft);
                }
            }
            if (!ptOk) {
                ok = false;
                continue;
            }

            outPos += w * (gx + quatRotate(qDel, rv.position - gr));
            outNrm += w * quatRotate(qDel, rv.normal);
            outTan += w * quatRotate(qDel, glm::vec3(rv.tangent));
            wSum += w;
            maxBound = std::max(maxBound, bound);
        }

        bool valid = ok && (wSum > 1e-6f);
        glm::vec3 candPos = valid ? (outPos / std::max(wSum, 1e-6f)) : rv.position;
        valid = valid && isValidVec3(candPos, rv.position, maxBound + 0.08f);

        const float nLen2 = glm::dot(outNrm, outNrm);
        const float tLen2 = glm::dot(outTan, outTan);
        const bool nOk = valid && isFiniteVec3(outNrm) && std::isfinite(nLen2) && nLen2 > 1e-8f;
        const bool tOk = valid && isFiniteVec3(outTan) && std::isfinite(tLen2) && tLen2 > 1e-8f;

        Vertex dst = rv;
        dst.position = valid ? candPos : rv.position;
        dst.normal = nOk ? (outNrm / std::sqrt(nLen2)) : rv.normal;
        dst.tangent = tOk ? glm::vec4(outTan / std::sqrt(tLen2), rv.tangent.w) : rv.tangent;
        proxyVerts_[vi] = dst;
    }
}

// --- HairSimGpu ---

struct HairSimGpu::Impl {
    struct QueuedTick {
        SolveParamsGpu params{};
        std::vector<HeadCapsuleGpu> capsules;
    };

    Gpu& gpu;
    GroomAsset asset;
    HairSimConfig config;

    uint32_t slotStride = 16u;
    uint32_t guideCount = 0u;
    uint32_t guidePointCount = 0u;
    uint32_t strandCount = 0u;
    uint32_t renderPointCount = 0u;
    uint32_t pointsPerStrand = 16u;
    uint32_t proxyVertexCount = 0u;
    uint32_t proxyOpaqueVertexCount = 0u;
    uint32_t proxyMaskedVertexCount = 0u;
    uint32_t proxyOpaqueIndexCount = 0u;
    uint32_t proxyMaskedIndexCount = 0u;
    uint32_t maxHairCapsules = 1u;

    Buffer solveParamBuf;
    Buffer displayParamBuf;
    Buffer guideBuf;
    Buffer restPointBuf;
    Buffer travelBoundBuf;
    Buffer pinnedPrecompBuf;
    Buffer displayGuideBuf;
    Buffer capsuleBuf;
    Buffer guidePos[2];
    Buffer guideVel;
    Buffer guideFrames[2];
    Buffer guideFaults;
    Buffer renderStrandBuf;
    Buffer renderRestPointBuf;
    Buffer renderPos[2];
    Buffer proxyBindingBuf;
    Buffer proxyRestVertBuf;
    Buffer proxyLiveVertBuf;
    Buffer proxyIndexBuf;

    VkDescriptorSetLayout setLayout{};
    VkDescriptorPool descPool{};
    VkPipelineLayout pipeLayout{};
    std::array<VkDescriptorSet, 4> sets{}; // [tickSlot * 2 + renderSlot]
    VkPipeline solvePipe{};
    VkPipeline interpPipe{};
    VkPipeline expandPipe{};
    VkPipeline proxyPipe{};

    uint32_t tickSlot = 0u;
    uint32_t renderSlot = 0u;
    uint64_t guideStateVersion = 1u;
    uint64_t lastInterpVersion = 0u;
    float lastInterpAlpha = -1.0f;
    bool initialized = false;
    bool pendingReset = true;
    bool resetRenderHistory = true;
    bool suspended = false;
    bool resetOnNextStep = false;
    bool hasDeferredPose = false;
    uint32_t lastSubmittedTicks = 0u;
    glm::mat4 deferredRoot{1.f};
    std::vector<glm::mat4> deferredSkinJoints;
    std::vector<glm::mat4> deferredModelJoints;
    uint32_t deferredFirstJoint = 0u;
    float deferredSeconds = 0.f;
    uint32_t prevActiveStrandCount = 0u;
    glm::mat4 prevTickHead{1.f};
    glm::mat4 currTickHead{1.f};
    glm::mat4 prevDisplayHead{1.f};
    glm::mat4 displayHead{1.f};
    std::vector<WorldCapsule> worldCapsules;
    std::vector<QueuedTick> pendingTicks;

    Impl(Gpu& g, const GroomAsset& a, HairSimConfig cfg) : gpu(g), asset(a), config(cfg) {
        slotStride = chooseSlotStride(asset);
        guideCount = static_cast<uint32_t>(asset.guides.size());
        guidePointCount = static_cast<uint32_t>(asset.guidePoints.size());
        strandCount = static_cast<uint32_t>(asset.strands.size());
        renderPointCount = static_cast<uint32_t>(asset.strandPoints.size());
        pointsPerStrand = strandCount ? asset.strands[0].pointCount : 16u;
        for (const auto& rs : asset.strands) {
            if (rs.pointCount != pointsPerStrand)
                throw std::invalid_argument("GroomAsset render strands must share a uniform pointCount");
        }

        proxyOpaqueVertexCount = static_cast<uint32_t>(asset.proxyOpaque.vertices.size());
        proxyMaskedVertexCount = static_cast<uint32_t>(asset.proxyMasked.vertices.size());
        std::vector<Vertex> proxyRestVerts;
        std::vector<uint32_t> proxyIndices;
        buildProxyBuffers(asset, proxyRestVerts, proxyIndices, proxyOpaqueIndexCount, proxyMaskedIndexCount);
        proxyVertexCount = static_cast<uint32_t>(proxyRestVerts.size());

        uint32_t hairCapCount = 0u;
        for (const auto& c : asset.colliders) {
            if ((c.layers & colliderHair) != 0u) ++hairCapCount;
        }
        maxHairCapsules = std::max(1u, hairCapCount);

        const std::vector<float> travelBounds = computeGuideTravelBounds(asset);
        const std::vector<PinnedPrecompGpu> pinnedPrecomp = computePinnedPrecomp(asset);

        // Allocate uniform and static storage buffers (always >= 1 element so descriptors are valid).
        solveParamBuf.create(gpu, sizeof(SolveParamsGpu),
                             VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        displayParamBuf.create(gpu, sizeof(DisplayParamsGpu),
                               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        if (guideCount > 0u) {
            guideBuf.upload(gpu, std::as_bytes(std::span(asset.guides)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            travelBoundBuf.upload(gpu, std::as_bytes(std::span(travelBounds)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        } else {
            GroomGuideStrand dummyG{};
            float dummyB = 0.5f;
            guideBuf.upload(gpu, std::as_bytes(std::span(&dummyG, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            travelBoundBuf.upload(gpu, std::as_bytes(std::span(&dummyB, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        }

        if (guidePointCount > 0u) {
            restPointBuf.upload(gpu, std::as_bytes(std::span(asset.guidePoints)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            pinnedPrecompBuf.upload(gpu, std::as_bytes(std::span(pinnedPrecomp)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            displayGuideBuf.create(gpu, VkDeviceSize(guidePointCount) * sizeof(DisplayGuidePointGpu),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        } else {
            GroomGuidePoint dummyP{};
            PinnedPrecompGpu dummyPre{};
            restPointBuf.upload(gpu, std::as_bytes(std::span(&dummyP, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            pinnedPrecompBuf.upload(gpu, std::as_bytes(std::span(&dummyPre, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            displayGuideBuf.create(gpu, sizeof(DisplayGuidePointGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        }

        capsuleBuf.create(gpu, VkDeviceSize(kMaxSubsteps) * maxHairCapsules * sizeof(HeadCapsuleGpu),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);

        const uint32_t safeGuidePts = std::max(1u, guidePointCount);
        const uint32_t safeGuides = std::max(1u, guideCount);
        std::vector<glm::vec4> initPos(safeGuidePts, glm::vec4(0.f));
        std::vector<glm::vec4> initVel(safeGuidePts, glm::vec4(0.f));
        std::vector<glm::vec4> initFrames(safeGuidePts, glm::vec4(0.f, 0.f, 0.f, 1.f));
        std::vector<uint32_t> initFaults(safeGuides, 0u);
        for (uint32_t i = 0; i < guidePointCount; ++i) {
            const auto& gp = asset.guidePoints[i];
            initPos[i] = {gp.restPosition, gp.invMass};
            initFrames[i] = isValidQuat(gp.restFrame) ? gp.restFrame : glm::vec4(0.f, 0.f, 0.f, 1.f);
        }
        constexpr VkBufferUsageFlags rwFlags = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                               VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        for (int s = 0; s < 2; ++s) {
            guidePos[s].upload(gpu, std::as_bytes(std::span(initPos)), rwFlags);
            guideFrames[s].upload(gpu, std::as_bytes(std::span(initFrames)), rwFlags);
        }
        guideVel.upload(gpu, std::as_bytes(std::span(initVel)), rwFlags);
        guideFaults.upload(gpu, std::as_bytes(std::span(initFaults)), rwFlags);

        if (strandCount > 0u && renderPointCount > 0u) {
            renderStrandBuf.upload(gpu, std::as_bytes(std::span(asset.strands)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            renderRestPointBuf.upload(gpu, std::as_bytes(std::span(asset.strandPoints)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            std::vector<glm::vec4> initRender(renderPointCount, glm::vec4(0.f));
            for (const auto& rs : asset.strands) {
                for (uint32_t k = 0; k < rs.pointCount; ++k) {
                    const uint32_t idx = rs.firstPoint + k;
                    if (idx >= renderPointCount) continue;
                    const auto& rp = asset.strandPoints[idx];
                    float r = glm::mix(rs.rootRadius, rs.tipRadius, std::clamp(rp.arcS, 0.f, 1.f));
                    initRender[idx] = {rp.restPosition, (std::isfinite(r) && r > 0.f) ? r : 4e-5f};
                }
            }
            for (int s = 0; s < 2; ++s) {
                renderPos[s].upload(gpu, std::as_bytes(std::span(initRender)), rwFlags);
            }
        } else {
            GroomRenderStrand dummyRS{};
            GroomRenderPoint dummyRP{};
            glm::vec4 dummyOut{0.f, 0.f, 0.f, 4e-5f};
            renderStrandBuf.upload(gpu, std::as_bytes(std::span(&dummyRS, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            renderRestPointBuf.upload(gpu, std::as_bytes(std::span(&dummyRP, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            for (int s = 0; s < 2; ++s) {
                renderPos[s].upload(gpu, std::as_bytes(std::span(&dummyOut, 1)), rwFlags);
            }
        }

        constexpr VkBufferUsageFlags rtVertFlags =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        constexpr VkBufferUsageFlags rtIdxFlags =
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

        if (proxyVertexCount > 0u) {
            proxyBindingBuf.upload(gpu, std::as_bytes(std::span(asset.proxyBindings)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            proxyRestVertBuf.upload(gpu, std::as_bytes(std::span(proxyRestVerts)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            proxyLiveVertBuf.upload(gpu, std::as_bytes(std::span(proxyRestVerts)), rtVertFlags);
        } else {
            GroomProxyBinding dummyB{};
            Vertex dummyV{};
            proxyBindingBuf.upload(gpu, std::as_bytes(std::span(&dummyB, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            proxyRestVertBuf.upload(gpu, std::as_bytes(std::span(&dummyV, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            proxyLiveVertBuf.upload(gpu, std::as_bytes(std::span(&dummyV, 1)), rtVertFlags);
        }

        if (!proxyIndices.empty()) {
            proxyIndexBuf.upload(gpu, std::as_bytes(std::span(proxyIndices)), rtIdxFlags);
        } else {
            uint32_t dummyI = 0u;
            proxyIndexBuf.upload(gpu, std::as_bytes(std::span(&dummyI, 1)), rtIdxFlags);
        }

        // Create descriptor layout, 4 pre-bound ping-pong descriptor sets, and 4 compute pipelines.
        constexpr VkDescriptorType U = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        constexpr VkDescriptorType S = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        constexpr std::array<VkDescriptorType, 21> slotTypes{
            U, U, S, S, S, S, S, S, S, S, S, S, S, S, S, S, S, S, S, S, S
        };

        std::array<VkDescriptorSetLayoutBinding, 21> bindings{};
        for (uint32_t i = 0; i < 21u; ++i) {
            bindings[i] = {i, slotTypes[i], 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        auto lInfo = vkInfo<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        lInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        lInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(gpu.device, &lInfo, nullptr, &setLayout));

        std::array<VkDescriptorPoolSize, 2> poolSizes{{
            {U, 2u * 4u},
            {S, 19u * 4u},
        }};
        auto pInfo = vkInfo<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        pInfo.maxSets = 4u;
        pInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
        pInfo.pPoolSizes = poolSizes.data();
        VK_CHECK(vkCreateDescriptorPool(gpu.device, &pInfo, nullptr, &descPool));

        std::array<VkDescriptorSetLayout, 4> layouts{setLayout, setLayout, setLayout, setLayout};
        auto aInfo = vkInfo<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        aInfo.descriptorPool = descPool;
        aInfo.descriptorSetCount = 4u;
        aInfo.pSetLayouts = layouts.data();
        VK_CHECK(vkAllocateDescriptorSets(gpu.device, &aInfo, sets.data()));

        for (uint32_t ts = 0u; ts < 2u; ++ts) {
            for (uint32_t rs = 0u; rs < 2u; ++rs) {
                VkDescriptorSet set = sets[ts * 2u + rs];
                const uint32_t prevTs = 1u - ts;
                const uint32_t prevRs = 1u - rs;
                const std::array<const Buffer*, 21> bufs{
                    &solveParamBuf,
                    &displayParamBuf,
                    &guideBuf,
                    &restPointBuf,
                    &travelBoundBuf,
                    &capsuleBuf,
                    &guidePos[prevTs],
                    &guidePos[ts],
                    &guideVel,
                    &guideFrames[prevTs],
                    &guideFrames[ts],
                    &guideFaults,
                    &renderStrandBuf,
                    &renderRestPointBuf,
                    &renderPos[rs],
                    &renderPos[prevRs],
                    &proxyBindingBuf,
                    &proxyRestVertBuf,
                    &proxyLiveVertBuf,
                    &pinnedPrecompBuf,
                    &displayGuideBuf,
                };
                std::array<VkDescriptorBufferInfo, 21> infos{};
                std::array<VkWriteDescriptorSet, 21> writes{};
                for (uint32_t i = 0; i < 21u; ++i) {
                    infos[i] = {bufs[i]->handle, 0, bufs[i]->bytes};
                    writes[i] = vkInfo<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
                    writes[i].dstSet = set;
                    writes[i].dstBinding = i;
                    writes[i].descriptorCount = 1u;
                    writes[i].descriptorType = slotTypes[i];
                    writes[i].pBufferInfo = &infos[i];
                }
                vkUpdateDescriptorSets(gpu.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
            }
        }

        auto plInfo = vkInfo<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        plInfo.setLayoutCount = 1u;
        plInfo.pSetLayouts = &setLayout;
        VK_CHECK(vkCreatePipelineLayout(gpu.device, &plInfo, nullptr, &pipeLayout));

        auto makePipe = [&](const char* entry) {
            VkShaderModule mod = loadHairShader(gpu, entry);
            auto stage = vkInfo<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
            stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            stage.module = mod;
            stage.pName = entry;
            auto ci = vkInfo<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
            ci.stage = stage;
            ci.layout = pipeLayout;
            VkPipeline pipe{};
            VkResult r = vkCreateComputePipelines(gpu.device, {}, 1, &ci, nullptr, &pipe);
            vkDestroyShaderModule(gpu.device, mod, nullptr);
            VK_CHECK(r);
            return pipe;
        };
        solvePipe = makePipe("strandSolveCS");
        interpPipe = makePipe("guideInterpCS");
        expandPipe = makePipe("strandExpandCS");
        proxyPipe = makePipe("proxyDeformCS");
    }

    ~Impl() {
        if (solvePipe) vkDestroyPipeline(gpu.device, solvePipe, nullptr);
        if (interpPipe) vkDestroyPipeline(gpu.device, interpPipe, nullptr);
        if (expandPipe) vkDestroyPipeline(gpu.device, expandPipe, nullptr);
        if (proxyPipe) vkDestroyPipeline(gpu.device, proxyPipe, nullptr);
        if (pipeLayout) vkDestroyPipelineLayout(gpu.device, pipeLayout, nullptr);
        if (descPool) vkDestroyDescriptorPool(gpu.device, descPool, nullptr);
        if (setLayout) vkDestroyDescriptorSetLayout(gpu.device, setLayout, nullptr);
    }
};

HairSimGpu::HairSimGpu(Gpu& gpu, const GroomAsset& asset, HairSimConfig config)
    : impl_(std::make_unique<Impl>(gpu, asset, config)) {}

HairSimGpu::~HairSimGpu() = default;

void HairSimGpu::reset(const SimPose& pose) {
    const glm::mat4 head = headWorldTransform(pose, impl_->asset);
    impl_->prevTickHead = impl_->currTickHead = impl_->prevDisplayHead = impl_->displayHead = head;
    impl_->initialized = true;
    impl_->pendingReset = true;
    impl_->resetRenderHistory = true;
    impl_->resetOnNextStep = false;
    impl_->hasDeferredPose = false;
    impl_->prevActiveStrandCount = 0u;
    impl_->pendingTicks.clear();

    if (!impl_->asset.colliders.empty()) {
        evaluateColliders(impl_->asset.colliders, pose.skinJoints, pose.root, impl_->worldCapsules, true, pose.firstJoint);
    } else {
        impl_->worldCapsules.clear();
    }
}

void HairSimGpu::setSuspended(bool suspended) {
    if (suspended) {
        impl_->suspended = true;
        impl_->pendingTicks.clear();
        impl_->hasDeferredPose = false;
        return;
    }
    if (!impl_->suspended) return;
    impl_->suspended = false;
    impl_->pendingTicks.clear();
    if (impl_->hasDeferredPose) {
        SimPose deferred{impl_->deferredRoot, impl_->deferredSkinJoints, impl_->deferredModelJoints,
                         impl_->deferredFirstJoint, impl_->deferredSeconds};
        reset(deferred);
    } else if (!impl_->pendingReset) {
        impl_->resetOnNextStep = true;
        impl_->pendingReset = true;
        impl_->resetRenderHistory = true;
    }
}

bool HairSimGpu::waitingForResetPose() const { return impl_->resetOnNextStep; }
size_t HairSimGpu::pendingTickCount() const { return impl_->pendingTicks.size(); }
uint32_t HairSimGpu::lastSubmittedSolveTicks() const { return impl_->lastSubmittedTicks; }

void HairSimGpu::step(float dt, const SimPose& start, const SimPose& end, const WindField& wind) {
    if (impl_->suspended) {
        impl_->pendingTicks.clear();
        impl_->deferredRoot = end.root;
        impl_->deferredSkinJoints.assign(end.skinJoints.begin(), end.skinJoints.end());
        impl_->deferredModelJoints.assign(end.modelJoints.begin(), end.modelJoints.end());
        impl_->deferredFirstJoint = end.firstJoint;
        impl_->deferredSeconds = end.seconds;
        impl_->hasDeferredPose = true;
        return;
    }
    if (impl_->resetOnNextStep) {
        reset(end);
        return;
    }
    if (!impl_->initialized) reset(start);

    Impl::QueuedTick qt{};
    glm::mat4 headStart{}, headEnd{};
    prepareTickParams(dt, start, end, impl_->prevTickHead, wind, impl_->asset, impl_->config,
                      impl_->worldCapsules, false, qt.params, qt.capsules, headStart, headEnd);
    impl_->prevTickHead = headStart;
    impl_->currTickHead = headEnd;
    impl_->pendingTicks.push_back(std::move(qt));
}

void HairSimGpu::recordSolve(VkCommandBuffer cmd) {
    impl_->lastSubmittedTicks = static_cast<uint32_t>(impl_->pendingTicks.size());
    if (impl_->guideCount == 0u) {
        impl_->pendingReset = false;
        impl_->pendingTicks.clear();
        return;
    }

    const uint32_t groups = (impl_->guideCount * impl_->slotStride + 63u) / 64u;

    if (impl_->pendingReset) {
        SolveParamsGpu rp{};
        rp.guideCount = impl_->guideCount;
        rp.slotStride = impl_->slotStride;
        rp.flags = kSolveFlagReset;
        vkCmdUpdateBuffer(cmd, impl_->solveParamBuf.handle, 0, sizeof(rp), &rp);
        computeMemoryBarrier(cmd,
                             VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_UNIFORM_READ_BIT);

        VkDescriptorSet set = impl_->sets[impl_->tickSlot * 2u + impl_->renderSlot];
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->solvePipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeLayout, 0, 1, &set, 0, nullptr);
        vkCmdDispatch(cmd, groups, 1u, 1u);

        computeMemoryBarrier(cmd,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

        // Mirror reset rest state into the previous-tick ping-pong slot so both snapshots hold exact rest.
        const uint32_t currTs = impl_->tickSlot;
        const uint32_t prevTs = 1u - currTs;
        VkBufferCopy posCopy{0, 0, impl_->guidePos[currTs].bytes};
        vkCmdCopyBuffer(cmd, impl_->guidePos[currTs].handle, impl_->guidePos[prevTs].handle, 1, &posCopy);
        VkBufferCopy frmCopy{0, 0, impl_->guideFrames[currTs].bytes};
        vkCmdCopyBuffer(cmd, impl_->guideFrames[currTs].handle, impl_->guideFrames[prevTs].handle, 1, &frmCopy);

        computeMemoryBarrier(cmd,
                             VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        impl_->pendingReset = false;
        ++impl_->guideStateVersion;
    }

    for (const auto& tick : impl_->pendingTicks) {
        impl_->tickSlot = 1u - impl_->tickSlot;
        vkCmdUpdateBuffer(cmd, impl_->solveParamBuf.handle, 0, sizeof(tick.params), &tick.params);
        if (!tick.capsules.empty()) {
            const VkDeviceSize capBytes = tick.capsules.size() * sizeof(HeadCapsuleGpu);
            if (capBytes > 65536u || capBytes > impl_->capsuleBuf.bytes) {
                throw std::runtime_error("Hair collider buffer size exceeds inline upload limit");
            }
            vkCmdUpdateBuffer(cmd, impl_->capsuleBuf.handle, 0, capBytes, tick.capsules.data());
        }
        computeMemoryBarrier(cmd,
                             VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                             VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

        VkDescriptorSet set = impl_->sets[impl_->tickSlot * 2u + impl_->renderSlot];
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->solvePipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeLayout, 0, 1, &set, 0, nullptr);
        vkCmdDispatch(cmd, groups, 1u, 1u);

        computeMemoryBarrier(cmd,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                             VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
        ++impl_->guideStateVersion;
    }

    impl_->pendingTicks.clear();
}

void HairSimGpu::recordExpand(VkCommandBuffer cmd, float displayAlpha, uint32_t activeStrandCount) {
    const float alpha = std::clamp(displayAlpha, 0.0f, 1.0f);
    impl_->renderSlot = 1u - impl_->renderSlot;
    const glm::mat4 nextHead = interpolateTransform(impl_->prevTickHead, impl_->currTickHead, alpha);
    impl_->prevDisplayHead = impl_->resetRenderHistory ? nextHead : impl_->displayHead;
    impl_->displayHead = nextHead;

    const uint32_t activeStrands = std::min(activeStrandCount, impl_->strandCount);
    if (activeStrands > 0u && impl_->pointsPerStrand > 0u) {
        DisplayParamsGpu dp{};
        dp.guideCount = impl_->guideCount;
        dp.strandCount = activeStrands;
        dp.pointsPerStrand = impl_->pointsPerStrand;
        dp.proxyVertexCount = impl_->proxyVertexCount;
        dp.displayAlpha = alpha;
        dp.resetHistoryFromStrand = impl_->resetRenderHistory ? 0u : impl_->prevActiveStrandCount;
        dp.totalRenderPoints = impl_->renderPointCount;
        dp.slotStride = impl_->slotStride;

        vkCmdUpdateBuffer(cmd, impl_->displayParamBuf.handle, 0, sizeof(dp), &dp);
        computeMemoryBarrier(cmd,
                             VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_UNIFORM_READ_BIT);

        VkDescriptorSet set = impl_->sets[impl_->tickSlot * 2u + impl_->renderSlot];
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeLayout, 0, 1, &set, 0, nullptr);

        if (impl_->guideCount > 0u &&
            (impl_->lastInterpVersion != impl_->guideStateVersion || impl_->lastInterpAlpha != alpha)) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->interpPipe);
            const uint32_t interpGroups = (impl_->guideCount * impl_->slotStride + 63u) / 64u;
            vkCmdDispatch(cmd, interpGroups, 1u, 1u);
            computeMemoryBarrier(cmd,
                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            impl_->lastInterpVersion = impl_->guideStateVersion;
            impl_->lastInterpAlpha = alpha;
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->expandPipe);
        const uint32_t totalPts = activeStrands * impl_->pointsPerStrand;
        vkCmdDispatch(cmd, (totalPts + 63u) / 64u, 1u, 1u);

        computeMemoryBarrier(cmd,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                             VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
    }
    impl_->resetRenderHistory = false;
    impl_->prevActiveStrandCount = activeStrands;
}

void HairSimGpu::recordProxyDeform(VkCommandBuffer cmd, float displayAlpha) {
    if (impl_->proxyVertexCount == 0u) return;
    const float alpha = std::clamp(displayAlpha, 0.0f, 1.0f);

    DisplayParamsGpu dp{};
    dp.guideCount = impl_->guideCount;
    dp.strandCount = impl_->strandCount;
    dp.pointsPerStrand = impl_->pointsPerStrand;
    dp.proxyVertexCount = impl_->proxyVertexCount;
    dp.displayAlpha = alpha;
    dp.resetHistoryFromStrand = impl_->strandCount;
    dp.totalRenderPoints = impl_->renderPointCount;
    dp.slotStride = impl_->slotStride;

    vkCmdUpdateBuffer(cmd, impl_->displayParamBuf.handle, 0, sizeof(dp), &dp);
    computeMemoryBarrier(cmd,
                         VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_UNIFORM_READ_BIT);

    VkDescriptorSet set = impl_->sets[impl_->tickSlot * 2u + impl_->renderSlot];
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipeLayout, 0, 1, &set, 0, nullptr);

    if (impl_->guideCount > 0u &&
        (impl_->lastInterpVersion != impl_->guideStateVersion || impl_->lastInterpAlpha != alpha)) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->interpPipe);
        const uint32_t interpGroups = (impl_->guideCount * impl_->slotStride + 63u) / 64u;
        vkCmdDispatch(cmd, interpGroups, 1u, 1u);
        computeMemoryBarrier(cmd,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        impl_->lastInterpVersion = impl_->guideStateVersion;
        impl_->lastInterpAlpha = alpha;
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->proxyPipe);
    vkCmdDispatch(cmd, (impl_->proxyVertexCount + 63u) / 64u, 1u, 1u);

    computeMemoryBarrier(cmd,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                         VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                         VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
}

void HairSimGpu::recordDisplay(VkCommandBuffer cmd, float displayAlpha, uint32_t activeStrandCount) {
    recordExpand(cmd, displayAlpha, activeStrandCount);
    recordProxyDeform(cmd, displayAlpha);
}

void HairSimGpu::recordPoisonGuidePoint(VkCommandBuffer cmd, uint32_t pointIndex, glm::vec3 badPosition) {
    if (pointIndex >= impl_->guidePointCount) return;
    const glm::vec4 poisoned{badPosition, impl_->asset.guidePoints[pointIndex].invMass};
    vkCmdUpdateBuffer(cmd, impl_->guidePos[impl_->tickSlot].handle,
                      VkDeviceSize(pointIndex) * sizeof(glm::vec4), sizeof(glm::vec4), &poisoned);
    computeMemoryBarrier(cmd,
                         VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    ++impl_->guideStateVersion;
}

const Buffer& HairSimGpu::guidePositions() const { return impl_->guidePos[impl_->tickSlot]; }
const Buffer& HairSimGpu::previousGuidePositions() const { return impl_->guidePos[1u - impl_->tickSlot]; }
const Buffer& HairSimGpu::guideVelocities() const { return impl_->guideVel; }
const Buffer& HairSimGpu::guideFrames() const { return impl_->guideFrames[impl_->tickSlot]; }
const Buffer& HairSimGpu::renderStrands() const { return impl_->renderStrandBuf; }
const Buffer& HairSimGpu::renderPositions() const { return impl_->renderPos[impl_->renderSlot]; }
const Buffer& HairSimGpu::previousRenderPositions() const { return impl_->renderPos[1u - impl_->renderSlot]; }
const Buffer& HairSimGpu::proxyVertices() const { return impl_->proxyLiveVertBuf; }
const Buffer& HairSimGpu::proxyIndices() const { return impl_->proxyIndexBuf; }
const Buffer& HairSimGpu::guideFaults() const { return impl_->guideFaults; }

uint32_t HairSimGpu::guideCount() const { return impl_->guideCount; }
uint32_t HairSimGpu::guidePointCount() const { return impl_->guidePointCount; }
uint32_t HairSimGpu::strandCount() const { return impl_->strandCount; }
uint32_t HairSimGpu::renderPointCount() const { return impl_->renderPointCount; }
uint32_t HairSimGpu::pointsPerStrand() const { return impl_->pointsPerStrand; }
uint32_t HairSimGpu::proxyVertexCount() const { return impl_->proxyVertexCount; }
uint32_t HairSimGpu::proxyOpaqueVertexCount() const { return impl_->proxyOpaqueVertexCount; }
uint32_t HairSimGpu::proxyMaskedVertexCount() const { return impl_->proxyMaskedVertexCount; }
uint32_t HairSimGpu::proxyOpaqueIndexCount() const { return impl_->proxyOpaqueIndexCount; }
uint32_t HairSimGpu::proxyMaskedIndexCount() const { return impl_->proxyMaskedIndexCount; }

glm::mat4 HairSimGpu::headTransform() const { return impl_->displayHead; }
glm::mat4 HairSimGpu::previousHeadTransform() const { return impl_->prevDisplayHead; }
glm::mat4 HairSimGpu::nextHeadTransform(float displayAlpha) const {
    const float alpha = std::clamp(displayAlpha, 0.0f, 1.0f);
    return interpolateTransform(impl_->prevTickHead, impl_->currTickHead, alpha);
}

const HairSimConfig& HairSimGpu::config() const { return impl_->config; }
void HairSimGpu::setConfig(HairSimConfig config) { impl_->config = config; }

HairClockResult stepClockedHair(FixedStepDriver& driver, const SimulationStepStream& stream,
                                std::span<const glm::mat4> bindMatrices,
                                const SimPose& displayPose, bool visible, bool waitingForResetPose,
                                const WindField& wind, SimSolver& solver,
                                std::vector<glm::mat4>& tickModelJoints) {
    const size_t jointCount = bindMatrices.size();
    if (tickModelJoints.size() < jointCount) tickModelJoints.resize(jointCount, glm::mat4(1.f));
    bool resetHistory = false;
    for (const auto& tick : stream.ticks) {
        if (tick.skinJoints.size() != jointCount) {
            throw std::runtime_error("SimulationTickPose joint count does not match strand-hair rig");
        }
        for (size_t j = 0; j < jointCount; ++j)
            tickModelJoints[j] = tick.skinJoints[j] * bindMatrices[j];
        const SimPose tickPose{tick.root, tick.skinJoints, tickModelJoints, 0u, displayPose.seconds};
        if (driver.stepTick(tickPose, wind, solver) && visible) resetHistory = true;
    }
    if (visible && waitingForResetPose && stream.ticks.empty()) {
        // Returned to visible on a zero-tick frame while waiting for a reset pose:
        // reset immediately to the current display pose so strands do not skip a frame.
        driver.requestReset();
        if (driver.stepTick(displayPose, wind, solver)) resetHistory = true;
    }
    return {stream.displayAlpha, resetHistory};
}

HairClockResult stepUnclockedHair(FixedStepDriver& driver, float dt, bool fixedCapture,
                                  const SimPose& pose, const WindField& wind, SimSolver& solver) {
    if (fixedCapture) {
        const bool didReset = driver.stepTick(pose, wind, solver);
        return {1.f, didReset};
    }
    const StepResult r = driver.advance(dt, pose, wind, solver);
    return {r.alpha, r.resetOccurred};
}
} // namespace tatara
