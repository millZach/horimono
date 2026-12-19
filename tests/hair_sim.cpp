#include "hair_sim.hpp"
#include <doctest/doctest.h>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <tuple>
#include <vector>

using namespace tatara;

namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr float kHeadBindY = 1.655f;

// 6-joint human-scale test rig: 0=root, 1=chest, 2=neck, 3=head, 4=shoulder_l, 5=shoulder_r.
struct TestRig {
    static constexpr uint32_t kJointCount = 6u;
    static constexpr uint32_t kHeadJoint = 3u;
    std::array<glm::vec3, kJointCount> bindPos{{
        {0.0f, 0.0f, 0.0f},
        {0.0f, 1.320f, 0.0f},
        {0.0f, 1.480f, 0.0f},
        {0.0f, kHeadBindY, 0.0f},
        {0.140f, 1.430f, 0.0f},
        {-0.140f, 1.430f, 0.0f},
    }};
    std::vector<glm::mat4> modelJoints;
    std::vector<glm::mat4> skinJoints;
    uint32_t firstJoint = 0u;

    explicit TestRig(uint32_t offset = 0u) : firstJoint(offset) {
        modelJoints.assign(firstJoint + kJointCount, glm::mat4(1.f));
        skinJoints.assign(firstJoint + kJointCount, glm::mat4(1.f));
        setHeadRotation(glm::mat4(1.f));
    }

    void setHeadRotation(const glm::mat4& headLocalRot) {
        for (uint32_t j = 0; j < kJointCount; ++j) {
            glm::mat4 m = glm::translate(glm::mat4(1.f), bindPos[j]);
            if (j == kHeadJoint) m = m * headLocalRot;
            glm::mat4 invBind = glm::translate(glm::mat4(1.f), -bindPos[j]);
            modelJoints[firstJoint + j] = m;
            skinJoints[firstJoint + j] = m * invBind;
        }
    }

    SimPose pose(const glm::mat4& root, float seconds) const {
        return {root, skinJoints, modelJoints, firstJoint, seconds};
    }
};

struct ScriptWind final : WindField {
    glm::vec3 velocity{};
    float density = 1.225f;
    mutable uint32_t samples = 0u;
    WindSample sample(glm::vec3, float) const override {
        ++samples;
        return {velocity, density};
    }
};

struct GustWind final : WindField {
    // Calm [0, 0.2s), smooth 6 m/s gust front crossing over [0.2s, 2.2s], calm afterwards.
    float gustStart = 0.20f;
    float gustDuration = 2.00f;
    float peakSpeed = 6.0f;
    WindSample sample(glm::vec3, float seconds) const override {
        if (seconds < gustStart || seconds > gustStart + gustDuration) return {{0.f, 0.f, 0.f}, 1.225f};
        float u = (seconds - gustStart) / gustDuration;
        float env = 0.5f * (1.0f - std::cos(kTwoPi * u));
        return {{peakSpeed * env, 0.f, -0.35f * peakSpeed * env}, 1.225f};
    }
};

glm::vec4 quatFromBasis(glm::vec3 x, glm::vec3 y, glm::vec3 z) {
    glm::quat q = glm::normalize(glm::quat_cast(glm::mat3(x, y, z)));
    return {q.x, q.y, q.z, q.w};
}

std::vector<BodyCapsule> makeBodyCapsules() {
    // Bind-pose human-scale head, jaw, neck, chest, left & right shoulders (matching docs/art-export.md).
    return {
        {{0.0f, 1.665f, 0.000f}, 0.088f, {0.0f, 1.615f, 0.008f}, 0.078f, 3u, colliderHair, 0.30f},
        {{0.0f, 1.575f, 0.025f}, 0.056f, {0.0f, 1.550f, 0.038f}, 0.044f, 3u, colliderHair, 0.30f},
        {{0.0f, 1.475f, -0.008f}, 0.054f, {0.0f, 1.565f, -0.002f}, 0.050f, 2u, colliderHair, 0.32f},
        {{0.0f, 1.240f, 0.000f}, 0.110f, {0.0f, 1.380f, 0.000f}, 0.095f, 1u, colliderHair, 0.35f},
        {{0.085f, 1.430f, -0.008f}, 0.062f, {0.195f, 1.400f, -0.012f}, 0.052f, 4u, colliderHair, 0.35f},
        {{-0.085f, 1.430f, -0.008f}, 0.062f, {-0.195f, 1.400f, -0.012f}, 0.052f, 5u, colliderHair, 0.35f},
    };
}

// Push a point outside all bind-pose head-local capsules with explicit clearance so rest pose is valid.
glm::vec3 pushOutsideBindCapsules(glm::vec3 p, const std::vector<WorldCapsule>& headLocalCaps, float clearance) {
    for (int iter = 0; iter < 4; ++iter) {
        bool any = false;
        for (const auto& wc : headLocalCaps) {
            bool hit = false;
            glm::vec3 q = projectTaperedCapsule(p, wc, clearance, &hit);
            if (hit) {
                p = q;
                any = true;
            }
        }
        if (!any) break;
    }
    return p;
}

GroomAsset makeCleanTestGroom(uint32_t numGuides = 48u, uint32_t ptsPerGuide = 16u, uint32_t numStrands = 192u) {
    std::mt19937 rng(20261217u ^ (numGuides * 7919u));
    auto uni = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };

    GroomAsset g;
    g.skeletonKey = 0x5441544152413036ULL;
    g.rootJoint = TestRig::kHeadJoint;
    g.tieJoint = 2u;
    g.fallbackMeshIndex = 1u;
    g.bindGravity = {0.f, -9.81f, 0.f};
    g.colliders = makeBodyCapsules();

    // Precompute head-local capsules at bind pose to ensure authored rest strands clear every collider cleanly.
    std::vector<WorldCapsule> bindHeadCaps(g.colliders.size());
    for (size_t i = 0; i < g.colliders.size(); ++i) {
        bindHeadCaps[i].a = g.colliders[i].a - glm::vec3(0.f, kHeadBindY, 0.f);
        bindHeadCaps[i].radiusA = g.colliders[i].radiusA;
        bindHeadCaps[i].b = g.colliders[i].b - glm::vec3(0.f, kHeadBindY, 0.f);
        bindHeadCaps[i].radiusB = g.colliders[i].radiusB;
        bindHeadCaps[i].prevA = bindHeadCaps[i].a;
        bindHeadCaps[i].prevRadiusA = bindHeadCaps[i].radiusA;
        bindHeadCaps[i].prevB = bindHeadCaps[i].b;
        bindHeadCaps[i].prevRadiusB = bindHeadCaps[i].radiusB;
        bindHeadCaps[i].layers = g.colliders[i].layers;
        bindHeadCaps[i].friction = g.colliders[i].friction;
    }

    constexpr float kHeadR = 0.096f;
    constexpr float kRestClearance = 0.005f;
    const glm::vec3 tiePos{0.0f, -0.095f, -0.102f};
    constexpr uint32_t kClumps = 12u; // 0..5 crown, 6..8 tail, 9..11 wisp
    std::vector<std::vector<uint32_t>> clumpMembers(kClumps);
    std::vector<std::vector<glm::vec3>> guideXyz(numGuides);
    std::vector<std::vector<glm::vec3>> guideU(numGuides), guideV(numGuides);

    for (uint32_t gi = 0; gi < numGuides; ++gi) {
        const float uReg = static_cast<float>(gi) / static_cast<float>(std::max(1u, numGuides));
        std::vector<glm::vec3> pts(ptsPerGuide);
        uint32_t clump = 0u;
        uint32_t flags = 0u;
        float omega = 0.f, beta = 0.f, bendComp = 0.f;

        if (uReg < 0.50f) {
            clump = gi % 6u;
            // Crown lock sweeping smoothly over the back/top skull into the nape tie.
            float az = uni(-2.7f, 2.7f);
            float el = uni(0.30f, 1.35f);
            glm::vec3 root{kHeadR * std::cos(el) * std::sin(az),
                           kHeadR * std::sin(el) + 0.010f,
                           kHeadR * std::cos(el) * std::cos(az)};
            root = pushOutsideBindCapsules(root, bindHeadCaps, kRestClearance);
            glm::vec3 targetTie = pushOutsideBindCapsules(tiePos, bindHeadCaps, kRestClearance);
            float phase = static_cast<float>(clump) * 0.7f + uni(-0.25f, 0.25f);
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
                // Arc over the upper hemisphere so forehead roots sweep over the crown instead of through the skull.
                glm::vec3 p = glm::mix(root, targetTie, s);
                p.y += 0.045f * std::sin(kPi * s);
                p.z -= 0.018f * std::sin(kPi * s);
                p.x += 0.004f * std::sin(3.0f * kPi * s + phase) * std::sin(kPi * s);
                p = pushOutsideBindCapsules(p, bindHeadCaps, kRestClearance);
                pts[k] = p;
            }
            pts[0] = root;
            pts.back() = targetTie;
            // Arc-length resample crown curve twice on the outer skull envelope so no single segment spans a deep chord.
            for (int rep = 0; rep < 2; ++rep) {
                std::vector<float> cum(ptsPerGuide, 0.f);
                for (uint32_t k = 1u; k < ptsPerGuide; ++k) cum[k] = cum[k - 1u] + glm::distance(pts[k], pts[k - 1u]);
                float total = std::max(1e-5f, cum.back());
                std::vector<glm::vec3> res(ptsPerGuide);
                res[0] = root;
                res.back() = targetTie;
                for (uint32_t k = 1u; k + 1u < ptsPerGuide; ++k) {
                    float targetS = total * (static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u));
                    uint32_t j = 0u;
                    while (j + 2u < ptsPerGuide && cum[j + 1u] < targetS) ++j;
                    float seg = std::max(1e-6f, cum[j + 1u] - cum[j]);
                    float t = std::clamp((targetS - cum[j]) / seg, 0.f, 1.f);
                    res[k] = pushOutsideBindCapsules(glm::mix(pts[j], pts[j + 1u], t), bindHeadCaps, kRestClearance);
                }
                pts = std::move(res);
            }
            flags = groomPinnedAtTie;
            omega = kTwoPi * uni(7.5f, 10.5f);
            beta = uni(0.22f, 0.36f);
            bendComp = 1.5e-4f;
        } else if (uReg < 0.75f) {
            clump = 6u + (gi % 3u);
            float ang = uni(0.f, kTwoPi);
            float rad = uni(0.004f, 0.014f);
            glm::vec3 root{tiePos.x + rad * std::cos(ang),
                           tiePos.y + rad * std::sin(ang) * 0.6f,
                           tiePos.z - 0.004f};
            root = pushOutsideBindCapsules(root, bindHeadCaps, kRestClearance);
            float tLen = uni(0.12f, 0.16f);
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
                glm::vec3 p{root.x + rad * std::cos(ang) * (1.2f * s) + 0.005f * std::sin(5.f * s + ang),
                            root.y - tLen * s,
                            root.z - 0.045f * s - 0.012f * std::sin(kPi * s)};
                pts[k] = pushOutsideBindCapsules(p, bindHeadCaps, kRestClearance);
            }
            flags = groomBrushTail;
            omega = kTwoPi * uni(3.5f, 6.0f);
            beta = uni(0.65f, 0.85f);
            bendComp = 3.5e-4f;
        } else {
            clump = 9u + (gi % 3u);
            float side = (gi & 1u) ? 1.0f : -1.0f;
            float az = side * uni(0.25f, 1.30f);
            float el = uni(0.38f, 0.95f);
            glm::vec3 root{kHeadR * std::cos(el) * std::sin(az),
                           kHeadR * std::sin(el) + 0.008f,
                           kHeadR * std::cos(el) * std::cos(az)};
            root = pushOutsideBindCapsules(root, bindHeadCaps, kRestClearance);
            float cLen = uni(0.11f, 0.16f);
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
                glm::vec3 p{root.x + side * (0.028f * std::sin(kPi * s) + 0.008f * s),
                            root.y - cLen * s,
                            root.z + 0.026f * std::sin(kPi * s) + 0.008f * s};
                pts[k] = pushOutsideBindCapsules(p, bindHeadCaps, kRestClearance);
            }
            flags = groomHeroWisp;
            omega = kTwoPi * uni(3.5f, 5.5f);
            beta = uni(0.60f, 0.82f);
            bendComp = 4.0e-4f;
        }

        // Compute Bishop frames, exact segment lengths, and signed rest curvature vectors.
        std::vector<glm::vec3> tang(ptsPerGuide), fu(ptsPerGuide), fv(ptsPerGuide);
        std::vector<float> segLen(ptsPerGuide, 0.f);
        for (uint32_t k = 0; k + 1u < ptsPerGuide; ++k) {
            glm::vec3 d = pts[k + 1u] - pts[k];
            segLen[k] = std::max(1e-4f, glm::length(d));
            tang[k] = d / segLen[k];
        }
        tang.back() = tang[ptsPerGuide - 2u];

        glm::vec3 ref = std::abs(tang[0].x) < 0.85f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 1.f, 0.f);
        fu[0] = glm::normalize(glm::cross(ref, tang[0]));
        fv[0] = glm::cross(tang[0], fu[0]);
        for (uint32_t k = 1u; k < ptsPerGuide; ++k) {
            glm::vec3 axis = glm::cross(tang[k - 1u], tang[k]);
            float sinA = glm::length(axis);
            float cosA = std::clamp(glm::dot(tang[k - 1u], tang[k]), -1.f, 1.f);
            glm::vec3 u = fu[k - 1u];
            if (sinA > 1e-5f) {
                glm::vec3 ax = axis / sinA;
                u = u * cosA + glm::cross(ax, u) * sinA + ax * (glm::dot(ax, u) * (1.f - cosA));
            }
            u = glm::normalize(u - tang[k] * glm::dot(u, tang[k]));
            fu[k] = u;
            fv[k] = glm::cross(tang[k], u);
        }

        const uint32_t firstPt = static_cast<uint32_t>(g.guidePoints.size());
        glm::vec4 prevRestQ{0.f, 0.f, 0.f, 1.f};
        for (uint32_t k = 0; k < ptsPerGuide; ++k) {
            float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
            glm::vec3 bend{0.f};
            if (k > 0u && k + 1u < ptsPerGuide) {
                glm::vec3 dt = tang[k] - tang[k - 1u];
                bend = {glm::dot(fu[k - 1u], dt), glm::dot(fv[k - 1u], dt), glm::dot(tang[k - 1u], dt)};
            }
            glm::vec4 rq = quatFromBasis(fu[k], fv[k], tang[k]);
            if (k > 0u && glm::dot(rq, prevRestQ) < 0.f) rq = -rq;
            prevRestQ = rq;
            float invM = (k == 0u || ((flags & groomPinnedAtTie) && k + 1u == ptsPerGuide)) ? 0.f : 1.f;
            g.guidePoints.push_back({pts[k], invM, bend, segLen[k], rq,
                                     omega * (1.f - 0.50f * s), bendComp, beta, 4e-5f * (1.f - 0.65f * s)});
        }
        g.guides.push_back({firstPt, ptsPerGuide, clump, flags, {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX}});
        clumpMembers[clump].push_back(gi);
        guideXyz[gi] = std::move(pts);
        guideU[gi] = std::move(fu);
        guideV[gi] = std::move(fv);
    }

    for (const auto& members : clumpMembers) {
        const size_t m = members.size();
        for (size_t i = 0; i < m; ++i) {
            uint32_t gid = members[i];
            int offs[4]{1, -1, 2, -2};
            for (int k = 0; k < 4 && m > 1; ++k) {
                size_t j = (i + m + static_cast<size_t>(offs[k] + static_cast<int>(m))) % m;
                if (members[j] != gid) g.guides[gid].neighbors[k] = members[j];
            }
        }
    }

    std::normal_distribution<float> normDist(0.f, 0.0045f);
    for (uint32_t st = 0; st < numStrands; ++st) {
        uint32_t g0 = st % numGuides;
        uint32_t clump = g.guides[g0].clumpId;
        uint32_t flags = g.guides[g0].flags;
        const auto& cm = clumpMembers[clump];
        GroomRenderStrand rs{};
        rs.firstPoint = static_cast<uint32_t>(g.strandPoints.size());
        rs.pointCount = ptsPerGuide;
        rs.clumpId = clump;
        rs.flags = flags;
        rs.colorSeed = st * 2654435761u;
        if ((flags & groomHeroWisp) || cm.size() < 2) {
            rs.guides[0] = g0;
            rs.weights[0] = 1.f;
        } else {
            // Find g0's exact slot in cm so every bound guide is strictly distinct (1, 2, or 3 distinct guides).
            size_t idxInClump = 0;
            for (size_t ci = 0; ci < cm.size(); ++ci) {
                if (cm[ci] == g0) { idxInClump = ci; break; }
            }
            rs.guides[0] = g0;
            if (cm.size() == 2 || ((st & 1u) != 0u && (flags & groomBrushTail))) {
                rs.guides[1] = cm[(idxInClump + 1) % cm.size()];
                rs.weights[0] = 0.70f;
                rs.weights[1] = 0.30f;
            } else {
                rs.guides[1] = cm[(idxInClump + 1) % cm.size()];
                rs.guides[2] = cm[(idxInClump + 2) % cm.size()];
                rs.weights[0] = 0.65f;
                rs.weights[1] = 0.22f;
                rs.weights[2] = 0.13f;
            }
        }
        float ou = normDist(rng), ov = normDist(rng);
        for (uint32_t k = 0; k < ptsPerGuide; ++k) {
            float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
            glm::vec3 p = guideXyz[g0][k] + guideU[g0][k] * (ou * (0.6f + 0.7f * s))
                                          + guideV[g0][k] * (ov * (0.6f + 0.7f * s));
            g.strandPoints.push_back({p, s});
        }
        g.strands.push_back(rs);
    }

    // Small opaque + masked proxy bound to guides via GroomProxyBinding.
    auto addProxyQuadLock = [&](uint32_t gid, Mesh& mesh, bool isRibbon) {
        const uint32_t baseV = static_cast<uint32_t>(mesh.vertices.size());
        const uint32_t segs = 6u;
        const uint32_t sides = isRibbon ? 2u : 4u;
        for (uint32_t seg = 0; seg <= segs; ++seg) {
            float s = static_cast<float>(seg) / static_cast<float>(segs);
            float gf = s * static_cast<float>(ptsPerGuide - 1u);
            uint32_t gi = std::min(ptsPerGuide - 2u, static_cast<uint32_t>(gf));
            float ft = gf - static_cast<float>(gi);
            glm::vec3 c = glm::mix(guideXyz[gid][gi], guideXyz[gid][gi + 1u], ft);
            glm::vec3 u = guideU[gid][gi], v = guideV[gid][gi];
            float rad = (isRibbon ? 0.005f : 0.008f) * (1.f - 0.5f * s);
            for (uint32_t sd = 0; sd < sides; ++sd) {
                glm::vec3 off = isRibbon
                    ? u * ((sd == 0 ? -1.f : 1.f) * rad)
                    : (u * (rad * std::cos(sd * 0.5f * kPi)) + v * (rad * std::sin(sd * 0.5f * kPi)));
                Vertex vert{};
                vert.position = c + off;
                vert.normal = glm::normalize(isRibbon ? v : off);
                vert.tangent = {1.f, 0.f, 0.f, 1.f};
                vert.uv = {static_cast<float>(sd) / static_cast<float>(sides), s};
                mesh.vertices.push_back(vert);
                GroomProxyBinding b{};
                b.guides[0] = gid;
                b.weights[0] = 1.f;
                b.arcS = s;
                b.restOffset = off;
                g.proxyBindings.push_back(b);
            }
        }
        for (uint32_t seg = 0; seg < segs; ++seg) {
            uint32_t r0 = baseV + seg * sides;
            uint32_t r1 = r0 + sides;
            if (isRibbon) {
                mesh.indices.insert(mesh.indices.end(), {r0, r1, r1 + 1, r0, r1 + 1, r0 + 1});
            } else {
                for (uint32_t sd = 0; sd < 4u; ++sd) {
                    uint32_t sn = (sd + 1u) % 4u;
                    mesh.indices.insert(mesh.indices.end(), {r0 + sd, r1 + sd, r1 + sn, r0 + sd, r1 + sn, r0 + sn});
                }
            }
        }
    };
    for (uint32_t i = 0; i < std::min(8u, numGuides); ++i) addProxyQuadLock(i, g.proxyOpaque, false);
    for (uint32_t i = numGuides / 2u; i < std::min(numGuides, numGuides / 2u + 8u); ++i) addProxyQuadLock(i, g.proxyMasked, true);
    return g;
}

struct InvariantReport {
    float maxEdgeStrain = 0.f;
    float maxTieError = 0.f;
    float maxTieLastEdgeStrain = 0.f;
    float maxPenetration = 0.f; // Positive means inside a collider (metres)
    uint32_t nonFiniteCount = 0u;
};

void checkTickInvariants(const HairSimCpu& sim, const SimPose& pose, InvariantReport& rep) {
    const auto& asset = sim.asset();
    const auto pos = sim.guidePositions();
    const auto vel = sim.guideVelocities();

    // Compute world-to-head inverse transform to check every guide point against all hair colliders.
    const glm::mat4 headWorld = pose.root * pose.modelJoints[pose.firstJoint + asset.rootJoint];
    const glm::mat4 invHead = glm::inverse(headWorld);
    std::vector<WorldCapsule> wCaps;
    evaluateColliders(asset.colliders, pose.skinJoints, pose.root, wCaps, true, pose.firstJoint);
    std::vector<WorldCapsule> hCaps;
    for (const auto& wc : wCaps) {
        if ((wc.layers & colliderHair) == 0u) continue;
        WorldCapsule hc = wc;
        hc.a = glm::vec3(invHead * glm::vec4(wc.a, 1.f));
        hc.b = glm::vec3(invHead * glm::vec4(wc.b, 1.f));
        hCaps.push_back(hc);
    }

    for (size_t gi = 0; gi < asset.guides.size(); ++gi) {
        const auto& g = asset.guides[gi];
        for (uint32_t k = 0; k < g.pointCount; ++k) {
            const uint32_t pt = g.firstPoint + k;
            const glm::vec3 p = glm::vec3(pos[pt]);
            const glm::vec3 v = glm::vec3(vel[pt]);
            if (!std::isfinite(p.x + p.y + p.z + v.x + v.y + v.z)) ++rep.nonFiniteCount;

            if (k + 1u < g.pointCount) {
                const float lRest = asset.guidePoints[pt].restLength;
                const float lNow = glm::length(glm::vec3(pos[pt + 1u]) - p);
                const float strain = std::abs(lNow - lRest) / std::max(1e-5f, lRest);
                rep.maxEdgeStrain = std::max(rep.maxEdgeStrain, strain);
                if ((g.flags & groomPinnedAtTie) && k + 2u == g.pointCount) {
                    rep.maxTieLastEdgeStrain = std::max(rep.maxTieLastEdgeStrain, strain);
                }
            }

            if (asset.guidePoints[pt].invMass > 0.f) {
                for (const auto& hc : hCaps) {
                    bool hit = false;
                    glm::vec3 proj = projectTaperedCapsule(p, hc, 0.0f, &hit);
                    if (hit) rep.maxPenetration = std::max(rep.maxPenetration, glm::distance(proj, p));
                }
            }
        }
        if (g.flags & groomPinnedAtTie) {
            const uint32_t tip = g.firstPoint + g.pointCount - 1u;
            rep.maxTieError = std::max(rep.maxTieError, glm::distance(glm::vec3(pos[tip]), asset.guidePoints[tip].restPosition));
        }
    }
}

float maxDriftFromRest(const HairSimCpu& sim) {
    const auto& asset = sim.asset();
    const auto pos = sim.guidePositions();
    float maxD = 0.f;
    for (size_t i = 0; i < pos.size(); ++i) {
        maxD = std::max(maxD, glm::distance(glm::vec3(pos[i]), asset.guidePoints[i].restPosition));
    }
    return maxD;
}
} // namespace

TEST_CASE("hair solver holds exact rest equilibrium over 600 ticks") {
    const GroomAsset groom = makeCleanTestGroom();
    HairSimCpu sim(groom);
    TestRig rig(2u); // Non-zero firstJoint exercises joint palette offset
    ScriptWind wind;
    FixedStepDriver driver;

    constexpr float dt = 1.f / 60.f;
    driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, sim);
    sim.expand(1.f);
    sim.deformProxy(1.f);

    float maxDriftAll = 0.f;
    float maxStepLast60 = 0.f;
    std::vector<glm::vec4> prevPts(sim.guidePositions().begin(), sim.guidePositions().end());

    for (int tick = 1; tick <= 600; ++tick) {
        driver.stepTick(rig.pose(glm::mat4(1.f), tick * dt), wind, sim);
        maxDriftAll = std::max(maxDriftAll, maxDriftFromRest(sim));
        if (tick > 540) {
            const auto cur = sim.guidePositions();
            for (size_t i = 0; i < cur.size(); ++i) {
                maxStepLast60 = std::max(maxStepLast60, glm::distance(glm::vec3(cur[i]), glm::vec3(prevPts[i])));
            }
        }
        prevPts.assign(sim.guidePositions().begin(), sim.guidePositions().end());
    }
    CHECK(wind.samples == 600u);
    CHECK(maxDriftAll < 5e-5f);     // < 0.05 mm
    CHECK(maxStepLast60 < 1e-6f);   // < 0.001 mm/tick
}

TEST_CASE("hair solver returns to rest, prevents stretch, holds ties, and clears colliders across all 4 named motions") {
    const GroomAsset groom = makeCleanTestGroom();
    constexpr float dt = 1.f / 60.f;
    constexpr int kSettleTicks = 120; // 2.0 s settle

    // 1. Fast head turn: 120 deg yaw in 0.20 s, straight back in 0.20 s, 2.0 s settle.
    {
        HairSimCpu sim(groom);
        TestRig rig;
        ScriptWind wind;
        FixedStepDriver driver;
        InvariantReport rep;
        float maxLooseDeflection = 0.f;

        driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, sim);
        for (int tick = 1; tick <= 24 + kSettleTicks; ++tick) {
            float t = tick * dt;
            float yaw = 0.f;
            if (tick <= 12) {
                float u = static_cast<float>(tick) / 12.f;
                yaw = glm::radians(120.f) * 0.5f * (1.f - std::cos(kPi * u));
            } else if (tick <= 24) {
                float u = static_cast<float>(tick - 12) / 12.f;
                yaw = glm::radians(120.f) * 0.5f * (1.f + std::cos(kPi * u));
            }
            rig.setHeadRotation(glm::rotate(glm::mat4(1.f), yaw, {0.f, 1.f, 0.f}));
            auto p = rig.pose(glm::mat4(1.f), t);
            driver.stepTick(p, wind, sim);
            checkTickInvariants(sim, p, rep);
            maxLooseDeflection = std::max(maxLooseDeflection, maxDriftFromRest(sim));
        }
        CHECK(maxLooseDeflection > 0.005f); // Loose hair actually responds (> 5 mm)
        CHECK(rep.nonFiniteCount == 0u);
        CHECK(rep.maxEdgeStrain < 1e-3f);          // < 0.1%
        CHECK(rep.maxTieError < 1e-5f);
        CHECK(rep.maxTieLastEdgeStrain < 1e-3f);
        CHECK(rep.maxPenetration < 2e-4f);         // < 0.2 mm
        CHECK(maxDriftFromRest(sim) < 5e-4f);      // < 0.5 mm after 2 s settle
    }

    // 2. Run start and stop: accel to 7 m/s over 1 s, hold 1 s, stop in 0.25 s, 3 Hz bob while moving, 2 s settle.
    {
        HairSimCpu sim(groom);
        TestRig rig;
        ScriptWind wind;
        FixedStepDriver driver;
        InvariantReport rep;
        float maxDefl = 0.f;

        driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, sim);
        float z = 0.f;
        for (int tick = 1; tick <= 135 + kSettleTicks; ++tick) {
            float t = tick * dt;
            float speed = 0.f;
            if (t <= 1.0f) speed = 7.0f * t;
            else if (t <= 2.0f) speed = 7.0f;
            else if (t <= 2.25f) speed = 7.0f * (1.0f - (t - 2.0f) / 0.25f);
            z += speed * dt;
            float bob = (speed > 0.05f) ? (0.025f * std::sin(kTwoPi * 3.0f * t) * (speed / 7.0f)) : 0.f;
            glm::mat4 root = glm::translate(glm::mat4(1.f), {0.f, bob, z});
            auto p = rig.pose(root, t);
            driver.stepTick(p, wind, sim);
            checkTickInvariants(sim, p, rep);
            maxDefl = std::max(maxDefl, maxDriftFromRest(sim));
        }
        CHECK(maxDefl > 0.010f); // Air drag + deceleration visibly moves loose hair
        CHECK(rep.nonFiniteCount == 0u);
        CHECK(rep.maxEdgeStrain < 1e-3f);
        CHECK(rep.maxTieError < 1e-5f);
        CHECK(rep.maxTieLastEdgeStrain < 1e-3f);
        CHECK(rep.maxPenetration < 2e-4f);
        CHECK(maxDriftFromRest(sim) < 5e-4f);
    }

    // 3. Jump and landing: 0.6 s parabolic flight, dead stop on landing, 2 s settle.
    {
        HairSimCpu sim(groom);
        TestRig rig;
        ScriptWind wind;
        FixedStepDriver driver;
        InvariantReport rep;
        float maxDefl = 0.f;

        driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, sim);
        constexpr float T = 0.60f;
        constexpr float v0 = 0.5f * 9.81f * T;
        for (int tick = 1; tick <= 36 + kSettleTicks; ++tick) {
            float t = tick * dt;
            float y = (t < T) ? std::max(0.f, v0 * t - 0.5f * 9.81f * t * t) : 0.f;
            glm::mat4 root = glm::translate(glm::mat4(1.f), {0.f, y, 0.f});
            auto p = rig.pose(root, t);
            driver.stepTick(p, wind, sim);
            checkTickInvariants(sim, p, rep);
            maxDefl = std::max(maxDefl, maxDriftFromRest(sim));
        }
        CHECK(maxDefl > 0.005f);
        CHECK(rep.nonFiniteCount == 0u);
        CHECK(rep.maxEdgeStrain < 1e-3f);
        CHECK(rep.maxTieError < 1e-5f);
        CHECK(rep.maxTieLastEdgeStrain < 1e-3f);
        CHECK(rep.maxPenetration < 2e-4f);
        CHECK(maxDriftFromRest(sim) < 5e-4f);
    }

    // 4. Gust: calm, 6 m/s front over 2 s, calm 2 s settle.
    {
        HairSimCpu sim(groom);
        TestRig rig;
        GustWind wind;
        FixedStepDriver driver;
        InvariantReport rep;
        float maxDefl = 0.f;

        driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, sim);
        for (int tick = 1; tick <= 132 + kSettleTicks; ++tick) {
            auto p = rig.pose(glm::mat4(1.f), tick * dt);
            driver.stepTick(p, wind, sim);
            checkTickInvariants(sim, p, rep);
            maxDefl = std::max(maxDefl, maxDriftFromRest(sim));
        }
        CHECK(maxDefl > 0.010f);
        CHECK(rep.nonFiniteCount == 0u);
        CHECK(rep.maxEdgeStrain < 1e-3f);
        CHECK(rep.maxTieError < 1e-5f);
        CHECK(rep.maxTieLastEdgeStrain < 1e-3f);
        CHECK(rep.maxPenetration < 2e-4f);
        CHECK(maxDriftFromRest(sim) < 5e-4f);
    }
}

TEST_CASE("hair solver resets cleanly on teleport and stays calm on the next tick") {
    const GroomAsset groom = makeCleanTestGroom();
    HairSimCpu sim(groom);
    TestRig rig;
    ScriptWind wind;
    wind.velocity = {5.f, 0.f, 0.f};
    FixedStepDriver driver;

    constexpr float dt = 1.f / 60.f;
    driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, sim);
    for (int i = 1; i <= 15; ++i) {
        driver.stepTick(rig.pose(glm::mat4(1.f), i * dt), wind, sim);
    }
    REQUIRE(maxDriftFromRest(sim) > 0.005f); // Confirm hair was actively displaced before teleport

    // Jump root by 4.0 m (> 1.5 m teleportDistance) and silence wind.
    wind.velocity = {0.f, 0.f, 0.f};
    glm::mat4 jumped = glm::translate(glm::mat4(1.f), {4.f, 0.f, 0.f});
    bool didReset = driver.stepTick(rig.pose(jumped, 16 * dt), wind, sim);
    CHECK(didReset);
    CHECK(maxDriftFromRest(sim) == 0.f);
    for (const auto& v : sim.guideVelocities()) CHECK(glm::length(glm::vec3(v)) == 0.f);

    // Expand immediately after reset: previousRenderPositions must match renderPositions (history invalidated).
    sim.expand(0.5f);
    for (size_t i = 0; i < sim.renderPositions().size(); ++i) {
        CHECK(glm::distance(glm::vec3(sim.renderPositions()[i]), glm::vec3(sim.previousRenderPositions()[i])) == 0.f);
    }

    // Next tick at the new location must be completely calm.
    bool didResetNext = driver.stepTick(rig.pose(jumped, 17 * dt), wind, sim);
    CHECK_FALSE(didResetNext);
    CHECK(maxDriftFromRest(sim) < 5e-5f);
}

TEST_CASE("frame rate (60, 90, 144 fps) does not change tick states through FixedStepDriver::advance") {
    const GroomAsset groom = makeCleanTestGroom(24u, 16u, 48u);

    auto runAtFps = [&](int fps) {
        HairSimCpu sim(groom);
        TestRig rig;
        ScriptWind wind;
        wind.velocity = {4.0f, 0.f, -2.0f};
        FixedStepDriver driver;

        const float frameDt = 1.0f / static_cast<float>(fps);
        const int totalFrames = fps / 2; // 0.50 s -> exact 30 simulation ticks for 60, 90, 144 fps!
        uint32_t totalSteps = 0u;
        bool sawZeroTickFrame = false;

        // Constant-velocity root turn + translation (exact under rigid interpolation at all sample rates).
        auto poseAt = [&](float t) {
            glm::mat4 root = glm::translate(glm::mat4(1.f), {0.f, 0.f, 3.0f * t})
                           * glm::rotate(glm::mat4(1.f), 2.4f * t, {0.f, 1.f, 0.f});
            return rig.pose(root, t);
        };

        auto r0 = driver.advance(frameDt, poseAt(0.f), wind, sim);
        REQUIRE(r0.resetOccurred);
        sim.expand(r0.alpha);
        for (int f = 1; f <= totalFrames; ++f) {
            float t = static_cast<float>(f) * frameDt;
            auto r = driver.advance(frameDt, poseAt(t), wind, sim);
            REQUIRE_FALSE(r.resetOccurred);
            totalSteps += r.stepsRun;
            if (r.stepsRun == 0u) sawZeroTickFrame = true;
            sim.expand(r.alpha);
            sim.deformProxy(r.alpha);
        }
        CHECK(totalSteps == 30u);
        if (fps > 60) CHECK(sawZeroTickFrame);
        return std::vector<glm::vec4>(sim.guidePositions().begin(), sim.guidePositions().end());
    };

    const auto state60 = runAtFps(60);
    const auto state90 = runAtFps(90);
    const auto state144 = runAtFps(144);
    REQUIRE(state60.size() == state90.size());
    REQUIRE(state60.size() == state144.size());

    float maxDiff90 = 0.f, maxDiff144 = 0.f;
    for (size_t i = 0; i < state60.size(); ++i) {
        maxDiff90 = std::max(maxDiff90, glm::distance(glm::vec3(state60[i]), glm::vec3(state90[i])));
        maxDiff144 = std::max(maxDiff144, glm::distance(glm::vec3(state60[i]), glm::vec3(state144[i])));
    }
    CHECK(maxDiff90 < 1e-4f);  // < 0.1 mm
    CHECK(maxDiff144 < 1e-4f); // < 0.1 mm
}

TEST_CASE("ADR 0013 bad-position rule catches NaN, Inf, and runaway points across all writers and resets in one tick") {
    const GroomAsset groom = makeCleanTestGroom(24u, 16u, 96u);
    const float qNan = std::numeric_limits<float>::quiet_NaN();
    const float pInf = std::numeric_limits<float>::infinity();

    for (const glm::vec3 badVal : {glm::vec3(qNan, 0.f, 0.f), glm::vec3(0.f, pInf, 0.f), glm::vec3(1e5f, -1e5f, 0.f)}) {
        HairSimCpu sim(groom);
        TestRig rig;
        ScriptWind wind;
        wind.velocity = {3.5f, 0.f, 0.f};
        FixedStepDriver driver;
        constexpr float dt = 1.f / 60.f;

        driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, sim);
        for (int i = 1; i <= 5; ++i) {
            driver.stepTick(rig.pose(glm::mat4(1.f), i * dt), wind, sim);
        }
        sim.expand(1.f);
        sim.deformProxy(1.f);

        // Poison guide 0 (which also binds proxy vertices and has clump neighbors) at point k = 7.
        const uint32_t badGuide = 0u;
        const uint32_t badPt = groom.guides[badGuide].firstPoint + 7u;
        sim.poisonGuidePoint(badPt, badVal);

        // Immediately run follower expansion and proxy deform BEFORE the next solve tick:
        // everything written MUST stay finite and fall back to posed rest by selection (never NaN * 0).
        sim.expand(0.5f);
        sim.deformProxy(0.5f);

        CHECK(sim.guideFaults()[badGuide] == 1u);
        for (const auto& p : sim.renderPositions()) {
            CHECK(std::isfinite(p.x));
            CHECK(std::isfinite(p.y));
            CHECK(std::isfinite(p.z));
            CHECK(std::isfinite(p.w));
            CHECK(p.w > 0.f);
        }
        for (const auto& p : sim.previousRenderPositions()) {
            CHECK(std::isfinite(p.x + p.y + p.z + p.w));
        }
        for (const auto& v : sim.proxyVertices()) {
            CHECK(std::isfinite(v.position.x + v.position.y + v.position.z));
            CHECK(std::isfinite(v.normal.x + v.normal.y + v.normal.z));
            CHECK(std::isfinite(v.tangent.x + v.tangent.y + v.tangent.z + v.tangent.w));
        }

        // Next tick: poisoned guide must be cleanly reset to rest with zero velocity, fault flag cleared,
        // and no neighbor guide in the same clump may become non-finite.
        driver.stepTick(rig.pose(glm::mat4(1.f), 6 * dt), wind, sim);
        sim.expand(0.5f);
        sim.deformProxy(0.5f);

        CHECK(sim.guideFaults()[badGuide] == 0u);
        for (uint32_t k = 0; k < groom.guides[badGuide].pointCount; ++k) {
            const uint32_t pt = groom.guides[badGuide].firstPoint + k;
            CHECK(glm::distance(glm::vec3(sim.guidePositions()[pt]), groom.guidePoints[pt].restPosition) < 1e-6f);
            CHECK(glm::length(glm::vec3(sim.guideVelocities()[pt])) == 0.f);
        }
        for (const auto& p : sim.guidePositions()) CHECK(std::isfinite(p.x + p.y + p.z));
        for (const auto& v : sim.guideVelocities()) CHECK(std::isfinite(v.x + v.y + v.z));
        for (const auto& p : sim.renderPositions()) CHECK(std::isfinite(p.x + p.y + p.z + p.w));
        for (const auto& v : sim.proxyVertices()) CHECK(std::isfinite(v.position.x + v.position.y + v.position.z));
    }
}

TEST_CASE("CPU reference hair solver replay is bit-identical") {
    const GroomAsset groom = makeCleanTestGroom(32u, 16u, 96u);

    auto runReplay = [&]() {
        HairSimCpu sim(groom);
        TestRig rig;
        GustWind wind;
        FixedStepDriver driver;
        constexpr float dt = 1.f / 60.f;

        driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, sim);
        for (int tick = 1; tick <= 60; ++tick) {
            float t = tick * dt;
            float yaw = 0.8f * std::sin(t * 7.0f);
            rig.setHeadRotation(glm::rotate(glm::mat4(1.f), yaw, {0.f, 1.f, 0.f}));
            glm::mat4 root = glm::translate(glm::mat4(1.f), {0.f, 0.02f * std::sin(t * 12.f), 0.5f * t});
            driver.stepTick(rig.pose(root, t), wind, sim);
        }
        sim.expand(0.37f);
        sim.deformProxy(0.37f);
        return std::tuple{
            std::vector<glm::vec4>(sim.guidePositions().begin(), sim.guidePositions().end()),
            std::vector<glm::vec4>(sim.guideVelocities().begin(), sim.guideVelocities().end()),
            std::vector<glm::vec4>(sim.guideFrames().begin(), sim.guideFrames().end()),
            std::vector<glm::vec4>(sim.renderPositions().begin(), sim.renderPositions().end()),
            std::vector<Vertex>(sim.proxyVertices().begin(), sim.proxyVertices().end()),
        };
    };

    const auto a = runReplay();
    const auto b = runReplay();
    CHECK(std::memcmp(std::get<0>(a).data(), std::get<0>(b).data(), std::get<0>(a).size() * sizeof(glm::vec4)) == 0);
    CHECK(std::memcmp(std::get<1>(a).data(), std::get<1>(b).data(), std::get<1>(a).size() * sizeof(glm::vec4)) == 0);
    CHECK(std::memcmp(std::get<2>(a).data(), std::get<2>(b).data(), std::get<2>(a).size() * sizeof(glm::vec4)) == 0);
    CHECK(std::memcmp(std::get<3>(a).data(), std::get<3>(b).data(), std::get<3>(a).size() * sizeof(glm::vec4)) == 0);
    CHECK(std::memcmp(std::get<4>(a).data(), std::get<4>(b).data(), std::get<4>(a).size() * sizeof(Vertex)) == 0);
}

TEST_CASE("follower expansion and proxy deform handle 1, 2, and 3 distinct guides accurately") {
    GroomAsset groom = makeCleanTestGroom(24u, 16u, 0u);
    groom.strands.clear();
    groom.strandPoints.clear();
    groom.proxyOpaque.vertices.clear();
    groom.proxyOpaque.indices.clear();
    groom.proxyMasked.vertices.clear();
    groom.proxyMasked.indices.clear();
    groom.proxyBindings.clear();

    // Pick 3 distinct loose guides from the brush tail region (so they move noticeably under wind).
    std::vector<uint32_t> tailGuides;
    for (uint32_t gi = 0; gi < groom.guides.size(); ++gi) {
        if (groom.guides[gi].flags & groomBrushTail) tailGuides.push_back(gi);
    }
    REQUIRE(tailGuides.size() >= 3u);
    const uint32_t gA = tailGuides[0], gB = tailGuides[1], gC = tailGuides[2];
    const uint32_t ptsPerStrand = 16u;

    auto addBoundStrand = [&](std::array<uint32_t, 3> gIds, std::array<float, 3> w) {
        GroomRenderStrand rs{};
        rs.firstPoint = static_cast<uint32_t>(groom.strandPoints.size());
        rs.pointCount = ptsPerStrand;
        for (int j = 0; j < 3; ++j) {
            rs.guides[j] = gIds[j];
            rs.weights[j] = w[j];
        }
        rs.clumpId = groom.guides[gIds[0]].clumpId;
        rs.flags = groom.guides[gIds[0]].flags;
        for (uint32_t k = 0; k < ptsPerStrand; ++k) {
            float s = static_cast<float>(k) / static_cast<float>(ptsPerStrand - 1u);
            glm::vec3 avgRest{0.f};
            for (int j = 0; j < 3; ++j) {
                if (w[j] > 0.f && gIds[j] < groom.guides.size()) {
                    avgRest += w[j] * groom.guidePoints[groom.guides[gIds[j]].firstPoint + k].restPosition;
                }
            }
            glm::vec3 off{0.004f * (0.5f + s), -0.002f * s, 0.003f};
            groom.strandPoints.push_back({avgRest + off, s});
        }
        groom.strands.push_back(rs);
    };

    addBoundStrand({gA, UINT32_MAX, UINT32_MAX}, {1.0f, 0.0f, 0.0f});
    addBoundStrand({gA, gB, UINT32_MAX}, {0.65f, 0.35f, 0.0f});
    addBoundStrand({gA, gB, gC}, {0.50f, 0.30f, 0.20f});

    // Add 3 proxy vertices bound to 1, 2, and 3 distinct guides respectively.
    auto addProxyVert = [&](std::array<uint32_t, 3> gIds, std::array<float, 3> w, float arcS) {
        const uint32_t k = std::min(ptsPerStrand - 1u, static_cast<uint32_t>(std::round(arcS * (ptsPerStrand - 1u))));
        glm::vec3 avgRest{0.f};
        for (int j = 0; j < 3; ++j) {
            if (w[j] > 0.f && gIds[j] < groom.guides.size()) {
                avgRest += w[j] * groom.guidePoints[groom.guides[gIds[j]].firstPoint + k].restPosition;
            }
        }
        glm::vec3 off{0.005f, 0.002f, -0.003f};
        Vertex v{};
        v.position = avgRest + off;
        v.normal = glm::normalize(off);
        v.tangent = {1.f, 0.f, 0.f, 1.f};
        groom.proxyOpaque.vertices.push_back(v);
        GroomProxyBinding b{};
        for (int j = 0; j < 3; ++j) {
            b.guides[j] = gIds[j];
            b.weights[j] = w[j];
        }
        b.arcS = static_cast<float>(k) / static_cast<float>(ptsPerStrand - 1u);
        b.restOffset = off;
        groom.proxyBindings.push_back(b);
    };
    addProxyVert({gA, UINT32_MAX, UINT32_MAX}, {1.0f, 0.0f, 0.0f}, 0.6f);
    addProxyVert({gA, gB, UINT32_MAX}, {0.65f, 0.35f, 0.0f}, 0.6f);
    addProxyVert({gA, gB, gC}, {0.50f, 0.30f, 0.20f}, 0.6f);
    groom.proxyOpaque.indices = {0u, 1u, 2u};

    HairSimCpu sim(groom);
    TestRig rig(3u);
    ScriptWind wind;
    wind.velocity = {5.0f, 0.f, -2.0f};
    FixedStepDriver driver;

    // 1. At exact rest pose, 1-, 2-, and 3-guide render strands & proxy vertices reconstruct rest within 1e-6 m.
    driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, sim);
    sim.expand(1.0f);
    sim.deformProxy(1.0f);
    for (size_t i = 0; i < groom.strandPoints.size(); ++i) {
        CHECK(glm::distance(glm::vec3(sim.renderPositions()[i]), groom.strandPoints[i].restPosition) < 1e-6f);
    }
    for (size_t i = 0; i < groom.proxyOpaque.vertices.size(); ++i) {
        CHECK(glm::distance(sim.proxyVertices()[i].position, groom.proxyOpaque.vertices[i].position) < 1e-6f);
    }

    // 2. After 15 ticks of wind, all 3 strands and all 3 proxy verts displace smoothly and stay finite;
    //    displayAlpha = 0.5 lands strictly between alpha = 0.0 and alpha = 1.0.
    constexpr float dt = 1.f / 60.f;
    for (int tick = 1; tick <= 15; ++tick) {
        driver.stepTick(rig.pose(glm::mat4(1.f), tick * dt), wind, sim);
    }
    sim.expand(0.0f);
    std::vector<glm::vec4> r0(sim.renderPositions().begin(), sim.renderPositions().end());
    sim.expand(1.0f);
    std::vector<glm::vec4> r1(sim.renderPositions().begin(), sim.renderPositions().end());
    sim.expand(0.5f);
    std::vector<glm::vec4> rHalf(sim.renderPositions().begin(), sim.renderPositions().end());
    sim.deformProxy(0.5f);

    for (uint32_t s = 0; s < 3u; ++s) {
        const uint32_t tip = groom.strands[s].firstPoint + ptsPerStrand - 1u;
        const float disp = glm::distance(glm::vec3(r1[tip]), groom.strandPoints[tip].restPosition);
        CHECK(disp > 0.005f);
        // Half-alpha position sits close to the midpoint of alpha=0 and alpha=1 (exact up to small Bishop rotation chord).
        const glm::vec3 mid = 0.5f * (glm::vec3(r0[tip]) + glm::vec3(r1[tip]));
        CHECK(glm::distance(glm::vec3(rHalf[tip]), mid) < 0.002f);
    }
    for (size_t vi = 0; vi < groom.proxyOpaque.vertices.size(); ++vi) {
        const float disp = glm::distance(sim.proxyVertices()[vi].position, groom.proxyOpaque.vertices[vi].position);
        CHECK(disp > 0.002f);
        CHECK(std::abs(glm::length(sim.proxyVertices()[vi].normal) - 1.f) < 1e-4f);
    }

    // 3. LOD increase (1 -> 3 active strands): newly activated strands must initialize previousRenderPositions
    //    to their current position so motion vectors do not read stale rest coordinates.
    sim.expand(0.8f, 1u);
    const glm::vec3 s0TipPrev = glm::vec3(sim.renderPositions()[ptsPerStrand - 1u]);
    sim.expand(1.0f, 3u);
    CHECK(glm::distance(glm::vec3(sim.previousRenderPositions()[ptsPerStrand - 1u]), s0TipPrev) < 1e-6f);
    for (uint32_t s = 1u; s < 3u; ++s) {
        const uint32_t tip = groom.strands[s].firstPoint + ptsPerStrand - 1u;
        CHECK(glm::distance(glm::vec3(sim.renderPositions()[tip]), glm::vec3(sim.previousRenderPositions()[tip])) < 1e-6f);
    }
}

TEST_CASE("HairSimCpu blends head transform at alpha 0.5 when a reset and tick occur before first expand") {
    const GroomAsset groom = makeCleanTestGroom(16u, 16u, 32u);
    HairSimCpu sim(groom);
    TestRig rig;
    ScriptWind wind;
    FixedStepDriver driver;

    const glm::mat4 root0 = glm::mat4(1.f);
    const glm::mat4 root1 = glm::translate(glm::mat4(1.f), {0.f, 0.f, 0.10f}) *
                            glm::rotate(glm::mat4(1.f), glm::radians(10.f), {0.f, 1.f, 0.f});
    const glm::mat4 head0 = root0 * rig.modelJoints[TestRig::kHeadJoint];
    const glm::mat4 head1 = root1 * rig.modelJoints[TestRig::kHeadJoint];

    // Frame 0 with an outer clock pushes initial seed (reset) and tick 1 (step) before the first expand(alpha).
    REQUIRE(driver.stepTick(rig.pose(root0, 0.f), wind, sim));
    REQUIRE_FALSE(driver.stepTick(rig.pose(root1, 1.f / 60.f), wind, sim));

    sim.expand(0.5f);
    const glm::mat4 expectedMid = interpolateTransform(head0, head1, 0.5f);
    const float posErrMm = glm::distance(glm::vec3(sim.headTransform()[3]), glm::vec3(expectedMid[3])) * 1000.f;
    CHECK(posErrMm < 0.01f);
    // Reset still invalidates motion history (prevDisplayHead == displayHead).
    const float prevDiff = glm::distance(glm::vec3(sim.previousHeadTransform()[3]), glm::vec3(sim.headTransform()[3]));
    CHECK(prevDiff < 1e-6f);
}

TEST_CASE("unclocked hair window path simulates 1.0 s across 144 frames at 144 Hz while fixed capture runs 1 tick/frame") {
    const GroomAsset groom = makeCleanTestGroom(16u, 16u, 32u);
    TestRig rig;
    struct CountingSolver final : SimSolver {
        uint32_t resets = 0u;
        uint32_t steps = 0u;
        float simTime = 0.f;
        void reset(const SimPose& p) override {
            ++resets;
            simTime = p.seconds;
        }
        void step(float dt, const SimPose&, const SimPose&, const WindField&) override {
            ++steps;
            simTime += dt;
        }
    };
    ScriptWind wind;

    // Live window (fixedCapture = false) at 144 Hz for 1.0 s: 1 reset on frame 0 + 60 steps = 1.0 s simulated time (not 2.4 s).
    {
        FixedStepDriver driver;
        CountingSolver solver;
        constexpr uint32_t kFps = 144u;
        constexpr float kDt = 1.f / static_cast<float>(kFps);
        auto r0 = stepUnclockedHair(driver, kDt, false, rig.pose(glm::mat4(1.f), 0.f), wind, solver);
        CHECK(r0.resetOccurred);
        for (uint32_t f = 1u; f <= kFps; ++f) {
            auto r = stepUnclockedHair(driver, kDt, false, rig.pose(glm::mat4(1.f), static_cast<float>(f) * kDt), wind, solver);
            CHECK_FALSE(r.resetOccurred);
            CHECK(r.displayAlpha >= 0.f);
            CHECK(r.displayAlpha <= 1.f);
        }
        CHECK(solver.resets == 1u);
        CHECK(solver.steps == 60u);
        CHECK(solver.simTime == doctest::Approx(1.0f).epsilon(1e-3f));
    }

    // Fixed capture (fixedCapture = true): deterministic 1 tick per frame at alpha = 1.0 regardless of dt.
    {
        FixedStepDriver driver;
        CountingSolver solver;
        auto r0 = stepUnclockedHair(driver, 1.f / 60.f, true, rig.pose(glm::mat4(1.f), 0.f), wind, solver);
        CHECK(r0.resetOccurred);
        CHECK(r0.displayAlpha == doctest::Approx(1.f));
        for (uint32_t f = 1u; f <= 10u; ++f) {
            auto r = stepUnclockedHair(driver, 1.f / 60.f, true, rig.pose(glm::mat4(1.f), static_cast<float>(f) / 60.f), wind, solver);
            CHECK_FALSE(r.resetOccurred);
            CHECK(r.displayAlpha == doctest::Approx(1.f));
        }
        CHECK(solver.steps == 10u);
    }
}

TEST_CASE("stepClockedHair resets once when returning to visible while moving, with or without a tick") {
    TestRig rig;
    const std::vector<glm::mat4> bindMatrices = rig.modelJoints;

    struct WaitingSolver final : SimSolver {
        bool suspended = false;
        bool waitingForResetPose = false;
        uint32_t resets = 0u;
        uint32_t steps = 0u;
        glm::mat4 prevTickHead{1.f};
        glm::mat4 currTickHead{1.f};

        void setSuspended(bool s) {
            if (suspended == s) return;
            suspended = s;
            if (!s) waitingForResetPose = true;
        }
        static glm::mat4 headOf(const SimPose& p) { return p.root * p.modelJoints[TestRig::kHeadJoint]; }
        void reset(const SimPose& p) override {
            ++resets;
            waitingForResetPose = false;
            prevTickHead = currTickHead = headOf(p);
        }
        void step(float, const SimPose& a, const SimPose& b, const WindField&) override {
            if (suspended) return;
            if (waitingForResetPose) {
                reset(b);
                return;
            }
            ++steps;
            prevTickHead = headOf(a);
            currTickHead = headOf(b);
        }
        glm::mat4 headAt(float alpha) const {
            return interpolateTransform(prevTickHead, currTickHead, std::clamp(alpha, 0.f, 1.f));
        }
    };

    auto makeTick = [&](float z) {
        SimulationTickPose tp{};
        tp.root = glm::translate(glm::mat4(1.f), {0.f, 0.f, z});
        tp.skinJoints = rig.skinJoints;
        return tp;
    };
    ScriptWind wind;
    std::vector<glm::mat4> scratch;

    // Case A: strands hidden then re-shown while moving, and the return frame HAS a physics tick.
    // Must reset once to the tick (not a second time to displayPose), so the next tick blends cleanly
    // from the return tick with zero lag.
    {
        FixedStepDriver driver;
        WaitingSolver solver;
        SimulationStepStream s0{};
        s0.active = true;
        s0.displayAlpha = 1.f;
        s0.ticks = {makeTick(0.00f), makeTick(0.024f)};
        stepClockedHair(driver, s0, bindMatrices, rig.pose(glm::translate(glm::mat4(1.f), {0.f, 0.f, 0.024f}), 1.f / 60.f),
                        true, solver.waitingForResetPose, wind, solver, scratch);
        REQUIRE(solver.resets == 1u);

        // Hide then re-show before a return frame carrying tick z=0.048 m (display pose mid-tick at z=0.036 m).
        solver.setSuspended(true);
        solver.setSuspended(false);
        REQUIRE(solver.waitingForResetPose);

        SimulationStepStream sRet{};
        sRet.active = true;
        sRet.displayAlpha = 0.5f;
        sRet.ticks = {makeTick(0.048f)};
        const SimPose dispRet = rig.pose(glm::translate(glm::mat4(1.f), {0.f, 0.f, 0.036f}), 2.f / 60.f);
        const uint32_t resetsBefore = solver.resets;
        const auto clkRet = stepClockedHair(driver, sRet, bindMatrices, dispRet, true,
                                            solver.waitingForResetPose, wind, solver, scratch);
        CHECK(clkRet.displayAlpha == doctest::Approx(0.5f));
        CHECK_FALSE(solver.waitingForResetPose);
        // Exactly one reset (on the tick), NOT a second reset overwriting currTickHead with dispRet.
        CHECK(solver.resets - resetsBefore == 1u);
        const float tickHeadZ = solver.currTickHead[3].z;
        CHECK(tickHeadZ == doctest::Approx(0.048f).epsilon(1e-5f));

        // Next tick (z=0.072 m) with alpha=0.5 must blend midway between 0.048 m and 0.072 m (0.060 m),
        // not from the overwritten 0.036 m display pose (which would lag by 6 mm).
        SimulationStepStream sNext{};
        sNext.active = true;
        sNext.displayAlpha = 0.5f;
        sNext.ticks = {makeTick(0.072f)};
        const SimPose dispNext = rig.pose(glm::translate(glm::mat4(1.f), {0.f, 0.f, 0.060f}), 3.f / 60.f);
        stepClockedHair(driver, sNext, bindMatrices, dispNext, true,
                        solver.waitingForResetPose, wind, solver, scratch);
        const float errMm = std::abs(solver.headAt(0.5f)[3].z - 0.060f) * 1000.f;
        CHECK(errMm < 0.01f);
    }

    // Case B: strands hidden then re-shown while moving on a zero-tick frame.
    // Must reset immediately to displayPose so strands do not skip a frame while waiting.
    {
        FixedStepDriver driver;
        WaitingSolver solver;
        SimulationStepStream s0{};
        s0.active = true;
        s0.displayAlpha = 1.f;
        s0.ticks = {makeTick(0.00f), makeTick(0.024f)};
        stepClockedHair(driver, s0, bindMatrices, rig.pose(glm::translate(glm::mat4(1.f), {0.f, 0.f, 0.024f}), 1.f / 60.f),
                        true, solver.waitingForResetPose, wind, solver, scratch);

        solver.setSuspended(true);
        solver.setSuspended(false);
        REQUIRE(solver.waitingForResetPose);

        SimulationStepStream sZero{};
        sZero.active = true;
        sZero.displayAlpha = 0.4f;
        const SimPose dispZero = rig.pose(glm::translate(glm::mat4(1.f), {0.f, 0.f, 0.0336f}), 1.4f / 60.f);
        const uint32_t resetsBefore = solver.resets;
        const auto clkZero = stepClockedHair(driver, sZero, bindMatrices, dispZero, true,
                                             solver.waitingForResetPose, wind, solver, scratch);
        CHECK(clkZero.resetOccurred);
        CHECK_FALSE(solver.waitingForResetPose);
        CHECK(solver.resets - resetsBefore == 1u);
        const float errMm = std::abs(solver.headAt(clkZero.displayAlpha)[3].z - 0.0336f) * 1000.f;
        CHECK(errMm < 0.01f);
    }
}
