#include "bench_vk.hpp"
#include "hair_sim.hpp"
#include <tatara/animation.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>

namespace bench {
namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr float kHeadBindY = 1.655f;

struct DrawParams {
    glm::mat4 vp;
    glm::mat4 lightVP;
    glm::vec4 eye;        // xyz, tanHalfFov
    glm::vec4 sunDir;     // xyz, shadeMode (1 = shaded)
    uint32_t width;
    uint32_t height;
    uint32_t strandCount;
    uint32_t pointsPerStrand;
    uint32_t cropMinX;
    uint32_t cropMinY;
    uint32_t cropW;
    uint32_t cropH;
    uint32_t domSize;
    uint32_t domStride;
    float zNearLocal;
    float zRangeLocal;
    uint32_t msaaTrueWidth;
    float denseWidthScale;
    uint32_t pad1, pad2;
};

struct OpaqueVert {
    glm::vec3 pos;
    float pad0;
    glm::vec3 normal;
    float pad1;
};

// 6-joint human-scale rig: 0=root, 1=chest, 2=neck, 3=head, 4=shoulder_l, 5=shoulder_r.
struct StripRig {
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

    StripRig() {
        modelJoints.resize(kJointCount, glm::mat4(1.f));
        skinJoints.resize(kJointCount, glm::mat4(1.f));
        setHeadRotation(glm::mat4(1.f));
    }

    void setHeadRotation(const glm::mat4& headLocalRot) {
        for (uint32_t j = 0; j < kJointCount; ++j) {
            glm::mat4 m = glm::translate(glm::mat4(1.f), bindPos[j]);
            if (j == kHeadJoint) m = m * headLocalRot;
            glm::mat4 invBind = glm::translate(glm::mat4(1.f), -bindPos[j]);
            modelJoints[j] = m;
            skinJoints[j] = m * invBind;
        }
    }

    SimPose pose(const glm::mat4& root, float seconds) const {
        return {root, skinJoints, modelJoints, 0u, seconds};
    }
};

struct StripWind final : WindField {
    std::function<glm::vec3(float)> fn;
    WindSample sample(glm::vec3, float seconds) const override {
        return {fn ? fn(seconds) : glm::vec3(0.f), 1.225f};
    }
};

glm::vec4 quatFromBasis(glm::vec3 x, glm::vec3 y, glm::vec3 z) {
    glm::quat q = glm::normalize(glm::quat_cast(glm::mat3(x, y, z)));
    return {q.x, q.y, q.z, q.w};
}

std::vector<BodyCapsule> makeBodyCapsules() {
    return {
        {{0.0f, 1.665f, 0.000f}, 0.088f, {0.0f, 1.615f, 0.008f}, 0.078f, 3u, colliderHair, 0.30f},
        {{0.0f, 1.575f, 0.025f}, 0.056f, {0.0f, 1.550f, 0.038f}, 0.044f, 3u, colliderHair, 0.30f},
        {{0.0f, 1.475f, -0.008f}, 0.054f, {0.0f, 1.565f, -0.002f}, 0.050f, 2u, colliderHair, 0.32f},
        {{0.0f, 1.240f, 0.000f}, 0.110f, {0.0f, 1.380f, 0.000f}, 0.095f, 1u, colliderHair, 0.35f},
        {{0.085f, 1.430f, -0.008f}, 0.062f, {0.195f, 1.400f, -0.012f}, 0.052f, 4u, colliderHair, 0.35f},
        {{-0.085f, 1.430f, -0.008f}, 0.062f, {-0.195f, 1.400f, -0.012f}, 0.052f, 5u, colliderHair, 0.35f},
    };
}

glm::vec3 pushOutsideCaps(glm::vec3 p, const std::vector<WorldCapsule>& caps, float clearance) {
    for (int iter = 0; iter < 4; ++iter) {
        bool any = false;
        for (const auto& wc : caps) {
            bool hit = false;
            glm::vec3 q = projectTaperedCapsule(p, wc, clearance, &hit);
            if (hit) { p = q; any = true; }
        }
        if (!any) break;
    }
    return p;
}

// Generate a clean full-scale styled groom (3,000x16 guides, 50,000x16 stratified strands, 8,192-tri proxy)
// whose bind-pose rest curves clear all 6 head/jaw/neck/chest/shoulder capsules by >= 5 mm.
GroomAsset makeProductionTestGroom(uint32_t numGuides, uint32_t ptsPerGuide, uint32_t numStrands) {
    std::mt19937 rng(20261217u ^ (numGuides * 7919u));
    auto uni = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };

    GroomAsset g;
    g.skeletonKey = 0x5441544152413036ULL;
    g.rootJoint = StripRig::kHeadJoint;
    g.tieJoint = 2u;
    g.fallbackMeshIndex = 1u;
    g.bindGravity = {0.f, -9.81f, 0.f};
    g.colliders = makeBodyCapsules();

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
    const glm::vec3 safeTiePos = pushOutsideCaps(tiePos, bindHeadCaps, kRestClearance);
    constexpr uint32_t kClumps = 64u; // 0..39 crown, 40..51 brush tail, 52..63 bangs/wisps
    std::vector<std::vector<uint32_t>> clumpMembers(kClumps);
    std::vector<std::vector<glm::vec3>> guideXyz(numGuides);
    std::vector<std::vector<glm::vec3>> guideU(numGuides), guideV(numGuides);

    g.guides.reserve(numGuides);
    g.guidePoints.reserve(size_t(numGuides) * ptsPerGuide);

    for (uint32_t gi = 0; gi < numGuides; ++gi) {
        const float uReg = static_cast<float>(gi) / static_cast<float>(std::max(1u, numGuides));
        std::vector<glm::vec3> pts(ptsPerGuide);
        uint32_t clump = 0u, flags = 0u;
        float omega = 0.f, beta = 0.f, bendComp = 0.f;

        if (uReg < 0.60f) {
            clump = gi % 40u;
            float az = uni(-2.85f, 2.85f);
            float el = uni(0.28f, 1.38f);
            glm::vec3 root{kHeadR * std::cos(el) * std::sin(az),
                           kHeadR * std::sin(el) + 0.010f,
                           kHeadR * std::cos(el) * std::cos(az)};
            root = pushOutsideCaps(root, bindHeadCaps, kRestClearance);
            float phase = static_cast<float>(clump) * 0.61f + uni(-0.25f, 0.25f);
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
                glm::vec3 p = glm::mix(root, safeTiePos, s);
                p.y += 0.048f * std::sin(kPi * s);
                p.z -= 0.018f * std::sin(kPi * s);
                p.x += 0.004f * std::sin(3.0f * kPi * s + phase) * std::sin(kPi * s);
                pts[k] = pushOutsideCaps(p, bindHeadCaps, kRestClearance);
            }
            pts[0] = root;
            pts.back() = safeTiePos;
            for (int rep = 0; rep < 2; ++rep) {
                std::vector<float> cum(ptsPerGuide, 0.f);
                for (uint32_t k = 1u; k < ptsPerGuide; ++k) cum[k] = cum[k - 1u] + glm::distance(pts[k], pts[k - 1u]);
                float total = std::max(1e-5f, cum.back());
                std::vector<glm::vec3> res(ptsPerGuide);
                res[0] = root;
                res.back() = safeTiePos;
                for (uint32_t k = 1u; k + 1u < ptsPerGuide; ++k) {
                    float targetS = total * (static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u));
                    uint32_t j = 0u;
                    while (j + 2u < ptsPerGuide && cum[j + 1u] < targetS) ++j;
                    float seg = std::max(1e-6f, cum[j + 1u] - cum[j]);
                    float t = std::clamp((targetS - cum[j]) / seg, 0.f, 1.f);
                    res[k] = pushOutsideCaps(glm::mix(pts[j], pts[j + 1u], t), bindHeadCaps, kRestClearance);
                }
                pts = std::move(res);
            }
            flags = groomPinnedAtTie;
            omega = kTwoPi * uni(7.5f, 11.0f);
            beta = uni(0.20f, 0.35f);
            bendComp = 1.5e-4f;
        } else if (uReg < 0.80f) {
            clump = 40u + (gi % 12u);
            float ang = uni(0.f, kTwoPi);
            float rad = uni(0.003f, 0.014f);
            glm::vec3 root{safeTiePos.x + rad * std::cos(ang),
                           safeTiePos.y + rad * std::sin(ang) * 0.6f,
                           safeTiePos.z - 0.004f};
            root = pushOutsideCaps(root, bindHeadCaps, kRestClearance);
            float tLen = uni(0.13f, 0.18f);
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
                glm::vec3 p{root.x + rad * std::cos(ang) * (1.5f * s) + 0.006f * std::sin(5.f * s + ang),
                            root.y - tLen * s,
                            root.z - 0.048f * s - 0.012f * std::sin(kPi * s)};
                pts[k] = pushOutsideCaps(p, bindHeadCaps, kRestClearance);
            }
            flags = groomBrushTail;
            omega = kTwoPi * uni(3.5f, 6.5f);
            beta = uni(0.65f, 0.85f);
            bendComp = 3.5e-4f;
        } else {
            clump = 52u + (gi % 12u);
            float side = (gi & 1u) ? 1.f : -1.f;
            float az = side * uni(0.18f, 1.35f);
            float el = uni(0.36f, 0.96f);
            glm::vec3 root{kHeadR * std::cos(el) * std::sin(az),
                           kHeadR * std::sin(el) + 0.008f,
                           kHeadR * std::cos(el) * std::cos(az)};
            root = pushOutsideCaps(root, bindHeadCaps, kRestClearance);
            float cLen = uni(0.12f, 0.18f);
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
                glm::vec3 p{root.x + side * (0.032f * std::sin(kPi * s) + 0.010f * s),
                            root.y - cLen * s,
                            root.z + 0.028f * std::sin(kPi * s) + 0.010f * s};
                pts[k] = pushOutsideCaps(p, bindHeadCaps, kRestClearance);
            }
            flags = groomHeroWisp;
            omega = kTwoPi * uni(3.2f, 5.8f);
            beta = uni(0.60f, 0.82f);
            bendComp = 4.0e-4f;
        }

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
        size_t m = members.size();
        for (size_t i = 0; i < m; ++i) {
            uint32_t gid = members[i];
            int offs[4]{1, -1, 2, -2};
            for (int k = 0; k < 4 && m > 1; ++k) {
                size_t j = (i + m + static_cast<size_t>(offs[k] + static_cast<int>(m))) % m;
                if (members[j] != gid) g.guides[gid].neighbors[k] = members[j];
            }
        }
    }

    // Stratified nested render strands (golden-ratio Weyl sequence so any prefix keeps the exact region mix).
    g.strands.reserve(numStrands);
    g.strandPoints.reserve(size_t(numStrands) * ptsPerGuide);
    std::normal_distribution<float> normDist(0.f, 0.0045f);
    for (uint32_t st = 0; st < numStrands; ++st) {
        float wU = std::fmod(static_cast<float>(st) * 0.61803398875f + 0.137f, 1.0f);
        uint32_t g0 = std::min(numGuides - 1u, static_cast<uint32_t>(wU * static_cast<float>(numGuides)));
        uint32_t clump = g.guides[g0].clumpId;
        uint32_t flags = g.guides[g0].flags;
        const auto& cm = clumpMembers[clump];

        GroomRenderStrand rs{};
        rs.firstPoint = static_cast<uint32_t>(g.strandPoints.size());
        rs.pointCount = ptsPerGuide;
        rs.clumpId = clump;
        rs.flags = flags;
        rs.rootRadius = uni(3.8e-5f, 4.4e-5f);
        rs.tipRadius = uni(1.2e-5f, 1.6e-5f);
        rs.colorSeed = st * 2654435761u;
        if ((flags & groomHeroWisp) || cm.size() < 2) {
            rs.guides[0] = g0;
            rs.weights[0] = 1.f;
        } else {
            size_t idxInClump = 0;
            for (size_t ci = 0; ci < cm.size(); ++ci) {
                if (cm[ci] == g0) { idxInClump = ci; break; }
            }
            rs.guides[0] = g0;
            if (cm.size() == 2 || ((st & 3u) == 1u && (flags & groomBrushTail))) {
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
            float spread = 0.6f + 0.7f * s;
            glm::vec3 p = guideXyz[g0][k] + guideU[g0][k] * (ou * spread) + guideV[g0][k] * (ov * spread);
            g.strandPoints.push_back({p, s});
        }
        g.strands.push_back(rs);
    }

    // 8,192-triangle ray-query proxy (64 opaque tapered locks = 6,144 tris + 128 masked ribbons = 2,048 tris).
    for (uint32_t lock = 0; lock < 64u; ++lock) {
        uint32_t gId = (lock * numGuides) / 64u;
        uint32_t baseV = static_cast<uint32_t>(g.proxyOpaque.vertices.size());
        for (uint32_t seg = 0; seg <= 12u; ++seg) {
            float s = static_cast<float>(seg) / 12.f;
            float gf = s * static_cast<float>(ptsPerGuide - 1u);
            uint32_t gi = std::min(ptsPerGuide - 2u, static_cast<uint32_t>(gf));
            float ft = gf - static_cast<float>(gi);
            glm::vec3 c = glm::mix(guideXyz[gId][gi], guideXyz[gId][gi + 1u], ft);
            glm::vec3 u = guideU[gId][gi], v = guideV[gId][gi];
            float rad = 0.009f * (1.f - 0.65f * s);
            for (uint32_t side = 0; side < 4u; ++side) {
                float a = static_cast<float>(side) * (0.5f * kPi);
                glm::vec3 off = u * (rad * std::cos(a)) + v * (rad * std::sin(a));
                Vertex vert{};
                vert.position = c + off;
                vert.normal = glm::normalize(off);
                vert.tangent = {1.f, 0.f, 0.f, 1.f};
                vert.uv = {side * 0.25f, s};
                g.proxyOpaque.vertices.push_back(vert);
                GroomProxyBinding b{};
                const auto& lockCm = clumpMembers[g.guides[gId].clumpId];
                size_t idxInClump = 0;
                for (size_t ci = 0; ci < lockCm.size(); ++ci) {
                    if (lockCm[ci] == gId) { idxInClump = ci; break; }
                }
                b.guides[0] = gId;
                if ((lock % 3u) == 1u && lockCm.size() >= 2u) {
                    b.guides[1] = lockCm[(idxInClump + 1u) % lockCm.size()];
                    b.weights[0] = 0.70f;
                    b.weights[1] = 0.30f;
                } else if ((lock % 3u) == 2u && lockCm.size() >= 3u) {
                    b.guides[1] = lockCm[(idxInClump + 1u) % lockCm.size()];
                    b.guides[2] = lockCm[(idxInClump + 2u) % lockCm.size()];
                    b.weights[0] = 0.60f;
                    b.weights[1] = 0.25f;
                    b.weights[2] = 0.15f;
                } else {
                    b.weights[0] = 1.f;
                }
                b.arcS = s;
                glm::vec3 avgC{0.f};
                for (int j = 0; j < 3; ++j) {
                    if (b.weights[j] > 0.f && b.guides[j] < numGuides) {
                        avgC += b.weights[j] * glm::mix(guideXyz[b.guides[j]][gi], guideXyz[b.guides[j]][gi + 1u], ft);
                    }
                }
                b.restOffset = vert.position - avgC;
                g.proxyBindings.push_back(b);
            }
        }
        for (uint32_t seg = 0; seg < 12u; ++seg) {
            uint32_t r0 = baseV + seg * 4u, r1 = r0 + 4u;
            for (uint32_t side = 0; side < 4u; ++side) {
                uint32_t sn = (side + 1u) % 4u;
                g.proxyOpaque.indices.insert(g.proxyOpaque.indices.end(),
                                             {r0 + side, r1 + side, r1 + sn, r0 + side, r1 + sn, r0 + sn});
            }
        }
    }
    for (uint32_t rib = 0; rib < 128u; ++rib) {
        uint32_t startG = static_cast<uint32_t>(numGuides * 0.60f);
        uint32_t gId = std::min(numGuides - 1u, startG + (rib * std::max(1u, numGuides - startG)) / 128u);
        uint32_t baseV = static_cast<uint32_t>(g.proxyMasked.vertices.size());
        for (uint32_t seg = 0; seg <= 8u; ++seg) {
            float s = static_cast<float>(seg) / 8.f;
            float gf = s * static_cast<float>(ptsPerGuide - 1u);
            uint32_t gi = std::min(ptsPerGuide - 2u, static_cast<uint32_t>(gf));
            float ft = gf - static_cast<float>(gi);
            glm::vec3 c = glm::mix(guideXyz[gId][gi], guideXyz[gId][gi + 1u], ft);
            glm::vec3 u = guideU[gId][gi], v = guideV[gId][gi];
            float hw = 0.006f * (1.f - 0.55f * s);
            for (uint32_t side = 0; side < 2u; ++side) {
                float sgn = side == 0u ? -1.f : 1.f;
                glm::vec3 off = u * (sgn * hw);
                Vertex vert{};
                vert.position = c + off;
                vert.normal = v;
                vert.tangent = {1.f, 0.f, 0.f, 1.f};
                vert.uv = {static_cast<float>(side), s};
                g.proxyMasked.vertices.push_back(vert);
                GroomProxyBinding b{};
                const auto& lockCm = clumpMembers[g.guides[gId].clumpId];
                size_t idxInClump = 0;
                for (size_t ci = 0; ci < lockCm.size(); ++ci) {
                    if (lockCm[ci] == gId) { idxInClump = ci; break; }
                }
                b.guides[0] = gId;
                if ((rib % 3u) == 1u && lockCm.size() >= 2u) {
                    b.guides[1] = lockCm[(idxInClump + 1u) % lockCm.size()];
                    b.weights[0] = 0.70f;
                    b.weights[1] = 0.30f;
                } else if ((rib % 3u) == 2u && lockCm.size() >= 3u) {
                    b.guides[1] = lockCm[(idxInClump + 1u) % lockCm.size()];
                    b.guides[2] = lockCm[(idxInClump + 2u) % lockCm.size()];
                    b.weights[0] = 0.60f;
                    b.weights[1] = 0.25f;
                    b.weights[2] = 0.15f;
                } else {
                    b.weights[0] = 1.f;
                }
                b.arcS = s;
                glm::vec3 avgC{0.f};
                for (int j = 0; j < 3; ++j) {
                    if (b.weights[j] > 0.f && b.guides[j] < numGuides) {
                        avgC += b.weights[j] * glm::mix(guideXyz[b.guides[j]][gi], guideXyz[b.guides[j]][gi + 1u], ft);
                    }
                }
                b.restOffset = vert.position - avgC;
                g.proxyBindings.push_back(b);
            }
        }
        for (uint32_t seg = 0; seg < 8u; ++seg) {
            uint32_t r0 = baseV + seg * 2u, r1 = r0 + 2u;
            g.proxyMasked.indices.insert(g.proxyMasked.indices.end(), {r0, r1, r1 + 1u, r0, r1 + 1u, r0 + 1u});
        }
    }
    return g;
}

// Tessellate the exact evaluated BodyCapsules (transformed into head-local space) so the drawn mannequin IS the collider body.
void tessellateBodyCapsulesHeadLocal(const std::vector<WorldCapsule>& worldCaps, const glm::mat4& headDisplayWorld,
                                     std::vector<OpaqueVert>& out) {
    out.clear();
    const glm::mat4 invHead = glm::inverse(headDisplayWorld);
    constexpr uint32_t kSlices = 18u;
    constexpr uint32_t kCapStacks = 5u;

    auto addSphereOrTaper = [&](const WorldCapsule& wc) {
        glm::vec3 a = glm::vec3(invHead * glm::vec4(wc.a, 1.f));
        glm::vec3 b = glm::vec3(invHead * glm::vec4(wc.b, 1.f));
        glm::vec3 ab = b - a;
        float len = glm::length(ab);
        glm::vec3 axis = len > 1e-5f ? (ab / len) : glm::vec3(0.f, 1.f, 0.f);
        glm::vec3 ref = std::abs(axis.x) < 0.85f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 1.f, 0.f);
        glm::vec3 u = glm::normalize(glm::cross(ref, axis));
        glm::vec3 v = glm::cross(axis, u);

        // Build latitude rings from south pole (-axis around a) through frustum to north pole (+axis around b).
        std::vector<std::vector<OpaqueVert>> rings;
        auto pushHemi = [&](glm::vec3 c, float r, float phiStart, float phiEnd) {
            for (uint32_t st = 0; st <= kCapStacks; ++st) {
                float t = static_cast<float>(st) / static_cast<float>(kCapStacks);
                float phi = glm::mix(phiStart, phiEnd, t);
                float sp = std::sin(phi), cp = std::cos(phi);
                std::vector<OpaqueVert> ring;
                ring.reserve(kSlices + 1u);
                for (uint32_t sl = 0; sl <= kSlices; ++sl) {
                    float th = kTwoPi * static_cast<float>(sl) / static_cast<float>(kSlices);
                    glm::vec3 n = (u * std::cos(th) + v * std::sin(th)) * cp + axis * sp;
                    ring.push_back({c + n * r, 0.f, glm::normalize(n), 0.f});
                }
                rings.push_back(std::move(ring));
            }
        };
        float sinCone = len > 1e-5f ? std::clamp((wc.radiusA - wc.radiusB) / len, -0.95f, 0.95f) : 0.f;
        float phiJoin = std::asin(sinCone);
        pushHemi(a, wc.radiusA, -0.5f * kPi, phiJoin);
        pushHemi(b, wc.radiusB, phiJoin, 0.5f * kPi);

        for (size_t r = 0; r + 1 < rings.size(); ++r) {
            for (uint32_t sl = 0; sl < kSlices; ++sl) {
                const auto& p00 = rings[r][sl];
                const auto& p01 = rings[r][sl + 1u];
                const auto& p10 = rings[r + 1][sl];
                const auto& p11 = rings[r + 1][sl + 1u];
                out.push_back(p00); out.push_back(p10); out.push_back(p11);
                out.push_back(p00); out.push_back(p11); out.push_back(p01);
            }
        }
    };
    for (const auto& wc : worldCaps) addSphereOrTaper(wc);
}

// Tiny 5x7 crisp bitmap font for stamping frame numbers ("F000", "F002", ...) onto contact sheet cells.
void drawBitmapLabel(std::vector<uint8_t>& img, uint32_t imgW, uint32_t imgH,
                     uint32_t ox, uint32_t oy, const std::string& text) {
    static constexpr uint8_t kGlyphs[11][7] = {
        {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E}, // 0
        {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E}, // 1
        {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F}, // 2
        {0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E}, // 3
        {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02}, // 4
        {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E}, // 5
        {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E}, // 6
        {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08}, // 7
        {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E}, // 8
        {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C}, // 9
        {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10}, // F
    };
    const uint32_t scale = 2u;
    const uint32_t boxW = static_cast<uint32_t>(text.size()) * 6u * scale + 6u;
    const uint32_t boxH = 7u * scale + 6u;
    for (uint32_t dy = 0; dy < boxH && oy + dy < imgH; ++dy) {
        for (uint32_t dx = 0; dx < boxW && ox + dx < imgW; ++dx) {
            size_t idx = (size_t(oy + dy) * imgW + (ox + dx)) * 4u;
            img[idx + 0] = 14; img[idx + 1] = 16; img[idx + 2] = 20; img[idx + 3] = 255;
        }
    }
    for (size_t ci = 0; ci < text.size(); ++ci) {
        int gi = -1;
        char c = text[ci];
        if (c >= '0' && c <= '9') gi = c - '0';
        else if (c == 'F' || c == 'f') gi = 10;
        if (gi < 0) continue;
        for (uint32_t row = 0; row < 7u; ++row) {
            uint8_t bits = kGlyphs[gi][row];
            for (uint32_t col = 0; col < 5u; ++col) {
                if ((bits & (1u << (4u - col))) == 0) continue;
                for (uint32_t sy = 0; sy < scale; ++sy) {
                    for (uint32_t sx = 0; sx < scale; ++sx) {
                        uint32_t px = ox + 3u + static_cast<uint32_t>(ci) * 6u * scale + col * scale + sx;
                        uint32_t py = oy + 3u + row * scale + sy;
                        if (px < imgW && py < imgH) {
                            size_t idx = (size_t(py) * imgW + px) * 4u;
                            img[idx + 0] = 245; img[idx + 1] = 245; img[idx + 2] = 245; img[idx + 3] = 255;
                        }
                    }
                }
            }
        }
    }
}

// Reuses the bench's own strand_draw.hlsl (4x MSAA visibility + 1x additive optical depth + 4-interval DOM).
struct BenchStrandRenderer {
    Gpu& gpu;
    uint32_t w, h;
    uint32_t domSize = 256u;
    BenchImage opColor, opDepth, outImg, msaaId, msaaDepth, msaaOptDepth;
    Buffer opaqueBuf, paramBuf, domFrontBuf, domBinsBuf, dummyVis, readback;
    DescriptorPack pack;
    VkPipeline opaquePipe{}, opaqueMsaaDepthPipe{}, msaaStrandPipe{}, msaaOptDepthPipe{};
    VkPipeline msaaResolvePipe{}, domClearPipe{}, domFrontPipe{}, domAccumPipe{};
    uint32_t maxOpaqueVerts = 0u;

    BenchStrandRenderer(Gpu& g, uint32_t width, uint32_t height, uint32_t maxOpVerts, const Buffer& initialStrands)
        : gpu(g), w(width), h(height), pack(g), maxOpaqueVerts(maxOpVerts) {
        opColor.create(gpu, {w, h}, VK_FORMAT_R16G16B16A16_SFLOAT,
                       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        opDepth.create(gpu, {w, h}, VK_FORMAT_D32_SFLOAT,
                       VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        outImg.create(gpu, {w, h}, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        msaaId.create(gpu, {w, h}, VK_FORMAT_R32_UINT,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SAMPLE_COUNT_4_BIT);
        msaaDepth.create(gpu, {w, h}, VK_FORMAT_D32_SFLOAT,
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SAMPLE_COUNT_4_BIT);
        msaaOptDepth.create(gpu, {w, h}, VK_FORMAT_R16_SFLOAT,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

        opaqueBuf.create(gpu, VkDeviceSize(maxOpaqueVerts) * sizeof(OpaqueVert),
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::upload);
        paramBuf.create(gpu, sizeof(DrawParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Memory::upload);
        domFrontBuf.create(gpu, VkDeviceSize(domSize) * domSize * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        domBinsBuf.create(gpu, VkDeviceSize(domSize) * domSize * 4u * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        dummyVis.create(gpu, sizeof(uint32_t) * 64u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        readback.create(gpu, VkDeviceSize(w) * h * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);

        constexpr VkDescriptorType U = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        constexpr VkDescriptorType SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        constexpr VkDescriptorType SI = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        constexpr VkDescriptorType ST = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        pack.init(std::array{U, SB, SB, SI, SI, SB, SB, SB, ST, SB, SB, SI, SI, SI});
        pack.bindBuffer(0, paramBuf);
        pack.bindBuffer(1, initialStrands);
        pack.bindBuffer(2, opaqueBuf);
        pack.bindImage(3, opDepth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        pack.bindImage(4, opColor.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        pack.bindBuffer(5, dummyVis);
        pack.bindBuffer(6, dummyVis);
        pack.bindBuffer(7, dummyVis);
        pack.bindImage(8, outImg.view, VK_IMAGE_LAYOUT_GENERAL);
        pack.bindBuffer(9, domFrontBuf);
        pack.bindBuffer(10, domBinsBuf);
        pack.bindImage(11, msaaId.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        pack.bindImage(12, msaaDepth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        pack.bindImage(13, msaaOptDepth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        opaquePipe = pack.graphics("opaqueVS", "opaquePS", VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT);
        opaqueMsaaDepthPipe = pack.graphics("opaqueVS", nullptr, VK_FORMAT_UNDEFINED, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT);
        msaaStrandPipe = pack.graphics("msaaStrandVS", "msaaStrandPS", VK_FORMAT_R32_UINT, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT);
        msaaOptDepthPipe = pack.graphics("msaaOptDepthVS", "msaaOptDepthPS", VK_FORMAT_R16_SFLOAT, VK_FORMAT_D32_SFLOAT,
                                         VK_SAMPLE_COUNT_1_BIT, false, true);
        msaaResolvePipe = pack.compute("msaaResolveCS");
        domClearPipe = pack.compute("domClearCS");
        domFrontPipe = pack.compute("domFrontCS");
        domAccumPipe = pack.compute("domAccumCS");
    }

    std::vector<uint8_t> renderFrame(BenchCmd& runner, const Buffer& strandBuf, uint32_t strandCount,
                                     uint32_t ptsPerStrand, const std::vector<OpaqueVert>& opVerts,
                                     const Camera& worldCam, const glm::mat4& headDisplayWorld,
                                     const std::string& label) {
        pack.bindBuffer(1, strandBuf);
        const uint32_t opCount = std::min(maxOpaqueVerts, static_cast<uint32_t>(opVerts.size()));
        if (opCount > 0u) opaqueBuf.write(opVerts.data(), opCount * sizeof(OpaqueVert));

        const glm::mat4 invHead = glm::inverse(headDisplayWorld);
        const glm::mat3 invHeadRot = glm::transpose(glm::mat3(headDisplayWorld));
        const glm::vec3 worldSun = glm::normalize(glm::vec3(0.55f, 0.58f, 0.60f));
        const glm::vec3 headCenter = glm::vec3(headDisplayWorld[3]);
        const glm::mat4 worldLightView = glm::lookAt(headCenter + worldSun * 0.5f,
                                                     headCenter + glm::vec3(0.f, -0.05f, 0.f), {0.f, 1.f, 0.f});
        const glm::mat4 worldLightProj = glm::ortho(-0.28f, 0.28f, -0.28f, 0.28f, 0.05f, 0.95f);

        DrawParams dp{};
        dp.vp = worldCam.viewProjection(static_cast<float>(w) / static_cast<float>(h)) * headDisplayWorld;
        dp.lightVP = worldLightProj * worldLightView * headDisplayWorld;
        dp.eye = {glm::vec3(invHead * glm::vec4(worldCam.eye, 1.f)),
                  std::tan(glm::radians(worldCam.verticalFov) * 0.5f)};
        dp.sunDir = {glm::normalize(invHeadRot * worldSun), 1.f};
        dp.width = w;
        dp.height = h;
        dp.strandCount = strandCount;
        dp.pointsPerStrand = ptsPerStrand;
        dp.cropW = w;
        dp.cropH = h;
        dp.domSize = domSize;
        dp.domStride = 4u;
        dp.zNearLocal = 0.2f;
        dp.zRangeLocal = 1.0f;
        dp.msaaTrueWidth = 0u;
        dp.denseWidthScale = 1.0f;
        paramBuf.write(&dp, sizeof(dp));

        const uint32_t totalSegs = strandCount * (ptsPerStrand - 1u);
        auto cmd = runner.begin();

        // 1. Opaque body capsules prepass.
        imageBarrier(cmd, opColor, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     0, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        imageBarrier(cmd, opDepth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                     0, 0, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

        auto colAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        colAtt.imageView = opColor.view;
        colAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colAtt.clearValue.color = {{0.56f, 0.62f, 0.68f, 1.f}};
        auto depAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        depAtt.imageView = opDepth.view;
        depAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depAtt.clearValue.depthStencil.depth = 0.f;

        VkViewport vpObj{0, 0, static_cast<float>(w), static_cast<float>(h), 0, 1};
        VkRect2D sc{{0, 0}, {w, h}};
        auto riOp = vkInfo<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
        riOp.renderArea.extent = {w, h};
        riOp.layerCount = 1;
        riOp.colorAttachmentCount = 1;
        riOp.pColorAttachments = &colAtt;
        riOp.pDepthAttachment = &depAtt;
        vkCmdBeginRendering(cmd, &riOp);
        vkCmdSetViewport(cmd, 0, 1, &vpObj);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, opaquePipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
        vkCmdDraw(cmd, opCount, 1, 0, 0);
        vkCmdEndRendering(cmd);

        imageBarrier(cmd, opColor, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        imageBarrier(cmd, opDepth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);

        // 2. Deep Opacity Map.
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, domClearPipe);
        vkCmdDispatch(cmd, (domSize + 7u) / 8u, (domSize + 7u) / 8u, 1u);
        computeBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, domFrontPipe);
        vkCmdDispatch(cmd, (totalSegs + 63u) / 64u, 1u, 1u);
        computeBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, domAccumPipe);
        vkCmdDispatch(cmd, (totalSegs + 63u) / 64u, 1u, 1u);
        computeBarrier(cmd);

        // 3. 1x additive R16F optical depth + 4x MSAA visibility + resolve.
        imageBarrier(cmd, msaaOptDepth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     0, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        imageBarrier(cmd, msaaId, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     0, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
        imageBarrier(cmd, msaaDepth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                     0, 0, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
        imageBarrier(cmd, outImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                     0, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        auto odAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        odAtt.imageView = msaaOptDepth.view;
        odAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        odAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        odAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        auto roDepth = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        roDepth.imageView = opDepth.view;
        roDepth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
        roDepth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        roDepth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
        auto riOd = vkInfo<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
        riOd.renderArea.extent = {w, h};
        riOd.layerCount = 1;
        riOd.colorAttachmentCount = 1;
        riOd.pColorAttachments = &odAtt;
        riOd.pDepthAttachment = &roDepth;
        vkCmdBeginRendering(cmd, &riOd);
        vkCmdSetViewport(cmd, 0, 1, &vpObj);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, msaaOptDepthPipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
        vkCmdDraw(cmd, totalSegs * 6u, 1, 0, 0);
        vkCmdEndRendering(cmd);

        imageBarrier(cmd, msaaOptDepth, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        imageBarrier(cmd, opDepth, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

        auto dAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        dAtt.imageView = msaaDepth.view;
        dAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        dAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        dAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        dAtt.clearValue.depthStencil.depth = 0.f;
        auto riDepth = vkInfo<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
        riDepth.renderArea.extent = {w, h};
        riDepth.layerCount = 1;
        riDepth.pDepthAttachment = &dAtt;
        vkCmdBeginRendering(cmd, &riDepth);
        vkCmdSetViewport(cmd, 0, 1, &vpObj);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, opaqueMsaaDepthPipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
        vkCmdDraw(cmd, opCount, 1, 0, 0);
        vkCmdEndRendering(cmd);

        imageBarrier(cmd, msaaDepth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

        auto idAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        idAtt.imageView = msaaId.view;
        idAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        idAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        idAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        dAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        auto riHair = vkInfo<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
        riHair.renderArea.extent = {w, h};
        riHair.layerCount = 1;
        riHair.colorAttachmentCount = 1;
        riHair.pColorAttachments = &idAtt;
        riHair.pDepthAttachment = &dAtt;
        vkCmdBeginRendering(cmd, &riHair);
        vkCmdSetViewport(cmd, 0, 1, &vpObj);
        vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, msaaStrandPipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
        vkCmdDraw(cmd, totalSegs * 6u, 1, 0, 0);
        vkCmdEndRendering(cmd);

        imageBarrier(cmd, msaaId, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        imageBarrier(cmd, msaaDepth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, msaaResolvePipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
        vkCmdDispatch(cmd, (w + 7u) / 8u, (h + 7u) / 8u, 1u);

        imageBarrier(cmd, outImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy cp{};
        cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.imageExtent = {w, h, 1};
        vkCmdCopyImageToBuffer(cmd, outImg.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.handle, 1, &cp);
        runner.finish(label);

        const auto* p = static_cast<const uint8_t*>(readback.read());
        return std::vector<uint8_t>(p, p + size_t(w) * h * 4u);
    }
};

struct ProxyBlas {
    Gpu& gpu;
    VkAccelerationStructureKHR handle{};
    Buffer storage, scratch;
    VkDeviceSize alignment = 256u;
    std::vector<VkAccelerationStructureGeometryKHR> geoms;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    std::vector<uint32_t> primCounts;
    VkAccelerationStructureBuildGeometryInfoKHR build{};

    ProxyBlas(Gpu& g, const HairSimGpu& sim) : gpu(g) {
        auto limits = vkInfo<VkPhysicalDeviceAccelerationStructurePropertiesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR);
        auto props = vkInfo<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
        props.pNext = &limits;
        vkGetPhysicalDeviceProperties2(gpu.physical, &props);
        alignment = std::max<VkDeviceSize>(256u, limits.minAccelerationStructureScratchOffsetAlignment);

        auto addGeom = [&](uint32_t firstIndex, uint32_t indexCount, bool opaque) {
            if (indexCount < 3u) return;
            auto geo = vkInfo<VkAccelerationStructureGeometryKHR>(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR);
            geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            geo.flags = opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;
            auto& tr = geo.geometry.triangles;
            tr.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            tr.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            tr.vertexData.deviceAddress = sim.proxyVertices().address();
            tr.vertexStride = sizeof(Vertex);
            tr.maxVertex = sim.proxyVertexCount() - 1u;
            tr.indexType = VK_INDEX_TYPE_UINT32;
            tr.indexData.deviceAddress = sim.proxyIndices().address() + VkDeviceSize(firstIndex) * sizeof(uint32_t);
            geoms.push_back(geo);
            VkAccelerationStructureBuildRangeInfoKHR rng{};
            rng.primitiveCount = indexCount / 3u;
            ranges.push_back(rng);
            primCounts.push_back(indexCount / 3u);
        };
        addGeom(0u, sim.proxyOpaqueIndexCount(), true);
        addGeom(sim.proxyOpaqueIndexCount(), sim.proxyMaskedIndexCount(), false);

        build = vkInfo<VkAccelerationStructureBuildGeometryInfoKHR>(
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR);
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        build.geometryCount = static_cast<uint32_t>(geoms.size());
        build.pGeometries = geoms.data();

        auto sizes = vkInfo<VkAccelerationStructureBuildSizesInfoKHR>(
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
        vkGetAccelerationStructureBuildSizesKHR(gpu.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                &build, primCounts.data(), &sizes);
        storage.create(gpu, sizes.accelerationStructureSize,
                       VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        scratch.create(gpu, std::max(sizes.buildScratchSize, sizes.updateScratchSize) + alignment,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        auto ci = vkInfo<VkAccelerationStructureCreateInfoKHR>(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR);
        ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        ci.buffer = storage.handle;
        ci.size = storage.bytes;
        VK_CHECK(vkCreateAccelerationStructureKHR(gpu.device, &ci, nullptr, &handle));
        build.dstAccelerationStructure = handle;
    }

    ~ProxyBlas() {
        if (handle) vkDestroyAccelerationStructureKHR(gpu.device, handle, nullptr);
    }

    void record(VkCommandBuffer cmd, bool refit) {
        build.mode = refit ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        build.srcAccelerationStructure = refit ? handle : VK_NULL_HANDLE;
        build.scratchData.deviceAddress = (scratch.address() + alignment - 1u) & ~(alignment - 1u);
        const auto* rPtr = ranges.data();
        vkCmdBuildAccelerationStructuresKHR(cmd, 1u, &build, &rPtr);
    }
};

template<class T>
std::vector<T> readbackBuffer(Gpu& gpu, BenchCmd& runner, const Buffer& src, size_t count, const std::string& label) {
    Buffer dst;
    dst.create(gpu, count * sizeof(T), VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
    auto cmd = runner.begin();
    VkBufferCopy cp{0, 0, count * sizeof(T)};
    vkCmdCopyBuffer(cmd, src.handle, dst.handle, 1, &cp);
    runner.finish(label);
    const auto* ptr = static_cast<const T*>(dst.read());
    return std::vector<T>(ptr, ptr + count);
}

struct MotionDef {
    std::string name;
    uint32_t totalTicks;
    uint32_t motionEndTick; // Tick when driving motion/gust ends and settle begins
    uint32_t restTailStart; // Tick where hair is expected to be calm rest
    int primaryAxis;        // 0 = yaw angle (deg), 1 = Z (run), 2 = Y (jump), 3 = X (gust)
    bool trackRootZ;
    float camDist;
    std::function<void(uint32_t tick, float dt, StripRig& rig, glm::mat4& outRoot)> poseFn;
    std::function<glm::vec3(float seconds)> windFn;
};

MotionDef makeFastHeadTurnMotion(const std::string& name = "head_turn") {
    MotionDef m;
    m.name = name;
    m.totalTicks = 154u;    // 10 rest + 12 turn + 12 return + 120 settle (2.0 s)
    m.motionEndTick = 34u;
    m.restTailStart = 130u;
    m.primaryAxis = 0;
    m.trackRootZ = false;
    m.camDist = 0.78f;
    m.poseFn = [](uint32_t tick, float, StripRig& rig, glm::mat4& outRoot) {
        outRoot = glm::mat4(1.f);
        float yaw = 0.f;
        if (tick >= 10u && tick <= 22u) {
            float u = static_cast<float>(tick - 10u) / 12.f;
            yaw = glm::radians(120.f) * 0.5f * (1.f - std::cos(kPi * u));
        } else if (tick > 22u && tick <= 34u) {
            float u = static_cast<float>(tick - 22u) / 12.f;
            yaw = glm::radians(120.f) * 0.5f * (1.f + std::cos(kPi * u));
        }
        rig.setHeadRotation(glm::rotate(glm::mat4(1.f), yaw, {0.f, 1.f, 0.f}));
    };
    m.windFn = [](float) { return glm::vec3(0.f); };
    return m;
}

MotionDef makeRunStartStopMotion() {
    MotionDef m;
    m.name = "run_start_stop";
    m.totalTicks = 262u;    // 6 rest + 60 accel + 60 hold + 15 stop + 121 settle (2.0 s)
    m.motionEndTick = 141u;
    m.restTailStart = 236u;
    m.primaryAxis = 1;
    m.trackRootZ = true;
    m.camDist = 0.82f;
    m.poseFn = [](uint32_t tick, float dt, StripRig& rig, glm::mat4& outRoot) {
        rig.setHeadRotation(glm::mat4(1.f));
        // Analytic integral of piecewise speed profile so pose(tick) is stateless.
        float t = tick > 6u ? static_cast<float>(tick - 6u) * dt : 0.f;
        float z = 0.f, speed = 0.f;
        if (t <= 0.f) {
            z = 0.f; speed = 0.f;
        } else if (t <= 1.0f) {
            speed = 7.0f * t;
            z = 3.5f * t * t;
        } else if (t <= 2.0f) {
            speed = 7.0f;
            z = 3.5f + 7.0f * (t - 1.0f);
        } else if (t <= 2.25f) {
            float u = t - 2.0f;
            speed = 7.0f * (1.0f - u / 0.25f);
            z = 10.5f + 7.0f * u - 14.0f * u * u;
        } else {
            speed = 0.f;
            z = 10.5f + 0.875f;
        }
        float bob = (speed > 0.05f) ? (0.025f * std::sin(kTwoPi * 3.0f * t) * (speed / 7.0f)) : 0.f;
        outRoot = glm::translate(glm::mat4(1.f), {0.f, bob, z});
    };
    m.windFn = [](float) { return glm::vec3(0.f); };
    return m;
}

MotionDef makeJumpLandingMotion() {
    MotionDef m;
    m.name = "jump_landing";
    m.totalTicks = 162u;    // 6 rest + 36 flight (0.6 s) + 120 settle (2.0 s)
    m.motionEndTick = 42u;
    m.restTailStart = 138u;
    m.primaryAxis = 2;
    m.trackRootZ = false;
    m.camDist = 1.52f;      // Wide enough to frame the full 0.44 m flight arc and crown cleanly at apex
    m.poseFn = [](uint32_t tick, float dt, StripRig& rig, glm::mat4& outRoot) {
        rig.setHeadRotation(glm::mat4(1.f));
        constexpr float T = 0.60f;
        constexpr float v0 = 0.5f * 9.81f * T;
        float t = tick > 6u ? static_cast<float>(tick - 6u) * dt : 0.f;
        float y = (t > 0.f && t < T) ? std::max(0.f, v0 * t - 0.5f * 9.81f * t * t) : 0.f;
        outRoot = glm::translate(glm::mat4(1.f), {0.f, y, 0.f});
    };
    m.windFn = [](float) { return glm::vec3(0.f); };
    return m;
}

MotionDef makeGustMotion() {
    MotionDef m;
    m.name = "gust";
    m.totalTicks = 252u;    // 12 calm + 120 gust (2.0 s) + 120 calm settle (2.0 s)
    m.motionEndTick = 132u;
    m.restTailStart = 228u;
    m.primaryAxis = 3;
    m.trackRootZ = false;
    m.camDist = 0.80f;
    m.poseFn = [](uint32_t, float, StripRig& rig, glm::mat4& outRoot) {
        rig.setHeadRotation(glm::mat4(1.f));
        outRoot = glm::mat4(1.f);
    };
    m.windFn = [](float seconds) -> glm::vec3 {
        if (seconds < 0.20f || seconds > 2.20f) return {0.f, 0.f, 0.f};
        float u = (seconds - 0.20f) / 2.0f;
        float env = 0.5f * (1.f - std::cos(kTwoPi * u));
        // 6 m/s traveling gust front from front-side so both side and behind strips show clear sweep.
        return {6.0f * env * 0.65f, 0.f, -6.0f * env * 0.76f};
    };
    return m;
}

nlohmann::json runMotionStrip(Gpu& gpu, BenchCmd& runner, BenchStrandRenderer& renderer,
                              const GroomAsset& groom, HairSimConfig cfg, const MotionDef& motion,
                              const fs::path& outDir, bool captureImages) {
    constexpr float dt = 1.f / 60.f;
    HairSimGpu sim(gpu, groom, cfg);
    StripRig rig;
    StripWind wind;
    wind.fn = motion.windFn;
    FixedStepDriver driver;

    // Identify loose lock tip indices (brush tail & hero wisps) and pinned crown guides.
    std::vector<uint32_t> looseTailTips, looseWispTips;
    for (uint32_t gi = 0; gi < groom.guides.size(); ++gi) {
        const auto& gd = groom.guides[gi];
        uint32_t tip = gd.firstPoint + gd.pointCount - 1u;
        if (gd.flags & groomBrushTail) looseTailTips.push_back(tip);
        if (gd.flags & groomHeroWisp) looseWispTips.push_back(tip);
    }

    Buffer guideReadback;
    guideReadback.create(gpu, sim.guidePositions().bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);

    const uint32_t cellW = renderer.w;
    const uint32_t cellH = renderer.h;
    const uint32_t sampledFrames = (motion.totalTicks + 1u) / 2u;
    const uint32_t cols = sampledFrames <= 72u ? 9u : 12u;
    const uint32_t rows = (sampledFrames + cols - 1u) / cols;

    std::array<std::vector<uint8_t>, 2> sheets, diffSheets, prevFrameImg;
    if (captureImages) {
        for (int v = 0; v < 2; ++v) {
            sheets[v].assign(size_t(cols * cellW) * (rows * cellH) * 4u, 20u);
            diffSheets[v].assign(size_t(cols * cellW) * (rows * cellH) * 4u, 0u);
            for (size_t i = 3; i < diffSheets[v].size(); i += 4) diffSheets[v][i] = 255u;
        }
    }

    float maxTailTrailMm = 0.f, maxWispTrailMm = 0.f, maxHeadTurnDeg = 0.f;
    float maxEdgeStrain = 0.f, maxTieErrorMm = 0.f, maxTieLastStrain = 0.f, maxPenMm = 0.f;
    float finalRestMaxMm = 0.f;
    uint32_t nonFiniteCount = 0u;
    uint32_t initRestDiffMaxPx = 0u;
    uint32_t restDiffMaxPx = 0u;
    double restDiffSumPx = 0.0;
    uint64_t restDiffSamples = 0u;
    uint32_t lastTickAbove05mm = motion.motionEndTick;
    uint32_t lastTickAbove20mm = motion.motionEndTick;

    // Track average signed deflection of loose tips after motionEndTick to count visible swings past rest.
    std::vector<float> postMotionSignal;
    std::vector<WorldCapsule> wCaps;
    std::vector<OpaqueVert> opVerts;

    for (uint32_t tick = 0u; tick < motion.totalTicks; ++tick) {
        glm::mat4 root{1.f};
        motion.poseFn(tick, dt, rig, root);
        SimPose pose = rig.pose(root, static_cast<float>(tick) * dt);
        driver.stepTick(pose, wind, sim);

        auto cmd = runner.begin();
        sim.recordSolve(cmd);
        sim.recordDisplay(cmd, 1.0f);
        VkBufferCopy cp{0, 0, sim.guidePositions().bytes};
        vkCmdCopyBuffer(cmd, sim.guidePositions().handle, guideReadback.handle, 1, &cp);
        runner.finish(motion.name + " tick " + std::to_string(tick));

        // Evaluate world capsules for both invariant checks and opaque capsule mesh drawing.
        evaluateColliders(groom.colliders, pose.skinJoints, pose.root, wCaps, tick == 0u, 0u);
        const glm::mat4 headW = sim.headTransform();
        const glm::mat4 invHead = glm::inverse(headW);
        std::vector<WorldCapsule> hCaps;
        hCaps.reserve(wCaps.size());
        for (const auto& wc : wCaps) {
            WorldCapsule hc = wc;
            hc.a = glm::vec3(invHead * glm::vec4(wc.a, 1.f));
            hc.b = glm::vec3(invHead * glm::vec4(wc.b, 1.f));
            hCaps.push_back(hc);
        }

        const auto* pos = static_cast<const glm::vec4*>(guideReadback.read());
        float tickMaxDrift = 0.f;
        for (uint32_t gi = 0; gi < groom.guides.size(); ++gi) {
            const auto& gd = groom.guides[gi];
            for (uint32_t k = 0; k < gd.pointCount; ++k) {
                uint32_t pt = gd.firstPoint + k;
                glm::vec3 p = glm::vec3(pos[pt]);
                if (!std::isfinite(p.x + p.y + p.z)) ++nonFiniteCount;
                float drift = glm::distance(p, groom.guidePoints[pt].restPosition);
                tickMaxDrift = std::max(tickMaxDrift, drift);
                if (k + 1u < gd.pointCount) {
                    float lRest = groom.guidePoints[pt].restLength;
                    float lNow = glm::length(glm::vec3(pos[pt + 1u]) - p);
                    float strain = std::abs(lNow - lRest) / std::max(1e-5f, lRest);
                    maxEdgeStrain = std::max(maxEdgeStrain, strain);
                    if ((gd.flags & groomPinnedAtTie) && k + 2u == gd.pointCount) {
                        maxTieLastStrain = std::max(maxTieLastStrain, strain);
                    }
                }
                if (groom.guidePoints[pt].invMass > 0.f) {
                    for (const auto& hc : hCaps) {
                        bool hit = false;
                        glm::vec3 proj = projectTaperedCapsule(p, hc, 0.f, &hit);
                        if (hit) maxPenMm = std::max(maxPenMm, glm::distance(proj, p) * 1000.f);
                    }
                }
            }
            if (gd.flags & groomPinnedAtTie) {
                uint32_t tip = gd.firstPoint + gd.pointCount - 1u;
                maxTieErrorMm = std::max(maxTieErrorMm, glm::distance(glm::vec3(pos[tip]), groom.guidePoints[tip].restPosition) * 1000.f);
            }
        }
        if (tick >= motion.motionEndTick) {
            if (tickMaxDrift > 5e-4f) lastTickAbove05mm = tick;
            if (tickMaxDrift > 2e-3f) lastTickAbove20mm = tick;
        }
        if (tick + 1u == motion.totalTicks) finalRestMaxMm = tickMaxDrift * 1000.f;

        // Measure loose tip trail in mm (and azimuth lag in degrees for head turn).
        double sumSignedDefl = 0.0;
        uint32_t sumCount = 0u;
        auto accumLoose = [&](const std::vector<uint32_t>& tips, float& maxMm) {
            for (uint32_t tip : tips) {
                glm::vec3 p = glm::vec3(pos[tip]);
                glm::vec3 r = groom.guidePoints[tip].restPosition;
                glm::vec3 d = p - r;
                maxMm = std::max(maxMm, glm::length(d) * 1000.f);
                if (motion.primaryAxis == 0) {
                    float aNow = std::atan2(p.x, p.z);
                    float aRest = std::atan2(r.x, r.z);
                    float da = aNow - aRest;
                    while (da > kPi) da -= kTwoPi;
                    while (da < -kPi) da += kTwoPi;
                    maxHeadTurnDeg = std::max(maxHeadTurnDeg, std::abs(glm::degrees(da)));
                    if (tick >= motion.motionEndTick) {
                        sumSignedDefl += static_cast<double>(da * std::hypot(r.x, r.z));
                        ++sumCount;
                    }
                } else if (tick >= motion.motionEndTick) {
                    if (motion.primaryAxis == 1) sumSignedDefl += d.z;
                    else if (motion.primaryAxis == 2) sumSignedDefl += d.y;
                    else sumSignedDefl += (d.x * 0.65f - d.z * 0.76f);
                    ++sumCount;
                }
            }
        };
        accumLoose(looseTailTips, maxTailTrailMm);
        accumLoose(looseWispTips, maxWispTrailMm);
        if (tick >= motion.motionEndTick && sumCount > 0u) {
            postMotionSignal.push_back(static_cast<float>(sumSignedDefl / static_cast<double>(sumCount)));
        }

        if (captureImages) {
            tessellateBodyCapsulesHeadLocal(wCaps, headW, opVerts);
            const float rootZ = motion.trackRootZ ? root[3][2] : 0.f;
            const float focusY = (motion.primaryAxis == 2) ? 1.80f : 1.54f;

            Camera cams[2];
            // View 0: Side (+X looking toward -X)
            cams[0].eye = {motion.camDist, focusY + 0.02f, rootZ + 0.04f};
            cams[0].verticalFov = 36.f;
            cams[0].aimAt({0.f, focusY, rootZ - 0.02f});
            // View 1: Behind (-Z looking toward +Z)
            cams[1].eye = {0.f, focusY + 0.03f, rootZ - motion.camDist};
            cams[1].verticalFov = 36.f;
            cams[1].aimAt({0.f, focusY, rootZ});

            for (int v = 0; v < 2; ++v) {
                auto img = renderer.renderFrame(runner, sim.renderPositions(), sim.strandCount(), sim.pointsPerStrand(),
                                                opVerts, cams[v], headW, motion.name + (v == 0 ? " side" : " behind"));
                std::vector<uint8_t> diffImg(img.size(), 0u);
                for (size_t i = 3; i < diffImg.size(); i += 4) diffImg[i] = 255u;
                if (!prevFrameImg[v].empty()) {
                    for (size_t i = 0; i < img.size(); i += 4) {
                        for (int c = 0; c < 3; ++c) {
                            uint32_t d = static_cast<uint32_t>(std::abs(int(img[i + c]) - int(prevFrameImg[v][i + c])));
                            if (tick >= 1u && tick <= 5u) initRestDiffMaxPx = std::max(initRestDiffMaxPx, d);
                            if (tick >= motion.restTailStart) {
                                restDiffMaxPx = std::max(restDiffMaxPx, d);
                                restDiffSumPx += static_cast<double>(d);
                                ++restDiffSamples;
                            }
                            diffImg[i + c] = static_cast<uint8_t>(std::min(255u, d * 8u));
                        }
                    }
                }
                prevFrameImg[v] = img;

                if ((tick % 2u) == 0u) {
                    const uint32_t cellIdx = tick / 2u;
                    const uint32_t cx = (cellIdx % cols) * cellW;
                    const uint32_t cy = (cellIdx / cols) * cellH;
                    const uint32_t sheetW = cols * cellW;
                    const uint32_t sheetH = rows * cellH;
                    for (uint32_t y = 0; y < cellH; ++y) {
                        std::memcpy(&sheets[v][(size_t(cy + y) * sheetW + cx) * 4u],
                                    &img[size_t(y) * cellW * 4u], cellW * 4u);
                        std::memcpy(&diffSheets[v][(size_t(cy + y) * sheetW + cx) * 4u],
                                    &diffImg[size_t(y) * cellW * 4u], cellW * 4u);
                    }
                    char buf[16];
                    std::snprintf(buf, sizeof(buf), "F%03u", tick);
                    drawBitmapLabel(sheets[v], sheetW, sheetH, cx + 4u, cy + 4u, buf);
                    drawBitmapLabel(diffSheets[v], sheetW, sheetH, cx + 4u, cy + 4u, buf);
                }
            }
        }
    }

    // Count visible zero crossings past rest (oscillations with peak amplitude >= 1.0 mm) after motion ends.
    uint32_t visibleSwings = 0u;
    int lastSign = 0;
    float segPeak = 0.f;
    for (float s : postMotionSignal) {
        float mag = std::abs(s);
        int curSign = (mag >= 0.001f) ? (s > 0.f ? 1 : -1) : 0;
        if (curSign == 0) continue;
        if (lastSign == 0) {
            lastSign = curSign;
            segPeak = mag;
        } else if (curSign == lastSign) {
            segPeak = std::max(segPeak, mag);
        } else {
            if (segPeak >= 0.001f) ++visibleSwings;
            lastSign = curSign;
            segPeak = mag;
        }
    }

    const float settle05s = static_cast<float>(lastTickAbove05mm - motion.motionEndTick) * dt;
    const float settle20s = static_cast<float>(lastTickAbove20mm - motion.motionEndTick) * dt;

    if (captureImages) {
        const uint32_t sheetW = cols * cellW;
        const uint32_t sheetH = rows * cellH;
        const char* cameraViews[2]{"side", "behind"};
        for (int v = 0; v < 2; ++v) {
            savePng(outDir / (motion.name + "_" + cameraViews[v] + ".png"), sheetW, sheetH, sheets[v].data());
            savePng(outDir / (motion.name + "_" + cameraViews[v] + "_diff8x.png"), sheetW, sheetH, diffSheets[v].data());
        }
    }

    std::cout << "  [" << motion.name << "] maxTrail=" << std::fixed << std::setprecision(1)
              << std::max(maxTailTrailMm, maxWispTrailMm) << " mm (tail=" << maxTailTrailMm
              << " wisp=" << maxWispTrailMm << ")";
    if (motion.primaryAxis == 0) std::cout << " trailDeg=" << maxHeadTurnDeg << " deg";
    const double restDiffMeanPx = restDiffSamples > 0u ? (restDiffSumPx / static_cast<double>(restDiffSamples)) : 0.0;
    std::cout << " settle(<0.5mm)=" << std::setprecision(2) << settle05s << "s (<2mm)=" << settle20s
              << "s swings=" << visibleSwings
              << " nonFinite=" << nonFiniteCount
              << " strain=" << std::setprecision(5) << maxEdgeStrain
              << " pen=" << std::setprecision(3) << maxPenMm << "mm"
              << " tieErr=" << maxTieErrorMm << "mm"
              << " restEnd=" << finalRestMaxMm << "mm"
              << " initRestDiffMaxPx=" << initRestDiffMaxPx
              << " restDiffMaxPx=" << restDiffMaxPx
              << " restDiffMeanPx=" << std::setprecision(5) << restDiffMeanPx << "\n";

    return {
        {"motion", motion.name},
        {"vel_cap", cfg.velCap},
        {"accel_cap", cfg.accelCap},
        {"max_tip_trail_mm", std::max(maxTailTrailMm, maxWispTrailMm)},
        {"brush_tail_max_mm", maxTailTrailMm},
        {"wisp_max_mm", maxWispTrailMm},
        {"max_tip_trail_deg", motion.primaryAxis == 0 ? maxHeadTurnDeg : 0.f},
        {"settle_05mm_s", settle05s},
        {"settle_20mm_s", settle20s},
        {"visible_swings_past_rest", visibleSwings},
        {"non_finite_count", nonFiniteCount},
        {"max_edge_strain", maxEdgeStrain},
        {"max_tie_error_mm", maxTieErrorMm},
        {"max_tie_last_edge_strain", maxTieLastStrain},
        {"max_penetration_mm", maxPenMm},
        {"rest_return_max_mm", finalRestMaxMm},
        {"init_rest_diff_max_px", initRestDiffMaxPx},
        {"rest_diff_max_px", restDiffMaxPx},
        {"rest_diff_mean_px", restDiffMeanPx},
    };
}
} // namespace

nlohmann::json runHairStripSuite(Gpu& gpu, const BenchOptions& opt) {
    std::cout << "\n=== Production Strand Hair Solver (GPU Parity, Poison, BLAS Refit, Cost, & 8 Motion Strips) ===\n";
    const bool shortValidate = (opt.frames <= 5u);
    BenchCmd runner(gpu);
    nlohmann::json out;

    // 1. Build clean 3,000 x 16 groom with 50,000 x 16 stratified strands and 8,192-tri ray-query proxy.
    const GroomAsset groom = makeProductionTestGroom(3000u, 16u, 50000u);
    std::cout << "Generated groom: " << groom.guides.size() << " guides x 16, "
              << groom.strands.size() << " strands x 16, "
              << (groom.proxyOpaque.indices.size() / 3) << " opaque + "
              << (groom.proxyMasked.indices.size() / 3) << " masked proxy tris\n";

    // 2. CPU vs GPU agreement over 30 ticks of the fast head turn (<= 0.1 mm gate).
    {
        const GroomAsset smallGroom = makeProductionTestGroom(256u, 16u, 1024u);
        HairSimCpu cpu(smallGroom);
        HairSimGpu gpuSim(gpu, smallGroom);
        StripRig rig;
        StripWind wind;
        wind.fn = [](float t) { return glm::vec3(1.5f * std::sin(t * 4.f), 0.f, -0.8f); };
        FixedStepDriver drvCpu, drvGpu;
        constexpr float dt = 1.f / 60.f;

        auto headTurnPose = [&](uint32_t tick) {
            float yaw = 0.f;
            if (tick >= 1u && tick <= 12u) {
                float u = static_cast<float>(tick) / 12.f;
                yaw = glm::radians(120.f) * 0.5f * (1.f - std::cos(kPi * u));
            } else if (tick > 12u && tick <= 24u) {
                float u = static_cast<float>(tick - 12u) / 12.f;
                yaw = glm::radians(120.f) * 0.5f * (1.f + std::cos(kPi * u));
            }
            rig.setHeadRotation(glm::rotate(glm::mat4(1.f), yaw, {0.f, 1.f, 0.f}));
            return rig.pose(glm::mat4(1.f), static_cast<float>(tick) * dt);
        };

        auto p0 = headTurnPose(0u);
        drvCpu.stepTick(p0, wind, cpu);
        drvGpu.stepTick(p0, wind, gpuSim);
        {
            // Reset + immediate tick before first expand at alpha 0.5: CPU reference and GPU must both
            // blend prevTickHead -> currTickHead by 0.5 and agree within 0.01 mm.
            const glm::mat4 rMid = glm::translate(glm::mat4(1.f), {0.f, 0.f, 0.10f}) *
                                   glm::rotate(glm::mat4(1.f), glm::radians(10.f), {0.f, 1.f, 0.f});
            const auto pResetTick = rig.pose(rMid, dt);
            drvCpu.stepTick(pResetTick, wind, cpu);
            drvGpu.stepTick(pResetTick, wind, gpuSim);
            auto cmd = runner.begin();
            gpuSim.recordSolve(cmd);
            gpuSim.recordDisplay(cmd, 0.5f);
            runner.finish("parity reset+tick alpha 0.5");
            cpu.expand(0.5f);
            cpu.deformProxy(0.5f);

            const glm::mat4 headA = p0.root * rig.modelJoints[StripRig::kHeadJoint];
            const glm::mat4 headB = rMid * rig.modelJoints[StripRig::kHeadJoint];
            const glm::mat4 expectMid = interpolateTransform(headA, headB, 0.5f);
            const float gpuMidErrMm = glm::distance(glm::vec3(gpuSim.headTransform()[3]), glm::vec3(expectMid[3])) * 1000.f;
            const float cpuGpuHeadErrMm =
                glm::distance(glm::vec3(gpuSim.headTransform()[3]), glm::vec3(cpu.headTransform()[3])) * 1000.f;
            auto rResetPos = readbackBuffer<glm::vec4>(gpu, runner, gpuSim.renderPositions(), gpuSim.renderPointCount(),
                                                       "parity reset render rb");
            float maxResetRenderErrMm = 0.f;
            for (size_t i = 0; i < rResetPos.size(); ++i) {
                maxResetRenderErrMm =
                    std::max(maxResetRenderErrMm, glm::distance(glm::vec3(rResetPos[i]), glm::vec3(cpu.renderPositions()[i])) * 1000.f);
            }
            std::cout << "CPU vs GPU reset+tick alpha 0.5 parity: gpuMidErr=" << std::fixed << std::setprecision(5)
                      << gpuMidErrMm << " mm, cpuGpuHeadErr=" << cpuGpuHeadErrMm
                      << " mm, renderErr=" << maxResetRenderErrMm << " mm\n";
            if (gpuMidErrMm > 0.05f || cpuGpuHeadErrMm > 0.05f || maxResetRenderErrMm > 0.1f) {
                throw std::runtime_error("Reset+tick alpha 0.5 CPU/GPU parity failed: gpuMidErrMm=" +
                                         std::to_string(gpuMidErrMm) + ", cpuGpuHeadErrMm=" +
                                         std::to_string(cpuGpuHeadErrMm) + ", renderErrMm=" +
                                         std::to_string(maxResetRenderErrMm));
            }
            out["parity_reset_alpha_0_5"] = {
                {"gpu_mid_err_mm", gpuMidErrMm},
                {"cpu_gpu_head_err_mm", cpuGpuHeadErrMm},
                {"max_render_diff_mm", maxResetRenderErrMm},
            };

            // Re-reset cleanly to p0 for the 30-tick head-turn parity loop below.
            drvCpu.requestReset();
            drvGpu.requestReset();
            drvCpu.stepTick(p0, wind, cpu);
            drvGpu.stepTick(p0, wind, gpuSim);
            auto cmd2 = runner.begin();
            gpuSim.recordSolve(cmd2);
            gpuSim.recordDisplay(cmd2, 1.0f);
            runner.finish("parity reset");
        }
        cpu.expand(1.0f);
        cpu.deformProxy(1.0f);

        float maxGuideDiffMm = 0.f, maxRenderDiffMm = 0.f, maxProxyDiffMm = 0.f;
        for (uint32_t tick = 1u; tick <= 30u; ++tick) {
            auto p = headTurnPose(tick);
            drvCpu.stepTick(p, wind, cpu);
            drvGpu.stepTick(p, wind, gpuSim);
            auto cmd = runner.begin();
            gpuSim.recordSolve(cmd);
            gpuSim.recordDisplay(cmd, 0.65f);
            runner.finish("parity tick " + std::to_string(tick));
            cpu.expand(0.65f);
            cpu.deformProxy(0.65f);

            if (tick == 12u || tick == 24u || tick == 30u) {
                auto gPos = readbackBuffer<glm::vec4>(gpu, runner, gpuSim.guidePositions(), gpuSim.guidePointCount(), "parity guide rb");
                for (size_t i = 0; i < gPos.size(); ++i) {
                    maxGuideDiffMm = std::max(maxGuideDiffMm, glm::distance(glm::vec3(gPos[i]), glm::vec3(cpu.guidePositions()[i])) * 1000.f);
                }
                auto rPos = readbackBuffer<glm::vec4>(gpu, runner, gpuSim.renderPositions(), gpuSim.renderPointCount(), "parity render rb");
                for (size_t i = 0; i < rPos.size(); ++i) {
                    maxRenderDiffMm = std::max(maxRenderDiffMm, glm::distance(glm::vec3(rPos[i]), glm::vec3(cpu.renderPositions()[i])) * 1000.f);
                }
                auto pxV = readbackBuffer<Vertex>(gpu, runner, gpuSim.proxyVertices(), gpuSim.proxyVertexCount(), "parity proxy rb");
                for (size_t i = 0; i < pxV.size(); ++i) {
                    maxProxyDiffMm = std::max(maxProxyDiffMm, glm::distance(pxV[i].position, cpu.proxyVertices()[i].position) * 1000.f);
                }
            }
        }
        std::cout << "CPU vs GPU agreement (30-tick head turn): guide=" << std::fixed << std::setprecision(5)
                  << maxGuideDiffMm << " mm, render=" << maxRenderDiffMm << " mm, proxy=" << maxProxyDiffMm << " mm\n";
        if (maxGuideDiffMm > 0.1f || maxRenderDiffMm > 0.1f || maxProxyDiffMm > 0.1f) {
            throw std::runtime_error("GPU solver diverged > 0.1 mm from CPU reference!");
        }
        out["parity_30tick"] = {
            {"max_guide_diff_mm", maxGuideDiffMm},
            {"max_render_diff_mm", maxRenderDiffMm},
            {"max_proxy_diff_mm", maxProxyDiffMm},
        };

        // 3. GPU ADR 0013 bad-position poison test (NaN injected before display -> finite outputs + reset in 1 tick).
        const uint32_t badGuide = 0u;
        const uint32_t badPt = smallGroom.guides[badGuide].firstPoint + 7u;
        {
            auto cmd = runner.begin();
            gpuSim.recordPoisonGuidePoint(cmd, badPt, {std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f});
            gpuSim.recordDisplay(cmd, 0.5f);
            runner.finish("gpu poison display");
        }
        auto rPoison = readbackBuffer<glm::vec4>(gpu, runner, gpuSim.renderPositions(), gpuSim.renderPointCount(), "poison render rb");
        auto rPrevPoison = readbackBuffer<glm::vec4>(gpu, runner, gpuSim.previousRenderPositions(), gpuSim.renderPointCount(), "poison prev render rb");
        auto pPoison = readbackBuffer<Vertex>(gpu, runner, gpuSim.proxyVertices(), gpuSim.proxyVertexCount(), "poison proxy rb");
        auto fPoison = readbackBuffer<uint32_t>(gpu, runner, gpuSim.guideFaults(), gpuSim.guideCount(), "poison faults rb");
        uint32_t badRender = 0u, badProxy = 0u;
        for (const auto& v : rPoison) if (!std::isfinite(v.x + v.y + v.z + v.w)) ++badRender;
        for (const auto& v : rPrevPoison) if (!std::isfinite(v.x + v.y + v.z + v.w)) ++badRender;
        for (const auto& v : pPoison) if (!std::isfinite(v.position.x + v.position.y + v.position.z + v.normal.x + v.normal.y + v.normal.z)) ++badProxy;
        if (badRender != 0u || badProxy != 0u || fPoison[badGuide] == 0u) {
            throw std::runtime_error("GPU poison guard failed on display writers!");
        }

        // Next tick resets the poisoned strand cleanly back to rest and clears the fault flag.
        auto pNext = headTurnPose(31u);
        drvGpu.stepTick(pNext, wind, gpuSim);
        {
            auto cmd = runner.begin();
            gpuSim.recordSolve(cmd);
            gpuSim.recordDisplay(cmd, 0.5f);
            runner.finish("gpu poison recovery tick");
        }
        auto gRec = readbackBuffer<glm::vec4>(gpu, runner, gpuSim.guidePositions(), gpuSim.guidePointCount(), "recovery guide rb");
        auto vRec = readbackBuffer<glm::vec4>(gpu, runner, gpuSim.guideVelocities(), gpuSim.guidePointCount(), "recovery vel rb");
        auto fRec = readbackBuffer<uint32_t>(gpu, runner, gpuSim.guideFaults(), gpuSim.guideCount(), "recovery faults rb");
        float recRestErrMm = 0.f, recVelMax = 0.f;
        for (uint32_t k = 0; k < smallGroom.guides[badGuide].pointCount; ++k) {
            uint32_t pt = smallGroom.guides[badGuide].firstPoint + k;
            recRestErrMm = std::max(recRestErrMm, glm::distance(glm::vec3(gRec[pt]), smallGroom.guidePoints[pt].restPosition) * 1000.f);
            recVelMax = std::max(recVelMax, glm::length(glm::vec3(vRec[pt])));
        }
        uint32_t recNonFinite = 0u;
        for (const auto& v : gRec) if (!std::isfinite(v.x + v.y + v.z)) ++recNonFinite;
        if (recNonFinite != 0u || fRec[badGuide] != 0u || recRestErrMm > 0.01f || recVelMax > 1e-6f) {
            throw std::runtime_error("GPU poison recovery failed on next tick!");
        }
        std::cout << "GPU poison test PASS: badRender=0, badProxy=0, faultFlagged=1 -> nextTick restErr="
                  << recRestErrMm << " mm, vel=" << recVelMax << ", faultCleared=1\n";
        out["gpu_poison"] = {
            {"bad_render_count", badRender},
            {"bad_proxy_count", badProxy},
            {"fault_flagged", fPoison[badGuide] != 0u},
            {"recovered_rest_err_mm", recRestErrMm},
            {"recovered_fault_cleared", fRec[badGuide] == 0u},
        };
    }

    // 4. Full-scale 3,000x16 solve + 50,000x16 expand + 8,192-tri proxy deform + real BLAS refit timing & validation.
    {
        HairSimGpu sim(gpu, groom);
        ProxyBlas blas(gpu, sim);
        StripRig rig;
        StripWind wind;
        wind.fn = [](float t) { return glm::vec3(2.5f * std::sin(t * 2.1f), 0.f, -1.0f); };
        FixedStepDriver driver;
        TimerPool timers(gpu, 8);
        constexpr float dt = 1.f / 60.f;

        driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, sim);
        {
            auto cmd = runner.begin();
            sim.recordSolve(cmd);
            sim.recordDisplay(cmd, 1.0f);
            blas.record(cmd, false); // Initial BLAS build directly from HairSimGpu::proxyVertices/proxyIndices!
            runner.finish("fullscale init + blas build");
        }

        std::vector<double> solveMs, expandMs, proxyMs, blasMs;
        solveMs.reserve(opt.frames);
        expandMs.reserve(opt.frames);
        proxyMs.reserve(opt.frames);
        blasMs.reserve(opt.frames);

        for (uint32_t f = 0; f < opt.warmup + opt.frames; ++f) {
            float t = static_cast<float>(f + 1u) * dt;
            float yaw = 0.7f * std::sin(t * 10.0f);
            rig.setHeadRotation(glm::rotate(glm::mat4(1.f), yaw, {0.f, 1.f, 0.f}));
            driver.stepTick(rig.pose(glm::mat4(1.f), t), wind, sim);

            auto cmd = runner.begin();
            timers.reset(cmd);
            timers.mark(cmd, 0);
            sim.recordSolve(cmd);
            timers.mark(cmd, 1);
            sim.recordExpand(cmd, 0.5f);
            timers.mark(cmd, 2);
            sim.recordProxyDeform(cmd, 0.5f);
            timers.mark(cmd, 3);
            blas.record(cmd, true); // Live BLAS refit from deformed proxy!
            timers.mark(cmd, 4);
            runner.finish("fullscale timing frame " + std::to_string(f));

            if (f >= opt.warmup) {
                auto ts = timers.read(5u, "fullscale timing");
                solveMs.push_back(timers.deltaMs(ts, 0, 1));
                expandMs.push_back(timers.deltaMs(ts, 1, 2));
                proxyMs.push_back(timers.deltaMs(ts, 2, 3));
                blasMs.push_back(timers.deltaMs(ts, 3, 4));
            }
        }
        Stats sSolve = summarize(solveMs), sExpand = summarize(expandMs);
        Stats sProxy = summarize(proxyMs), sBlas = summarize(blasMs);
        printRow("hair_solve 3000x16 (4 sub)", sSolve);
        printRow("hair_expand 50000x16 (ping-pong)", sExpand);
        printRow("hair_proxy_deform 8192 tris", sProxy);
        printRow("hair_proxy_blas_refit 8192 tris", sBlas);

        out["timings"] = {
            {"solve_3000x16_4sub", statsJson(sSolve)},
            {"expand_50000x16", statsJson(sExpand)},
            {"proxy_deform_8192tri", statsJson(sProxy)},
            {"proxy_blas_refit_8192tri", statsJson(sBlas)},
        };

        // Quick 1-frame validation of the strip renderer pipeline during --validate runs.
        if (shortValidate) {
            BenchStrandRenderer renderer(gpu, 256u, 256u, 32768u, sim.renderPositions());
            std::vector<WorldCapsule> wCaps;
            evaluateColliders(groom.colliders, rig.skinJoints, glm::mat4(1.f), wCaps, true, 0u);
            std::vector<OpaqueVert> opVerts;
            tessellateBodyCapsulesHeadLocal(wCaps, sim.headTransform(), opVerts);
            Camera cam;
            cam.eye = {0.78f, 1.56f, 0.04f};
            cam.verticalFov = 36.f;
            cam.aimAt({0.f, 1.54f, -0.02f});
            (void)renderer.renderFrame(runner, sim.renderPositions(), sim.strandCount(), sim.pointsPerStrand(),
                                       opVerts, cam, sim.headTransform(), "validate strip renderer");
            std::cout << "Short validation run complete (strip rendering skipped when --frames <= 5).\n";
            return out;
        }
    }

    // 5. GPU 600-tick rest-holds check on full 3,000x16 groom.
    {
        HairSimGpu sim(gpu, groom);
        StripRig rig;
        StripWind wind;
        FixedStepDriver driver;
        constexpr float dt = 1.f / 60.f;
        driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, sim);
        {
            auto cmd = runner.begin();
            sim.recordSolve(cmd);
            runner.finish("gpu rest init");
        }
        Buffer rb;
        rb.create(gpu, sim.guidePositions().bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
        float maxRestDriftMm = 0.f, maxStepLast60Mm = 0.f;
        std::vector<glm::vec4> prevPts;
        for (uint32_t tick = 1u; tick <= 600u; ++tick) {
            driver.stepTick(rig.pose(glm::mat4(1.f), static_cast<float>(tick) * dt), wind, sim);
            auto cmd = runner.begin();
            sim.recordSolve(cmd);
            if (tick == 540u || tick > 540u || (tick % 60u) == 0u) {
                VkBufferCopy cp{0, 0, sim.guidePositions().bytes};
                vkCmdCopyBuffer(cmd, sim.guidePositions().handle, rb.handle, 1, &cp);
            }
            runner.finish("gpu rest tick " + std::to_string(tick));
            if (tick == 540u || tick > 540u || (tick % 60u) == 0u) {
                const auto* cur = static_cast<const glm::vec4*>(rb.read());
                for (uint32_t i = 0; i < sim.guidePointCount(); ++i) {
                    maxRestDriftMm = std::max(maxRestDriftMm, glm::distance(glm::vec3(cur[i]), groom.guidePoints[i].restPosition) * 1000.f);
                    if (tick > 540u && !prevPts.empty()) {
                        maxStepLast60Mm = std::max(maxStepLast60Mm, glm::distance(glm::vec3(cur[i]), glm::vec3(prevPts[i])) * 1000.f);
                    }
                }
                if (tick >= 540u) prevPts.assign(cur, cur + sim.guidePointCount());
            }
        }
        std::cout << "GPU 600-tick rest holds: maxDrift=" << std::fixed << std::setprecision(6)
                  << maxRestDriftMm << " mm (<0.05), last60Step=" << maxStepLast60Mm << " mm (<0.001)\n";
        if (maxRestDriftMm >= 0.05f || maxStepLast60Mm >= 0.001f) {
            throw std::runtime_error("GPU 600-tick rest-holds check exceeded tolerance!");
        }
        out["gpu_rest_600"] = {{"max_drift_mm", maxRestDriftMm}, {"max_step_last60_mm", maxStepLast60Mm}};
    }

    // 6. Capture all 4 named motions (side + behind = 8 contact sheets + 8 diff8x strips) + higher-cap head-turn comparison.
    fs::path stripDir = opt.outDir;
    fs::create_directories(stripDir);
    std::cout << "\nCapturing motion strips (256x256 cells, every 2nd frame, 8x diff strips) -> " << stripDir << "\n";
    HairSimGpu dummyForInit(gpu, groom);
    BenchStrandRenderer renderer(gpu, 256u, 256u, 32768u, dummyForInit.renderPositions());

    nlohmann::json strips = nlohmann::json::array();
    HairSimConfig adrCfg{}; // Default ADR 0014 caps: velCap = 1.0 m/s, accelCap = 90 m/s^2
    strips.push_back(runMotionStrip(gpu, runner, renderer, groom, adrCfg, makeFastHeadTurnMotion("head_turn"), stripDir, true));
    strips.push_back(runMotionStrip(gpu, runner, renderer, groom, adrCfg, makeRunStartStopMotion(), stripDir, true));
    strips.push_back(runMotionStrip(gpu, runner, renderer, groom, adrCfg, makeJumpLandingMotion(), stripDir, true));
    strips.push_back(runMotionStrip(gpu, runner, renderer, groom, adrCfg, makeGustMotion(), stripDir, true));

    // Also capture fast head turn with higher caps (V = 2.5 m/s, A = 180 m/s^2) so the lead can compare side by side.
    HairSimConfig looseCapCfg = adrCfg;
    looseCapCfg.velCap = 2.5f;
    looseCapCfg.accelCap = 180.f;
    strips.push_back(runMotionStrip(gpu, runner, renderer, groom, looseCapCfg, makeFastHeadTurnMotion("head_turn_cap25"), stripDir, true));

    out["strips"] = std::move(strips);
    return out;
}

namespace {
Skeleton loadSkeletonFromRig(const fs::path& rigPath) {
    cooked::RigFiles files;
    {
        cooked::Reader r(rigPath);
        cooked::rig(r, files);
        r.finish();
    }
    if (files.models.empty()) throw std::runtime_error("Cooked rig has no models: " + rigPath.string());
    const fs::path meshPath = rigPath.parent_path() / (files.models.front().hex() + ".mesh");
    cooked::Model mdl;
    {
        cooked::Reader r(meshPath);
        cooked::model(r, mdl);
        r.finish();
    }
    if (mdl.skeleton.empty()) throw std::runtime_error("Cooked rig model has empty skeleton: " + meshPath.string());
    return mdl.skeleton;
}

struct SkeletonRig {
    Skeleton skeleton;
    uint32_t headJoint = 0u;
    std::vector<Transform> localPose;
    std::vector<glm::mat4> modelJoints;
    std::vector<glm::mat4> skinJoints;
    glm::quat headParentBindQ{1.f, 0.f, 0.f, 0.f};
    glm::quat headBindLocalQ{1.f, 0.f, 0.f, 0.f};
    glm::vec3 headBindPos{0.f, kHeadBindY, 0.f};

    SkeletonRig(const Skeleton& skel, uint32_t rootJointIdx) : skeleton(skel), headJoint(rootJointIdx) {
        if (skeleton.empty()) throw std::invalid_argument("SkeletonRig requires a non-empty skeleton");
        if (headJoint >= skeleton.size()) throw std::out_of_range("Groom rootJoint exceeds skeleton size");
        localPose.resize(skeleton.size());
        modelJoints.resize(skeleton.size(), glm::mat4(1.f));
        skinJoints.resize(skeleton.size(), glm::mat4(1.f));
        for (size_t i = 0; i < skeleton.size(); ++i) localPose[i] = skeleton[i].rest;
        modelMatrices(skeleton, localPose, modelJoints);
        headBindPos = glm::vec3(modelJoints[headJoint][3]);
        headBindLocalQ = glm::normalize(skeleton[headJoint].rest.rotation);
        const uint32_t parent = skeleton[headJoint].parent;
        if (parent != UINT32_MAX) {
            glm::mat3 pm(modelJoints[parent]);
            for (int c = 0; c < 3; ++c) {
                float len = glm::length(pm[c]);
                if (len > 1e-6f) pm[c] /= len;
            }
            headParentBindQ = glm::normalize(glm::quat_cast(pm));
        }
        setHeadYaw(0.f);
    }

    void setHeadYaw(float yawRad) {
        for (size_t i = 0; i < skeleton.size(); ++i) localPose[i] = skeleton[i].rest;
        if (std::abs(yawRad) > 0.f) {
            const glm::quat qYaw = glm::angleAxis(yawRad, glm::vec3(0.f, 1.f, 0.f));
            localPose[headJoint].rotation = glm::normalize(glm::conjugate(headParentBindQ) * qYaw * headParentBindQ * headBindLocalQ);
        }
        modelMatrices(skeleton, localPose, modelJoints);
        for (size_t i = 0; i < skeleton.size(); ++i) {
            skinJoints[i] = modelJoints[i] * skeleton[i].inverseBind;
        }
    }

    SimPose pose(const glm::mat4& root, float seconds) const {
        return {root, skinJoints, modelJoints, 0u, seconds};
    }
};

struct RealMotionDef {
    std::string name;
    uint32_t totalTicks{};
    uint32_t motionEndTick{};
    uint32_t restTailStart{};
    int primaryAxis{}; // 0 = yaw, 2 = jump Y
    float camDist{};
    std::function<void(uint32_t tick, float dt, SkeletonRig& rig, glm::mat4& outRoot)> poseFn;
};

struct FastCapsule {
    glm::vec3 a{};
    glm::vec3 axis{0.f, 1.f, 0.f};
    float len{};
    float radiusA{};
    float k{};
    float kOverSqrt{};

    static FastCapsule fromWorld(const WorldCapsule& c) {
        FastCapsule fc;
        fc.a = c.a;
        fc.radiusA = c.radiusA;
        glm::vec3 ab = c.b - c.a;
        fc.len = glm::length(ab);
        if (fc.len > 1e-6f) {
            fc.axis = ab / fc.len;
            fc.k = std::clamp((c.radiusB - c.radiusA) / fc.len, -0.98f, 0.98f);
            fc.kOverSqrt = fc.k / std::sqrt(std::max(1e-6f, 1.f - fc.k * fc.k));
        }
        return fc;
    }

    float signedDist(glm::vec3 p) const {
        glm::vec3 center = a;
        float radius = radiusA;
        if (len > 1e-6f) {
            glm::vec3 ap = p - a;
            float z = glm::dot(ap, axis);
            glm::vec3 perp = ap - z * axis;
            float rho = glm::length(perp);
            float s = std::clamp(z + kOverSqrt * rho, 0.f, len);
            center = a + s * axis;
            radius = radiusA + k * s;
        }
        return glm::length(p - center) - radius;
    }
};

struct GuideGeomStats {
    float largestBendDeg{};
    float totalTurnDeg{};
    float minSegMm{};
    float maxSegMm{};
    float avgSegMm{};
    float totalLenMm{};
};

GuideGeomStats computeGuideGeomStats(const GroomAsset& groom, size_t gi) {
    const auto& g = groom.guides[gi];
    GuideGeomStats st{};
    st.minSegMm = 1e9f;
    glm::vec3 prevTan{0.f};
    bool hasPrev = false;
    uint32_t segCount = 0u;
    for (uint32_t k = 0u; k + 1u < g.pointCount; ++k) {
        glm::vec3 d = groom.guidePoints[g.firstPoint + k + 1u].restPosition -
                      groom.guidePoints[g.firstPoint + k].restPosition;
        float lenM = glm::length(d);
        float lenMm = lenM * 1000.f;
        st.minSegMm = std::min(st.minSegMm, lenMm);
        st.maxSegMm = std::max(st.maxSegMm, lenMm);
        st.totalLenMm += lenMm;
        ++segCount;
        if (lenM > 1e-7f) {
            glm::vec3 tan = d / lenM;
            if (hasPrev) {
                float c = std::clamp(glm::dot(prevTan, tan), -1.f, 1.f);
                float deg = glm::degrees(std::acos(c));
                st.largestBendDeg = std::max(st.largestBendDeg, deg);
                st.totalTurnDeg += deg;
            }
            prevTan = tan;
            hasPrev = true;
        }
    }
    if (segCount == 0u) st.minSegMm = 0.f;
    st.avgSegMm = segCount > 0u ? (st.totalLenMm / static_cast<float>(segCount)) : 0.f;
    return st;
}

std::vector<glm::vec4> buildNudgedGuidePositions(const GroomAsset& groom, float nudgeMm) {
    std::vector<glm::vec4> out(groom.guidePoints.size());
    std::mt19937 rng(20261218u);
    std::uniform_real_distribution<float> uZ(-1.f, 1.f);
    std::uniform_real_distribution<float> uPhi(0.f, kTwoPi);
    const float nudgeM = nudgeMm * 1e-3f;
    for (size_t i = 0; i < groom.guidePoints.size(); ++i) {
        const auto& gp = groom.guidePoints[i];
        glm::vec3 p = gp.restPosition;
        if (nudgeM > 0.f && gp.invMass > 0.f) {
            float z = uZ(rng);
            float phi = uPhi(rng);
            float r = std::sqrt(std::max(0.f, 1.f - z * z));
            p += glm::vec3(r * std::cos(phi), r * std::sin(phi), z) * nudgeM;
        }
        out[i] = {p, gp.invMass};
    }
    return out;
}

nlohmann::json runRealMotionStrip(Gpu& gpu, BenchCmd& runner, BenchStrandRenderer& renderer,
                                  const GroomAsset& groom, const Skeleton& skeleton, HairSimConfig cfg,
                                  const RealMotionDef& motion, const fs::path& outDir, bool captureImages) {
    constexpr float dt = 1.f / 60.f;
    HairSimGpu sim(gpu, groom, cfg);
    SkeletonRig rig(skeleton, groom.rootJoint);
    StripWind wind;
    FixedStepDriver driver;

    std::vector<uint32_t> looseTailTips, looseWispTips, looseFreeTips;
    for (uint32_t gi = 0; gi < groom.guides.size(); ++gi) {
        const auto& gd = groom.guides[gi];
        uint32_t tip = gd.firstPoint + gd.pointCount - 1u;
        if (gd.flags & groomBrushTail) looseTailTips.push_back(tip);
        else if (gd.flags & groomHeroWisp) looseWispTips.push_back(tip);
        else if ((gd.flags & groomPinnedAtTie) == 0u) looseFreeTips.push_back(tip);
    }

    Buffer guideReadback, faultReadback, renderReadback;
    guideReadback.create(gpu, sim.guidePositions().bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
    faultReadback.create(gpu, sim.guideFaults().bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
    renderReadback.create(gpu, sim.renderPositions().bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);

    const uint32_t cellW = renderer.w;
    const uint32_t cellH = renderer.h;
    const uint32_t sampledFrames = (motion.totalTicks + 1u) / 2u;
    const uint32_t cols = sampledFrames <= 72u ? 9u : 12u;
    const uint32_t rows = (sampledFrames + cols - 1u) / cols;

    std::array<std::vector<uint8_t>, 2> sheets, diffSheets, prevFrameImg;
    if (captureImages) {
        for (int v = 0; v < 2; ++v) {
            sheets[v].assign(size_t(cols * cellW) * (rows * cellH) * 4u, 20u);
            diffSheets[v].assign(size_t(cols * cellW) * (rows * cellH) * 4u, 0u);
            for (size_t i = 3; i < diffSheets[v].size(); i += 4) diffSheets[v][i] = 255u;
        }
    }

    float maxTailTrailMm = 0.f, maxWispTrailMm = 0.f, maxFreeTrailMm = 0.f;
    float maxEdgeStrain = 0.f, maxTieErrorMm = 0.f, maxTieLastStrain = 0.f, maxPenMm = 0.f;
    float minGuideClearMm = 1e9f;
    float finalRestMaxMm = 0.f;
    uint32_t nonFiniteCount = 0u;
    uint64_t guideFaultTicks = 0u;
    std::set<uint32_t> faultedGuides;
    uint64_t colliderHitPointTicks = 0u;
    uint64_t near2mmPointTicks = 0u;
    uint32_t restColliderHitPoints = 0u;
    std::set<uint32_t> uniqueHitPoints, uniqueNear2mmPoints;

    // Drawn (render) strand body-contact counters across all 50,000 strands.
    uint64_t strandHitPointTicks = 0u;
    uint64_t strandNear2mmPointTicks = 0u;
    float strandMaxPenMm = 0.f;
    float strandMinClearMm = 1e9f;
    uint64_t strandRootHitPointTicks = 0u;
    float strandRootMaxPenMm = 0.f;
    std::vector<uint8_t> strandPtEverHit(groom.strandPoints.size(), 0u);

    uint32_t initRestDiffMaxPx = 0u;
    uint32_t restDiffMaxPx = 0u;
    double restDiffSumPx = 0.0;
    uint64_t restDiffSamples = 0u;
    uint32_t lastTickAbove05mm = motion.motionEndTick;
    uint32_t lastTickAbove20mm = motion.motionEndTick;

    std::vector<WorldCapsule> wCaps;
    std::vector<FastCapsule> fastCaps;
    std::vector<OpaqueVert> opVerts;

    for (uint32_t tick = 0u; tick < motion.totalTicks; ++tick) {
        glm::mat4 root{1.f};
        motion.poseFn(tick, dt, rig, root);
        SimPose pose = rig.pose(root, static_cast<float>(tick) * dt);
        driver.stepTick(pose, wind, sim);

        auto cmd = runner.begin();
        sim.recordSolve(cmd);
        sim.recordDisplay(cmd, 1.0f);
        VkBufferCopy cpGuide{0, 0, sim.guidePositions().bytes};
        vkCmdCopyBuffer(cmd, sim.guidePositions().handle, guideReadback.handle, 1, &cpGuide);
        VkBufferCopy cpFault{0, 0, sim.guideFaults().bytes};
        vkCmdCopyBuffer(cmd, sim.guideFaults().handle, faultReadback.handle, 1, &cpFault);
        VkBufferCopy cpRender{0, 0, sim.renderPositions().bytes};
        vkCmdCopyBuffer(cmd, sim.renderPositions().handle, renderReadback.handle, 1, &cpRender);
        runner.finish(motion.name + " tick " + std::to_string(tick));

        evaluateColliders(groom.colliders, pose.skinJoints, pose.root, wCaps, tick == 0u, 0u);
        const glm::mat4 headW = sim.headTransform();
        const glm::mat4 invHead = glm::inverse(headW);
        fastCaps.clear();
        fastCaps.reserve(wCaps.size());
        for (const auto& wc : wCaps) {
            if ((wc.layers & colliderHair) == 0u) continue;
            WorldCapsule hc = wc;
            hc.a = glm::vec3(invHead * glm::vec4(wc.a, 1.f));
            hc.b = glm::vec3(invHead * glm::vec4(wc.b, 1.f));
            fastCaps.push_back(FastCapsule::fromWorld(hc));
        }

        const auto* faults = static_cast<const uint32_t*>(faultReadback.read());
        for (uint32_t gi = 0u; gi < groom.guides.size(); ++gi) {
            if (faults[gi] != 0u) {
                ++guideFaultTicks;
                faultedGuides.insert(gi);
            }
        }

        const auto* pos = static_cast<const glm::vec4*>(guideReadback.read());
        float tickMaxDrift = 0.f;
        for (uint32_t gi = 0; gi < groom.guides.size(); ++gi) {
            const auto& gd = groom.guides[gi];
            for (uint32_t k = 0; k < gd.pointCount; ++k) {
                uint32_t pt = gd.firstPoint + k;
                glm::vec3 p = glm::vec3(pos[pt]);
                if (!std::isfinite(p.x + p.y + p.z)) ++nonFiniteCount;
                float drift = glm::distance(p, groom.guidePoints[pt].restPosition);
                tickMaxDrift = std::max(tickMaxDrift, drift);
                if (k + 1u < gd.pointCount) {
                    float lRest = groom.guidePoints[pt].restLength;
                    float lNow = glm::length(glm::vec3(pos[pt + 1u]) - p);
                    float strain = std::abs(lNow - lRest) / std::max(1e-5f, lRest);
                    maxEdgeStrain = std::max(maxEdgeStrain, strain);
                    if ((gd.flags & groomPinnedAtTie) && k + 2u == gd.pointCount) {
                        maxTieLastStrain = std::max(maxTieLastStrain, strain);
                    }
                }
                if (groom.guidePoints[pt].invMass > 0.f) {
                    float minD = 1e9f;
                    for (const auto& fc : fastCaps) minD = std::min(minD, fc.signedDist(p));
                    if (minD < 1e8f) {
                        minGuideClearMm = std::min(minGuideClearMm, minD * 1000.f);
                        if (minD <= 0.002f) {
                            ++near2mmPointTicks;
                            uniqueNear2mmPoints.insert(pt);
                        }
                        if (minD < -1e-6f) {
                            maxPenMm = std::max(maxPenMm, -minD * 1000.f);
                            ++colliderHitPointTicks;
                            uniqueHitPoints.insert(pt);
                            if (tick == 0u) ++restColliderHitPoints;
                        }
                    }
                }
            }
            if (gd.flags & groomPinnedAtTie) {
                uint32_t tip = gd.firstPoint + gd.pointCount - 1u;
                maxTieErrorMm = std::max(maxTieErrorMm, glm::distance(glm::vec3(pos[tip]), groom.guidePoints[tip].restPosition) * 1000.f);
            }
        }

        // Test all 50,000 drawn render strands against the hair capsules on every tick.
        const auto* rPos = static_cast<const glm::vec4*>(renderReadback.read());
        for (size_t si = 0; si < groom.strands.size(); ++si) {
            const auto& rs = groom.strands[si];
            for (uint32_t k = 0; k < rs.pointCount; ++k) {
                const uint32_t pt = rs.firstPoint + k;
                const glm::vec3 p = glm::vec3(rPos[pt]);
                float minD = 1e9f;
                for (const auto& fc : fastCaps) minD = std::min(minD, fc.signedDist(p));
                if (minD >= 1e8f) continue;
                if (k == 0u) {
                    if (minD < -1e-6f) {
                        ++strandRootHitPointTicks;
                        strandRootMaxPenMm = std::max(strandRootMaxPenMm, -minD * 1000.f);
                    }
                } else {
                    strandMinClearMm = std::min(strandMinClearMm, minD * 1000.f);
                    if (minD <= 0.002f) ++strandNear2mmPointTicks;
                    if (minD < -1e-6f) {
                        ++strandHitPointTicks;
                        strandPtEverHit[pt] = 1u;
                        strandMaxPenMm = std::max(strandMaxPenMm, -minD * 1000.f);
                    }
                }
            }
        }

        if (tick >= motion.motionEndTick) {
            if (tickMaxDrift > 5e-4f) lastTickAbove05mm = tick;
            if (tickMaxDrift > 2e-3f) lastTickAbove20mm = tick;
        }
        if (tick + 1u == motion.totalTicks) finalRestMaxMm = tickMaxDrift * 1000.f;

        auto accumLoose = [&](const std::vector<uint32_t>& tips, float& maxMm) {
            for (uint32_t tip : tips) {
                float dMm = glm::distance(glm::vec3(pos[tip]), groom.guidePoints[tip].restPosition) * 1000.f;
                maxMm = std::max(maxMm, dMm);
            }
        };
        accumLoose(looseTailTips, maxTailTrailMm);
        accumLoose(looseWispTips, maxWispTrailMm);
        accumLoose(looseFreeTips, maxFreeTrailMm);

        if (captureImages) {
            tessellateBodyCapsulesHeadLocal(wCaps, headW, opVerts);
            const float focusY = (motion.primaryAxis == 2) ? (rig.headBindPos.y + 0.22f) : (rig.headBindPos.y + 0.04f);

            Camera cams[2];
            cams[0].eye = {motion.camDist, focusY + 0.02f, rig.headBindPos.z + 0.02f};
            cams[0].verticalFov = 36.f;
            cams[0].aimAt({0.f, focusY, rig.headBindPos.z - 0.02f});
            cams[1].eye = {0.f, focusY + 0.03f, rig.headBindPos.z - motion.camDist};
            cams[1].verticalFov = 36.f;
            cams[1].aimAt({0.f, focusY, rig.headBindPos.z});

            for (int v = 0; v < 2; ++v) {
                auto img = renderer.renderFrame(runner, sim.renderPositions(), sim.strandCount(), sim.pointsPerStrand(),
                                                opVerts, cams[v], headW, motion.name + (v == 0 ? " side" : " behind"));
                std::vector<uint8_t> diffImg(img.size(), 0u);
                for (size_t i = 3; i < diffImg.size(); i += 4) diffImg[i] = 255u;
                if (!prevFrameImg[v].empty()) {
                    for (size_t i = 0; i < img.size(); i += 4) {
                        for (int c = 0; c < 3; ++c) {
                            uint32_t d = static_cast<uint32_t>(std::abs(int(img[i + c]) - int(prevFrameImg[v][i + c])));
                            if (tick >= 1u && tick <= 5u) initRestDiffMaxPx = std::max(initRestDiffMaxPx, d);
                            if (tick >= motion.restTailStart) {
                                restDiffMaxPx = std::max(restDiffMaxPx, d);
                                restDiffSumPx += static_cast<double>(d);
                                ++restDiffSamples;
                            }
                            diffImg[i + c] = static_cast<uint8_t>(std::min(255u, d * 8u));
                        }
                    }
                }
                prevFrameImg[v] = img;

                if ((tick % 2u) == 0u) {
                    const uint32_t cellIdx = tick / 2u;
                    const uint32_t cx = (cellIdx % cols) * cellW;
                    const uint32_t cy = (cellIdx / cols) * cellH;
                    const uint32_t sheetW = cols * cellW;
                    const uint32_t sheetH = rows * cellH;
                    for (uint32_t y = 0; y < cellH; ++y) {
                        std::memcpy(&sheets[v][(size_t(cy + y) * sheetW + cx) * 4u],
                                    &img[size_t(y) * cellW * 4u], cellW * 4u);
                        std::memcpy(&diffSheets[v][(size_t(cy + y) * sheetW + cx) * 4u],
                                    &diffImg[size_t(y) * cellW * 4u], cellW * 4u);
                    }
                    char buf[16];
                    std::snprintf(buf, sizeof(buf), "F%03u", tick);
                    drawBitmapLabel(sheets[v], sheetW, sheetH, cx + 4u, cy + 4u, buf);
                    drawBitmapLabel(diffSheets[v], sheetW, sheetH, cx + 4u, cy + 4u, buf);
                }
            }
        }
    }

    const uint64_t strandUniqueHitPts = static_cast<uint64_t>(
        std::count(strandPtEverHit.begin(), strandPtEverHit.end(), uint8_t{1}));
    const float settleWindowS = static_cast<float>(motion.totalTicks - 1u - motion.motionEndTick) * dt;
    const float settle05s = static_cast<float>(lastTickAbove05mm - motion.motionEndTick) * dt;
    const float settle20s = static_cast<float>(lastTickAbove20mm - motion.motionEndTick) * dt;
    const bool settled05 = (lastTickAbove05mm + 1u < motion.totalTicks) && (finalRestMaxMm < 0.5f);
    const double restDiffMeanPx = restDiffSamples > 0u ? (restDiffSumPx / static_cast<double>(restDiffSamples)) : 0.0;
    const float maxTrailMm = std::max({maxTailTrailMm, maxWispTrailMm, maxFreeTrailMm});

    const bool motionPassed =
        (maxTrailMm > 5.0f) &&
        (guideFaultTicks == 0u) &&
        (nonFiniteCount == 0u) &&
        (maxEdgeStrain < 1e-3f) &&
        (maxTieErrorMm < 0.01f) &&
        (maxTieLastStrain < 1e-3f) &&
        (colliderHitPointTicks == 0u) &&
        (maxPenMm < 0.2f) &&
        settled05;

    if (captureImages) {
        const uint32_t sheetW = cols * cellW;
        const uint32_t sheetH = rows * cellH;
        const char* cameraViews[2]{"side", "behind"};
        for (int v = 0; v < 2; ++v) {
            savePng(outDir / (motion.name + "_" + cameraViews[v] + ".png"), sheetW, sheetH, sheets[v].data());
            savePng(outDir / (motion.name + "_" + cameraViews[v] + "_diff8x.png"), sheetW, sheetH, diffSheets[v].data());
        }
    }

    std::cout << "  [" << motion.name << "] " << (motionPassed ? "PASS" : "FAIL")
              << " maxTrail=" << std::fixed << std::setprecision(1) << maxTrailMm
              << " mm (tail=" << maxTailTrailMm << " wisp=" << maxWispTrailMm << " free=" << maxFreeTrailMm << ")"
              << " settle(<0.5mm)=" << std::setprecision(2) << settle05s << "s/" << settleWindowS << "s"
              << " (settled=" << (settled05 ? "yes" : "NO") << ")"
              << " faults=" << guideFaultTicks << " (guides=" << faultedGuides.size() << ")"
              << " strain=" << std::setprecision(5) << maxEdgeStrain
              << " guideInside=" << colliderHitPointTicks << " (maxPen=" << std::setprecision(3) << maxPenMm << "mm)"
              << " guideNear2mm=" << near2mmPointTicks << " (unique=" << uniqueNear2mmPoints.size()
              << ", minClr=" << minGuideClearMm << "mm)"
              << " strandInside=" << strandHitPointTicks << " (unique=" << strandUniqueHitPts
              << ", maxPen=" << strandMaxPenMm << "mm, rootMaxPen=" << strandRootMaxPenMm << "mm)"
              << " tieErr=" << maxTieErrorMm << "mm"
              << " restEnd=" << finalRestMaxMm << "mm\n";

    return {
        {"motion", motion.name},
        {"passed", motionPassed},
        {"max_tip_trail_mm", maxTrailMm},
        {"brush_tail_max_mm", maxTailTrailMm},
        {"wisp_max_mm", maxWispTrailMm},
        {"free_max_mm", maxFreeTrailMm},
        {"settle_window_s", settleWindowS},
        {"settle_05mm_s", settle05s},
        {"settle_20mm_s", settle20s},
        {"settled_05mm", settled05},
        {"guide_fault_ticks", guideFaultTicks},
        {"guide_fault_unique_guides", faultedGuides.size()},
        {"readback_non_finite", nonFiniteCount},
        {"max_edge_strain", maxEdgeStrain},
        {"max_tie_error_mm", maxTieErrorMm},
        {"max_tie_last_edge_strain", maxTieLastStrain},
        {"collider_hit_point_ticks", colliderHitPointTicks},
        {"unique_points_entering_collider", uniqueHitPoints.size()},
        {"rest_collider_hit_points", restColliderHitPoints},
        {"max_penetration_mm", maxPenMm},
        {"near_contact_2mm_point_ticks", near2mmPointTicks},
        {"unique_near_contact_2mm_points", uniqueNear2mmPoints.size()},
        {"min_guide_capsule_clearance_mm", minGuideClearMm < 1e8f ? minGuideClearMm : 0.f},
        {"render_strand_hit_point_ticks", strandHitPointTicks},
        {"render_strand_unique_hit_points", strandUniqueHitPts},
        {"render_strand_max_pen_mm", strandMaxPenMm},
        {"render_strand_near_2mm_point_ticks", strandNear2mmPointTicks},
        {"render_strand_min_clearance_mm", strandMinClearMm < 1e8f ? strandMinClearMm : 0.f},
        {"render_strand_root_hit_point_ticks", strandRootHitPointTicks},
        {"render_strand_root_max_pen_mm", strandRootMaxPenMm},
        {"rest_return_max_mm", finalRestMaxMm},
        {"init_rest_diff_max_px", initRestDiffMaxPx},
        {"rest_diff_max_px", restDiffMaxPx},
        {"rest_diff_mean_px", restDiffMeanPx},
    };
}

// Contact-proof run: push the neck hair capsule (first hair capsule not bound to root_joint,
// else root_joint) 30 mm backward (-Z in bind world space) into the hanging brush tail & nape
// hair without burying any pinned roots, then run HairSimGpu for 60 ticks to prove capsule
// collision actively fires and pushes every free-tip point cleanly outside.
nlohmann::json runPushedCapsuleContactProof(Gpu& gpu, BenchCmd& runner, const GroomAsset& groom,
                                            const Skeleton& skeleton) {
    GroomAsset pushed = groom;
    int pushedIdx = -1;
    for (size_t ci = 0; ci < pushed.colliders.size(); ++ci) {
        if ((pushed.colliders[ci].layers & colliderHair) != 0u &&
            pushed.colliders[ci].joint != pushed.rootJoint) {
            pushedIdx = static_cast<int>(ci);
            break;
        }
    }
    if (pushedIdx < 0) {
        for (size_t ci = 0; ci < pushed.colliders.size(); ++ci) {
            if ((pushed.colliders[ci].layers & colliderHair) != 0u) {
                pushedIdx = static_cast<int>(ci);
                break;
            }
        }
    }
    if (pushedIdx < 0) throw std::runtime_error("Contact proof: no hair capsule available");
    constexpr float kPushM = 0.030f; // 30 mm backward (-Z) into the hanging tail/nape hair
    pushed.colliders[static_cast<size_t>(pushedIdx)].a.z -= kPushM;
    pushed.colliders[static_cast<size_t>(pushedIdx)].b.z -= kPushM;

    constexpr float dt = 1.f / 60.f;
    constexpr uint32_t kTicks = 60u;
    HairSimGpu sim(gpu, pushed);
    SkeletonRig rig(skeleton, pushed.rootJoint);
    StripWind wind;
    FixedStepDriver driver;

    // Evaluate pushed capsules in head-local space at bind pose.
    const SimPose bindPose = rig.pose(glm::mat4(1.f), 0.f);
    std::vector<WorldCapsule> wCaps;
    evaluateColliders(pushed.colliders, bindPose.skinJoints, bindPose.root, wCaps, true, 0u);
    const glm::mat4 invHead = glm::inverse(bindPose.root * bindPose.modelJoints[pushed.rootJoint]);
    std::vector<FastCapsule> fastCaps;
    for (const auto& wc : wCaps) {
        if ((wc.layers & colliderHair) == 0u) continue;
        WorldCapsule hc = wc;
        hc.a = glm::vec3(invHead * glm::vec4(wc.a, 1.f));
        hc.b = glm::vec3(invHead * glm::vec4(wc.b, 1.f));
        fastCaps.push_back(FastCapsule::fromWorld(hc));
    }

    uint32_t freeInitInside = 0u, pinnedInitInside = 0u;
    float freeInitMaxPenMm = 0.f, pinnedInitMaxPenMm = 0.f;
    for (size_t gi = 0; gi < pushed.guides.size(); ++gi) {
        const auto& g = pushed.guides[gi];
        const bool isPinned = (g.flags & groomPinnedAtTie) != 0u;
        for (uint32_t k = 0; k < g.pointCount; ++k) {
            const uint32_t pt = g.firstPoint + k;
            if (pushed.guidePoints[pt].invMass <= 0.f) continue;
            float minD = 1e9f;
            for (const auto& fc : fastCaps) minD = std::min(minD, fc.signedDist(pushed.guidePoints[pt].restPosition));
            if (minD < -1e-6f) {
                float penMm = -minD * 1000.f;
                if (isPinned) {
                    ++pinnedInitInside;
                    pinnedInitMaxPenMm = std::max(pinnedInitMaxPenMm, penMm);
                } else {
                    ++freeInitInside;
                    freeInitMaxPenMm = std::max(freeInitMaxPenMm, penMm);
                }
            }
        }
    }

    driver.stepTick(bindPose, wind, sim);
    {
        auto cmd = runner.begin();
        sim.recordSolve(cmd);
        runner.finish("contact proof reset");
    }

    Buffer guideRb, faultRb;
    guideRb.create(gpu, sim.guidePositions().bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
    faultRb.create(gpu, sim.guideFaults().bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);

    uint64_t freePostInsideTicks = 0u, freeNear2mmTicks = 0u, faultTicks = 0u;
    float freePostMaxPenMm = 0.f, freeMaxDispMm = 0.f;
    for (uint32_t tick = 1u; tick <= kTicks; ++tick) {
        driver.stepTick(rig.pose(glm::mat4(1.f), static_cast<float>(tick) * dt), wind, sim);
        auto cmd = runner.begin();
        sim.recordSolve(cmd);
        VkBufferCopy cpG{0, 0, sim.guidePositions().bytes};
        vkCmdCopyBuffer(cmd, sim.guidePositions().handle, guideRb.handle, 1, &cpG);
        VkBufferCopy cpF{0, 0, sim.guideFaults().bytes};
        vkCmdCopyBuffer(cmd, sim.guideFaults().handle, faultRb.handle, 1, &cpF);
        runner.finish("contact proof tick " + std::to_string(tick));

        const auto* faults = static_cast<const uint32_t*>(faultRb.read());
        for (uint32_t gi = 0u; gi < pushed.guides.size(); ++gi) {
            if (faults[gi] != 0u) ++faultTicks;
        }
        const auto* pos = static_cast<const glm::vec4*>(guideRb.read());
        for (size_t gi = 0; gi < pushed.guides.size(); ++gi) {
            const auto& g = pushed.guides[gi];
            if ((g.flags & groomPinnedAtTie) != 0u) continue;
            for (uint32_t k = 0; k < g.pointCount; ++k) {
                const uint32_t pt = g.firstPoint + k;
                if (pushed.guidePoints[pt].invMass <= 0.f) continue;
                glm::vec3 p = glm::vec3(pos[pt]);
                freeMaxDispMm = std::max(freeMaxDispMm, glm::distance(p, pushed.guidePoints[pt].restPosition) * 1000.f);
                float minD = 1e9f;
                for (const auto& fc : fastCaps) minD = std::min(minD, fc.signedDist(p));
                if (minD <= 0.002f) ++freeNear2mmTicks;
                if (minD < -1e-6f) {
                    ++freePostInsideTicks;
                    freePostMaxPenMm = std::max(freePostMaxPenMm, -minD * 1000.f);
                }
            }
        }
    }

    const bool passed = (freeInitInside > 0u) && (freePostInsideTicks == 0u) &&
                        (freePostMaxPenMm < 0.2f) && (freeNear2mmTicks > 0u) &&
                        (freeMaxDispMm > 5.0f) && (faultTicks == 0u);
    std::cout << "Contact proof (+30mm pushed capsule #" << pushedIdx << "): " << (passed ? "PASS" : "FAIL")
              << " freeInitInside=" << freeInitInside << " (maxPen=" << std::fixed << std::setprecision(2)
              << freeInitMaxPenMm << "mm, pinnedInitInside=" << pinnedInitInside << ")"
              << " -> postSolveInside=" << freePostInsideTicks << " (maxPen=" << std::setprecision(3)
              << freePostMaxPenMm << "mm), near2mm=" << freeNear2mmTicks
              << ", maxDisp=" << std::setprecision(2) << freeMaxDispMm << "mm, faults=" << faultTicks << "\n";
    return {
        {"passed", passed},
        {"pushed_capsule_index", pushedIdx},
        {"push_mm", 30.0},
        {"ticks", kTicks},
        {"free_initial_inside_points", freeInitInside},
        {"free_initial_max_pen_mm", freeInitMaxPenMm},
        {"pinned_initial_inside_points", pinnedInitInside},
        {"pinned_initial_max_pen_mm", pinnedInitMaxPenMm},
        {"free_post_solve_inside_point_ticks", freePostInsideTicks},
        {"free_post_solve_max_pen_mm", freePostMaxPenMm},
        {"free_near_2mm_point_ticks", freeNear2mmTicks},
        {"free_max_displacement_mm", freeMaxDispMm},
        {"guide_fault_ticks", faultTicks},
    };
}
} // namespace

nlohmann::json runRealGroomCheckSuite(Gpu& gpu, const BenchOptions& opt) {
    std::cout << "\n=== Cooked Groom Check (10s Rest CPU/GPU, Head-Turn & Jump Strips, Contact Proof, Timings) ===\n";
    if (opt.groomPath.empty()) throw std::invalid_argument("--only check-groom requires --groom <path.groom>");
    if (opt.restTicks < 600u) {
        throw std::invalid_argument("--rest-ticks must be >= 600 for check-groom (shorter rest runs hide instability)");
    }
    if (!opt.restOnly && opt.frames < 10u) {
        throw std::invalid_argument("--frames must be >= 10 for check-groom (use --rest-only for rest-only checks)");
    }

    GroomAsset groom;
    {
        cooked::Reader r(opt.groomPath);
        cooked::groom(r, groom);
        r.finish();
    }
    const uint64_t groomBytes = fs::file_size(opt.groomPath);

    fs::path rigPath = opt.rigPath;
    if (rigPath.empty()) {
        fs::path candidate = opt.groomPath;
        candidate.replace_extension(".rig");
        if (fs::is_regular_file(candidate)) rigPath = candidate;
    }
    if (rigPath.empty() || !fs::is_regular_file(rigPath)) {
        throw std::runtime_error("Missing cooked rig for --only check-groom (pass --rig <path.rig>)");
    }
    const Skeleton skeleton = loadSkeletonFromRig(rigPath);
    if (skeletonCompatibilityKey(skeleton) != groom.skeletonKey) {
        throw std::runtime_error("Groom skeletonKey does not match rig skeleton: " + rigPath.filename().string());
    }

    fs::create_directories(opt.outDir);
    std::cout << "Loaded " << opt.groomPath.filename().string() << " (" << groomBytes << " B): "
              << groom.guides.size() << " guides x " << (groom.guides.empty() ? 0u : groom.guides[0].pointCount)
              << ", " << groom.strands.size() << " strands x " << (groom.strands.empty() ? 0u : groom.strands[0].pointCount)
              << ", " << groom.colliders.size() << " hair colliders, "
              << (groom.proxyOpaque.indices.size() / 3) << " opaque + "
              << (groom.proxyMasked.indices.size() / 3) << " masked proxy tris"
              << (opt.nudgeMm > 0.f ? (" [tick-0 nudge=" + std::to_string(opt.nudgeMm) + " mm]") : "") << "\n";

    BenchCmd runner(gpu);
    nlohmann::json out{
        {"groom_file", opt.groomPath.filename().string()},
        {"rig_file", rigPath.filename().string()},
        {"groom_bytes", groomBytes},
        {"guides", groom.guides.size()},
        {"strands", groom.strands.size()},
        {"hair_colliders", groom.colliders.size()},
        {"proxy_opaque_tris", groom.proxyOpaque.indices.size() / 3},
        {"proxy_masked_tris", groom.proxyMasked.indices.size() / 3},
        {"nudge_mm", opt.nudgeMm},
    };

    const uint32_t restTicks = opt.restTicks;
    const uint32_t tailStartTick = opt.nudgeMm > 0.f ? (restTicks / 2u + 1u) : 1u;
    const auto nudgedInit = buildNudgedGuidePositions(groom, opt.nudgeMm);
    std::vector<std::string> failures;

    auto writeFailingFile = [&](const std::string& filename, const std::vector<float>& gMaxAll,
                                const std::vector<float>& gMaxTail, const std::vector<float>& gEnd,
                                const std::vector<float>& gLast60, const std::vector<uint32_t>& gFaults) {
        nlohmann::json list = nlohmann::json::array();
        std::vector<size_t> failingIds;
        for (size_t gi = 0; gi < groom.guides.size(); ++gi) {
            if (gMaxTail[gi] > 0.05f || gLast60[gi] > 0.001f || gFaults[gi] > 0u) failingIds.push_back(gi);
        }
        std::sort(failingIds.begin(), failingIds.end(), [&](size_t a, size_t b) {
            if (gMaxTail[a] != gMaxTail[b]) return gMaxTail[a] > gMaxTail[b];
            return a < b;
        });
        for (size_t gi : failingIds) {
            const auto& g = groom.guides[gi];
            const auto geom = computeGuideGeomStats(groom, gi);
            list.push_back({
                {"guide_id", gi},
                {"clump_id", g.clumpId},
                {"flags", g.flags},
                {"max_drift_mm", gMaxAll[gi]},
                {"max_drift_tail_mm", gMaxTail[gi]},
                {"end_drift_mm", gEnd[gi]},
                {"last60_step_mm", gLast60[gi]},
                {"fault_ticks", gFaults[gi]},
                {"largest_bend_deg", geom.largestBendDeg},
                {"total_turn_deg", geom.totalTurnDeg},
                {"min_seg_mm", geom.minSegMm},
                {"max_seg_mm", geom.maxSegMm},
                {"avg_seg_mm", geom.avgSegMm},
                {"total_len_mm", geom.totalLenMm},
            });
        }
        std::ofstream f(opt.outDir / filename);
        f << list.dump(2) << '\n';
        return failingIds;
    };

    // 1. Check 3: 10-second rest holds (600 ticks at 60 Hz) on CPU reference and GPU paths (every tick inspected on both).
    {
        constexpr float dt = 1.f / 60.f;
        HairSimCpu cpu(groom);
        SkeletonRig rig(skeleton, groom.rootJoint);
        StripWind wind;
        FixedStepDriver driver;
        driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, cpu);
        if (opt.nudgeMm > 0.f) {
            for (uint32_t pt = 0u; pt < groom.guidePoints.size(); ++pt) {
                if (groom.guidePoints[pt].invMass > 0.f) cpu.poisonGuidePoint(pt, glm::vec3(nudgedInit[pt]));
            }
        }

        float maxDriftAllMm = 0.f, maxDriftTailMm = 0.f, maxStepLast60Mm = 0.f;
        uint32_t cpuNonFinite = 0u;
        uint64_t cpuFaultTicks = 0u;
        std::vector<float> gMaxAll(groom.guides.size(), 0.f), gMaxTail(groom.guides.size(), 0.f);
        std::vector<float> gEnd(groom.guides.size(), 0.f), gLast60(groom.guides.size(), 0.f);
        std::vector<uint32_t> gFaults(groom.guides.size(), 0u);
        std::vector<glm::vec4> prevPts(cpu.guidePositions().begin(), cpu.guidePositions().end());

        for (uint32_t tick = 1u; tick <= restTicks; ++tick) {
            driver.stepTick(rig.pose(glm::mat4(1.f), static_cast<float>(tick) * dt), wind, cpu);
            const auto faults = cpu.guideFaults();
            for (size_t gi = 0; gi < groom.guides.size(); ++gi) {
                if (faults[gi] != 0u) {
                    ++cpuFaultTicks;
                    ++gFaults[gi];
                }
            }
            const auto cur = cpu.guidePositions();
            for (size_t gi = 0; gi < groom.guides.size(); ++gi) {
                const auto& g = groom.guides[gi];
                float gCurMax = 0.f, gStepMax = 0.f;
                for (uint32_t k = 0; k < g.pointCount; ++k) {
                    const uint32_t i = g.firstPoint + k;
                    glm::vec3 p = glm::vec3(cur[i]);
                    if (!std::isfinite(p.x + p.y + p.z)) ++cpuNonFinite;
                    float dMm = glm::distance(p, groom.guidePoints[i].restPosition) * 1000.f;
                    gCurMax = std::max(gCurMax, dMm);
                    maxDriftAllMm = std::max(maxDriftAllMm, dMm);
                    if (tick >= tailStartTick) maxDriftTailMm = std::max(maxDriftTailMm, dMm);
                    if (tick > restTicks - 60u) {
                        float stepMm = glm::distance(p, glm::vec3(prevPts[i])) * 1000.f;
                        gStepMax = std::max(gStepMax, stepMm);
                        maxStepLast60Mm = std::max(maxStepLast60Mm, stepMm);
                    }
                }
                gMaxAll[gi] = std::max(gMaxAll[gi], gCurMax);
                if (tick >= tailStartTick) gMaxTail[gi] = std::max(gMaxTail[gi], gCurMax);
                if (tick > restTicks - 60u) gLast60[gi] = std::max(gLast60[gi], gStepMax);
                if (tick == restTicks) gEnd[gi] = gCurMax;
            }
            prevPts.assign(cur.begin(), cur.end());
        }

        auto failingIds = writeFailingFile("rest_failing_guides_cpu.json", gMaxAll, gMaxTail, gEnd, gLast60, gFaults);
        const uint32_t over005 = static_cast<uint32_t>(
            std::count_if(gMaxTail.begin(), gMaxTail.end(), [](float d) { return d > 0.05f; }));
        const uint32_t over050 = static_cast<uint32_t>(
            std::count_if(gMaxTail.begin(), gMaxTail.end(), [](float d) { return d > 0.50f; }));
        const bool cpuPassed = (maxDriftTailMm < 0.05f) && (maxStepLast60Mm < 0.001f) &&
                               (cpuFaultTicks == 0u) && (cpu.totalFaultsDetected() == 0u) &&
                               (cpuNonFinite == 0u) && failingIds.empty();
        if (!cpuPassed) failures.push_back("cpu_rest");

        std::cout << "CPU " << restTicks << "-tick rest: " << (cpuPassed ? "PASS" : "FAIL")
                  << " maxDrift=" << std::fixed << std::setprecision(6) << maxDriftTailMm
                  << " mm (threshold <0.05), last60Step=" << maxStepLast60Mm
                  << " mm (threshold <0.001), guideFaults=" << cpuFaultTicks
                  << " (total=" << cpu.totalFaultsDetected() << "), failingGuides=" << failingIds.size()
                  << " (wrote rest_failing_guides_cpu.json)\n";
        out["cpu_rest"] = {
            {"passed", cpuPassed},
            {"ticks", restTicks},
            {"ticks_inspected", restTicks},
            {"max_drift_all_mm", maxDriftAllMm},
            {"max_drift_mm", maxDriftTailMm},
            {"max_step_last60_mm", maxStepLast60Mm},
            {"guide_fault_ticks", cpuFaultTicks},
            {"total_faults_detected", cpu.totalFaultsDetected()},
            {"readback_non_finite", cpuNonFinite},
            {"guides_over_0_05mm", over005},
            {"guides_over_0_50mm", over050},
            {"failing_guide_count", failingIds.size()},
            {"failing_guides_file", "rest_failing_guides_cpu.json"},
        };
    }

    {
        constexpr float dt = 1.f / 60.f;
        HairSimGpu sim(gpu, groom);
        SkeletonRig rig(skeleton, groom.rootJoint);
        StripWind wind;
        FixedStepDriver driver;
        driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, sim);
        {
            auto cmd = runner.begin();
            sim.recordSolve(cmd);
            runner.finish("real groom gpu rest init");
        }
        if (opt.nudgeMm > 0.f) {
            Buffer nudgeUpload;
            nudgeUpload.create(gpu, sim.guidePositions().bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
            nudgeUpload.write(nudgedInit.data(), sim.guidePositions().bytes);
            auto cmd = runner.begin();
            VkBufferCopy cp{0, 0, sim.guidePositions().bytes};
            vkCmdCopyBuffer(cmd, nudgeUpload.handle, sim.guidePositions().handle, 1, &cp);
            auto mb = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
            mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);
            runner.finish("real groom gpu rest nudge");
        }

        Buffer rb, faultRb;
        rb.create(gpu, sim.guidePositions().bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
        faultRb.create(gpu, sim.guideFaults().bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
        float maxDriftAllMm = 0.f, maxDriftTailMm = 0.f, maxStepLast60Mm = 0.f;
        uint32_t gpuNonFinite = 0u;
        uint64_t gpuFaultTicks = 0u;
        std::vector<float> gMaxAll(groom.guides.size(), 0.f), gMaxTail(groom.guides.size(), 0.f);
        std::vector<float> gEnd(groom.guides.size(), 0.f), gLast60(groom.guides.size(), 0.f);
        std::vector<uint32_t> gFaults(groom.guides.size(), 0u);
        std::vector<glm::vec4> prevPts = nudgedInit;

        for (uint32_t tick = 1u; tick <= restTicks; ++tick) {
            driver.stepTick(rig.pose(glm::mat4(1.f), static_cast<float>(tick) * dt), wind, sim);
            auto cmd = runner.begin();
            sim.recordSolve(cmd);
            VkBufferCopy cpPos{0, 0, sim.guidePositions().bytes};
            vkCmdCopyBuffer(cmd, sim.guidePositions().handle, rb.handle, 1, &cpPos);
            VkBufferCopy cpF{0, 0, sim.guideFaults().bytes};
            vkCmdCopyBuffer(cmd, sim.guideFaults().handle, faultRb.handle, 1, &cpF);
            runner.finish("real groom gpu rest tick " + std::to_string(tick));

            const auto* faults = static_cast<const uint32_t*>(faultRb.read());
            for (size_t gi = 0; gi < groom.guides.size(); ++gi) {
                if (faults[gi] != 0u) {
                    ++gpuFaultTicks;
                    ++gFaults[gi];
                }
            }
            const auto* cur = static_cast<const glm::vec4*>(rb.read());
            for (size_t gi = 0; gi < groom.guides.size(); ++gi) {
                const auto& g = groom.guides[gi];
                float gCurMax = 0.f, gStepMax = 0.f;
                for (uint32_t k = 0; k < g.pointCount; ++k) {
                    const uint32_t i = g.firstPoint + k;
                    glm::vec3 p = glm::vec3(cur[i]);
                    if (!std::isfinite(p.x + p.y + p.z)) ++gpuNonFinite;
                    float dMm = glm::distance(p, groom.guidePoints[i].restPosition) * 1000.f;
                    gCurMax = std::max(gCurMax, dMm);
                    maxDriftAllMm = std::max(maxDriftAllMm, dMm);
                    if (tick >= tailStartTick) maxDriftTailMm = std::max(maxDriftTailMm, dMm);
                    if (tick > restTicks - 60u) {
                        float stepMm = glm::distance(p, glm::vec3(prevPts[i])) * 1000.f;
                        gStepMax = std::max(gStepMax, stepMm);
                        maxStepLast60Mm = std::max(maxStepLast60Mm, stepMm);
                    }
                }
                gMaxAll[gi] = std::max(gMaxAll[gi], gCurMax);
                if (tick >= tailStartTick) gMaxTail[gi] = std::max(gMaxTail[gi], gCurMax);
                if (tick > restTicks - 60u) gLast60[gi] = std::max(gLast60[gi], gStepMax);
                if (tick == restTicks) gEnd[gi] = gCurMax;
            }
            prevPts.assign(cur, cur + sim.guidePointCount());
        }

        auto failingIds = writeFailingFile("rest_failing_guides_gpu.json", gMaxAll, gMaxTail, gEnd, gLast60, gFaults);
        const uint32_t gpuOver005 = static_cast<uint32_t>(
            std::count_if(gMaxTail.begin(), gMaxTail.end(), [](float d) { return d > 0.05f; }));
        const uint32_t gpuOver050 = static_cast<uint32_t>(
            std::count_if(gMaxTail.begin(), gMaxTail.end(), [](float d) { return d > 0.50f; }));
        const bool gpuPassed = (maxDriftTailMm < 0.05f) && (maxStepLast60Mm < 0.001f) &&
                               (gpuFaultTicks == 0u) && (gpuNonFinite == 0u) && failingIds.empty();
        if (!gpuPassed) failures.push_back("gpu_rest");

        std::cout << "GPU " << restTicks << "-tick rest: " << (gpuPassed ? "PASS" : "FAIL")
                  << " maxDrift=" << std::fixed << std::setprecision(6) << maxDriftTailMm
                  << " mm (threshold <0.05), last60Step=" << maxStepLast60Mm
                  << " mm (threshold <0.001), guideFaults=" << gpuFaultTicks
                  << ", failingGuides=" << failingIds.size()
                  << " (wrote rest_failing_guides_gpu.json)\n";
        out["gpu_rest"] = {
            {"passed", gpuPassed},
            {"ticks", restTicks},
            {"ticks_inspected", restTicks},
            {"max_drift_all_mm", maxDriftAllMm},
            {"max_drift_mm", maxDriftTailMm},
            {"max_step_last60_mm", maxStepLast60Mm},
            {"guide_fault_ticks", gpuFaultTicks},
            {"readback_non_finite", gpuNonFinite},
            {"guides_over_0_05mm", gpuOver005},
            {"guides_over_0_50mm", gpuOver050},
            {"failing_guide_count", failingIds.size()},
            {"failing_guides_file", "rest_failing_guides_gpu.json"},
        };
    }

    if (opt.restOnly) {
        out["passed"] = failures.empty();
        out["failures"] = failures;
        return out;
    }

    // 2. Check 5: GPU timings at 20,000, 35,000, and 50,000 strands + proxy deform & BLAS refit.
    {
        nlohmann::json timings = nlohmann::json::object();
        const uint32_t totalStrands = static_cast<uint32_t>(groom.strands.size());
        const std::array<uint32_t, 3> tiers{20000u, 35000u, 50000u};
        for (uint32_t tier : tiers) {
            const uint32_t active = std::min(tier, totalStrands);
            HairSimGpu sim(gpu, groom);
            ProxyBlas blas(gpu, sim);
            SkeletonRig rig(skeleton, groom.rootJoint);
            StripWind wind;
            wind.fn = [](float t) { return glm::vec3(2.5f * std::sin(t * 2.1f), 0.f, -1.0f); };
            FixedStepDriver driver;
            TimerPool timers(gpu, 8);
            constexpr float dt = 1.f / 60.f;

            driver.stepTick(rig.pose(glm::mat4(1.f), 0.f), wind, sim);
            {
                auto cmd = runner.begin();
                sim.recordSolve(cmd);
                sim.recordDisplay(cmd, 1.0f, active);
                blas.record(cmd, false);
                runner.finish("real groom timing init " + std::to_string(active));
            }

            std::vector<double> solveMs, expandMs, proxyMs, blasMs;
            solveMs.reserve(opt.frames);
            expandMs.reserve(opt.frames);
            proxyMs.reserve(opt.frames);
            blasMs.reserve(opt.frames);

            for (uint32_t f = 0; f < opt.warmup + opt.frames; ++f) {
                float t = static_cast<float>(f + 1u) * dt;
                float yaw = 0.7f * std::sin(t * 10.0f);
                rig.setHeadYaw(yaw);
                driver.stepTick(rig.pose(glm::mat4(1.f), t), wind, sim);

                auto cmd = runner.begin();
                timers.reset(cmd);
                timers.mark(cmd, 0);
                sim.recordSolve(cmd);
                timers.mark(cmd, 1);
                sim.recordExpand(cmd, 0.5f, active);
                timers.mark(cmd, 2);
                sim.recordProxyDeform(cmd, 0.5f);
                timers.mark(cmd, 3);
                blas.record(cmd, true);
                timers.mark(cmd, 4);
                runner.finish("real groom timing " + std::to_string(active) + " f" + std::to_string(f));

                if (f >= opt.warmup) {
                    auto ts = timers.read(5u, "real groom timing");
                    solveMs.push_back(timers.deltaMs(ts, 0, 1));
                    expandMs.push_back(timers.deltaMs(ts, 1, 2));
                    proxyMs.push_back(timers.deltaMs(ts, 2, 3));
                    blasMs.push_back(timers.deltaMs(ts, 3, 4));
                }
            }
            Stats sSolve = summarize(solveMs), sExpand = summarize(expandMs);
            Stats sProxy = summarize(proxyMs), sBlas = summarize(blasMs);
            const std::string key = std::to_string(tier);
            printRow("real_solve (" + std::to_string(groom.guides.size()) + "g, tier=" + key + ")", sSolve);
            printRow("real_expand (" + std::to_string(active) + " strands)", sExpand);
            if (tier == 50000u) {
                printRow("real_proxy_deform", sProxy);
                printRow("real_proxy_blas_refit", sBlas);
            }
            timings["tier_" + key] = {
                {"active_strands", active},
                {"solve", statsJson(sSolve)},
                {"expand", statsJson(sExpand)},
                {"proxy_deform", statsJson(sProxy)},
                {"proxy_blas_refit", statsJson(sBlas)},
            };
        }
        out["timings"] = std::move(timings);
    }

    // 3. Contact proof: push head capsule 30 mm into the hair so body contact is proven active.
    auto contactProof = runPushedCapsuleContactProof(gpu, runner, groom, skeleton);
    if (!contactProof.value("passed", false)) failures.push_back("contact_proof");
    out["contact_proof"] = std::move(contactProof);

    // 4. Check 4: head_turn and jump_landing motions with frame strips + 8x diff strips + 50k render strand checks.
    std::cout << "\nCapturing real groom motion strips (head_turn, jump_landing)...\n";
    HairSimGpu dummyForInit(gpu, groom);
    BenchStrandRenderer renderer(gpu, 256u, 256u, 32768u, dummyForInit.renderPositions());

    RealMotionDef headTurn{
        "head_turn", 154u, 34u, 130u, 0, 0.78f,
        [](uint32_t tick, float, SkeletonRig& rig, glm::mat4& outRoot) {
            outRoot = glm::mat4(1.f);
            float yaw = 0.f;
            if (tick >= 10u && tick <= 22u) {
                float u = static_cast<float>(tick - 10u) / 12.f;
                yaw = glm::radians(120.f) * 0.5f * (1.f - std::cos(kPi * u));
            } else if (tick > 22u && tick <= 34u) {
                float u = static_cast<float>(tick - 22u) / 12.f;
                yaw = glm::radians(120.f) * 0.5f * (1.f + std::cos(kPi * u));
            }
            rig.setHeadYaw(yaw);
        },
    };
    RealMotionDef jumpLanding{
        "jump_landing", 162u, 42u, 138u, 2, 1.52f,
        [](uint32_t tick, float dt, SkeletonRig& rig, glm::mat4& outRoot) {
            rig.setHeadYaw(0.f);
            constexpr float T = 0.60f;
            constexpr float v0 = 0.5f * 9.81f * T;
            float t = tick > 6u ? static_cast<float>(tick - 6u) * dt : 0.f;
            float y = (t > 0.f && t < T) ? std::max(0.f, v0 * t - 0.5f * 9.81f * t * t) : 0.f;
            outRoot = glm::translate(glm::mat4(1.f), {0.f, y, 0.f});
        },
    };

    HairSimConfig adrCfg{};
    nlohmann::json strips = nlohmann::json::array();
    auto htRes = runRealMotionStrip(gpu, runner, renderer, groom, skeleton, adrCfg, headTurn, opt.outDir, true);
    if (!htRes.value("passed", false)) failures.push_back("motion_head_turn");
    auto jpRes = runRealMotionStrip(gpu, runner, renderer, groom, skeleton, adrCfg, jumpLanding, opt.outDir, true);
    if (!jpRes.value("passed", false)) failures.push_back("motion_jump_landing");
    strips.push_back(std::move(htRes));
    strips.push_back(std::move(jpRes));
    out["strips"] = std::move(strips);
    out["passed"] = failures.empty();
    out["failures"] = std::move(failures);
    return out;
}
} // namespace bench
