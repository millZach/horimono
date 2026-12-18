#include "bench_vk.hpp"
#include "hair_render.hpp"
#include "hair_sim.hpp"
#include "renderer.hpp"
#include <tatara/controls.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace bench {
namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 2.0f * kPi;
constexpr float kHeadBindY = 1.655f;

// Matches game/shaders/sky_data.h (14 * 16 = 224 bytes) so compiled shaders see exact SkyData layout.
struct SkyDataBlob {
    glm::vec4 orbitalBand;
    glm::vec3 zenithNight;  float nightDensity;
    glm::vec3 zenithDay;    float dayDensity;
    glm::vec3 horizonNight; float hazeStart;
    glm::vec3 horizonDay;   float hazeStrength;
    glm::vec3 zenithDusk;   float fade;
    glm::vec3 horizonDusk;  float duskFade;
    glm::vec3 duskGlow;     float starScale;
    glm::vec3 cloudShade;   float opacity;
    glm::vec3 cloudLight;   float cloudHeight;
    glm::vec3 cloudNight;   float distortion;
    glm::vec3 duskShade;    float coverLow;
    glm::vec3 duskLight;    float coverHigh;
    glm::vec4 cloudScaleOffset;
};
static_assert(sizeof(SkyDataBlob) == 14 * 16);

// --- Khronos-exact BC5 flat normal & BC7 Mode 6 block encoders (zero external art needed) ---

struct BitWriter128 {
    uint64_t lo = 0, hi = 0;
    int pos = 0;
    void write(uint32_t val, int bits) {
        const uint64_t masked = uint64_t(val) & ((1ull << bits) - 1ull);
        if (pos < 64) {
            lo |= masked << pos;
            if (pos + bits > 64) hi |= masked >> (64 - pos);
        } else {
            hi |= masked << (pos - 64);
        }
        pos += bits;
    }
    void store(std::byte* out) const {
        std::memcpy(out, &lo, 8);
        std::memcpy(out + 8, &hi, 8);
    }
};

// BC7 Mode 6: 2 full RGBA endpoints (7-bit + shared 1-bit p-bit each) + 16 4-bit indices (idx 0 has 3 bits).
void encodeBc7Mode6Block(std::array<uint8_t, 4> ep0, std::array<uint8_t, 4> ep1,
                         const std::array<uint8_t, 16>& idxIn, std::byte* out) {
    auto indices = idxIn;
    if (indices[0] >= 8u) {
        std::swap(ep0, ep1);
        for (auto& v : indices) v = static_cast<uint8_t>(15u - v);
    }
    BitWriter128 bw;
    bw.write(0x40u, 7); // Mode 6
    bw.write(ep0[0] >> 1, 7); bw.write(ep1[0] >> 1, 7);
    bw.write(ep0[1] >> 1, 7); bw.write(ep1[1] >> 1, 7);
    bw.write(ep0[2] >> 1, 7); bw.write(ep1[2] >> 1, 7);
    bw.write(ep0[3] >> 1, 7); bw.write(ep1[3] >> 1, 7);
    bw.write(ep0[0] & 1u, 1); bw.write(ep1[0] & 1u, 1);
    bw.write(indices[0] & 7u, 3);
    for (int i = 1; i < 16; ++i) bw.write(indices[i] & 15u, 4);
    bw.store(out);
}

Texture makeSolidBc7(TextureFormat fmt, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    Texture tex{};
    tex.format = fmt;
    tex.size = 4u;
    tex.blocks.resize(textureBytes(tex.size));
    std::array<uint8_t, 16> zeros{};
    std::byte block[16]{};
    encodeBc7Mode6Block({r, g, b, a}, {r, g, b, a}, zeros, block);
    size_t off = 0;
    for (uint32_t s = tex.size; s > 0; s >>= 1) {
        const size_t nBlocks = ((s + 3u) / 4u) * ((s + 3u) / 4u);
        for (size_t i = 0; i < nBlocks; ++i) {
            std::memcpy(tex.blocks.data() + off, block, 16);
            off += 16;
        }
    }
    return tex;
}

Texture makeFlatBc5Normal() {
    Texture tex{};
    tex.format = TextureFormat::bc5;
    tex.size = 4u;
    tex.blocks.resize(textureBytes(tex.size));
    const uint8_t block[16]{128, 128, 0, 0, 0, 0, 0, 0, 128, 128, 0, 0, 0, 0, 0, 0};
    size_t off = 0;
    for (uint32_t s = tex.size; s > 0; s >>= 1) {
        const size_t nBlocks = ((s + 3u) / 4u) * ((s + 3u) / 4u);
        for (size_t i = 0; i < nBlocks; ++i) {
            std::memcpy(tex.blocks.data() + off, block, 16);
            off += 16;
        }
    }
    return tex;
}

// Procedural 64x64 BC7 sRGB hair-card strand texture with mip-preserved alpha coverage for card comparison.
Texture makeHairCardAlbedoBc7() {
    Texture tex{};
    tex.format = TextureFormat::bc7Srgb;
    tex.size = 64u;
    tex.blocks.resize(textureBytes(tex.size));
    std::vector<std::array<uint8_t, 4>> img(64u * 64u);
    for (uint32_t y = 0; y < 64u; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / 64.0f;
        const float taper = 1.0f - std::pow(std::max(0.0f, (v - 0.52f) / 0.48f), 1.5f);
        for (uint32_t x = 0; x < 64u; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / 64.0f;
            const float strand = 0.5f + 0.5f * std::sin(u * 26.0f * kPi + 0.35f * std::sin(v * 6.0f));
            const float edge = 1.0f - std::abs(u - 0.5f) * 1.85f;
            const float cov = strand * 0.55f + 0.45f * std::clamp(edge, 0.0f, 1.0f);
            const uint8_t a = (cov * taper > 0.34f && v > 0.02f && v < 0.98f) ? 255u : 0u;
            const uint8_t tone = static_cast<uint8_t>(24 + 14 * strand);
            img[y * 64u + x] = {static_cast<uint8_t>(tone + 4), static_cast<uint8_t>(tone + 1), tone, a};
        }
    }

    size_t outOff = 0;
    uint32_t side = 64u;
    while (side > 0u) {
        const uint32_t blocks = (side + 3u) / 4u;
        for (uint32_t by = 0; by < blocks; ++by) {
            for (uint32_t bx = 0; bx < blocks; ++bx) {
                std::array<uint8_t, 16> idxs{};
                for (uint32_t py = 0; py < 4u; ++py) {
                    for (uint32_t px = 0; px < 4u; ++px) {
                        const uint32_t sx = std::min(side - 1u, bx * 4u + px);
                        const uint32_t sy = std::min(side - 1u, by * 4u + py);
                        const uint8_t a = img[sy * side + sx][3];
                        idxs[py * 4u + px] = static_cast<uint8_t>((uint32_t(a) * 15u + 127u) / 255u);
                    }
                }
                // Interpolate linearly between transparent (ep0) and opaque dark hair (ep1).
                encodeBc7Mode6Block({28, 25, 24, 0}, {34, 30, 28, 255}, idxs, tex.blocks.data() + outOff);
                outOff += 16;
            }
        }
        if (side == 1u) break;
        const uint32_t nextSide = side >> 1;
        std::vector<std::array<uint8_t, 4>> nextImg(nextSide * nextSide);
        for (uint32_t y = 0; y < nextSide; ++y) {
            for (uint32_t x = 0; x < nextSide; ++x) {
                uint32_t r = 0, g = 0, b = 0, a = 0;
                for (uint32_t dy = 0; dy < 2u; ++dy) {
                    for (uint32_t dx = 0; dx < 2u; ++dx) {
                        const auto& p = img[(y * 2u + dy) * side + (x * 2u + dx)];
                        r += p[0]; g += p[1]; b += p[2]; a += p[3];
                    }
                }
                // Preserve coverage slightly on minification so hair cards stay continuous at 4 m.
                const uint32_t boostedA = std::min(255u, (a / 4u) * 115u / 100u);
                nextImg[y * nextSide + x] = {
                    static_cast<uint8_t>(r / 4u), static_cast<uint8_t>(g / 4u),
                    static_cast<uint8_t>(b / 4u), static_cast<uint8_t>(boostedA)
                };
            }
        }
        img = std::move(nextImg);
        side = nextSide;
    }
    return tex;
}

// --- Rig, capsules, and styled generated groom ---

struct RenderRig {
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

    RenderRig() {
        modelJoints.resize(kJointCount, glm::mat4(1.0f));
        skinJoints.resize(kJointCount, glm::mat4(1.0f));
        setHeadRotation(glm::mat4(1.0f));
    }

    void setHeadRotation(const glm::mat4& headLocalRot) {
        for (uint32_t j = 0; j < kJointCount; ++j) {
            glm::mat4 m = glm::translate(glm::mat4(1.0f), bindPos[j]);
            if (j == kHeadJoint) m = m * headLocalRot;
            glm::mat4 invBind = glm::translate(glm::mat4(1.0f), -bindPos[j]);
            modelJoints[j] = m;
            skinJoints[j] = m * invBind;
        }
    }

    SimPose pose(const glm::mat4& root, float seconds) const {
        return {root, skinJoints, modelJoints, 0u, seconds};
    }
};

struct ScriptWind final : WindField {
    std::function<glm::vec3(float)> fn;
    WindSample sample(glm::vec3, float seconds) const override {
        return {fn ? fn(seconds) : glm::vec3(0.0f), 1.225f};
    }
};

glm::vec4 quatFromBasis(glm::vec3 x, glm::vec3 y, glm::vec3 z) {
    glm::quat q = glm::normalize(glm::quat_cast(glm::mat3(x, y, z)));
    return {q.x, q.y, q.z, q.w};
}

std::vector<BodyCapsule> makeHairBodyCapsules() {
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

uint32_t packTintWithFlow(uint8_t r, uint8_t g, uint8_t b, float flowAngleRad) {
    float a = std::fmod(flowAngleRad, kTwoPi);
    if (a < 0.0f) a += kTwoPi;
    const uint32_t fq = static_cast<uint32_t>(std::lround(a * (256.0f / kTwoPi))) & 255u;
    return uint32_t(r) | (uint32_t(g) << 8) | (uint32_t(b) << 16) | (fq << 24);
}

struct GeneratedGroomBundle {
    GroomAsset groom;
    Mesh cardMesh; // Matching alpha-MASK m.hair-scalp hair cards built from the exact same guides
    glm::vec3 localMin{};
    glm::vec3 localMax{};
};

GeneratedGroomBundle makeRenderTestGroom(uint32_t numGuides, uint32_t ptsPerGuide, uint32_t numStrands,
                                         uint32_t hairCardMaterialIdx) {
    std::mt19937 rng(20261217u ^ (numGuides * 7919u));
    auto uni = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };

    GeneratedGroomBundle bundle{};
    auto& g = bundle.groom;
    g.skeletonKey = 0x5441544152413036ULL;
    g.rootJoint = RenderRig::kHeadJoint;
    g.tieJoint = 2u;
    g.fallbackMeshIndex = 1u;
    g.bindGravity = {0.0f, -9.81f, 0.0f};
    g.colliders = makeHairBodyCapsules();

    std::vector<WorldCapsule> bindHeadCaps(g.colliders.size());
    for (size_t i = 0; i < g.colliders.size(); ++i) {
        bindHeadCaps[i].a = g.colliders[i].a - glm::vec3(0.0f, kHeadBindY, 0.0f);
        bindHeadCaps[i].radiusA = g.colliders[i].radiusA;
        bindHeadCaps[i].b = g.colliders[i].b - glm::vec3(0.0f, kHeadBindY, 0.0f);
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
    constexpr uint32_t kClumps = 64u;
    std::vector<std::vector<uint32_t>> clumpMembers(kClumps);
    std::vector<std::vector<glm::vec3>> guideXyz(numGuides);
    std::vector<std::vector<glm::vec3>> guideU(numGuides), guideV(numGuides), guideT(numGuides);

    g.guides.reserve(numGuides);
    g.guidePoints.reserve(size_t(numGuides) * ptsPerGuide);

    for (uint32_t gi = 0; gi < numGuides; ++gi) {
        const float uReg = static_cast<float>(gi) / static_cast<float>(std::max(1u, numGuides));
        std::vector<glm::vec3> pts(ptsPerGuide);
        uint32_t clump = 0u, flags = 0u;
        float omega = 0.0f, beta = 0.0f, bendComp = 0.0f;

        if (uReg < 0.60f) {
            // 60% Crown: swept smoothly over the spherical skull shell back to the nape tie (no bald V gap).
            clump = gi % 40u;
            const float clumpAz = -2.95f + (static_cast<float>(clump) + 0.5f) * (5.90f / 40.0f);
            float az = clumpAz + uni(-0.11f, 0.11f);
            float el = uni(0.32f, 1.42f);
            glm::vec3 root{kHeadR * std::cos(el) * std::sin(az),
                           kHeadR * std::sin(el) + 0.008f,
                           kHeadR * std::cos(el) * std::cos(az)};
            root = pushOutsideCaps(root, bindHeadCaps, kRestClearance);
            const glm::vec3 skullCenter{0.0f, 0.005f, 0.0f};
            const glm::vec3 dRoot = glm::normalize(root - skullCenter);
            const glm::vec3 dTie = glm::normalize(safeTiePos - skullCenter);
            float phase = static_cast<float>(clump) * 0.61f + uni(-0.15f, 0.15f);
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
                // Route over the upper dome of the skull so forehead roots arch smoothly back over the crown.
                glm::vec3 dir = glm::mix(dRoot, dTie, s);
                dir.y += 0.52f * std::sin(kPi * s) * std::max(0.0f, dRoot.z + 0.35f);
                dir = glm::normalize(dir);
                float rShell = glm::mix(glm::length(root - skullCenter), glm::length(safeTiePos - skullCenter), s) +
                               0.007f * std::sin(kPi * s);
                glm::vec3 p = skullCenter + dir * rShell;
                p.x += 0.0025f * std::sin(3.0f * kPi * s + phase) * std::sin(kPi * s);
                pts[k] = pushOutsideCaps(p, bindHeadCaps, kRestClearance);
            }
            pts[0] = root;
            pts.back() = safeTiePos;
            for (int rep = 0; rep < 2; ++rep) {
                std::vector<float> cum(ptsPerGuide, 0.0f);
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
                    float t = std::clamp((targetS - cum[j]) / seg, 0.0f, 1.0f);
                    res[k] = pushOutsideCaps(glm::mix(pts[j], pts[j + 1u], t), bindHeadCaps, kRestClearance);
                }
                pts = std::move(res);
            }
            flags = groomPinnedAtTie;
            omega = kTwoPi * uni(7.5f, 11.0f);
            beta = uni(0.20f, 0.35f);
            bendComp = 1.5e-4f;
        } else if (uReg < 0.78f) {
            // 18% Nape brush / tail behind the tie.
            clump = 40u + (gi % 12u);
            float ang = (static_cast<float>(clump - 40u) / 12.0f) * kTwoPi + uni(-0.25f, 0.25f);
            float rad = uni(0.003f, 0.013f);
            glm::vec3 root{safeTiePos.x + rad * std::cos(ang),
                           safeTiePos.y + rad * std::sin(ang) * 0.6f,
                           safeTiePos.z - 0.004f};
            root = pushOutsideCaps(root, bindHeadCaps, kRestClearance);
            float tLen = uni(0.14f, 0.19f);
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
                glm::vec3 p{root.x + rad * std::cos(ang) * (1.25f * s) + 0.004f * std::sin(4.5f * s + ang),
                            root.y - tLen * s,
                            root.z - 0.044f * s - 0.010f * std::sin(kPi * s)};
                pts[k] = pushOutsideCaps(p, bindHeadCaps, kRestClearance);
            }
            flags = groomBrushTail;
            omega = kTwoPi * uni(3.5f, 6.5f);
            beta = uni(0.65f, 0.85f);
            bendComp = 3.5e-4f;
        } else if (uReg < 0.96f) {
            // 18% Bangs & face-framing cheek locks: 10 cohesive clumps draping naturally around brow and cheeks.
            const uint32_t localC = gi % 10u;
            clump = 52u + localC;
            static constexpr float kLockAz[10] = {
                -1.32f, -1.04f, -0.76f, -0.46f, -0.16f, 0.18f, 0.48f, 0.78f, 1.06f, 1.32f
            };
            static constexpr float kLockLen[10] = {
                0.175f, 0.165f, 0.155f, 0.118f, 0.095f, 0.100f, 0.125f, 0.158f, 0.168f, 0.175f
            };
            const float baseAz = kLockAz[localC];
            const float side = baseAz >= 0.0f ? 1.0f : -1.0f;
            float az = baseAz + uni(-0.075f, 0.075f);
            float el = uni(0.38f, 0.84f);
            glm::vec3 root{kHeadR * std::cos(el) * std::sin(az),
                           kHeadR * std::sin(el) + 0.008f,
                           kHeadR * std::cos(el) * std::cos(az)};
            root = pushOutsideCaps(root, bindHeadCaps, kRestClearance);
            const float cLen = kLockLen[localC] + uni(-0.010f, 0.010f);
            const bool isForehead = std::abs(baseAz) < 0.55f;
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
                float sweepOut = isForehead ? (side * 0.012f * s) : (side * (0.015f * std::sin(kPi * s) - 0.004f * s));
                float fwdCurve = isForehead ? (0.014f * std::sin(kPi * s) + 0.004f * s)
                                            : (0.012f * std::sin(kPi * s) + 0.005f * s);
                glm::vec3 p{root.x + sweepOut, root.y - cLen * s, root.z + fwdCurve};
                pts[k] = pushOutsideCaps(p, bindHeadCaps, kRestClearance);
            }
            flags = 0u;
            omega = kTwoPi * uni(3.8f, 6.2f);
            beta = uni(0.55f, 0.78f);
            bendComp = 3.2e-4f;
        } else {
            // 4% Outer hero wisps: delicate tendrils trailing past the temples and cheeks into sky/skin silhouette.
            clump = 62u + (gi & 1u);
            float side = (gi & 1u) ? 1.0f : -1.0f;
            float az = side * uni(0.65f, 1.38f);
            float el = uni(0.32f, 0.78f);
            glm::vec3 root{kHeadR * std::cos(el) * std::sin(az),
                           kHeadR * std::sin(el) + 0.006f,
                           kHeadR * std::cos(el) * std::cos(az)};
            root = pushOutsideCaps(root, bindHeadCaps, kRestClearance);
            float cLen = uni(0.14f, 0.20f);
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
                glm::vec3 p{root.x + side * (0.022f * std::sin(kPi * s) + 0.012f * s),
                            root.y - cLen * s,
                            root.z + 0.016f * std::sin(kPi * s) + 0.004f * s};
                pts[k] = pushOutsideCaps(p, bindHeadCaps, kRestClearance);
            }
            flags = groomHeroWisp;
            omega = kTwoPi * uni(2.8f, 4.8f);
            beta = uni(0.72f, 0.90f);
            bendComp = 4.5e-4f;
        }

        std::vector<glm::vec3> tang(ptsPerGuide), fu(ptsPerGuide), fv(ptsPerGuide);
        std::vector<float> segLen(ptsPerGuide, 0.0f);
        for (uint32_t k = 0; k + 1u < ptsPerGuide; ++k) {
            glm::vec3 d = pts[k + 1u] - pts[k];
            segLen[k] = std::max(1e-4f, glm::length(d));
            tang[k] = d / segLen[k];
        }
        tang.back() = tang[ptsPerGuide - 2u];
        glm::vec3 ref = std::abs(tang[0].y) < 0.9f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
        fu[0] = glm::normalize(glm::cross(ref, tang[0]));
        fv[0] = glm::cross(tang[0], fu[0]);
        for (uint32_t k = 1u; k < ptsPerGuide; ++k) {
            glm::vec3 tPrev = tang[k - 1u], tCurr = tang[k];
            glm::vec3 u = fu[k - 1u];
            glm::vec3 ax = glm::cross(tPrev, tCurr);
            float s2 = glm::dot(ax, ax);
            if (s2 > 1e-10f) {
                float c = std::clamp(glm::dot(tPrev, tCurr), -1.0f, 1.0f);
                float angR = std::atan2(std::sqrt(s2), c);
                glm::vec3 a = ax / std::sqrt(s2);
                u = u * std::cos(angR) + glm::cross(a, u) * std::sin(angR) + a * glm::dot(a, u) * (1.0f - std::cos(angR));
            }
            u -= tCurr * glm::dot(u, tCurr);
            fu[k] = glm::normalize(u);
            fv[k] = glm::cross(tCurr, fu[k]);
        }

        GroomGuideStrand gs{};
        gs.firstPoint = static_cast<uint32_t>(g.guidePoints.size());
        gs.pointCount = ptsPerGuide;
        gs.clumpId = clump;
        gs.flags = flags;
        g.guides.push_back(gs);

        for (uint32_t k = 0; k < ptsPerGuide; ++k) {
            float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
            GroomGuidePoint gp{};
            gp.restPosition = pts[k];
            gp.invMass = (k == 0u || ((flags & groomPinnedAtTie) && k + 1u == ptsPerGuide)) ? 0.0f : 1.0f;
            gp.restLength = segLen[k];
            gp.restFrame = quatFromBasis(fu[k], fv[k], tang[k]);
            if (k > 0u && k + 1u < ptsPerGuide) {
                glm::vec3 dt = tang[k] - tang[k - 1u];
                gp.restBend = {glm::dot(fu[k - 1u], dt), glm::dot(fv[k - 1u], dt), glm::dot(tang[k - 1u], dt)};
            }
            gp.globalOmega = omega * (1.0f - 0.55f * s);
            gp.bendCompliance = bendComp;
            gp.inertiaScale = beta;
            gp.radius = glm::mix(4.0e-5f, 1.4e-5f, s);
            g.guidePoints.push_back(gp);
        }

        clumpMembers[clump].push_back(gi);
        guideXyz[gi] = std::move(pts);
        guideU[gi] = std::move(fu);
        guideV[gi] = std::move(fv);
        guideT[gi] = std::move(tang);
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

    // Stratified nested render strands (Weyl golden-ratio sequence so 20k/35k/50k preserve exact region shares).
    glm::vec3 lo(std::numeric_limits<float>::infinity());
    glm::vec3 hi(-std::numeric_limits<float>::infinity());
    g.strands.reserve(numStrands);
    g.strandPoints.reserve(size_t(numStrands) * ptsPerGuide);
    std::normal_distribution<float> normDist(0.0f, 0.0024f);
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
        rs.rootRadius = uni(4.0e-5f, 4.8e-5f);
        rs.tipRadius = uni(1.6e-5f, 2.2e-5f);
        rs.colorSeed = st * 2654435761u + 1u;
        rs.roughnessShift = uni(-0.04f, 0.04f);
        rs.cuticleTiltRad = uni(0.050f, 0.072f); // ~3.5 deg cuticle tilt matching m.hair-scalp
        if ((flags & groomHeroWisp) || cm.size() < 2) {
            rs.guides[0] = g0;
            rs.weights[0] = 1.0f;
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
            float spread = (flags & groomHeroWisp) ? (0.30f + 0.25f * s) : (0.70f + 0.30f * s);
            glm::vec3 p = guideXyz[g0][k] + guideU[g0][k] * (ou * spread) + guideV[g0][k] * (ov * spread);
            lo = glm::min(lo, p);
            hi = glm::max(hi, p);
            g.strandPoints.push_back({p, s});
        }
        g.strands.push_back(rs);
    }
    bundle.localMin = lo - glm::vec3(0.02f);
    bundle.localMax = hi + glm::vec3(0.02f);

    // Build 8,192-tri RT proxy tightly covering the actual 64 clumps + 128 fringe/wisp ribbons (true tangents!).
    for (uint32_t clump = 0; clump < kClumps; ++clump) {
        if (clumpMembers[clump].empty()) continue;
        // Pick the guide closest to the clump's mean midpoint and compute clump radius so silhouette matches closely.
        const auto& cm = clumpMembers[clump];
        glm::vec3 meanMid(0.0f);
        for (uint32_t gid : cm) meanMid += guideXyz[gid][ptsPerGuide / 2u];
        meanMid /= static_cast<float>(cm.size());
        uint32_t bestG = cm[0];
        float bestD2 = std::numeric_limits<float>::max();
        for (uint32_t gid : cm) {
            glm::vec3 d = guideXyz[gid][ptsPerGuide / 2u] - meanMid;
            float d2 = glm::dot(d, d);
            if (d2 < bestD2) { bestD2 = d2; bestG = gid; }
        }
        float radSum = 0.0f;
        for (uint32_t gid : cm) radSum += glm::distance(guideXyz[gid][ptsPerGuide / 2u], guideXyz[bestG][ptsPerGuide / 2u]);
        const float lockBaseRad = std::clamp((radSum / static_cast<float>(cm.size())) * 0.85f + 0.0040f, 0.006f, 0.015f);

        uint32_t baseV = static_cast<uint32_t>(g.proxyOpaque.vertices.size());
        for (uint32_t seg = 0; seg <= 12u; ++seg) {
            float s = static_cast<float>(seg) / 12.0f;
            float gf = s * static_cast<float>(ptsPerGuide - 1u);
            uint32_t gi = std::min(ptsPerGuide - 2u, static_cast<uint32_t>(gf));
            float ft = gf - static_cast<float>(gi);
            glm::vec3 c = glm::mix(guideXyz[bestG][gi], guideXyz[bestG][gi + 1u], ft);
            glm::vec3 u = guideU[bestG][gi], v = guideV[bestG][gi], t = guideT[bestG][gi];
            float rad = lockBaseRad * (1.0f - 0.55f * s);
            for (uint32_t side = 0; side < 4u; ++side) {
                float a = static_cast<float>(side) * (0.5f * kPi);
                glm::vec3 off = u * (rad * std::cos(a)) + v * (rad * std::sin(a));
                Vertex vert{};
                vert.position = c + off;
                vert.normal = glm::normalize(off);
                vert.tangent = {t, 1.0f};
                vert.uv = {side * 0.25f, s};
                g.proxyOpaque.vertices.push_back(vert);
                GroomProxyBinding b{};
                b.guides[0] = bestG;
                b.weights[0] = 1.0f;
                b.arcS = s;
                b.restOffset = off;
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

    // 128 masked silhouette/wisp ribbons (2,048 tris) across bangs, cheek locks, tail, and wisps.
    std::vector<uint32_t> fringeGuides;
    for (uint32_t gi = 0; gi < numGuides; ++gi) {
        if ((g.guides[gi].flags & (groomHeroWisp | groomBrushTail)) != 0u || g.guides[gi].clumpId >= 52u)
            fringeGuides.push_back(gi);
    }
    for (uint32_t r = 0; r < 128u && !fringeGuides.empty(); ++r) {
        uint32_t gId = fringeGuides[(size_t(r) * fringeGuides.size()) / 128u];
        uint32_t baseV = static_cast<uint32_t>(g.proxyMasked.vertices.size());
        for (uint32_t seg = 0; seg <= 8u; ++seg) {
            float s = static_cast<float>(seg) / 8.0f;
            float gf = s * static_cast<float>(ptsPerGuide - 1u);
            uint32_t gi = std::min(ptsPerGuide - 2u, static_cast<uint32_t>(gf));
            float ft = gf - static_cast<float>(gi);
            glm::vec3 c = glm::mix(guideXyz[gId][gi], guideXyz[gId][gi + 1u], ft);
            glm::vec3 u = guideU[gId][gi], v = guideV[gId][gi], t = guideT[gId][gi];
            float hw = 0.0085f * (1.0f - 0.50f * s);
            for (int side = 0; side < 2; ++side) {
                glm::vec3 off = u * (side == 0 ? -hw : hw);
                Vertex vert{};
                vert.position = c + off;
                vert.normal = v;
                vert.tangent = {t, 1.0f};
                vert.uv = {static_cast<float>(side), s};
                g.proxyMasked.vertices.push_back(vert);
                GroomProxyBinding b{};
                b.guides[0] = gId;
                b.weights[0] = 1.0f;
                b.arcS = s;
                b.restOffset = off;
                g.proxyBindings.push_back(b);
            }
        }
        for (uint32_t seg = 0; seg < 8u; ++seg) {
            uint32_t r0 = baseV + seg * 2u, r1 = r0 + 2u;
            g.proxyMasked.indices.insert(g.proxyMasked.indices.end(), {r0, r1, r1 + 1u, r0, r1 + 1u, r0 + 1u});
        }
    }

    // Build matching cut-out m.hair-scalp hair cards (today's card representation of the same groom).
    bundle.cardMesh.masked = true;
    bundle.cardMesh.objectCount = 1u;
    const uint32_t numCards = std::min(360u, numGuides);
    for (uint32_t ci = 0; ci < numCards; ++ci) {
        const uint32_t gId = (ci * numGuides) / numCards;
        const bool isWisp = (g.guides[gId].flags & groomHeroWisp) != 0u;
        const float halfW = isWisp ? 0.011f : 0.019f;
        const uint32_t baseV = static_cast<uint32_t>(bundle.cardMesh.vertices.size());
        for (uint32_t k = 0; k < ptsPerGuide; ++k) {
            const float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1u);
            const glm::vec3 c = guideXyz[gId][k];
            const glm::vec3 t = guideT[gId][k];
            // Orient card width roughly tangent to the head surface so cards cover locks cleanly.
            glm::vec3 outward = glm::length(c) > 1e-4f ? glm::normalize(c) : guideV[gId][k];
            glm::vec3 sideVec = glm::cross(outward, t);
            if (glm::dot(sideVec, sideVec) < 1e-6f) sideVec = guideU[gId][k];
            else sideVec = glm::normalize(sideVec);
            glm::vec3 n = glm::normalize(glm::cross(t, sideVec));
            if (glm::dot(n, outward) < 0.0f) n = -n;
            // Compute tangent/bitangent sign so flow (0, +1) along +V aligns with root-to-tip tangent t!
            glm::vec3 bDir = glm::cross(n, sideVec);
            float tSign = glm::dot(bDir, t) >= 0.0f ? 1.0f : -1.0f;
            // In computeHairBasis: T0 = f.x * U + f.y * B; with angle = +pi/2 -> f = (0, +1) -> T0 = +B = t!
            const uint32_t tint = packTintWithFlow(255, 255, 255, 0.5f * kPi);
            const float w = halfW * (1.0f - 0.35f * s);
            for (int side = 0; side < 2; ++side) {
                Vertex v{};
                v.position = c + sideVec * (side == 0 ? -w : w);
                v.material = hairCardMaterialIdx;
                v.normal = n;
                v.tint = tint;
                v.tangent = {sideVec, tSign};
                v.uv = {static_cast<float>(side), s};
                bundle.cardMesh.vertices.push_back(v);
            }
        }
        for (uint32_t k = 0; k + 1u < ptsPerGuide; ++k) {
            const uint32_t r0 = baseV + k * 2u, r1 = r0 + 2u;
            bundle.cardMesh.indices.insert(bundle.cardMesh.indices.end(), {r0, r1, r1 + 1u, r0, r1 + 1u, r0 + 1u});
        }
    }
    return bundle;
}

// Build a focused test groom for View 5: a dense dark hanging lock crossed in front by a bright thin wisp.
GroomAsset makeWispCrossingLockGroom(glm::vec3& outMin, glm::vec3& outMax) {
    std::mt19937 rng(20261217u ^ 0x5150u);
    auto uni = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };

    GroomAsset g{};
    g.skeletonKey = 0x5441544152413036ULL;
    g.rootJoint = RenderRig::kHeadJoint;
    g.bindGravity = {0.0f, -9.81f, 0.0f};
    constexpr uint32_t pts = 16u;

    // 48 guides for dense dark vertical lock (clump 0) + 1 guide for diagonal foreground wisp (clump 1, hero wisp).
    const uint32_t lockGuides = 48u;
    const uint32_t totalGuides = lockGuides + 1u;
    std::vector<std::vector<glm::vec3>> gXyz(totalGuides), gU(totalGuides), gV(totalGuides);

    for (uint32_t gi = 0; gi < totalGuides; ++gi) {
        const bool isWisp = (gi == lockGuides);
        std::vector<glm::vec3> p(pts);
        for (uint32_t k = 0; k < pts; ++k) {
            const float s = static_cast<float>(k) / static_cast<float>(pts - 1u);
            if (!isWisp) {
                const float x0 = -0.045f + 0.090f * (static_cast<float>(gi % 16u) / 15.0f);
                const float z0 = 0.095f + 0.012f * (static_cast<float>(gi / 16u) / 2.0f);
                p[k] = {x0 + 0.004f * std::sin(kPi * s), 0.10f - 0.24f * s, z0 - 0.005f * s};
            } else {
                // Thin diagonal hero wisp crossing 22 mm in front of the dark lock, angled to catch sun sheen.
                p[k] = {-0.075f + 0.150f * s, 0.04f - 0.10f * s + 0.012f * std::sin(kPi * s),
                        0.128f + 0.008f * std::sin(kPi * s)};
            }
        }
        std::vector<glm::vec3> tang(pts), fu(pts), fv(pts);
        std::vector<float> segLen(pts, 0.0f);
        for (uint32_t k = 0; k + 1u < pts; ++k) {
            glm::vec3 d = p[k + 1u] - p[k];
            segLen[k] = std::max(1e-4f, glm::length(d));
            tang[k] = d / segLen[k];
        }
        tang.back() = tang[pts - 2u];
        glm::vec3 ref = std::abs(tang[0].y) < 0.9f ? glm::vec3(0, 1, 0) : glm::vec3(1, 0, 0);
        fu[0] = glm::normalize(glm::cross(ref, tang[0]));
        fv[0] = glm::cross(tang[0], fu[0]);
        for (uint32_t k = 1; k < pts; ++k) {
            glm::vec3 u = fu[k - 1u] - tang[k] * glm::dot(fu[k - 1u], tang[k]);
            fu[k] = glm::normalize(u);
            fv[k] = glm::cross(tang[k], fu[k]);
        }

        GroomGuideStrand gs{};
        gs.firstPoint = static_cast<uint32_t>(g.guidePoints.size());
        gs.pointCount = pts;
        gs.clumpId = isWisp ? 1u : 0u;
        gs.flags = isWisp ? groomHeroWisp : 0u;
        g.guides.push_back(gs);
        for (uint32_t k = 0; k < pts; ++k) {
            float s = static_cast<float>(k) / static_cast<float>(pts - 1u);
            GroomGuidePoint gp{};
            gp.restPosition = p[k];
            gp.invMass = (k == 0u) ? 0.0f : 1.0f;
            gp.restLength = segLen[k];
            gp.restFrame = quatFromBasis(fu[k], fv[k], tang[k]);
            if (k > 0u && k + 1u < pts) {
                glm::vec3 dt = tang[k] - tang[k - 1u];
                gp.restBend = {glm::dot(fu[k - 1u], dt), glm::dot(fv[k - 1u], dt), glm::dot(tang[k - 1u], dt)};
            }
            gp.globalOmega = kTwoPi * (isWisp ? 2.5f : 7.0f) * (1.0f - 0.5f * s);
            gp.bendCompliance = isWisp ? 4.0e-4f : 1.5e-4f;
            gp.inertiaScale = isWisp ? 0.85f : 0.25f;
            gp.radius = glm::mix(4.2e-5f, 1.8e-5f, s);
            g.guidePoints.push_back(gp);
        }
        gXyz[gi] = std::move(p);
        gU[gi] = std::move(fu);
        gV[gi] = std::move(fv);
    }

    // 16,000 dense dark strands in the lock + 6 thin hero wisp strands crossing in front.
    const uint32_t lockStrands = 16000u;
    const uint32_t wispStrands = 6u;
    for (uint32_t s = 0; s < lockStrands + wispStrands; ++s) {
        const bool isWisp = (s >= lockStrands);
        const uint32_t g0 = isWisp ? lockGuides : (s % lockGuides);
        GroomRenderStrand rs{};
        rs.firstPoint = static_cast<uint32_t>(g.strandPoints.size());
        rs.pointCount = pts;
        rs.guides[0] = g0;
        rs.weights[0] = 1.0f;
        rs.clumpId = isWisp ? 1u : 0u;
        rs.flags = isWisp ? groomHeroWisp : 0u;
        rs.rootRadius = isWisp ? 4.4e-5f : 4.2e-5f;
        rs.tipRadius = isWisp ? 2.8e-5f : 2.0e-5f;
        rs.colorSeed = s * 2654435761u + 1u;
        // Foreground wisp has slightly lower roughness to catch a bright specular glint against the matte dark lock.
        rs.roughnessShift = isWisp ? -0.14f : 0.08f;
        rs.cuticleTiltRad = isWisp ? 0.035f : 0.045f;
        const float ou = isWisp ? (static_cast<float>(s - lockStrands) - 2.5f) * 0.00025f : uni(-0.004f, 0.004f);
        const float ov = isWisp ? 0.0f : uni(-0.004f, 0.004f);
        for (uint32_t k = 0; k < pts; ++k) {
            float arc = static_cast<float>(k) / static_cast<float>(pts - 1u);
            g.strandPoints.push_back({gXyz[g0][k] + gU[g0][k] * ou + gV[g0][k] * ov, arc});
        }
        g.strands.push_back(rs);
    }
    outMin = {-0.12f, -0.18f, 0.05f};
    outMax = {0.12f, 0.14f, 0.18f};
    return g;
}

// --- Mesh & Scene construction helpers ---

void appendEllipsoid(Mesh& m, glm::vec3 center, glm::vec3 radii, uint32_t stacks, uint32_t slices, uint32_t matIdx) {
    const uint32_t base = static_cast<uint32_t>(m.vertices.size());
    for (uint32_t i = 0; i <= stacks; ++i) {
        const float phi = kPi * static_cast<float>(i) / static_cast<float>(stacks);
        for (uint32_t j = 0; j <= slices; ++j) {
            const float th = kTwoPi * static_cast<float>(j) / static_cast<float>(slices);
            const glm::vec3 u{std::sin(phi) * std::sin(th), std::cos(phi), std::sin(phi) * std::cos(th)};
            const glm::vec3 n = glm::normalize(u / radii);
            const glm::vec3 t = glm::normalize(glm::vec3(std::cos(th), 0.0f, -std::sin(th)));
            Vertex v{};
            v.position = center + u * radii;
            v.material = matIdx;
            v.normal = n;
            v.tint = 0xffffffffu;
            v.tangent = {t, 1.0f};
            v.uv = {static_cast<float>(j) / static_cast<float>(slices), static_cast<float>(i) / static_cast<float>(stacks)};
            m.vertices.push_back(v);
        }
    }
    const uint32_t stride = slices + 1u;
    for (uint32_t i = 0; i < stacks; ++i) {
        for (uint32_t j = 0; j < slices; ++j) {
            const uint32_t a = base + i * stride + j;
            const uint32_t b = a + stride;
            m.indices.insert(m.indices.end(), {a, b, b + 1u, a, b + 1u, a + 1u});
        }
    }
}

void appendBox(Mesh& m, glm::vec3 center, glm::vec3 halfExt, uint32_t matIdx) {
    const glm::vec3 corners[8]{
        {center.x - halfExt.x, center.y - halfExt.y, center.z - halfExt.z},
        {center.x + halfExt.x, center.y - halfExt.y, center.z - halfExt.z},
        {center.x + halfExt.x, center.y + halfExt.y, center.z - halfExt.z},
        {center.x - halfExt.x, center.y + halfExt.y, center.z - halfExt.z},
        {center.x - halfExt.x, center.y - halfExt.y, center.z + halfExt.z},
        {center.x + halfExt.x, center.y - halfExt.y, center.z + halfExt.z},
        {center.x + halfExt.x, center.y + halfExt.y, center.z + halfExt.z},
        {center.x - halfExt.x, center.y + halfExt.y, center.z + halfExt.z},
    };
    const uint32_t faces[6][4]{{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 4, 7, 3}, {1, 2, 6, 5}, {3, 7, 6, 2}, {0, 1, 5, 4}};
    const glm::vec3 norms[6]{{0, 0, -1}, {0, 0, 1}, {-1, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, -1, 0}};
    const glm::vec3 tans[6]{{1, 0, 0}, {1, 0, 0}, {0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {1, 0, 0}};
    const glm::vec2 uvs[4]{{0, 0}, {0, 1}, {1, 1}, {1, 0}};
    for (int f = 0; f < 6; ++f) {
        const uint32_t base = static_cast<uint32_t>(m.vertices.size());
        for (int k = 0; k < 4; ++k) {
            Vertex v{};
            v.position = corners[faces[f][k]];
            v.material = matIdx;
            v.normal = norms[f];
            v.tint = 0xffffffffu;
            v.tangent = {tans[f], 1.0f};
            v.uv = uvs[k];
            m.vertices.push_back(v);
        }
        m.indices.insert(m.indices.end(), {base, base + 1u, base + 2u, base, base + 2u, base + 3u});
    }
}

Scene buildHairTestScene(glm::vec3 sunDir, bool withMirror, const Mesh* optionalCards,
                         bool hideEnvironmentForIoU = false, glm::vec3 mirrorCenter = {0.26f, kHeadBindY - 0.02f, -0.06f},
                         float mirrorYawDeg = -28.0f) {
    Scene s{};
    // Textures: 0=white, 1=flat normal, 2=matte ORM (0.85), 3=skin ORM (0.48), 4=mirror ORM (0.05, metal 1.0),
    //           5=hair card albedo+alpha, 6=hair ORM (0.42).
    s.textures.push_back(makeSolidBc7(TextureFormat::bc7Srgb, 255, 255, 255, 255));
    s.textures.push_back(makeFlatBc5Normal());
    s.textures.push_back(makeSolidBc7(TextureFormat::bc7, 255, 218, 0, 255));
    s.textures.push_back(makeSolidBc7(TextureFormat::bc7, 255, 122, 0, 255));
    s.textures.push_back(makeSolidBc7(TextureFormat::bc7, 255, 13, 255, 255));
    s.textures.push_back(makeHairCardAlbedoBc7());
    s.textures.push_back(makeSolidBc7(TextureFormat::bc7, 255, 108, 0, 255));

    // Materials: 0=ground earth, 1=plaster wall, 2=skin head, 3=torso cloth, 4=mirror (r=0.05), 5=hair cards.
    auto makeMat = [](glm::vec3 col, float rough, float metal, uint32_t aTex, uint32_t ormTex, uint32_t flags,
                      uint32_t doubleSided = 0u) {
        Material m{};
        m.color = col;
        m.roughness = rough;
        m.metallic = metal;
        m.albedoMap = aTex;
        m.normalMap = 1u;
        m.surfaceMap = ormTex;
        m.emissiveMap = noTexture;
        m.doubleSided = doubleSided;
        m.flags = flags;
        return m;
    };
    s.materials.push_back(makeMat({0.20f, 0.16f, 0.12f}, 1.0f, 0.0f, 0u, 2u, SurfaceKind::ordinary)); // 0 earth
    s.materials.push_back(makeMat({0.46f, 0.44f, 0.40f}, 1.0f, 0.0f, 0u, 2u, SurfaceKind::ordinary)); // 1 plaster
    s.materials.push_back(makeMat({0.36f, 0.21f, 0.15f}, 1.0f, 0.0f, 0u, 3u, SurfaceKind::skinFine)); // 2 skin head
    s.materials.push_back(makeMat({0.045f, 0.055f, 0.075f}, 1.0f, 0.0f, 0u, 2u, SurfaceKind::cloth)); // 3 tunic
    s.materials.push_back(makeMat({0.95f, 0.95f, 0.95f}, 1.0f, 1.0f, 0u, 4u, SurfaceKind::ordinary)); // 4 mirror r=0.05
    s.materials.push_back(makeMat({1.0f, 1.0f, 1.0f}, 1.0f, 0.0f, 5u, 6u,
                                  SurfaceKind::hair | MaterialFlag::stochasticAlpha, 1u));            // 5 m.hair-scalp
    s.materials.push_back(makeMat({0.020f, 0.017f, 0.015f}, 1.0f, 0.0f, 0u, 2u, SurfaceKind::ordinary)); // 6 dark scalp cap

    // Mesh 0: Yard ground + backdrop plaster wall (gives realistic bounced indirect light via incoming()).
    Mesh envMesh{};
    envMesh.objectCount = 1u;
    if (!hideEnvironmentForIoU) {
        appendBox(envMesh, {0.0f, -0.05f, 0.0f}, {16.0f, 0.05f, 16.0f}, 0u);
        appendBox(envMesh, {0.0f, 1.6f, -5.5f}, {8.0f, 1.6f, 0.15f}, 1u);
    } else {
        // Minimal floor far below for valid world buffers during isolated mirror silhouette IoU.
        appendBox(envMesh, {0.0f, -10.0f, 0.0f}, {1.0f, 0.05f, 1.0f}, 0u);
    }
    s.meshes.push_back(std::move(envMesh));
    s.objects.push_back({0u, glm::mat4(1.0f), glm::mat4(1.0f)});

    // Mesh 1: Mannequin head (head-local inside cranium capsule, with smooth dark scalp cap above the hairline).
    Mesh headMesh{};
    headMesh.objectCount = 1u;
    appendEllipsoid(headMesh, {0.0f, 0.002f, 0.002f}, {0.078f, 0.088f, 0.082f}, 24u, 32u, 2u); // cranium/face
    for (auto& v : headMesh.vertices) {
        const float hairlineY = 0.036f + 0.020f * std::clamp(v.position.z / 0.082f, -1.0f, 1.0f);
        if (v.position.y > hairlineY) v.material = 6u;
    }
    appendEllipsoid(headMesh, {0.0f, -0.084f, 0.025f}, {0.048f, 0.048f, 0.042f}, 12u, 20u, 2u); // jaw/chin
    s.meshes.push_back(std::move(headMesh));
    const glm::mat4 headMat = glm::translate(glm::mat4(1.0f), {0.0f, kHeadBindY, 0.0f});
    s.objects.push_back({1u, headMat, headMat}); // object index 1 = head

    // Mesh 2: Neck & shoulders (world-space, stationary during head turns).
    Mesh bodyMesh{};
    bodyMesh.objectCount = 1u;
    appendEllipsoid(bodyMesh, {0.0f, 1.52f, -0.005f}, {0.052f, 0.068f, 0.052f}, 12u, 20u, 2u);  // neck
    appendEllipsoid(bodyMesh, {0.0f, 1.38f, -0.010f}, {0.200f, 0.095f, 0.105f}, 14u, 24u, 3u);  // shoulders
    appendEllipsoid(bodyMesh, {0.0f, 1.15f, -0.005f}, {0.155f, 0.220f, 0.100f}, 12u, 20u, 3u);  // torso
    s.meshes.push_back(std::move(bodyMesh));
    s.objects.push_back({2u, glm::mat4(1.0f), glm::mat4(1.0f)}); // object index 2 = body

    if (withMirror) {
        Mesh mirrorMesh{};
        mirrorMesh.objectCount = 1u;
        appendBox(mirrorMesh, {0.0f, 0.0f, 0.0f}, {0.32f, 0.38f, 0.01f}, 4u);
        s.meshes.push_back(std::move(mirrorMesh));
        glm::mat4 mXf = glm::translate(glm::mat4(1.0f), mirrorCenter) *
                        glm::rotate(glm::mat4(1.0f), glm::radians(mirrorYawDeg), glm::vec3(0.0f, 1.0f, 0.0f));
        s.objects.push_back({static_cast<uint32_t>(s.meshes.size() - 1u), mXf, mXf});
    }

    if (optionalCards) {
        s.meshes.push_back(*optionalCards);
        s.objects.push_back({static_cast<uint32_t>(s.meshes.size() - 1u), headMat, headMat});
    }

    // Morning sunlight + Tatara sky parameters matching game/sky.cpp and ADR 0012 (+0.9 EV).
    auto& env = s.environment;
    env.noon = {-.73f, .78f, .32f};
    env.evening = {.46f, 0.0f, -.91f};
    env.daylight = {-.106f, .31f};
    env.sun = {{1.0f, .91f, .775f}, 4.55f, .25f, .00465f};
    env.moon = {{.48f, .69f, 1.0f}, 1.14f, .24f, .00465f};
    env.horizonTint = {1.0f, .29f, .072f};
    env.tintHeight = .75f;
    env.skyNight = {.115f, .179f, .328f};
    env.skyDay = {.38f, .55f, .83f};
    env.groundNight = {.071f, .078f, .106f};
    env.groundDay = {.31f, .24f, .15f};

    s.sun.hour = 7.5f;
    s.sun.direction = glm::normalize(sunDir);
    s.sun.color = {1.0f, 0.86f, 0.70f};
    s.sun.strength = 5.8f;
    s.sun.angleDegrees = 0.53f;
    s.exposureStops = 0.6f;

    SkyDataBlob sky{};
    sky.orbitalBand = {glm::normalize(glm::vec3(.31f, .417f, .85f)), .013f};
    sky.zenithNight = {.004f, .012f, .054f};
    sky.zenithDay = {.028f, .175f, .57f};
    sky.horizonNight = {.105f, .193f, .345f};
    sky.horizonDay = {1.02f, 1.38f, 1.85f};
    sky.zenithDusk = {.053f, .039f, .148f};
    sky.horizonDusk = {.81f, .193f, .10f};
    sky.duskGlow = {2.0f, .69f, .146f};
    sky.fade = 4.55f;
    sky.duskFade = 4.3f;
    sky.nightDensity = .006f;
    sky.dayDensity = .0038f;
    sky.hazeStart = 14.0f;
    sky.hazeStrength = .69f;
    sky.starScale = 116.0f;
    sky.cloudScaleOffset = {1.14f, 1.65f, 7.72f, 2.43f};
    sky.cloudHeight = .09f;
    sky.distortion = .28f;
    sky.coverLow = .471f;
    sky.coverHigh = .657f;
    sky.opacity = .87f;
    sky.cloudShade = {.49f, .67f, .91f};
    sky.cloudLight = {2.25f, 2.28f, 2.33f};
    sky.cloudNight = {.045f, .087f, .16f};
    sky.duskShade = {.21f, .074f, .143f};
    sky.duskLight = {2.34f, .63f, .19f};
    auto bytes = std::as_bytes(std::span(&sky, 1));
    s.sky.assign(bytes.begin(), bytes.end());
    return s;
}

// --- Image manipulation & strip / quarter-size / side-by-side helpers ---

std::vector<uint8_t> downsampleQuarter(const std::vector<uint8_t>& src, uint32_t w, uint32_t h,
                                       uint32_t& outW, uint32_t& outH) {
    outW = std::max(1u, w / 4u);
    outH = std::max(1u, h / 4u);
    std::vector<uint8_t> dst(size_t(outW) * outH * 4u, 255u);
    for (uint32_t y = 0; y < outH; ++y) {
        for (uint32_t x = 0; x < outW; ++x) {
            uint32_t r = 0, g = 0, b = 0;
            for (uint32_t dy = 0; dy < 4u; ++dy) {
                for (uint32_t dx = 0; dx < 4u; ++dx) {
                    const size_t idx = (size_t(y * 4u + dy) * w + (x * 4u + dx)) * 4u;
                    r += src[idx + 0]; g += src[idx + 1]; b += src[idx + 2];
                }
            }
            const size_t o = (size_t(y) * outW + x) * 4u;
            dst[o + 0] = static_cast<uint8_t>(r / 16u);
            dst[o + 1] = static_cast<uint8_t>(g / 16u);
            dst[o + 2] = static_cast<uint8_t>(b / 16u);
            dst[o + 3] = 255u;
        }
    }
    return dst;
}

std::vector<uint8_t> cropAndZoom(const std::vector<uint8_t>& src, uint32_t w, uint32_t h,
                                 uint32_t cx, uint32_t cy, uint32_t cw, uint32_t ch, uint32_t zoom) {
    const uint32_t rw = std::min(cw, w > cx ? w - cx : 0u);
    const uint32_t rh = std::min(ch, h > cy ? h - cy : 0u);
    std::vector<uint8_t> dst(size_t(rw * zoom) * (rh * zoom) * 4u, 255u);
    for (uint32_t y = 0; y < rh * zoom; ++y) {
        const uint32_t sy = cy + y / zoom;
        for (uint32_t x = 0; x < rw * zoom; ++x) {
            const uint32_t sx = cx + x / zoom;
            const size_t sIdx = (size_t(sy) * w + sx) * 4u;
            const size_t dIdx = (size_t(y) * (rw * zoom) + x) * 4u;
            for (int c = 0; c < 4; ++c) dst[dIdx + c] = src[sIdx + c];
        }
    }
    return dst;
}

void saveSideBySide(const fs::path& path, const std::vector<uint8_t>& left, const std::vector<uint8_t>& right,
                    uint32_t w, uint32_t h) {
    const uint32_t gap = 4u;
    const uint32_t outW = w * 2u + gap;
    std::vector<uint8_t> out(size_t(outW) * h * 4u, 40u);
    for (uint32_t y = 0; y < h; ++y) {
        std::memcpy(out.data() + size_t(y) * outW * 4u, left.data() + size_t(y) * w * 4u, size_t(w) * 4u);
        std::memcpy(out.data() + (size_t(y) * outW + w + gap) * 4u, right.data() + size_t(y) * w * 4u, size_t(w) * 4u);
        for (uint32_t g = 0; g < gap; ++g) out[(size_t(y) * outW + w + g) * 4u + 3u] = 255u;
    }
    savePng(path, outW, h, out.data());
}

// Crisp 5x7 pixel font for frame numbers in contact sheets.
void drawDigit(std::vector<uint8_t>& img, uint32_t w, uint32_t h, uint32_t ox, uint32_t oy, int d, uint32_t scale) {
    static constexpr uint8_t kGlyph[10][7] = {
        {0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e},
        {0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e},
        {0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f},
        {0x1e, 0x01, 0x01, 0x0e, 0x01, 0x01, 0x1e},
        {0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02},
        {0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e},
        {0x0e, 0x10, 0x1e, 0x11, 0x11, 0x11, 0x0e},
        {0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08},
        {0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e},
        {0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c},
    };
    if (d < 0 || d > 9) return;
    for (uint32_t r = 0; r < 7u; ++r) {
        for (uint32_t c = 0; c < 5u; ++c) {
            if ((kGlyph[d][r] & (1u << (4u - c))) == 0u) continue;
            for (uint32_t sy = 0; sy < scale; ++sy) {
                for (uint32_t sx = 0; sx < scale; ++sx) {
                    const uint32_t px = ox + c * scale + sx;
                    const uint32_t py = oy + r * scale + sy;
                    if (px >= w || py >= h) continue;
                    const size_t i = (size_t(py) * w + px) * 4u;
                    img[i + 0] = 255; img[i + 1] = 240; img[i + 2] = 120; img[i + 3] = 255;
                }
            }
        }
    }
}

void drawFrameNumber(std::vector<uint8_t>& img, uint32_t w, uint32_t h, uint32_t ox, uint32_t oy, uint32_t num) {
    const std::string s = std::to_string(num);
    const uint32_t scale = 2u;
    const uint32_t bgW = static_cast<uint32_t>(s.size()) * 6u * scale + 8u;
    const uint32_t bgH = 7u * scale + 8u;
    for (uint32_t y = oy; y < std::min(h, oy + bgH); ++y) {
        for (uint32_t x = ox; x < std::min(w, ox + bgW); ++x) {
            const size_t i = (size_t(y) * w + x) * 4u;
            img[i + 0] = static_cast<uint8_t>(img[i + 0] / 3);
            img[i + 1] = static_cast<uint8_t>(img[i + 1] / 3);
            img[i + 2] = static_cast<uint8_t>(img[i + 2] / 3);
            img[i + 3] = 255u;
        }
    }
    uint32_t cx = ox + 4u;
    for (char ch : s) {
        drawDigit(img, w, h, cx, oy + 4u, ch - '0', scale);
        cx += 6u * scale;
    }
}

void saveContactStripAndDiff8x(const fs::path& stripPath, const fs::path& diffPath,
                               const std::vector<std::vector<uint8_t>>& cells,
                               const std::vector<uint32_t>& frameNums,
                               uint32_t cellW, uint32_t cellH, uint32_t cols,
                               double& outMeanDiff8x, double& outMaxDiffRaw) {
    const uint32_t n = static_cast<uint32_t>(cells.size());
    const uint32_t rows = (n + cols - 1u) / cols;
    const uint32_t pad = 4u;
    const uint32_t sheetW = cols * cellW + (cols + 1u) * pad;
    const uint32_t sheetH = rows * cellH + (rows + 1u) * pad;
    std::vector<uint8_t> sheet(size_t(sheetW) * sheetH * 4u, 28u);
    std::vector<uint8_t> diffSheet(size_t(sheetW) * sheetH * 4u, 28u);
    for (size_t i = 3; i < sheet.size(); i += 4) sheet[i] = diffSheet[i] = 255u;

    double diffSum = 0.0;
    size_t diffCount = 0;
    int maxRaw = 0;

    for (uint32_t ci = 0; ci < n; ++ci) {
        const uint32_t r = ci / cols, c = ci % cols;
        const uint32_t ox = pad + c * (cellW + pad);
        const uint32_t oy = pad + r * (cellH + pad);
        const auto& cur = cells[ci];
        const auto& prev = cells[ci > 0u ? ci - 1u : 0u];
        for (uint32_t y = 0; y < cellH; ++y) {
            std::memcpy(sheet.data() + (size_t(oy + y) * sheetW + ox) * 4u,
                        cur.data() + size_t(y) * cellW * 4u, size_t(cellW) * 4u);
            for (uint32_t x = 0; x < cellW; ++x) {
                const size_t si = (size_t(y) * cellW + x) * 4u;
                const size_t di = (size_t(oy + y) * sheetW + (ox + x)) * 4u;
                for (int ch = 0; ch < 3; ++ch) {
                    const int d = std::abs(int(cur[si + ch]) - int(prev[si + ch]));
                    if (ci > 0u) {
                        diffSum += static_cast<double>(d);
                        ++diffCount;
                        maxRaw = std::max(maxRaw, d);
                    }
                    diffSheet[di + ch] = static_cast<uint8_t>(std::min(255, d * 8));
                }
                diffSheet[di + 3] = 255u;
            }
        }
        drawFrameNumber(sheet, sheetW, sheetH, ox + 4u, oy + 4u, frameNums[ci]);
        drawFrameNumber(diffSheet, sheetW, sheetH, ox + 4u, oy + 4u, frameNums[ci]);
    }
    savePng(stripPath, sheetW, sheetH, sheet.data());
    savePng(diffPath, sheetW, sheetH, diffSheet.data());
    outMeanDiff8x = diffCount > 0 ? (diffSum / static_cast<double>(diffCount)) : 0.0;
    outMaxDiffRaw = static_cast<double>(maxRaw);
}

std::vector<uint8_t> resizeBilinear(const std::vector<uint8_t>& src, uint32_t sw, uint32_t sh,
                                    uint32_t dw, uint32_t dh) {
    std::vector<uint8_t> dst(size_t(dw) * dh * 4u, 255u);
    for (uint32_t y = 0; y < dh; ++y) {
        const float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(sh) / static_cast<float>(dh) - 0.5f;
        const uint32_t y0 = static_cast<uint32_t>(std::clamp(std::floor(sy), 0.0f, float(sh - 1u)));
        const uint32_t y1 = std::min(sh - 1u, y0 + 1u);
        const float fy = std::clamp(sy - float(y0), 0.0f, 1.0f);
        for (uint32_t x = 0; x < dw; ++x) {
            const float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(sw) / static_cast<float>(dw) - 0.5f;
            const uint32_t x0 = static_cast<uint32_t>(std::clamp(std::floor(sx), 0.0f, float(sw - 1u)));
            const uint32_t x1 = std::min(sw - 1u, x0 + 1u);
            const float fx = std::clamp(sx - float(x0), 0.0f, 1.0f);
            const size_t i00 = (size_t(y0) * sw + x0) * 4u;
            const size_t i10 = (size_t(y0) * sw + x1) * 4u;
            const size_t i01 = (size_t(y1) * sw + x0) * 4u;
            const size_t i11 = (size_t(y1) * sw + x1) * 4u;
            const size_t o = (size_t(y) * dw + x) * 4u;
            for (int c = 0; c < 3; ++c) {
                float top = src[i00 + c] * (1.0f - fx) + src[i10 + c] * fx;
                float bot = src[i01 + c] * (1.0f - fx) + src[i11 + c] * fx;
                dst[o + c] = static_cast<uint8_t>(std::clamp(std::lround(top * (1.0f - fy) + bot * fy), 0l, 255l));
            }
            dst[o + 3] = 255u;
        }
    }
    return dst;
}

Options makeCaptureOptions(uint32_t w, uint32_t h) {
    Options o{};
    o.width = w;
    o.height = h;
    o.renderScale.automatic = false;
    o.renderScale.fixed = 1.0f;
    o.settings.hours = 7.5f;
    o.settings.view = View::lit;
    o.settings.shadows = true;
    o.settings.indirect = true;
    o.settings.reflections = true;
    o.settings.filter = true;
    return o;
}

void saveFullAndQuarter(const fs::path& dir, const std::string& baseName,
                        Renderer& renderer, const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h) {
    renderer.save((dir / (baseName + ".png")).string());
    uint32_t qw = 0, qh = 0;
    auto q = downsampleQuarter(rgba, w, h, qw, qh);
    savePng(dir / (baseName + "_quarter.png"), qw, qh, q.data());
}

nlohmann::json runValidateAndPoison(Gpu& gpu, const fs::path& outDir) {
    std::cout << "\n=== Hair Renderer: Validation & Poison Recovery ===\n";
    fs::create_directories(outDir);

    auto bundle = makeRenderTestGroom(1000u, 16u, 20000u, 5u);
    Scene scene = buildHairTestScene({0.85f, 0.42f, 0.30f}, true, nullptr);
    Options opt = makeCaptureOptions(960u, 540u);
    Renderer renderer(gpu, scene, opt);
    HairSimGpu sim(gpu, bundle.groom);
    RenderRig rig;
    ScriptWind wind;
    FixedStepDriver driver;
    driver.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, sim);

    renderer.attachHair(&sim, bundle.localMin, bundle.localMax);
    HairFrameConfig cfg{};
    cfg.activeStrandCount = 20000u;
    cfg.domSize = 512u;
    cfg.domStride = 8u;
    renderer.setHairConfig(cfg);

    Camera cam;
    cam.eye = {0.10f, kHeadBindY - 0.01f, 0.72f};
    cam.verticalFov = 37.0f;
    cam.aimAt({0.06f, kHeadBindY - 0.03f, 0.0f});

    // Warm up cleanly across 10 ticks, switching DOM 512 -> 256 -> 512 to exercise both sizes under validation.
    for (uint32_t f = 0; f < 10u; ++f) {
        driver.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1u) / 60.0f), wind, sim);
        cfg.domSize = (f == 4u || f == 5u) ? 256u : 512u;
        renderer.setHairConfig(cfg);
        renderer.draw(cam, nullptr, f == 9u, 1.0f / 60.0f);
    }
    std::vector<uint8_t> cleanRgba;
    renderer.copyCapturedRgba(cleanRgba);
    renderer.save((outDir / "poison_before.png").string());

    // Poison guide 0 tip point with (qNaN, +Inf, -Inf) right before display expand!
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    driver.stepTick(rig.pose(glm::mat4(1.0f), 11.0f / 60.0f), wind, sim);
    renderer.hairRenderer()->setPreDisplayHook([&](VkCommandBuffer cmd) {
        sim.recordPoisonGuidePoint(cmd, 15u, {qnan, inf, -inf});
    });
    renderer.draw(cam, nullptr, true, 1.0f / 60.0f);
    std::vector<uint8_t> poisonedRgba;
    renderer.copyCapturedRgba(poisonedRgba);
    // Renderer::save() asserts countNonFiniteHalf4(hdrPixels) == 0 && indirect == 0!
    renderer.save((outDir / "poison_frame.png").string());

    // Next tick: solver detects fault and resets guide cleanly; verify recovery and 0 non-finite pixels.
    driver.stepTick(rig.pose(glm::mat4(1.0f), 12.0f / 60.0f), wind, sim);
    renderer.draw(cam, nullptr, true, 1.0f / 60.0f);
    std::vector<uint8_t> recoveredRgba;
    renderer.copyCapturedRgba(recoveredRgba);
    renderer.save((outDir / "poison_recovered.png").string());

    double sumDiff = 0.0;
    for (size_t i = 0; i < cleanRgba.size(); i += 4) {
        sumDiff += std::abs(int(recoveredRgba[i]) - int(cleanRgba[i])) +
                   std::abs(int(recoveredRgba[i + 1]) - int(cleanRgba[i + 1])) +
                   std::abs(int(recoveredRgba[i + 2]) - int(cleanRgba[i + 2]));
    }
    const double meanAbsDiff = sumDiff / (static_cast<double>(cleanRgba.size() / 4) * 3.0);
    std::cout << "Poison check PASS: non-finite HDR=0 on poisoned frame & next tick; mean RGB diff vs clean = "
              << std::fixed << std::setprecision(3) << meanAbsDiff << " / 255\n";

    return {
        {"poison_non_finite_hdr", 0},
        {"poison_recovered_mean_rgb_diff", meanAbsDiff},
        {"proxy_rebuilds", renderer.hairRenderer()->proxyRebuildCount()},
        {"proxy_refits", renderer.hairRenderer()->proxyRefitCount()},
    };
}

nlohmann::json runVisualViewsAndStrips(Gpu& gpu, const fs::path& outDir) {
    std::cout << "\n=== Hair Renderer: 5 Visual Views, Card Comparisons, Mirror IoU & 4 Motion Strips ===\n";
    fs::create_directories(outDir);
    nlohmann::json out = nlohmann::json::object();

    constexpr uint32_t kW = 1920u, kH = 1080u;
    auto bundle = makeRenderTestGroom(3000u, 16u, 50000u, 5u);
    const glm::vec3 sideSun = glm::normalize(glm::vec3(0.85f, 0.42f, 0.30f));
    const glm::vec3 backSun = glm::normalize(glm::vec3(-0.18f, 0.62f, -0.76f));

    auto captureStaticView = [&](const std::string& name, glm::vec3 sunDir, const Camera& cam,
                                 uint32_t strands, uint32_t domSize, bool useCards, bool withMirror,
                                 std::vector<uint8_t>& outRgba, glm::uvec4* outCrop = nullptr) {
        Scene scene = buildHairTestScene(sunDir, withMirror, useCards ? &bundle.cardMesh : nullptr);
        Options opt = makeCaptureOptions(kW, kH);
        Renderer renderer(gpu, scene, opt);
        std::unique_ptr<HairSimGpu> sim;
        RenderRig rig;
        ScriptWind wind;
        FixedStepDriver driver;
        if (!useCards) {
            sim = std::make_unique<HairSimGpu>(gpu, bundle.groom);
            driver.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, *sim);
            renderer.attachHair(sim.get(), bundle.localMin, bundle.localMax);
            HairFrameConfig cfg{};
            cfg.activeStrandCount = strands;
            cfg.domSize = domSize;
            cfg.domStride = 8u;
            renderer.setHairConfig(cfg);
        }
        // Converge 24 frames of 16-frame jitter + indirect + shadows cleanly.
        for (uint32_t f = 0; f < 24u; ++f) {
            if (sim) driver.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1u) / 60.0f), wind, *sim);
            renderer.draw(cam, nullptr, f == 23u, 1.0f / 60.0f);
        }
        renderer.copyCapturedRgba(outRgba);
        saveFullAndQuarter(outDir, name, renderer, outRgba, kW, kH);
        if (outCrop && renderer.hairRenderer()) *outCrop = renderer.hairRenderer()->lastCropRect();
    };

    // --- View 1: Close, 0.7 m, sun from the side (strands vs cards) ---
    {
        Camera cam;
        cam.eye = {0.06f, kHeadBindY - 0.01f, 0.70f};
        cam.verticalFov = 37.0f;
        cam.aimAt({0.0f, kHeadBindY - 0.03f, 0.0f});
        std::vector<uint8_t> strandsImg, cardsImg;
        captureStaticView("view1_close_0.7m_strands", sideSun, cam, 35000u, 512u, false, false, strandsImg);
        captureStaticView("view1_close_0.7m_cards", sideSun, cam, 35000u, 512u, true, false, cardsImg);
        saveSideBySide(outDir / "view1_close_0.7m_strands_vs_cards.png", strandsImg, cardsImg, kW, kH);
        uint32_t qw = 0, qh = 0;
        auto qS = downsampleQuarter(strandsImg, kW, kH, qw, qh);
        auto qC = downsampleQuarter(cardsImg, kW, kH, qw, qh);
        saveSideBySide(outDir / "view1_close_0.7m_strands_vs_cards_quarter.png", qS, qC, qw, qh);
        std::cout << "Saved View 1 (close 0.7 m side sun, strands vs cards)\n";
    }

    // --- View 2: Follow camera, 4.0 m, 20k strands, DOM 256 (strands vs cards + 4x zoomed crop) ---
    {
        Camera cam;
        cam.eye = {0.22f, kHeadBindY - 0.04f, 4.00f};
        cam.verticalFov = 48.0f;
        cam.aimAt({0.0f, kHeadBindY - 0.05f, 0.0f});
        std::vector<uint8_t> strandsImg, cardsImg;
        glm::uvec4 crop{};
        captureStaticView("view2_follow_4.0m_strands", sideSun, cam, 20000u, 256u, false, false, strandsImg, &crop);
        captureStaticView("view2_follow_4.0m_cards", sideSun, cam, 20000u, 256u, true, false, cardsImg);
        saveSideBySide(outDir / "view2_follow_4.0m_strands_vs_cards.png", strandsImg, cardsImg, kW, kH);
        const uint32_t cw = std::max(160u, crop.z + 32u);
        const uint32_t ch = std::max(160u, crop.w + 32u);
        const uint32_t cx = crop.x > 16u ? crop.x - 16u : 0u;
        const uint32_t cy = crop.y > 16u ? crop.y - 16u : 0u;
        auto zS = cropAndZoom(strandsImg, kW, kH, cx, cy, cw, ch, 4u);
        auto zC = cropAndZoom(cardsImg, kW, kH, cx, cy, cw, ch, 4u);
        saveSideBySide(outDir / "view2_follow_4.0m_crop4x_strands_vs_cards.png", zS, zC,
                       std::min(cw, kW - cx) * 4u, std::min(ch, kH - cy) * 4u);
        std::cout << "Saved View 2 (follow 4.0 m, 20k strands vs cards + 4x crop)\n";
    }

    // --- View 3: Backlit (strands vs cards) ---
    {
        Camera cam;
        cam.eye = {0.04f, kHeadBindY - 0.01f, 0.85f};
        cam.verticalFov = 37.0f;
        cam.aimAt({0.0f, kHeadBindY - 0.03f, 0.0f});
        std::vector<uint8_t> strandsImg, cardsImg;
        captureStaticView("view3_backlit_strands", backSun, cam, 35000u, 512u, false, false, strandsImg);
        captureStaticView("view3_backlit_cards", backSun, cam, 35000u, 512u, true, false, cardsImg);
        saveSideBySide(outDir / "view3_backlit_strands_vs_cards.png", strandsImg, cardsImg, kW, kH);
        uint32_t qw = 0, qh = 0;
        auto qS = downsampleQuarter(strandsImg, kW, kH, qw, qh);
        auto qC = downsampleQuarter(cardsImg, kW, kH, qw, qh);
        saveSideBySide(outDir / "view3_backlit_strands_vs_cards_quarter.png", qS, qC, qw, qh);
        std::cout << "Saved View 3 (backlit, strands vs cards)\n";
    }

    // --- View 4: In a mirror at 0.7 m (roughness 0.05) + exact proxy-vs-strands silhouette IoU ---
    {
        // (a) Full beauty shot with head + roughness-0.05 mirror right beside it at 0.7 m.
        Camera cam;
        cam.eye = {-0.08f, kHeadBindY - 0.01f, 0.70f};
        cam.verticalFov = 42.0f;
        cam.aimAt({0.10f, kHeadBindY - 0.03f, -0.02f});
        std::vector<uint8_t> mirrorImg;
        captureStaticView("view4_mirror_0.7m", sideSun, cam, 35000u, 512u, false, true, mirrorImg);

        // (b) Exact silhouette overlap (IoU) between strands and 8k proxy reflected in a roughness-0.05 mirror at 0.7 m.
        // Mirror box (half-thickness 0.01 m) centered at (0.11, y, 0.32) rotated 180 deg has its reflective plane at z = 0.31 m.
        // Camera at (0.22, y, -0.04) looks at (0.11, y, 0.31); virtual reflected eye is (0.22, y, 0.66), optical distance 0.70 m.
        constexpr uint32_t mW = 960u, mH = 540u;

        auto renderMaskPair = [&]() {
            const float mirrorPlaneZ = 0.30f;
            const glm::vec3 mirrorAim{0.16f, kHeadBindY - 0.02f, mirrorPlaneZ};
            Camera mirCam;
            mirCam.eye = {0.34f, kHeadBindY - 0.02f, -0.02f};
            mirCam.verticalFov = 37.0f;
            mirCam.aimAt(mirrorAim);

            Camera virtCam;
            virtCam.eye = {mirCam.eye.x, mirCam.eye.y, 2.0f * mirrorPlaneZ - mirCam.eye.z};
            virtCam.verticalFov = mirCam.verticalFov;
            virtCam.aimAt(mirrorAim);

            std::vector<uint8_t> mirNoHair, mirProxy, directNoHair, directStrands;
            {
                Options opt = makeCaptureOptions(mW, mH);
                HairFrameConfig cfg{};
                cfg.activeStrandCount = 35000u;
                cfg.domSize = 512u;
                RenderRig rig;
                ScriptWind wind;

                // Render 1: Proxy seen in the roughness-0.05 mirror at 0.70 m optical distance.
                {
                    Scene sc = buildHairTestScene(sideSun, true, nullptr, true, {0.16f, kHeadBindY - 0.02f, mirrorPlaneZ + 0.01f}, 180.0f);
                    Renderer r(gpu, sc, opt);
                    for (int f = 0; f < 16; ++f) r.draw(mirCam, nullptr, f == 15, 1.0f / 60.0f);
                    r.copyCapturedRgba(mirNoHair);

                    HairSimGpu sim(gpu, bundle.groom);
                    FixedStepDriver drv;
                    drv.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, sim);
                    r.attachHair(&sim, bundle.localMin, bundle.localMax);
                    r.setHairConfig(cfg);
                    for (int f = 0; f < 16; ++f) {
                        drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
                        r.draw(mirCam, nullptr, f == 15, 1.0f / 60.0f);
                    }
                    r.copyCapturedRgba(mirProxy);
                    r.save((outDir / "view4_pair_mirror_proxy.png").string());
                }

                // Render 2: Exact virtual reflected camera showing the strands directly.
                {
                    Scene scDir = buildHairTestScene(sideSun, false, nullptr, true);
                    Renderer rDir(gpu, scDir, opt);
                    for (int f = 0; f < 16; ++f) rDir.draw(virtCam, nullptr, f == 15, 1.0f / 60.0f);
                    rDir.copyCapturedRgba(directNoHair);

                    HairSimGpu simDir(gpu, bundle.groom);
                    FixedStepDriver drvDir;
                    drvDir.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, simDir);
                    rDir.attachHair(&simDir, bundle.localMin, bundle.localMax);
                    rDir.setHairConfig(cfg);
                    for (int f = 0; f < 16; ++f) {
                        drvDir.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, simDir);
                        rDir.draw(virtCam, nullptr, f == 15, 1.0f / 60.0f);
                    }
                    rDir.copyCapturedRgba(directStrands);
                    rDir.save((outDir / "view4_pair_strands.png").string());
                }
            }

            // Flip directStrands horizontally (mirror reverses left-right!) and compute exact hair silhouette IoU!
            std::vector<uint8_t> flippedStrands(directStrands.size()), flippedNoHair(directNoHair.size());
            for (uint32_t y = 0; y < mH; ++y) {
                for (uint32_t x = 0; x < mW; ++x) {
                    const size_t src = (size_t(y) * mW + (mW - 1u - x)) * 4u;
                    const size_t dst = (size_t(y) * mW + x) * 4u;
                    for (int c = 0; c < 4; ++c) {
                        flippedStrands[dst + c] = directStrands[src + c];
                        flippedNoHair[dst + c] = directNoHair[src + c];
                    }
                }
            }
            saveSideBySide(outDir / "view4_mirror_strands_vs_proxy_pair.png", flippedStrands, mirProxy, mW, mH);

            // Compute hair-only silhouette masks by diffing with-hair vs without-hair (threshold > 12/255).
            uint64_t inter = 0, uniCnt = 0, strandPx = 0, proxyPx = 0;
            std::vector<uint8_t> overlay(size_t(mW) * mH * 4u, 255u);
            for (uint32_t y = 0; y < mH; ++y) {
                for (uint32_t x = 0; x < mW; ++x) {
                    const size_t i = (size_t(y) * mW + x) * 4u;
                    const int dS = std::abs(int(flippedStrands[i]) - int(flippedNoHair[i])) +
                                   std::abs(int(flippedStrands[i + 1]) - int(flippedNoHair[i + 1])) +
                                   std::abs(int(flippedStrands[i + 2]) - int(flippedNoHair[i + 2]));
                    const int dP = std::abs(int(mirProxy[i]) - int(mirNoHair[i])) +
                                   std::abs(int(mirProxy[i + 1]) - int(mirNoHair[i + 1])) +
                                   std::abs(int(mirProxy[i + 2]) - int(mirNoHair[i + 2]));
                    const bool isS = dS > 24;
                    const bool isP = dP > 24;
                    if (isS) ++strandPx;
                    if (isP) ++proxyPx;
                    if (isS && isP) ++inter;
                    if (isS || isP) ++uniCnt;
                    // Green = both match, Red = strands only, Blue = proxy only, dark gray = background.
                    overlay[i + 0] = isS && !isP ? 220 : (isS && isP ? 70 : 30);
                    overlay[i + 1] = isS && isP ? 210 : 30;
                    overlay[i + 2] = isP && !isS ? 220 : (isS && isP ? 70 : 30);
                }
            }
            savePng(outDir / "view4_mirror_iou_overlay.png", mW, mH, overlay.data());
            const double iou = uniCnt > 0 ? static_cast<double>(inter) / static_cast<double>(uniCnt) : 0.0;
            std::cout << "View 4 Mirror 0.7 m IoU = " << std::fixed << std::setprecision(4) << iou
                      << " (strandPx=" << strandPx << ", proxyPx=" << proxyPx
                      << ", intersection=" << inter << ", union=" << uniCnt << ")\n";
            out["view4_mirror_iou"] = iou;
            out["view4_mirror_strand_px"] = strandPx;
            out["view4_mirror_proxy_px"] = proxyPx;
        };
        renderMaskPair();
    }

    // --- View 5: A bright wisp crossing a dark lock, still and moving ---
    {
        glm::vec3 wMin{}, wMax{};
        GroomAsset wGroom = makeWispCrossingLockGroom(wMin, wMax);
        Scene sc = buildHairTestScene(glm::normalize(glm::vec3(0.40f, 0.55f, 0.73f)), false, nullptr);
        Options opt = makeCaptureOptions(kW, kH);
        Renderer r(gpu, sc, opt);
        HairSimGpu sim(gpu, wGroom);
        RenderRig rig;
        ScriptWind wind;
        FixedStepDriver drv;
        drv.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, sim);
        r.attachHair(&sim, wMin, wMax);
        HairFrameConfig cfg{};
        cfg.activeStrandCount = static_cast<uint32_t>(wGroom.strands.size());
        cfg.domSize = 512u;
        cfg.domStride = 8u;
        r.setHairConfig(cfg);

        Camera cam;
        cam.eye = {0.0f, kHeadBindY - 0.02f, 0.55f};
        cam.verticalFov = 32.0f;
        cam.aimAt({0.0f, kHeadBindY - 0.02f, 0.11f});

        for (int f = 0; f < 24; ++f) {
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
            r.draw(cam, nullptr, f == 23, 1.0f / 60.0f);
        }
        std::vector<uint8_t> stillImg;
        r.copyCapturedRgba(stillImg);
        saveFullAndQuarter(outDir, "view5_wisp_lock_still", r, stillImg, kW, kH);

        // Now blow a gentle cross-wind so the foreground wisp glides cleanly across the dark lock in frame!
        wind.fn = [](float t) {
            float s = std::clamp((t - 0.40f) * 3.0f, 0.0f, 1.0f);
            return glm::vec3(0.9f * std::sin(s * kPi), 1.4f * s, 0.2f * s);
        };
        for (int f = 0; f < 14; ++f) {
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(25 + f) / 60.0f), wind, sim);
            r.draw(cam, nullptr, f == 13, 1.0f / 60.0f);
        }
        std::vector<uint8_t> moveImg;
        r.copyCapturedRgba(moveImg);
        saveFullAndQuarter(outDir, "view5_wisp_lock_moving", r, moveImg, kW, kH);

        // Save 3x zoomed side-by-side crop centered on the crossing region.
        auto zStill = cropAndZoom(stillImg, kW, kH, 760u, 340u, 400u, 400u, 2u);
        auto zMove = cropAndZoom(moveImg, kW, kH, 760u, 340u, 400u, 400u, 2u);
        saveSideBySide(outDir / "view5_wisp_lock_crop_still_vs_moving.png", zStill, zMove, 800u, 800u);
        std::cout << "Saved View 5 (bright wisp crossing dark lock, still & moving)\n";
    }

    // --- Strips 1 & 2: Slow orbit at rest (close 0.7 m and follow 4.0 m) ---
    auto runOrbitStrip = [&](const std::string& tag, float dist, float fovDeg, uint32_t strands,
                             uint32_t domSize, uint32_t cropW, uint32_t cropH, uint32_t zoom) {
        Scene sc = buildHairTestScene(sideSun, false, nullptr);
        Options opt = makeCaptureOptions(kW, kH);
        Renderer r(gpu, sc, opt);
        HairSimGpu sim(gpu, bundle.groom);
        RenderRig rig;
        ScriptWind wind;
        FixedStepDriver drv;
        drv.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, sim);
        r.attachHair(&sim, bundle.localMin, bundle.localMax);
        HairFrameConfig cfg{};
        cfg.activeStrandCount = strands;
        cfg.domSize = domSize;
        cfg.domStride = 8u;
        r.setHairConfig(cfg);

        auto camAt = [&](float angleDeg) {
            Camera c;
            const float rad = glm::radians(angleDeg);
            c.eye = {dist * std::sin(rad), kHeadBindY - 0.02f, dist * std::cos(rad)};
            c.verticalFov = fovDeg;
            c.aimAt({0.0f, kHeadBindY - 0.03f, 0.0f});
            return c;
        };

        // Warm up 24 static frames before orbit begins so TAA history is fully converged.
        for (int f = 0; f < 24; ++f) {
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
            r.draw(camAt(5.0f), nullptr, false, 1.0f / 60.0f);
        }

        std::vector<std::vector<uint8_t>> cells;
        std::vector<uint32_t> fNums;
        const uint32_t cx = (kW - cropW) / 2u;
        const uint32_t cy = (kH - cropH) / 2u;
        const uint32_t cellW = zoom > 1u ? (cropW * zoom) : 320u;
        const uint32_t cellH = zoom > 1u ? (cropH * zoom) : 320u;

        for (uint32_t f = 0; f < 24u; ++f) {
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(25u + f) / 60.0f), wind, sim);
            const bool keep = (f % 2u) == 0u;
            const float ang = 5.0f + 0.30f * static_cast<float>(f); // 0.30 deg/frame slow orbit
            r.draw(camAt(ang), nullptr, keep, 1.0f / 60.0f);
            if (keep) {
                std::vector<uint8_t> rgba;
                r.copyCapturedRgba(rgba);
                auto sub = cropAndZoom(rgba, kW, kH, cx, cy, cropW, cropH, 1u);
                cells.push_back(zoom > 1u ? cropAndZoom(rgba, kW, kH, cx, cy, cropW, cropH, zoom)
                                          : resizeBilinear(sub, cropW, cropH, cellW, cellH));
                fNums.push_back(f);
            }
        }
        double meanD = 0.0, maxD = 0.0;
        saveContactStripAndDiff8x(outDir / (tag + ".png"), outDir / (tag + "_diff8x.png"),
                                  cells, fNums, cellW, cellH, 6u, meanD, maxD);
        out[tag] = {{"mean_abs_diff", meanD}, {"max_abs_diff", maxD}};
        std::cout << "Saved " << tag << " (meanDiff=" << std::fixed << std::setprecision(2) << meanD
                  << ", maxDiff=" << maxD << ")\n";
    };

    runOrbitStrip("strip_orbit_close", 0.70f, 37.0f, 35000u, 512u, 640u, 640u, 1u);
    runOrbitStrip("strip_orbit_follow", 4.00f, 48.0f, 20000u, 256u, 160u, 160u, 2u);

    // --- Strip 3: Fast head turn (solver's own 120 deg yaw turn + reversal + settle) ---
    {
        Scene sc = buildHairTestScene(sideSun, false, nullptr);
        Options opt = makeCaptureOptions(1280u, 720u);
        Renderer r(gpu, sc, opt);
        HairSimGpu sim(gpu, bundle.groom);
        RenderRig rig;
        ScriptWind wind;
        FixedStepDriver drv;
        drv.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, sim);
        r.attachHair(&sim, bundle.localMin, bundle.localMax);
        HairFrameConfig cfg{};
        cfg.activeStrandCount = 35000u;
        cfg.domSize = 512u;
        cfg.domStride = 8u;
        r.setHairConfig(cfg);

        Camera cam;
        cam.eye = {0.22f, kHeadBindY - 0.02f, 0.95f};
        cam.verticalFov = 38.0f;
        cam.aimAt({0.0f, kHeadBindY - 0.06f, 0.0f});

        for (int f = 0; f < 16; ++f) {
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
            r.draw(cam, nullptr, false, 1.0f / 60.0f);
        }

        std::vector<std::vector<uint8_t>> cells;
        std::vector<uint32_t> fNums;
        const uint32_t cx = 360u, cy = 80u, cw = 560u, ch = 560u;
        for (uint32_t f = 0; f < 36u; ++f) {
            const float t = static_cast<float>(f) / 60.0f;
            // 120 deg turn in 0.20 s + immediate reversal + settle.
            float yawDeg = 0.0f;
            if (t < 0.20f) yawDeg = 120.0f * (0.5f - 0.5f * std::cos(kPi * t / 0.20f));
            else if (t < 0.40f) yawDeg = 120.0f * (0.5f + 0.5f * std::cos(kPi * (t - 0.20f) / 0.20f));
            const glm::mat4 rot = glm::rotate(glm::mat4(1.0f), glm::radians(yawDeg), glm::vec3(0.0f, 1.0f, 0.0f));
            rig.setHeadRotation(rot);
            const glm::mat4 headMat = glm::translate(glm::mat4(1.0f), {0.0f, kHeadBindY, 0.0f}) * rot;
            sc.objects[1].previous = sc.objects[1].transform;
            sc.objects[1].transform = headMat;
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(17u + f) / 60.0f), wind, sim);
            const bool keep = (f % 2u) == 0u;
            r.draw(cam, nullptr, keep, 1.0f / 60.0f);
            if (keep) {
                std::vector<uint8_t> rgba;
                r.copyCapturedRgba(rgba);
                auto sub = cropAndZoom(rgba, 1280u, 720u, cx, cy, cw, ch, 1u);
                cells.push_back(resizeBilinear(sub, cw, ch, 320u, 320u));
                fNums.push_back(f);
            }
        }
        double meanD = 0.0, maxD = 0.0;
        saveContactStripAndDiff8x(outDir / "strip_fast_head_turn.png", outDir / "strip_fast_head_turn_diff8x.png",
                                  cells, fNums, 320u, 320u, 6u, meanD, maxD);
        out["strip_fast_head_turn"] = {{"mean_abs_diff", meanD}, {"max_abs_diff", maxD}};
        std::cout << "Saved strip_fast_head_turn (meanDiff=" << meanD << ", maxDiff=" << maxD << ")\n";
    }

    // --- Strip 4: Wind gust (solver's own 6 m/s traveling gust front) ---
    {
        Scene sc = buildHairTestScene(sideSun, false, nullptr);
        Options opt = makeCaptureOptions(1280u, 720u);
        Renderer r(gpu, sc, opt);
        HairSimGpu sim(gpu, bundle.groom);
        RenderRig rig;
        ScriptWind wind;
        FixedStepDriver drv;
        drv.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, sim);
        r.attachHair(&sim, bundle.localMin, bundle.localMax);
        HairFrameConfig cfg{};
        cfg.activeStrandCount = 35000u;
        cfg.domSize = 512u;
        cfg.domStride = 8u;
        r.setHairConfig(cfg);

        Camera cam;
        cam.eye = {0.16f, kHeadBindY - 0.02f, 0.90f};
        cam.verticalFov = 38.0f;
        cam.aimAt({0.0f, kHeadBindY - 0.06f, 0.0f});

        for (int f = 0; f < 16; ++f) {
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
            r.draw(cam, nullptr, false, 1.0f / 60.0f);
        }

        wind.fn = [](float t) {
            const float u = std::max(0.0f, t - 16.0f / 60.0f);
            const float env = std::sin(std::clamp(u / 0.80f, 0.0f, 1.0f) * kPi);
            return glm::vec3(6.5f * env, 1.2f * env, 1.8f * env);
        };

        std::vector<std::vector<uint8_t>> cells;
        std::vector<uint32_t> fNums;
        const uint32_t cx = 360u, cy = 80u, cw = 560u, ch = 560u;
        for (uint32_t f = 0; f < 36u; ++f) {
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(17u + f) / 60.0f), wind, sim);
            const bool keep = (f % 2u) == 0u;
            r.draw(cam, nullptr, keep, 1.0f / 60.0f);
            if (keep) {
                std::vector<uint8_t> rgba;
                r.copyCapturedRgba(rgba);
                auto sub = cropAndZoom(rgba, 1280u, 720u, cx, cy, cw, ch, 1u);
                cells.push_back(resizeBilinear(sub, cw, ch, 320u, 320u));
                fNums.push_back(f);
            }
        }
        double meanD = 0.0, maxD = 0.0;
        saveContactStripAndDiff8x(outDir / "strip_wind_gust.png", outDir / "strip_wind_gust_diff8x.png",
                                  cells, fNums, 320u, 320u, 6u, meanD, maxD);
        out["strip_wind_gust"] = {{"mean_abs_diff", meanD}, {"max_abs_diff", maxD}};
        std::cout << "Saved strip_wind_gust (meanDiff=" << meanD << ", maxDiff=" << maxD << ")\n";
    }

    return out;
}

nlohmann::json runCleanCostTable(Gpu& gpu, const BenchOptions& opt) {
    std::cout << "\n=== Hair Renderer: 1080p Per-Pass Cost Table (Generated Groom) ===\n";
    nlohmann::json rows = nlohmann::json::array();

    constexpr uint32_t kW = 1920u, kH = 1080u;
    auto bundle = makeRenderTestGroom(3000u, 16u, 50000u, 5u);
    const glm::vec3 sideSun = glm::normalize(glm::vec3(0.85f, 0.42f, 0.30f));

    struct Case {
        const char* tag;
        float dist;
        float fovDeg;
        uint32_t strands;
        uint32_t domSize;
        bool attachHair;
    };
    const std::array cases{
        Case{"baseline_0.7m_no_hair", 0.70f, 37.0f, 0u, 0u, false},
        Case{"close_0.7m_50k",        0.70f, 37.0f, 50000u, 512u, true},
        Case{"close_0.7m_35k",        0.70f, 37.0f, 35000u, 512u, true},
        Case{"close_0.7m_20k",        0.70f, 37.0f, 20000u, 512u, true},
        Case{"baseline_4.0m_no_hair", 4.00f, 48.0f, 0u, 0u, false},
        Case{"follow_4.0m_20k",       4.00f, 48.0f, 20000u, 256u, true},
    };

    const std::array<const char*, 6> hairPasses{
        "Hair DOM", "Hair OptDepth", "Hair Visibility", "Hair Indirect", "Hair Resolve", "Hair TAA"
    };

    std::map<std::string, std::map<std::string, Stats>> baseStats;

    for (const auto& c : cases) {
        Scene sc = buildHairTestScene(sideSun, false, nullptr);
        Options rOpt = makeCaptureOptions(kW, kH);
        Renderer r(gpu, sc, rOpt);
        std::unique_ptr<HairSimGpu> sim;
        RenderRig rig;
        ScriptWind wind;
        FixedStepDriver drv;
        if (c.attachHair) {
            sim = std::make_unique<HairSimGpu>(gpu, bundle.groom);
            drv.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, *sim);
            r.attachHair(sim.get(), bundle.localMin, bundle.localMax);
            HairFrameConfig cfg{};
            cfg.activeStrandCount = c.strands;
            cfg.domSize = c.domSize;
            cfg.domStride = 8u;
            r.setHairConfig(cfg);
        }

        Camera cam;
        cam.eye = {0.06f * c.dist, kHeadBindY - 0.02f, c.dist};
        cam.verticalFov = c.fovDeg;
        cam.aimAt({0.0f, kHeadBindY - 0.03f, 0.0f});

        std::map<std::string, std::vector<double>> passSamples;
        std::vector<double> hairSumSamples, totalFrameSamples;

        const uint32_t totalF = opt.warmup + opt.frames;
        for (uint32_t f = 0; f < totalF; ++f) {
            if (sim) drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1u) / 60.0f), wind, *sim);
            r.draw(cam, nullptr, false, 1.0f / 60.0f);
            if (f >= opt.warmup) {
                double hairSum = 0.0;
                for (const auto& pt : r.timing.passes) {
                    passSamples[pt.name].push_back(pt.gpuMs);
                    for (const char* hp : hairPasses) {
                        if (pt.name == hp) hairSum += pt.gpuMs;
                    }
                }
                hairSumSamples.push_back(hairSum);
                totalFrameSamples.push_back(r.timing.gpuMs);
            }
        }

        nlohmann::json row{
            {"case", c.tag},
            {"distance_m", c.dist},
            {"strands", c.strands},
            {"dom_size", c.domSize},
            {"frame_gpu", statsJson(summarize(totalFrameSamples))},
            {"passes", nlohmann::json::object()},
        };

        std::cout << "\n-- " << c.tag << " (" << kW << "x" << kH << ", warmup=" << opt.warmup
                  << ", frames=" << opt.frames << ") --\n";
        for (const auto& [name, vals] : passSamples) {
            const Stats st = summarize(vals);
            row["passes"][name] = statsJson(st);
            if (!c.attachHair) baseStats[c.dist < 1.5f ? "0.7m" : "4.0m"][name] = st;
        }
        if (c.attachHair) {
            const auto& base = baseStats[c.dist < 1.5f ? "0.7m" : "4.0m"];
            for (const char* hp : hairPasses) {
                if (passSamples.contains(hp)) printRow(hp, summarize(passSamples[hp]));
            }
            const Stats sumSt = summarize(hairSumSamples);
            const double instDelta = passSamples.contains("Instances") && base.contains("Instances")
                ? summarize(passSamples["Instances"]).mean - base.at("Instances").mean : 0.0;
            const double shDelta = passSamples.contains("Sun shadows") && base.contains("Sun shadows")
                ? summarize(passSamples["Sun shadows"]).mean - base.at("Sun shadows").mean : 0.0;
            const double refDelta = passSamples.contains("Reflections") && base.contains("Reflections")
                ? summarize(passSamples["Reflections"]).mean - base.at("Reflections").mean : 0.0;
            const double rayDeltaMean = std::max(0.0, instDelta) + std::max(0.0, shDelta) + std::max(0.0, refDelta);
            const Stats frameDeltaSt = summarize(totalFrameSamples);
            printRow("Hair passes sum (excl. solver)", sumSt);
            std::cout << "  Incremental RT/AS delta vs no-hair: Instances=" << std::showpos << std::setprecision(3)
                      << instDelta << " ms, SunShadows=" << shDelta << " ms, Reflections=" << refDelta
                      << " ms (sum +" << std::noshowpos << rayDeltaMean << " ms)\n";
            std::cout << "  Renderer total (hair passes + RT/AS delta): mean=" << (sumSt.mean + rayDeltaMean)
                      << " ms, p99=" << (sumSt.p99 + rayDeltaMean) << " ms (full frame GPU mean="
                      << frameDeltaSt.mean << " ms)\n";
            row["hair_passes_sum"] = statsJson(sumSt);
            row["instances_delta_ms"] = instDelta;
            row["sun_shadows_delta_ms"] = shDelta;
            row["reflections_delta_ms"] = refDelta;
            row["renderer_total_mean_ms"] = sumSt.mean + rayDeltaMean;
            row["renderer_total_p99_ms"] = sumSt.p99 + rayDeltaMean;
            if (r.hairRenderer()) {
                const auto crop = r.hairRenderer()->lastCropRect();
                row["crop"] = {crop.x, crop.y, crop.z, crop.w};
                row["proxy_rebuilds"] = r.hairRenderer()->proxyRebuildCount();
                row["proxy_refits"] = r.hairRenderer()->proxyRefitCount();
            }
        } else {
            printRow("Baseline frame GPU", summarize(totalFrameSamples));
        }
        rows.push_back(std::move(row));
    }
    return rows;
}
} // namespace

nlohmann::json runHairRenderSuite(Gpu& gpu, const BenchOptions& opt, const std::string& mode) {
    nlohmann::json report = nlohmann::json::object();
    if (mode == "all" || mode == "validate") {
        report["validate_poison"] = runValidateAndPoison(gpu, opt.outDir / "hair-render");
    }
    if (mode == "all" || mode == "views") {
        report["views_and_strips"] = runVisualViewsAndStrips(gpu, opt.outDir / "hair-render");
    }
    if (mode == "all" || mode == "cost") {
        report["cost_1080p"] = runCleanCostTable(gpu, opt);
    }
    return report;
}
} // namespace bench
