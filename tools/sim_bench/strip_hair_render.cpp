#include "bench_vk.hpp"
#include "hair_render.hpp"
#include "hair_sim.hpp"
#include "renderer.hpp"
#include <tatara/assets.hpp>
#include <tatara/controls.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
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
                vert.uv = {static_cast<float>(side) * 0.25f, s};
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
                         float mirrorYawDeg = -28.0f, bool withRealEyes = false) {
    Scene s{};
    // Textures: 0=white, 1=flat normal, 2=matte ORM (0.85), 3=skin ORM (0.48), 4=mirror ORM (0.05, metal 1.0),
    //           5=hair card albedo+alpha, 6=hair ORM (0.42), 7=eye globe ORM (0.16), 8=cornea ORM (0.04).
    s.textures.push_back(makeSolidBc7(TextureFormat::bc7Srgb, 255, 255, 255, 255));
    s.textures.push_back(makeFlatBc5Normal());
    s.textures.push_back(makeSolidBc7(TextureFormat::bc7, 255, 218, 0, 255));
    s.textures.push_back(makeSolidBc7(TextureFormat::bc7, 255, 122, 0, 255));
    s.textures.push_back(makeSolidBc7(TextureFormat::bc7, 255, 13, 255, 255));
    s.textures.push_back(makeHairCardAlbedoBc7());
    s.textures.push_back(makeSolidBc7(TextureFormat::bc7, 255, 108, 0, 255));
    s.textures.push_back(makeSolidBc7(TextureFormat::bc7, 255, 42, 0, 255));
    s.textures.push_back(makeSolidBc7(TextureFormat::bc7, 255, 10, 0, 255));

    // Materials: 0=ground earth, 1=plaster wall, 2=skin head, 3=torso cloth, 4=mirror (r=0.05),
    //            5=hair cards, 6=dark scalp cap, 7=m.eye-white (eyeGlobe), 8=m.eye-cornea (clearLayer).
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
    {
        Material eyeG = makeMat({0.14f, 0.08f, 0.05f}, 1.0f, 0.0f, 0u, 7u, SurfaceKind::eyeGlobe);
        eyeG.reflectance = 0.0192f;
        eyeG.scatterWeight = 0.072f;
        eyeG.scatterScale = 0.56f;
        eyeG.aux = 0.39f;
        s.materials.push_back(eyeG); // 7 eyeGlobe
    }
    {
        Material eyeC = makeMat({1.0f, 1.0f, 1.0f}, 0.031f, 0.0f, 0u, 8u,
                                SurfaceKind::eyeCornea | MaterialFlag::clearLayer);
        eyeC.reflectance = 1.43f;
        eyeC.scatterScale = 1.376f;
        eyeC.aux = 0.010f;
        s.materials.push_back(eyeC); // 8 eyeCornea (clearLayer -> Optics glint + bloom)
    }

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

    if (withRealEyes) {
        // Real eye globes + clear-layer cornea domes seated at anatomically normal spacing behind the bangs.
        Mesh eyeGlobeMesh{};
        eyeGlobeMesh.objectCount = 1u;
        Mesh eyeCorneaMesh{};
        eyeCorneaMesh.objectCount = 1u;
        eyeCorneaMesh.clear = true;
        for (float sx : {-0.024f, 0.024f}) {
            const glm::vec3 eyeC{sx, 0.010f, 0.072f};
            appendEllipsoid(eyeGlobeMesh, eyeC, {0.0135f, 0.0135f, 0.0135f}, 20u, 28u, 7u);
            appendEllipsoid(eyeCorneaMesh, eyeC + glm::vec3(0.0f, 0.0f, 0.0018f),
                            {0.0142f, 0.0142f, 0.0142f}, 20u, 28u, 8u);
        }
        s.meshes.push_back(std::move(eyeGlobeMesh));
        s.objects.push_back({static_cast<uint32_t>(s.meshes.size() - 1u), headMat, headMat});
        s.meshes.push_back(std::move(eyeCorneaMesh));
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

    // Warm up cleanly across 40 ticks so gravity settles before capturing the clean reference,
    // switching DOM 512 -> 256 -> 512 mid-warmup to exercise both sizes under validation.
    constexpr uint32_t kWarmTicks = 40u;
    for (uint32_t f = 0; f < kWarmTicks; ++f) {
        driver.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1u) / 60.0f), wind, sim);
        cfg.domSize = (f == 4u || f == 5u) ? 256u : 512u;
        renderer.setHairConfig(cfg);
        renderer.draw(cam, nullptr, f + 1u == kWarmTicks, 1.0f / 60.0f);
    }
    std::vector<uint8_t> cleanRgba;
    renderer.copyCapturedRgba(cleanRgba);
    renderer.save((outDir / "poison_before.png").string());

    // 1. Pre-composite poison tripwire: poison raw hairHistory before composite and prove non-finite counter triggers.
    const auto cleanRaw = renderer.hairRenderer()->countNonFiniteTargets();
    if (cleanRaw.rawPixels != 0u || cleanRaw.historyPixels != 0u || cleanRaw.indirectTilePixels != 0u) {
        throw std::runtime_error("Clean hair targets unexpectedly contained non-finite pixels");
    }
    renderer.hairRenderer()->poisonHistoryTargets();
    const auto trippedRaw = renderer.hairRenderer()->countNonFiniteTargets();
    if (trippedRaw.historyPixels == 0u) {
        throw std::runtime_error("Poison tripwire FAILED: countNonFiniteTargets() did not detect poisoned hairHistory");
    }
    std::cout << "Poison tripwire VERIFIED RED: deliberate hairHistory poison detected "
              << trippedRaw.historyPixels << " non-finite pixels before composite\n";

    // Run 1 frame after poisoning hairHistory: hairTaaCS must self-heal to 0 non-finite raw/history pixels.
    driver.stepTick(rig.pose(glm::mat4(1.0f), float(kWarmTicks + 1u) / 60.0f), wind, sim);
    renderer.draw(cam, nullptr, true, 1.0f / 60.0f);
    const auto healedHist = renderer.hairRenderer()->countNonFiniteTargets();
    if (healedHist.rawPixels != 0u || healedHist.historyPixels != 0u || healedHist.indirectTilePixels != 0u) {
        throw std::runtime_error("Hair history poison did not self-heal on next frame");
    }

    // 2. Poison guide 0 tip point with (qNaN, +Inf, -Inf) right before display expand!
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    driver.stepTick(rig.pose(glm::mat4(1.0f), float(kWarmTicks + 2u) / 60.0f), wind, sim);
    renderer.hairRenderer()->setPreDisplayHook([&](VkCommandBuffer cmd) {
        sim.recordPoisonGuidePoint(cmd, 15u, {qnan, inf, -inf});
    });
    renderer.draw(cam, nullptr, true, 1.0f / 60.0f);
    const auto poisonGuideRaw = renderer.hairRenderer()->countNonFiniteTargets();
    const size_t poisonGuideHdr = renderer.countNonFiniteHdr();
    if (poisonGuideRaw.rawPixels != 0u || poisonGuideRaw.historyPixels != 0u ||
        poisonGuideRaw.indirectTilePixels != 0u || poisonGuideHdr != 0u) {
        throw std::runtime_error("Poisoned guide leaked non-finite pixels into raw hair or HDR targets");
    }
    std::vector<uint8_t> poisonedRgba;
    renderer.copyCapturedRgba(poisonedRgba);
    renderer.save((outDir / "poison_frame.png").string());

    // Next tick: solver detects fault and resets guide cleanly; verify recovery and 0 non-finite raw & HDR pixels.
    driver.stepTick(rig.pose(glm::mat4(1.0f), float(kWarmTicks + 3u) / 60.0f), wind, sim);
    renderer.draw(cam, nullptr, true, 1.0f / 60.0f);
    const auto recRaw = renderer.hairRenderer()->countNonFiniteTargets();
    const size_t recHdr = renderer.countNonFiniteHdr();
    const size_t totalPoisonHdr = poisonGuideHdr + recHdr;
    if (recRaw.rawPixels != 0u || recRaw.historyPixels != 0u ||
        recRaw.indirectTilePixels != 0u || recHdr != 0u) {
        throw std::runtime_error("Recovered frame still had non-finite pixels in raw hair or HDR targets");
    }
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
    constexpr double kMaxRecoveryMeanDiff = 1.0;
    std::cout << "Poison check: raw/history/tile/hdr non-finite=" << totalPoisonHdr
              << " on poisoned & recovery frames; mean RGB diff vs clean = "
              << std::fixed << std::setprecision(3) << meanAbsDiff
              << " / 255 (limit <= " << kMaxRecoveryMeanDiff << ")\n";
    if (meanAbsDiff > kMaxRecoveryMeanDiff) {
        throw std::runtime_error("Poison recovery mean RGB diff exceeded limit: " + std::to_string(meanAbsDiff));
    }

    // 3. DOM radius quantization: verify quantized DOM texel size stays steady across a 30-frame wind gust.
    const float windStartSec = float(kWarmTicks + 3u) / 60.0f;
    wind.fn = [windStartSec](float t) {
        const float env = std::sin(std::clamp((t - windStartSec) / 0.5f, 0.0f, 1.0f) * kPi);
        return glm::vec3(6.0f * env, 0.8f * env, 1.2f * env);
    };
    float prevDomTexel = renderer.hairRenderer()->lastDomTexelSizeMeters();
    uint32_t domTexelTransitions = 0u;
    for (uint32_t f = 0; f < 30u; ++f) {
        driver.stepTick(rig.pose(glm::mat4(1.0f), float(kWarmTicks + 4u + f) / 60.0f), wind, sim);
        renderer.draw(cam, nullptr, false, 1.0f / 60.0f);
        const float curTexel = renderer.hairRenderer()->lastDomTexelSizeMeters();
        if (std::abs(curTexel - prevDomTexel) > 1e-6f) {
            ++domTexelTransitions;
            prevDomTexel = curTexel;
        }
    }
    std::cout << "DOM radius quantization under 30f wind: finalTexel=" << prevDomTexel * 1000.0f
              << " mm, stepTransitions=" << domTexelTransitions << "\n";
    if (domTexelTransitions > 4u) {
        throw std::runtime_error("DOM radius quantization check failed: texel size changed too often under wind");
    }

    // Exercise live visible=false -> visible=true toggle under validation and prove hidden matches detached pixels.
    {
        Scene scDet = buildHairTestScene({0.85f, 0.42f, 0.30f}, true, nullptr);
        Renderer rDet(gpu, scDet, opt);
        for (uint32_t f = 0; f < 4u; ++f) rDet.draw(cam, nullptr, f == 3u, 1.0f / 60.0f);
        std::vector<uint8_t> detRefRgba;
        rDet.copyCapturedRgba(detRefRgba);

        Scene scTog = buildHairTestScene({0.85f, 0.42f, 0.30f}, true, nullptr);
        Renderer rTog(gpu, scTog, opt);
        HairSimGpu simTog(gpu, bundle.groom);
        FixedStepDriver drvTog;
        ScriptWind wZero;
        drvTog.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wZero, simTog);
        rTog.attachHair(&simTog, bundle.localMin, bundle.localMax);
        HairFrameConfig tCfg = cfg;
        tCfg.visible = false;
        rTog.setHairConfig(tCfg);
        for (uint32_t f = 0; f < 4u; ++f) rTog.draw(cam, nullptr, f == 3u, 1.0f / 60.0f);
        std::vector<uint8_t> hidRgba;
        rTog.copyCapturedRgba(hidRgba);
        uint64_t hidDiffPx = 0u;
        for (size_t i = 0; i < detRefRgba.size(); i += 4u) {
            if (detRefRgba[i] != hidRgba[i] || detRefRgba[i + 1] != hidRgba[i + 1] || detRefRgba[i + 2] != hidRgba[i + 2])
                ++hidDiffPx;
        }
        if (hidDiffPx != 0u) {
            throw std::runtime_error("Hidden hair pixel parity vs detached failed: diffPx=" + std::to_string(hidDiffPx));
        }

        cfg.visible = false;
        renderer.setHairConfig(cfg);
        for (uint32_t f = 0; f < 3u; ++f) renderer.draw(cam, nullptr, f == 2u, 1.0f / 60.0f);
        cfg.visible = true;
        renderer.setHairConfig(cfg);
        for (uint32_t f = 0; f < 3u; ++f) {
            driver.stepTick(rig.pose(glm::mat4(1.0f), float(44u + f) / 60.0f), wind, sim);
            renderer.draw(cam, nullptr, f == 2u, 1.0f / 60.0f);
        }
        std::cout << "Live visible=true->false->true graph switch & hidden-vs-detached parity: diffPx=" << hidDiffPx << "\n";
    }

    // 4. Render-scale step: prove hair temporal age survives across an automatic scale-down step.
    uint32_t scaleStepsObserved = 0u;
    uint32_t scaleStepsPreserved = 0u;
    double scaleStepMinPreservedRatio = 1.0;
    double scaleStepMeanAge = 0.0;
    uint32_t scaleStepMaxAge = 0u;
    {
        Scene scScale = buildHairTestScene({0.85f, 0.42f, 0.30f}, false, nullptr);
        Options sOpt = makeCaptureOptions(960u, 540u);
        sOpt.renderScale.automatic = true;
        sOpt.renderScale.budgetMs = 0.05f; // Force automatic scale-down step cleanly after 16-frame window
        Renderer rScale(gpu, scScale, sOpt);
        HairSimGpu simScale(gpu, bundle.groom);
        FixedStepDriver drvS;
        ScriptWind wZero;
        drvS.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wZero, simScale);
        rScale.attachHair(&simScale, bundle.localMin, bundle.localMax);
        rScale.setHairConfig(cfg);
        VkExtent2D prevSz{0u, 0u};
        for (uint32_t f = 0; f < 22u; ++f) {
            drvS.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1u) / 60.0f), wZero, simScale);
            rScale.draw(cam, nullptr, f == 21u, 1.0f / 60.0f);
            if (prevSz.width != 0u &&
                (rScale.timing.renderSize.width != prevSz.width || rScale.timing.renderSize.height != prevSz.height)) {
                ++scaleStepsObserved;
                const auto age = rScale.hairRenderer()->readHistoryAgeStats();
                const double ratio = age.coveredPixels > 0u
                    ? static_cast<double>(age.preservedPixels) / static_cast<double>(age.coveredPixels) : 0.0;
                scaleStepMinPreservedRatio = std::min(scaleStepMinPreservedRatio, ratio);
                scaleStepMeanAge = age.meanAge;
                scaleStepMaxAge = age.maxAge;
                std::cout << "  Scale step at frame " << f << " (" << prevSz.width << "x" << prevSz.height
                          << " -> " << rScale.timing.renderSize.width << "x" << rScale.timing.renderSize.height
                          << "): covered=" << age.coveredPixels << ", preserved(age>=2)=" << age.preservedPixels
                          << " (" << std::fixed << std::setprecision(1) << (ratio * 100.0) << "%)"
                          << ", meanAge=" << std::setprecision(2) << age.meanAge
                          << ", maxAge=" << age.maxAge << "\n";
                if (age.coveredPixels > 100u && ratio >= 0.50 && age.maxAge >= 2u && age.meanAge >= 2.0) {
                    ++scaleStepsPreserved;
                }
            }
            prevSz = rScale.timing.renderSize;
        }
        const auto sRaw = rScale.hairRenderer()->countNonFiniteTargets();
        if (scaleStepsObserved == 0u || scaleStepsPreserved != scaleStepsObserved ||
            sRaw.rawPixels != 0u || sRaw.historyPixels != 0u) {
            throw std::runtime_error("Render-scale step history-age check failed (observed=" +
                                     std::to_string(scaleStepsObserved) + ", preserved=" +
                                     std::to_string(scaleStepsPreserved) + ")");
        }
        std::cout << "Render-scale step with hair attached: stepsObserved=" << scaleStepsObserved
                  << ", stepsPreserved=" << scaleStepsPreserved
                  << ", finalRenderSize=" << prevSz.width << "x" << prevSz.height << ", rawNonFinite=0\n";
    }

    // 5. Live strand crop expansion: pinned outer flyaway wisp reaching +0.30 m past the proxy;
    //    prove the exact projected wisp tip starts outside proxy-only crop0 and lands strictly inside crop3.
    bool flyawayCropCovered = false;
    {
        auto bFar = bundle;
        const auto& rs0 = bFar.groom.strands[0];
        const auto& gs0 = bFar.groom.guides[rs0.guides[0]];
        for (uint32_t k = 0; k < gs0.pointCount; ++k) {
            const float s = static_cast<float>(k) / static_cast<float>(gs0.pointCount - 1u);
            auto& gp = bFar.groom.guidePoints[gs0.firstPoint + k];
            gp.restPosition.x += 0.30f * s;
            gp.invMass = 0.0f; // Pin guide so the exact deformed tip position is known deterministically
        }
        for (uint32_t k = 1; k < rs0.pointCount; ++k) {
            const float s = static_cast<float>(k) / static_cast<float>(rs0.pointCount - 1u);
            bFar.groom.strandPoints[rs0.firstPoint + k].restPosition.x += 0.30f * s;
        }
        // Only follow pinned guide 0 for strand 0 so expand places its tip at the exact extended position.
        bFar.groom.strands[0].weights[0] = 1.0f;
        bFar.groom.strands[0].weights[1] = 0.0f;
        bFar.groom.strands[0].weights[2] = 0.0f;
        const glm::vec3 tipLocal = bFar.groom.strandPoints[rs0.firstPoint + rs0.pointCount - 1u].restPosition;

        Scene scFar = buildHairTestScene({0.85f, 0.42f, 0.30f}, false, nullptr);
        Options fOpt = makeCaptureOptions(1280u, 720u);
        Renderer rFar(gpu, scFar, fOpt);
        HairSimGpu simFar(gpu, bFar.groom);
        FixedStepDriver drvF;
        ScriptWind wZero;
        drvF.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wZero, simFar);
        // Deliberately pass tight proxy-only initial bounds so ONLY live strand-bounds readback can widen the crop!
        rFar.attachHair(&simFar, {-0.18f, -0.22f, -0.18f}, {0.18f, 0.16f, 0.18f});
        rFar.setHairConfig(cfg);
        Camera farCam;
        farCam.eye = {0.0f, kHeadBindY - 0.01f, 1.40f};
        farCam.verticalFov = 42.0f;
        farCam.aimAt({0.0f, kHeadBindY - 0.02f, 0.0f});
        glm::uvec4 crop0{}, crop3{};
        for (uint32_t f = 0; f < 4u; ++f) {
            drvF.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1u) / 60.0f), wZero, simFar);
            rFar.draw(farCam, nullptr, false, 1.0f / 60.0f);
            if (f == 0u) crop0 = rFar.hairRenderer()->lastCropRect();
            if (f == 3u) crop3 = rFar.hairRenderer()->lastCropRect();
        }
        const glm::vec4 tipWorld = simFar.headTransform() * glm::vec4(tipLocal, 1.0f);
        const glm::vec4 tipClip = farCam.viewProjection(1280.0f / 720.0f) * tipWorld;
        const float tipPx = (0.5f * tipClip.x / tipClip.w + 0.5f) * 1280.0f;
        const float tipPy = (0.5f * tipClip.y / tipClip.w + 0.5f) * 720.0f;
        const bool outsideFrame0 = tipPx >= static_cast<float>(crop0.x + crop0.z);
        const bool insideFrame3 = tipPx >= static_cast<float>(crop3.x) &&
                                  tipPx < static_cast<float>(crop3.x + crop3.z) &&
                                  tipPy >= static_cast<float>(crop3.y) &&
                                  tipPy < static_cast<float>(crop3.y + crop3.w);
        flyawayCropCovered = outsideFrame0 && insideFrame3;
        std::cout << "Live strand crop expansion: projectedTip=(" << std::fixed << std::setprecision(1)
                  << tipPx << "," << tipPy << "), frame0=[" << crop0.x << ".." << (crop0.x + crop0.z)
                  << "], frame3=[" << crop3.x << ".." << (crop3.x + crop3.z) << "] x ["
                  << crop3.y << ".." << (crop3.y + crop3.w) << "] (outside0=" << (outsideFrame0 ? "YES" : "NO")
                  << ", inside3=" << (insideFrame3 ? "YES" : "NO") << ")\n";
        if (!flyawayCropCovered) {
            throw std::runtime_error("Live strand crop check failed: projected wisp tip not covered by live strand crop");
        }
    }

    // 6. Odd-column isolated wisp indirect cache: isolated 1-px vertical wisp pinned strictly to an odd pixel column (x=321.5).
    //    Subtract an identical run with hair hidden (visible=false) at the same frame index so ONLY
    //    actual wisp pixels count; if hairIndirectTileCS skips odd columns the wisp renders black
    //    (shownLuma <= hiddenLuma) and oddWispLitPx drops to 0.
    uint32_t oddWispLitPx = 0u;
    uint32_t oddWispCoveredPx = 0u;
    {
        // Compute exact world x that projects to x = 321.5 (center of odd column 321) at z = 0.12 from eye z = 0.65.
        constexpr uint32_t kWW = 640u, kWH = 360u;
        const float distZ = 0.65f - 0.12f;
        const float pxWorld = (2.0f * distZ * std::tan(glm::radians(36.0f * 0.5f))) / static_cast<float>(kWH);
        const float oddColX = 1.5f * pxWorld; // x = 321.5 -> strictly inside odd column 321 (even cols 320/322 untouched by 0.5px vis ribbon)

        GroomAsset wg{};
        wg.skeletonKey = 0x5441544152413036ULL;
        wg.rootJoint = RenderRig::kHeadJoint;
        wg.bindGravity = {0.0f, -9.81f, 0.0f};
        GroomGuideStrand gs{};
        gs.firstPoint = 0u;
        gs.pointCount = 8u;
        gs.flags = groomHeroWisp;
        wg.guides.push_back(gs);
        for (uint32_t k = 0; k < 8u; ++k) {
            const float s = static_cast<float>(k) / 7.0f;
            GroomGuidePoint gp{};
            gp.restPosition = {oddColX, 0.11f - 0.22f * s, 0.12f};
            gp.invMass = 0.0f; // Pinned so strand stays strictly on odd column 321
            gp.restLength = 0.22f / 7.0f;
            gp.restFrame = {1.0f, 0.0f, 0.0f, 0.0f};
            gp.globalOmega = 20.0f;
            gp.bendCompliance = 1e-4f;
            gp.inertiaScale = 0.2f;
            gp.radius = 4.5e-5f;
            wg.guidePoints.push_back(gp);
        }
        GroomRenderStrand rs{};
        rs.firstPoint = 0u;
        rs.pointCount = 8u;
        rs.guides[0] = 0u;
        rs.weights[0] = 1.0f;
        rs.flags = groomHeroWisp;
        rs.rootRadius = 4.5e-5f;
        rs.tipRadius = 4.5e-5f;
        rs.colorSeed = 17u;
        rs.cuticleTiltRad = 0.035f;
        wg.strands.push_back(rs);
        for (uint32_t k = 0; k < 8u; ++k) {
            wg.strandPoints.push_back({wg.guidePoints[k].restPosition, static_cast<float>(k) / 7.0f});
        }

        auto makeWispScene = [&]() {
            Scene sc = buildHairTestScene({0.85f, 0.42f, 0.30f}, false, nullptr);
            // Darken wall and head behind the wisp so in View::indirect the background is dark (~15/255)
            // while sky bounce lights the pale wisp brightly (~70-120/255) ONLY when indirectTile hits it.
            sc.materials[1].color = {0.015f, 0.015f, 0.015f};
            sc.materials[2].color = {0.015f, 0.015f, 0.015f};
            sc.materials[6].color = {0.015f, 0.015f, 0.015f};
            return sc;
        };

        Options wOpt = makeCaptureOptions(kWW, kWH);
        wOpt.settings.view = View::indirect;
        wOpt.settings.filter = false; // Zero jitter so the vertical wisp stays pinned on odd column 321

        Camera wCam;
        wCam.eye = {0.0f, kHeadBindY, 0.65f};
        wCam.verticalFov = 36.0f;
        wCam.aimAt({0.0f, kHeadBindY, 0.12f});

        HairFrameConfig wCfg{};
        wCfg.activeStrandCount = 1u;
        wCfg.domSize = 0u;
        wCfg.material.baseAlbedo = {0.65f, 0.62f, 0.60f};

        // Run 1: hair hidden (visible=false) at frame 0 (rotOff=(0,0) -> column 320, misses column 321).
        std::vector<uint8_t> rgbaHidden;
        {
            Scene scH = makeWispScene();
            Renderer rH(gpu, scH, wOpt);
            HairSimGpu simH(gpu, wg);
            FixedStepDriver drvH;
            ScriptWind wZero;
            drvH.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wZero, simH);
            rH.attachHair(&simH, {-0.05f, -0.14f, 0.08f}, {0.05f, 0.14f, 0.16f});
            HairFrameConfig hCfg = wCfg;
            hCfg.visible = false;
            rH.setHairConfig(hCfg);
            rH.draw(wCam, nullptr, true, 1.0f / 60.0f);
            rH.copyCapturedRgba(rgbaHidden);
        }

        // Run 2: hair shown (visible=true) at the exact same frame 0 & seed so non-wisp background cancels identically.
        std::vector<uint8_t> rgbaShown;
        glm::uvec4 wCrop{};
        {
            Scene scS = makeWispScene();
            Renderer rS(gpu, scS, wOpt);
            HairSimGpu simS(gpu, wg);
            FixedStepDriver drvS;
            ScriptWind wZero;
            drvS.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wZero, simS);
            rS.attachHair(&simS, {-0.05f, -0.14f, 0.08f}, {0.05f, 0.14f, 0.16f});
            rS.setHairConfig(wCfg);
            rS.draw(wCam, nullptr, true, 1.0f / 60.0f);
            rS.copyCapturedRgba(rgbaShown);
            wCrop = rS.hairRenderer()->lastCropRect();
        }

        for (uint32_t y = wCrop.y; y < wCrop.y + wCrop.w; ++y) {
            for (uint32_t x = wCrop.x; x < wCrop.x + wCrop.z; ++x) {
                if ((x & 1u) == 0u) continue;
                const size_t i = (size_t(y) * kWW + x) * 4u;
                const int lH = std::max({int(rgbaHidden[i]), int(rgbaHidden[i + 1]), int(rgbaHidden[i + 2])});
                const int lS = std::max({int(rgbaShown[i]), int(rgbaShown[i + 1]), int(rgbaShown[i + 2])});
                if (std::abs(lS - lH) > 4) ++oddWispCoveredPx;
                if (lS > lH + 15) ++oddWispLitPx;
            }
        }
        std::cout << "Odd-column 1-px vertical wisp indirect cache (subtracted vs hidden): coveredOddPx="
                  << oddWispCoveredPx << ", litOddWispPx=" << oddWispLitPx << "\n";
        if (oddWispLitPx < 20u || oddWispLitPx > 800u) {
            throw std::runtime_error("Odd-column wisp indirect check failed: unexpected lit odd-column wisp pixel count " +
                                     std::to_string(oddWispLitPx));
        }
    }

    // 7. Sun-shadow refresh for moving, teleported, hidden, and detached strand hair via ShadowDirtyList.
    //    Settle 70 frames (past the 64-frame shadowHistory confidence cap) in front of a bright sunlit plaster
    //    wall with mannequin body moved off-screen so ONLY strand hair casts shadow on the wall, then evaluate
    //    on exact transition frame f=70 across: (a) 0.54 m step move, (b) 2.0 m teleport reset, (c) hide, (d) detach.
    double shadowLagMean = 0.0;
    double shadowLagFrac = 0.0;
    double newShadowLagMean = 0.0;
    double teleportLagMean = 0.0;
    double hideLagMean = 0.0;
    double detachLagMean = 0.0;
    uint32_t oldShadowPx = 0u;
    uint32_t newShadowPx = 0u;
    {
        constexpr uint32_t kSW = 640u, kSH = 360u;
        constexpr uint32_t kSettleF = 70u;
        const glm::vec3 wallSun = glm::normalize(glm::vec3(0.32f, 0.28f, 0.90f));
        auto makeShadowWallScene = [&]() {
            Scene sc = buildHairTestScene(wallSun, false, nullptr, true);
            Mesh wall{};
            wall.objectCount = 1u;
            appendBox(wall, {0.0f, kHeadBindY, -0.55f}, {2.5f, 1.8f, 0.05f}, 1u);
            sc.meshes[0] = std::move(wall);
            const glm::mat4 hiddenPos = glm::translate(glm::mat4(1.0f), {0.0f, -20.0f, 0.0f});
            sc.objects[1].transform = sc.objects[1].previous = hiddenPos;
            sc.objects[2].transform = sc.objects[2].previous = hiddenPos;
            return sc;
        };
        Camera sCam;
        sCam.eye = {0.0f, kHeadBindY - 0.02f, 1.35f};
        sCam.verticalFov = 38.0f;
        sCam.aimAt({0.0f, kHeadBindY - 0.02f, -0.55f});
        Options sOpt = makeCaptureOptions(kSW, kSH);

        const glm::mat4 leftRoot = glm::translate(glm::mat4(1.0f), {-0.24f, 0.0f, 0.0f});
        const glm::mat4 rightRoot = glm::translate(glm::mat4(1.0f), {0.30f, 0.0f, 0.0f});
        const glm::mat4 teleportRoot = glm::translate(glm::mat4(1.0f), {1.76f, 0.0f, 0.0f}); // 2.0 m jump -> triggers reset()

        GroomAsset rigidGroom = bundle.groom;
        for (auto& gp : rigidGroom.guidePoints) gp.invMass = 0.0f;

        // Run A: hair settles at leftRoot for 70 frames, then steps 0.54 m to rightRoot on f=70.
        std::vector<uint8_t> beforeMoveRgba, afterMoveRgba;
        {
            Scene sc = makeShadowWallScene();
            Renderer r(gpu, sc, sOpt);
            HairSimGpu simS(gpu, rigidGroom);
            FixedStepDriver drvS;
            ScriptWind wZero;
            drvS.stepTick(rig.pose(leftRoot, 0.0f), wZero, simS);
            r.attachHair(&simS, bundle.localMin, bundle.localMax);
            HairFrameConfig hCfg{};
            hCfg.activeStrandCount = 20000u;
            hCfg.domSize = 512u;
            r.setHairConfig(hCfg);
            for (uint32_t f = 0; f <= kSettleF; ++f) {
                const glm::mat4 root = f < kSettleF ? leftRoot : rightRoot;
                drvS.stepTick(rig.pose(root, static_cast<float>(f + 1u) / 60.0f), wZero, simS);
                r.draw(sCam, nullptr, f == kSettleF - 1u || f == kSettleF, 1.0f / 60.0f);
                if (f == kSettleF - 1u) r.copyCapturedRgba(beforeMoveRgba);
                if (f == kSettleF) r.copyCapturedRgba(afterMoveRgba);
            }
        }

        // Run B: stationary reference at rightRoot for all 71 frames (exact same frame index 70).
        std::vector<uint8_t> refRightRgba;
        {
            Scene sc = makeShadowWallScene();
            Renderer r(gpu, sc, sOpt);
            HairSimGpu simS(gpu, rigidGroom);
            FixedStepDriver drvS;
            ScriptWind wZero;
            drvS.stepTick(rig.pose(rightRoot, 0.0f), wZero, simS);
            r.attachHair(&simS, bundle.localMin, bundle.localMax);
            HairFrameConfig hCfg{};
            hCfg.activeStrandCount = 20000u;
            hCfg.domSize = 512u;
            r.setHairConfig(hCfg);
            for (uint32_t f = 0; f <= kSettleF; ++f) {
                drvS.stepTick(rig.pose(rightRoot, static_cast<float>(f + 1u) / 60.0f), wZero, simS);
                r.draw(sCam, nullptr, f == kSettleF, 1.0f / 60.0f);
                if (f == kSettleF) r.copyCapturedRgba(refRightRgba);
            }
        }

        // Run C: clean sunlit wall reference with no hair at all (exact same frame index 70).
        std::vector<uint8_t> refNoHairRgba;
        {
            Scene sc = makeShadowWallScene();
            Renderer r(gpu, sc, sOpt);
            for (uint32_t f = 0; f <= kSettleF; ++f) {
                r.draw(sCam, nullptr, f == kSettleF, 1.0f / 60.0f);
                if (f == kSettleF) r.copyCapturedRgba(refNoHairRgba);
            }
        }

        // Run D: settle 70 frames at leftRoot, then 2.0 m teleport jump (triggers FixedStepDriver::needsReset -> sim.reset).
        std::vector<uint8_t> afterTeleportRgba;
        {
            Scene sc = makeShadowWallScene();
            Renderer r(gpu, sc, sOpt);
            HairSimGpu simS(gpu, rigidGroom);
            FixedStepDriver drvS;
            ScriptWind wZero;
            drvS.stepTick(rig.pose(leftRoot, 0.0f), wZero, simS);
            r.attachHair(&simS, bundle.localMin, bundle.localMax);
            HairFrameConfig hCfg{};
            hCfg.activeStrandCount = 20000u;
            hCfg.domSize = 512u;
            r.setHairConfig(hCfg);
            bool resetTriggered = false;
            for (uint32_t f = 0; f <= kSettleF; ++f) {
                const glm::mat4 root = f < kSettleF ? leftRoot : teleportRoot;
                const bool didReset = drvS.stepTick(rig.pose(root, static_cast<float>(f + 1u) / 60.0f), wZero, simS);
                if (f == kSettleF) resetTriggered = didReset;
                r.draw(sCam, nullptr, f == kSettleF, 1.0f / 60.0f);
                if (f == kSettleF) r.copyCapturedRgba(afterTeleportRgba);
            }
            if (!resetTriggered) throw std::runtime_error("2.0 m teleport did not trigger FixedStepDriver reset()");
        }

        // Run E: settle 70 frames at leftRoot, then hide hair (visible=false) on f=70.
        std::vector<uint8_t> afterHideRgba;
        {
            Scene sc = makeShadowWallScene();
            Renderer r(gpu, sc, sOpt);
            HairSimGpu simS(gpu, rigidGroom);
            FixedStepDriver drvS;
            ScriptWind wZero;
            drvS.stepTick(rig.pose(leftRoot, 0.0f), wZero, simS);
            r.attachHair(&simS, bundle.localMin, bundle.localMax);
            HairFrameConfig hCfg{};
            hCfg.activeStrandCount = 20000u;
            hCfg.domSize = 512u;
            r.setHairConfig(hCfg);
            for (uint32_t f = 0; f <= kSettleF; ++f) {
                if (f == kSettleF) {
                    hCfg.visible = false;
                    r.setHairConfig(hCfg);
                } else {
                    drvS.stepTick(rig.pose(leftRoot, static_cast<float>(f + 1u) / 60.0f), wZero, simS);
                }
                r.draw(sCam, nullptr, f == kSettleF, 1.0f / 60.0f);
                if (f == kSettleF) r.copyCapturedRgba(afterHideRgba);
            }
        }

        // Run F: settle 70 frames at leftRoot, then detachHair() on f=70.
        std::vector<uint8_t> afterDetachRgba;
        {
            Scene sc = makeShadowWallScene();
            Renderer r(gpu, sc, sOpt);
            HairSimGpu simS(gpu, rigidGroom);
            FixedStepDriver drvS;
            ScriptWind wZero;
            drvS.stepTick(rig.pose(leftRoot, 0.0f), wZero, simS);
            r.attachHair(&simS, bundle.localMin, bundle.localMax);
            HairFrameConfig hCfg{};
            hCfg.activeStrandCount = 20000u;
            hCfg.domSize = 512u;
            r.setHairConfig(hCfg);
            for (uint32_t f = 0; f <= kSettleF; ++f) {
                if (f == kSettleF) {
                    r.detachHair();
                } else {
                    drvS.stepTick(rig.pose(leftRoot, static_cast<float>(f + 1u) / 60.0f), wZero, simS);
                }
                r.draw(sCam, nullptr, f == kSettleF, 1.0f / 60.0f);
                if (f == kSettleF) r.copyCapturedRgba(afterDetachRgba);
            }
        }

        double lagSum = 0.0, newLagSum = 0.0, tpLagSum = 0.0, hideLagSum = 0.0, detLagSum = 0.0;
        uint32_t lagPx = 0u;
        for (uint32_t y = 40u; y < kSH - 40u; ++y) {
            for (uint32_t x = 40u; x < kSW - 40u; ++x) {
                const size_t i = (size_t(y) * kSW + x) * 4u;
                auto lumaOf = [](const std::vector<uint8_t>& im, size_t idx) {
                    return 0.2126 * im[idx] + 0.7152 * im[idx + 1] + 0.0722 * im[idx + 2];
                };
                const double lBefore = lumaOf(beforeMoveRgba, i);
                const double lAfter = lumaOf(afterMoveRgba, i);
                const double lRef = lumaOf(refRightRgba, i);
                const double lClean = lumaOf(refNoHairRgba, i);
                if (lRef > 225.0 && lBefore > 155.0 && (lRef - lBefore) > 20.0) {
                    ++oldShadowPx;
                    const double lag = std::max(0.0, lRef - lAfter);
                    lagSum += lag;
                    if (lag > 12.0) ++lagPx;
                    tpLagSum += std::max(0.0, lClean - lumaOf(afterTeleportRgba, i));
                    hideLagSum += std::max(0.0, lClean - lumaOf(afterHideRgba, i));
                    detLagSum += std::max(0.0, lClean - lumaOf(afterDetachRgba, i));
                }
                if (lBefore > 225.0 && lRef > 155.0 && (lBefore - lRef) > 20.0) {
                    ++newShadowPx;
                    newLagSum += std::max(0.0, lAfter - lRef);
                }
            }
        }
        shadowLagMean = oldShadowPx > 0u ? lagSum / static_cast<double>(oldShadowPx) : 999.0;
        shadowLagFrac = oldShadowPx > 0u ? static_cast<double>(lagPx) / static_cast<double>(oldShadowPx) : 1.0;
        newShadowLagMean = newShadowPx > 0u ? newLagSum / static_cast<double>(newShadowPx) : 999.0;
        teleportLagMean = oldShadowPx > 0u ? tpLagSum / static_cast<double>(oldShadowPx) : 999.0;
        hideLagMean = oldShadowPx > 0u ? hideLagSum / static_cast<double>(oldShadowPx) : 999.0;
        detachLagMean = oldShadowPx > 0u ? detLagSum / static_cast<double>(oldShadowPx) : 999.0;
        saveSideBySide(outDir / "moving_hair_shadow_refresh.png", beforeMoveRgba, afterMoveRgba, kSW, kSH);
        saveSideBySide(outDir / "moving_hair_shadow_after_vs_ref.png", afterMoveRgba, refRightRgba, kSW, kSH);
        std::cout << "Moving/teleported/hidden/detached hair shadow refresh (70f settle, exact f=70): "
                  << "oldShadowPx=" << oldShadowPx
                  << ", stepOldLag=" << std::fixed << std::setprecision(3) << shadowLagMean
                  << "/255 (>" << 12 << ": " << std::setprecision(1) << (shadowLagFrac * 100.0) << "%)"
                  << ", stepNewLag=" << std::setprecision(3) << newShadowLagMean << "/255"
                  << ", teleport2mLag=" << teleportLagMean << "/255"
                  << ", hideLag=" << hideLagMean << "/255"
                  << ", detachLag=" << detachLagMean << "/255\n";
        constexpr double kLagLimit = 12.0;
        if (oldShadowPx < 300u || newShadowPx < 300u ||
            shadowLagMean > kLagLimit || shadowLagFrac > 0.05 || newShadowLagMean > kLagLimit ||
            teleportLagMean > kLagLimit || hideLagMean > kLagLimit || detachLagMean > kLagLimit) {
            throw std::runtime_error("Hair sun-shadow refresh check failed: stepOld=" +
                                     std::to_string(shadowLagMean) + ", stepNew=" + std::to_string(newShadowLagMean) +
                                     ", teleport2m=" + std::to_string(teleportLagMean) +
                                     ", hide=" + std::to_string(hideLagMean) +
                                     ", detach=" + std::to_string(detachLagMean));
        }
    }

    // 8. Fallback hair-card suppression across raster, ray scene (mirror), and sun shadows:
    //    proves BOTH directions (cards hidden on exact switch frame when strands show; cards back when
    //    hidden or detached), UINT32_MAX hides nothing, and brows/lashes/tie cord are never hidden.
    uint32_t fbRasterDet = 0, fbRasterNoHide = 0, fbRasterShown = 0, fbRasterHidden = 0, fbRasterReDet = 0;
    uint32_t fbMirrorDet = 0, fbMirrorShown = 0, fbMirrorHidden = 0;
    double fbShadowDropDet = 0.0, fbShadowDropShown = 0.0, fbShadowDropHidden = 0.0;
    uint32_t browDet = 0, browShown = 0, lashDet = 0, lashShown = 0, tieDet = 0, tieShown = 0;
    {
        constexpr uint32_t kFW = 640u, kFH = 360u;
        const glm::vec3 fbSun = glm::normalize(glm::vec3(0.30f, 0.25f, 0.92f));
        uint32_t fallbackObj = 0u;
        auto makeFallbackScene = [&]() {
            Scene s = buildHairTestScene(fbSun, true, nullptr, true, {0.48f, kHeadBindY, -0.05f}, -42.0f);
            // Sunlit plaster wall directly behind the scene at z = -0.55 m to catch the card's sun shadow cleanly.
            Mesh wall{};
            wall.objectCount = 1u;
            appendBox(wall, {0.0f, kHeadBindY, -0.55f}, {2.5f, 1.8f, 0.05f}, 1u);
            s.meshes[0] = std::move(wall);
            // Hide mannequin head/torso far below so shadows and mirror stay unobstructed and unambiguous.
            const glm::mat4 under = glm::translate(glm::mat4(1.0f), {0.0f, -20.0f, 0.0f});
            s.objects[1].transform = s.objects[1].previous = under;
            s.objects[2].transform = s.objects[2].previous = under;

            auto addColorMat = [&](glm::vec3 col) -> uint32_t {
                Material m = s.materials[1];
                m.color = col;
                m.roughness = 0.85f;
                m.metallic = 0.0f;
                s.materials.push_back(m);
                return static_cast<uint32_t>(s.materials.size() - 1u);
            };
            const uint32_t matCard = addColorMat({0.95f, 0.01f, 0.01f});  // Vivid crimson hair-card fallback
            const uint32_t matBrow = addColorMat({0.01f, 0.92f, 0.02f});  // Vivid green brow
            const uint32_t matLash = addColorMat({0.02f, 0.12f, 0.96f});  // Vivid blue lash
            const uint32_t matTie  = addColorMat({0.96f, 0.88f, 0.01f});  // Vivid yellow tie cord

            auto addSeparateBox = [&](glm::vec3 center, glm::vec3 halfExt, uint32_t matIdx) -> uint32_t {
                Mesh m{};
                m.objectCount = 1u;
                appendBox(m, center, halfExt, matIdx);
                s.meshes.push_back(std::move(m));
                s.objects.push_back({static_cast<uint32_t>(s.meshes.size() - 1u), glm::mat4(1.0f), glm::mat4(1.0f)});
                return static_cast<uint32_t>(s.objects.size() - 1u);
            };
            fallbackObj = addSeparateBox({-0.28f, kHeadBindY + 0.02f, 0.06f}, {0.11f, 0.11f, 0.015f}, matCard);
            (void)addSeparateBox({0.02f, kHeadBindY + 0.11f, 0.16f}, {0.065f, 0.018f, 0.015f}, matBrow);
            (void)addSeparateBox({0.02f, kHeadBindY + 0.02f, 0.16f}, {0.065f, 0.018f, 0.015f}, matLash);
            (void)addSeparateBox({0.02f, kHeadBindY - 0.09f, 0.16f}, {0.065f, 0.022f, 0.015f}, matTie);
            return s;
        };
        Scene sc = makeFallbackScene();

        // Build a compact dense lock positioned cleanly above the green/blue/yellow bars (y in [+0.19..+0.29])
        // so it reaches high opacity over the sunlit wall without occluding the crimson card, its shadow, or the bars.
        GroomAsset miniGroom{};
        miniGroom.skeletonKey = 0x5441544152413037ULL;
        miniGroom.rootJoint = RenderRig::kHeadJoint;
        miniGroom.bindGravity = {0.0f, -9.81f, 0.0f};
        constexpr uint32_t kMiniGuides = 16u;
        constexpr uint32_t kMiniStrands = 2048u;
        for (uint32_t gi = 0; gi < kMiniGuides; ++gi) {
            const float u = static_cast<float>(gi) / static_cast<float>(kMiniGuides - 1u);
            const float gx = -0.05f + 0.10f * u;
            GroomGuideStrand gs{};
            gs.firstPoint = gi * 8u;
            gs.pointCount = 8u;
            miniGroom.guides.push_back(gs);
            for (uint32_t k = 0; k < 8u; ++k) {
                GroomGuidePoint gp{};
                gp.restPosition = {gx, 0.29f - 0.014f * static_cast<float>(k), 0.12f};
                gp.invMass = 0.0f;
                gp.restLength = 0.014f;
                gp.restFrame = {0.0f, 0.0f, 0.0f, 1.0f};
                gp.globalOmega = 20.0f;
                gp.bendCompliance = 1e-4f;
                gp.radius = 1.2e-4f;
                miniGroom.guidePoints.push_back(gp);
            }
        }
        for (uint32_t si = 0; si < kMiniStrands; ++si) {
            const float u = static_cast<float>(si) / static_cast<float>(kMiniStrands - 1u);
            const float sx = -0.05f + 0.10f * u;
            const float sz = 0.11f + 0.02f * static_cast<float>(si % 4u) / 3.0f;
            const uint32_t gi = std::min(kMiniGuides - 1u, si * kMiniGuides / kMiniStrands);
            GroomRenderStrand rs{};
            rs.firstPoint = si * 8u;
            rs.pointCount = 8u;
            rs.guides[0] = gi;
            rs.weights[0] = 1.0f;
            rs.rootRadius = 1.2e-4f;
            rs.tipRadius = 8.0e-5f;
            rs.colorSeed = si;
            rs.cuticleTiltRad = 0.035f;
            miniGroom.strands.push_back(rs);
            for (uint32_t k = 0; k < 8u; ++k) {
                miniGroom.strandPoints.push_back({{sx, 0.29f - 0.014f * static_cast<float>(k), sz},
                                                  static_cast<float>(k) / 7.0f});
            }
        }
        // Include a small proxy triangle so State A (N draws + 0 proxy) and State B (N-1 draws + 1 proxy)
        // hold the EXACT same TLAS instance count (N), exercising forced TLAS rebuild on topology swap.
        {
            const std::array<glm::vec3, 3> tri{{{0.0f, 0.27f, 0.12f}, {0.01f, 0.25f, 0.12f}, {-0.01f, 0.25f, 0.12f}}};
            for (uint32_t vi = 0; vi < 3u; ++vi) {
                Vertex v{};
                v.position = tri[vi];
                v.normal = {0.f, 0.f, 1.f};
                v.tangent = {1.f, 0.f, 0.f, 1.f};
                miniGroom.proxyOpaque.vertices.push_back(v);
                miniGroom.proxyOpaque.indices.push_back(vi);
                GroomProxyBinding b{};
                b.guides[0] = 0u;
                b.weights[0] = 1.f;
                b.arcS = 0.2f;
                b.restOffset = tri[vi] - miniGroom.guidePoints[0].restPosition;
                miniGroom.proxyBindings.push_back(b);
            }
            miniGroom.proxyOpaque.objectCount = 1u;
        }

        Camera fCam;
        fCam.eye = {0.08f, kHeadBindY, 1.38f};
        fCam.verticalFov = 38.0f;
        fCam.aimAt({0.08f, kHeadBindY, 0.0f});
        Options fOpt = makeCaptureOptions(kFW, kFH);
        fOpt.settings.filter = false; // Zero temporal lag: verify exact single switch frame!

        // Clean reference with the crimson card permanently hidden at the exact same frame index (frame 2)
        // as imgShown so single-sample RNG seeds match identically on the sunlit wall.
        std::vector<uint8_t> imgNoCardRef;
        {
            Scene scRef = makeFallbackScene();
            scRef.objects[fallbackObj].hidden = true;
            Renderer rRef(gpu, scRef, fOpt);
            for (uint32_t f = 0; f < 3u; ++f) rRef.draw(fCam, nullptr, f == 2u, 1.0f / 60.0f);
            rRef.copyCapturedRgba(imgNoCardRef);
        }

        Renderer r(gpu, sc, fOpt);
        HairSimGpu simFb(gpu, miniGroom);
        FixedStepDriver drvFb;
        ScriptWind wZero;
        drvFb.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wZero, simFb);

        auto renderN = [&](uint32_t n, bool stepHair, std::vector<uint8_t>& outRgba) {
            for (uint32_t f = 0; f < n; ++f) {
                if (stepHair) drvFb.stepTick(rig.pose(glm::mat4(1.0f), static_cast<float>(f + 1u) / 60.0f), wZero, simFb);
                r.draw(fCam, nullptr, f + 1u == n, 1.0f / 60.0f);
            }
            r.copyCapturedRgba(outRgba);
        };

        std::vector<uint8_t> imgDet, imgNoHide, imgShown, imgShownSteady, imgHidden, imgHiddenSteady, imgReDet;
        // State A: detached (N draws + 0 proxy = N TLAS instances; cards visible everywhere)
        renderN(2u, false, imgDet);
        const uint64_t tlasAfterDet = r.topLevelBuildCount();

        // State B: attach with fallbackObj & visible=true directly from detached -> exact same TLAS instance count
        // (N-1 draws + 1 proxy = N instances) with brow/lash/tie shifted down by 1 slot. Verify on the EXACT 1st
        // switch frame that cards vanish everywhere while strands appear, brow/lash/tie stay intact, and a single
        // full TLAS rebuild occurs on the switch frame (followed by 0 rebuilds on the next steady frame).
        r.attachHair(&simFb, {-0.12f, 0.16f, 0.04f}, {0.12f, 0.34f, 0.16f}, fallbackObj);
        HairFrameConfig cfgFb{};
        cfgFb.activeStrandCount = kMiniStrands;
        cfgFb.domSize = 256u;
        cfgFb.visible = true;
        r.setHairConfig(cfgFb);
        renderN(1u, true, imgShown);
        const uint64_t tlasAfterSwitchShown = r.topLevelBuildCount();
        const glm::uvec4 switchCrop = r.hairRenderer()->lastCropRect();
        renderN(1u, true, imgShownSteady);
        const uint64_t tlasAfterSteadyShown = r.topLevelBuildCount();

        // State C: attached & hidden -> verify on the EXACT 1st switch frame that cards return everywhere,
        // with +1 full TLAS rebuild on the switch frame and 0 on the next steady frame.
        cfgFb.visible = false;
        r.setHairConfig(cfgFb);
        renderN(1u, false, imgHidden);
        const uint64_t tlasAfterSwitchHidden = r.topLevelBuildCount();
        renderN(1u, false, imgHiddenSteady);
        const uint64_t tlasAfterSteadyHidden = r.topLevelBuildCount();

        // State D: detached -> Object::hidden cleared and cards stay visible everywhere.
        r.detachHair();
        if (sc.objects[fallbackObj].hidden) {
            throw std::runtime_error("Fallback mesh Object::hidden was not cleared by detachHair()");
        }
        renderN(1u, false, imgReDet);

        // State E: attached with fallbackObjectIndex == UINT32_MAX -> nothing hidden, card stays visible.
        r.attachHair(&simFb, {-0.12f, 0.16f, 0.04f}, {0.12f, 0.34f, 0.16f}, UINT32_MAX);
        cfgFb.visible = true;
        r.setHairConfig(cfgFb);
        renderN(1u, true, imgNoHide);
        r.detachHair();

        // Pixel classifiers:
        // - Crimson card raster: x < 300 (left half), strong red R > 150 && R > G + 90 && R > B + 90
        // - Crimson card mirror reflection: x >= 380 (right mirror slab), strong red R > 130 && R > G + 60 && R > B + 60
        // - Green brow / blue lash / yellow tie: raster (x in [240..370]) AND mirror reflection (x >= 440)
        auto classify = [&](const std::vector<uint8_t>& img, uint32_t& cRas, uint32_t& cMir,
                            uint32_t& gBr, uint32_t& bLa, uint32_t& yTi, uint32_t& keptMir) {
            cRas = cMir = gBr = bLa = yTi = keptMir = 0u;
            for (uint32_t y = 0; y < kFH; ++y) {
                for (uint32_t x = 0; x < kFW; ++x) {
                    const size_t i = (size_t(y) * kFW + x) * 4u;
                    const int R = img[i], G = img[i + 1], B = img[i + 2];
                    if (x < 300u && R > 150 && R > G + 90 && R > B + 90) ++cRas;
                    if (x >= 380u && R > 130 && R > G + 60 && R > B + 60) ++cMir;
                    if (x >= 240u && x < 370u) {
                        if (G > 140 && G > R + 70 && G > B + 70) ++gBr;
                        if (B > 140 && B > R + 60 && B > G + 40) ++bLa;
                        if (R > 200 && G > 190 && (R - B) > 85) ++yTi;
                    }
                    if (x >= 440u) {
                        const bool isG = G > 130 && G > R + 60 && G > B + 60;
                        const bool isB = B > 130 && B > R + 50 && B > G + 30;
                        const bool isY = R > 180 && G > 170 && (R - B) > 85;
                        if (isG || isB || isY) ++keptMir;
                    }
                }
            }
        };
        uint32_t dummyMir = 0, dummyBr = 0, dummyLa = 0, dummyTi = 0;
        uint32_t keptMirDet = 0, keptMirShown = 0, keptMirHidden = 0, dummyKeptMir = 0;
        classify(imgDet, fbRasterDet, fbMirrorDet, browDet, lashDet, tieDet, keptMirDet);
        classify(imgNoHide, fbRasterNoHide, dummyMir, dummyBr, dummyLa, dummyTi, dummyKeptMir);
        classify(imgShown, fbRasterShown, fbMirrorShown, browShown, lashShown, tieShown, keptMirShown);
        classify(imgHidden, fbRasterHidden, fbMirrorHidden, dummyBr, dummyLa, dummyTi, keptMirHidden);
        classify(imgReDet, fbRasterReDet, dummyMir, dummyBr, dummyLa, dummyTi, dummyKeptMir);

        // Card sun shadow on plaster wall (left of crimson card, x < 230): measure exact same-pixel luma drop
        // relative to imgNoCardRef (eliminating any vertical wall shading gradient).
        uint32_t cardShadowPx = 0u;
        double sumDropDet = 0.0, sumDropShown = 0.0, sumDropHidden = 0.0;
        for (uint32_t y = 80u; y < kFH - 40u; ++y) {
            for (uint32_t x = 40u; x < 230u; ++x) {
                const size_t i = (size_t(y) * kFW + x) * 4u;
                const int R = imgDet[i], G = imgDet[i + 1], B = imgDet[i + 2];
                if (R > G + 50 && R > B + 50) continue; // skip crimson card itself
                const double lRef = 0.2126 * imgNoCardRef[i] + 0.7152 * imgNoCardRef[i + 1] + 0.0722 * imgNoCardRef[i + 2];
                const double lD = 0.2126 * R + 0.7152 * G + 0.0722 * B;
                const double lS = 0.2126 * imgShown[i] + 0.7152 * imgShown[i + 1] + 0.0722 * imgShown[i + 2];
                const double lH = 0.2126 * imgHidden[i] + 0.7152 * imgHidden[i + 1] + 0.0722 * imgHidden[i + 2];
                if ((lRef - lD) > 20.0) {
                    ++cardShadowPx;
                    sumDropDet += lRef - lD;
                    sumDropShown += lRef - lS;
                    sumDropHidden += lRef - lH;
                }
            }
        }
        fbShadowDropDet = cardShadowPx > 0u ? sumDropDet / static_cast<double>(cardShadowPx) : 0.0;
        fbShadowDropShown = cardShadowPx > 0u ? std::max(0.0, sumDropShown / static_cast<double>(cardShadowPx)) : 999.0;
        fbShadowDropHidden = cardShadowPx > 0u ? sumDropHidden / static_cast<double>(cardShadowPx) : 0.0;

        // Also check that strands actually rendered on the exact same switch frame inside switchCrop
        // (dark strand pixels relative to the same-frame sunlit wall reference imgNoCardRef).
        uint32_t strandsOnSwitchFramePx = 0u;
        for (uint32_t y = switchCrop.y; y < std::min(kFH, switchCrop.y + switchCrop.w); ++y) {
            for (uint32_t x = switchCrop.x; x < std::min(kFW, switchCrop.x + switchCrop.z); ++x) {
                const size_t i = (size_t(y) * kFW + x) * 4u;
                const double lRef = 0.2126 * imgNoCardRef[i] + 0.7152 * imgNoCardRef[i + 1] + 0.0722 * imgNoCardRef[i + 2];
                const double lS = 0.2126 * imgShown[i] + 0.7152 * imgShown[i + 1] + 0.0722 * imgShown[i + 2];
                if (lRef - lS > 30.0) ++strandsOnSwitchFramePx;
            }
        }

        // Also verify with temporal shadow filtering ON (after 20f shadow-history convergence) that hiding the card
        // clears its wall sun shadow immediately on the exact switch frame via hiddenToggledObjects_ fast dirty box.
        double filteredSwitchShadowDrop = 999.0;
        {
            Options tOpt = makeCaptureOptions(kFW, kFH);
            tOpt.settings.filter = true;
            Scene scRefT = makeFallbackScene();
            scRefT.objects[fallbackObj].hidden = true;
            std::vector<uint8_t> imgNoCardT;
            {
                Renderer rRefT(gpu, scRefT, tOpt);
                for (uint32_t f = 0; f < 21u; ++f) rRefT.draw(fCam, nullptr, f == 20u, 1.0f / 60.0f);
                rRefT.copyCapturedRgba(imgNoCardT);
            }
            Scene scT = makeFallbackScene();
            Renderer rT(gpu, scT, tOpt);
            HairSimGpu simT(gpu, miniGroom);
            FixedStepDriver drvT;
            drvT.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wZero, simT);
            for (uint32_t f = 0; f < 20u; ++f) rT.draw(fCam, nullptr, false, 1.0f / 60.0f);
            rT.attachHair(&simT, {-0.12f, 0.16f, 0.04f}, {0.12f, 0.34f, 0.16f}, fallbackObj);
            rT.setHairConfig(cfgFb);
            drvT.stepTick(rig.pose(glm::mat4(1.0f), 21.0f / 60.0f), wZero, simT);
            rT.draw(fCam, nullptr, true, 1.0f / 60.0f);
            std::vector<uint8_t> imgSwitchT;
            rT.copyCapturedRgba(imgSwitchT);
            double sumDropT = 0.0;
            uint32_t cntT = 0u;
            for (uint32_t y = 80u; y < kFH - 40u; ++y) {
                for (uint32_t x = 40u; x < 230u; ++x) {
                    const size_t i = (size_t(y) * kFW + x) * 4u;
                    const int R = imgDet[i], G = imgDet[i + 1], B = imgDet[i + 2];
                    if (R > G + 50 && R > B + 50) continue;
                    const double lRef = 0.2126 * imgNoCardRef[i] + 0.7152 * imgNoCardRef[i + 1] + 0.0722 * imgNoCardRef[i + 2];
                    const double lD = 0.2126 * R + 0.7152 * G + 0.0722 * B;
                    if ((lRef - lD) > 20.0) {
                        const double lRefT = 0.2126 * imgNoCardT[i] + 0.7152 * imgNoCardT[i + 1] + 0.0722 * imgNoCardT[i + 2];
                        const double lSwT = 0.2126 * imgSwitchT[i] + 0.7152 * imgSwitchT[i + 1] + 0.0722 * imgSwitchT[i + 2];
                        sumDropT += std::max(0.0, lRefT - lSwT);
                        ++cntT;
                    }
                }
            }
            filteredSwitchShadowDrop = cntT > 0u ? sumDropT / static_cast<double>(cntT) : 999.0;
        }

        saveSideBySide(outDir / "fallback_mesh_detached_vs_shown.png", imgDet, imgShown, kFW, kFH);
        saveSideBySide(outDir / "fallback_mesh_hidden_vs_redetached.png", imgHidden, imgReDet, kFW, kFH);

        std::cout << "Fallback hair-card suppression check (exact 1-frame switch): "
                  << "cardRaster(det=" << fbRasterDet << ", noHide=" << fbRasterNoHide
                  << ", shown=" << fbRasterShown << ", hidden=" << fbRasterHidden << ", reDet=" << fbRasterReDet << "), "
                  << "cardMirror(det=" << fbMirrorDet << ", shown=" << fbMirrorShown
                  << ", hidden=" << fbMirrorHidden << "), "
                  << "cardWallShadow(" << cardShadowPx << " px, dropDet=" << std::fixed << std::setprecision(1)
                  << fbShadowDropDet << ", dropShown=" << fbShadowDropShown << ", dropHidden=" << fbShadowDropHidden
                  << ", filteredSwitchDrop=" << filteredSwitchShadowDrop << "), "
                  << "strandsSwitchPx=" << strandsOnSwitchFramePx << ", "
                  << "kept(brow=" << browDet << "->" << browShown
                  << ", lash=" << lashDet << "->" << lashShown
                  << ", tie=" << tieDet << "->" << tieShown
                  << ", keptMirror=" << keptMirDet << "->" << keptMirShown << "->" << keptMirHidden
                  << "), tlasBuilds(det=" << tlasAfterDet << ", swShown=" << tlasAfterSwitchShown
                  << ", steadyShown=" << tlasAfterSteadyShown << ", swHidden=" << tlasAfterSwitchHidden
                  << ", steadyHidden=" << tlasAfterSteadyHidden << ")\n";

        if (tlasAfterDet != 1u || tlasAfterSwitchShown != tlasAfterDet + 1u ||
            tlasAfterSteadyShown != tlasAfterSwitchShown ||
            tlasAfterSwitchHidden != tlasAfterSteadyShown + 1u ||
            tlasAfterSteadyHidden != tlasAfterSwitchHidden) {
            throw std::runtime_error("Fallback switch TLAS rebuild count mismatch: det=" + std::to_string(tlasAfterDet) +
                                     ", swShown=" + std::to_string(tlasAfterSwitchShown) +
                                     ", steadyShown=" + std::to_string(tlasAfterSteadyShown) +
                                     ", swHidden=" + std::to_string(tlasAfterSwitchHidden) +
                                     ", steadyHidden=" + std::to_string(tlasAfterSteadyHidden));
        }

        if (fbRasterDet < 500u || fbMirrorDet < 100u || cardShadowPx < 300u || fbShadowDropDet < 25.0) {
            throw std::runtime_error("Fallback mesh test setup failed: detached card not visible in raster/mirror/shadow");
        }
        if (browDet < 100u || lashDet < 100u || tieDet < 100u || keptMirDet < 200u) {
            throw std::runtime_error("Fallback mesh test setup failed: brow/lash/tie fixtures not visible");
        }
        if (fbRasterNoHide * 100u < fbRasterDet * 95u) {
            throw std::runtime_error("Fallback mesh check failed: UINT32_MAX fallback hid card mesh");
        }
        // Direction 1: on the EXACT switch frame, hair cards vanish completely while strands appear.
        if (fbRasterShown != 0u || fbMirrorShown != 0u || fbShadowDropShown > 2.5 ||
            filteredSwitchShadowDrop > 6.0 || strandsOnSwitchFramePx < 30u) {
            throw std::runtime_error("Fallback mesh suppression failed when strands shown: raster=" +
                                     std::to_string(fbRasterShown) + ", mirror=" + std::to_string(fbMirrorShown) +
                                     ", shadowDrop=" + std::to_string(fbShadowDropShown) +
                                     ", filteredSwitchDrop=" + std::to_string(filteredSwitchShadowDrop) +
                                     ", strandsSwitchPx=" + std::to_string(strandsOnSwitchFramePx));
        }
        // Brows, lashes, and tie cord must never be hidden in raster OR in the mirror.
        if (browShown * 100u < browDet * 95u || lashShown * 100u < lashDet * 95u || tieShown * 100u < tieDet * 95u ||
            keptMirShown * 100u < keptMirDet * 90u) {
            throw std::runtime_error("Fallback mesh suppression hid/corrupted non-card meshes (brow/lash/tie or mirror)");
        }
        // Direction 2: on the EXACT switch frame when strands hide or detach, hair cards return everywhere.
        if (fbRasterHidden * 100u < fbRasterDet * 95u || fbMirrorHidden * 100u < fbMirrorDet * 95u ||
            fbShadowDropHidden < 25.0 || fbRasterReDet * 100u < fbRasterDet * 95u ||
            keptMirHidden * 100u < keptMirDet * 90u) {
            throw std::runtime_error("Fallback mesh failed to return when strands hidden/detached: hiddenRaster=" +
                                     std::to_string(fbRasterHidden) + ", hiddenMirror=" + std::to_string(fbMirrorHidden) +
                                     ", hiddenShadowDrop=" + std::to_string(fbShadowDropHidden));
        }
    }

    // 9. Hidden-hair solver suspend/reset & mirror motion-vector check:
    //    Hides hair for 600 ticks while turning/moving the head (< 1.5 m so FixedStepDriver::needsReset
    //    does not trigger on distance), then re-shows and verifies:
    //      (a) pendingTicks stays 0 while hidden and <= 1 solve tick is submitted on the re-show frame,
    //      (b) first shown frame's GPU renderPositions match the authored reset pose within 0.05 mm,
    //      (c) previousHeadTransform == headTransform on re-show (zero stale mirror motion vector),
    //    plus verifies the caller-pauses-while-hidden path resets cleanly to the new pose without whipping.
    uint32_t hiddenSubmittedTicksA = 999u, hiddenSubmittedTicksB = 999u;
    double hiddenResetErrMmA = 999.0, hiddenResetErrMmB = 999.0;
    double hiddenHeadMotionErrA = 999.0, hiddenHeadMotionErrB = 999.0;
    {
        auto maxRenderPosErrMm = [&](const HairSimGpu& s, const GroomAsset& g) -> double {
            const VkDeviceSize bytes = s.renderPositions().bytes;
            Buffer staging;
            staging.create(gpu, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
            VkCommandBuffer cmd = gpu.begin();
            VkBufferCopy copy{0, 0, bytes};
            vkCmdCopyBuffer(cmd, s.renderPositions().handle, staging.handle, 1, &copy);
            gpu.finish();
            std::vector<glm::vec4> pts(bytes / sizeof(glm::vec4));
            std::memcpy(pts.data(), staging.read(), bytes);
            double maxErrMm = 0.0;
            const size_t n = std::min(pts.size(), g.strandPoints.size());
            for (size_t i = 0; i < n; ++i) {
                const double d = static_cast<double>(glm::length(glm::vec3(pts[i]) - g.strandPoints[i].restPosition)) * 1000.0;
                if (!std::isfinite(d)) return 9999.0;
                maxErrMm = std::max(maxErrMm, d);
            }
            return maxErrMm;
        };
        auto maxMatDiff = [](const glm::mat4& a, const glm::mat4& b) -> double {
            double m = 0.0;
            for (int c = 0; c < 4; ++c)
                for (int r = 0; r < 4; ++r)
                    m = std::max(m, std::abs(static_cast<double>(a[c][r]) - static_cast<double>(b[c][r])));
            return m;
        };

        Scene scH = buildHairTestScene({0.85f, 0.42f, 0.30f}, false, nullptr);
        Options optH = makeCaptureOptions(320u, 180u);
        Renderer rH(gpu, scH, optH);
        HairSimGpu simH(gpu, bundle.groom);
        FixedStepDriver drvH;
        ScriptWind gustWind;
        gustWind.fn = [](float) { return glm::vec3(8.0f, 0.0f, 2.0f); };

        const glm::mat4 poseA = glm::mat4(1.0f);
        const glm::mat4 poseB = glm::translate(glm::mat4(1.0f), {0.40f, 0.0f, 0.0f}) *
                                glm::rotate(glm::mat4(1.0f), glm::radians(75.0f), glm::vec3(0.0f, 1.0f, 0.0f));
        Camera camH;
        camH.eye = {0.40f, kHeadBindY, 0.90f};
        camH.verticalFov = 38.0f;
        camH.aimAt({0.40f, kHeadBindY, 0.0f});

        drvH.stepTick(rig.pose(poseA, 0.0f), gustWind, simH);
        rH.attachHair(&simH, bundle.localMin, bundle.localMax);
        HairFrameConfig cfgH{};
        cfgH.activeStrandCount = 20000u;
        cfgH.domSize = 256u;
        cfgH.visible = true;
        rH.setHairConfig(cfgH);
        for (uint32_t f = 0; f < 5u; ++f) {
            drvH.stepTick(rig.pose(poseA, static_cast<float>(f + 1u) / 60.0f), gustWind, simH);
            rH.draw(camH, nullptr, false, 1.0f / 60.0f);
        }

        // Path A: hide hair and keep stepping 600 ticks under strong wind while moving to poseB (< 1.5 m),
        // interleaving a hidden draw every 10th tick to match the real game loop.
        cfgH.visible = false;
        rH.setHairConfig(cfgH);
        for (uint32_t t = 0; t < 600u; ++t) {
            const float u = static_cast<float>(t + 1u) / 600.0f;
            const glm::mat4 rt = glm::translate(glm::mat4(1.0f), {0.40f * u, 0.0f, 0.0f}) *
                                 glm::rotate(glm::mat4(1.0f), glm::radians(75.0f * u), glm::vec3(0.0f, 1.0f, 0.0f));
            drvH.stepTick(rig.pose(rt, static_cast<float>(6u + t) / 60.0f), gustWind, simH);
            if (((t + 1u) % 10u) == 0u) rH.draw(camH, nullptr, false, 1.0f / 60.0f);
        }
        const size_t queuedWhileHidden = simH.pendingTickCount();
        if (queuedWhileHidden != 0u) {
            throw std::runtime_error("Hidden hair accumulated queued ticks: " + std::to_string(queuedWhileHidden));
        }

        // Re-show: must submit <= 1 tick, reset strands to rest pose at poseB, and match prevDisplayHead == displayHead.
        cfgH.visible = true;
        rH.setHairConfig(cfgH);
        rH.draw(camH, nullptr, false, 1.0f / 60.0f);
        hiddenSubmittedTicksA = simH.lastSubmittedSolveTicks();
        const glm::mat4 expectedHeadB = poseB * rig.modelJoints[RenderRig::kHeadJoint];
        const double poseBHeadErr = maxMatDiff(simH.headTransform(), expectedHeadB);
        hiddenHeadMotionErrA = std::max(poseBHeadErr, maxMatDiff(simH.previousHeadTransform(), simH.headTransform()));
        hiddenResetErrMmA = maxRenderPosErrMm(simH, bundle.groom);

        // Path B: hide hair, pause stepping for 10 frames, then re-show:
        //   (b1) drawing before any step() arrives must skip strand draw (empty crop, waitingForResetPose == true),
        //   (b2) stepping 1 tick at poseA (0.40 m away) must then reset cleanly to poseA with zero stale motion.
        cfgH.visible = false;
        rH.setHairConfig(cfgH);
        for (uint32_t f = 0; f < 10u; ++f) rH.draw(camH, nullptr, false, 1.0f / 60.0f);
        const uint32_t blasOpsBeforeWait = rH.hairRenderer()->proxyRefitCount() + rH.hairRenderer()->proxyRebuildCount();
        cfgH.visible = true;
        rH.setHairConfig(cfgH);
        rH.draw(camH, nullptr, false, 1.0f / 60.0f);
        const bool waitedBeforeTick = simH.waitingForResetPose();
        const glm::uvec4 cropWhileWaiting = rH.hairRenderer()->lastCropRect();
        const size_t proxyCountWhileWaiting = rH.hairRenderer()->proxyInstances().size();
        const uint32_t blasOpsWhileWaiting =
            (rH.hairRenderer()->proxyRefitCount() + rH.hairRenderer()->proxyRebuildCount()) - blasOpsBeforeWait;
        if (!waitedBeforeTick || cropWhileWaiting.z != 0u || cropWhileWaiting.w != 0u ||
            proxyCountWhileWaiting != 0u || blasOpsWhileWaiting != 0u) {
            throw std::runtime_error("Re-shown paused hair drew or published proxy at old pose before receiving a tick: waiting=" +
                                     std::to_string(waitedBeforeTick) + ", crop=" +
                                     std::to_string(cropWhileWaiting.z) + "x" + std::to_string(cropWhileWaiting.w) +
                                     ", proxyInstances=" + std::to_string(proxyCountWhileWaiting) +
                                     ", blasOps=" + std::to_string(blasOpsWhileWaiting));
        }
        drvH.stepTick(rig.pose(poseA, 12.0f), gustWind, simH);
        rH.draw(camH, nullptr, false, 1.0f / 60.0f);
        if (rH.hairRenderer()->proxyInstances().size() != 1u) {
            throw std::runtime_error("Re-shown paused hair failed to restore proxy instance after receiving reset pose");
        }
        hiddenSubmittedTicksB = simH.lastSubmittedSolveTicks();
        hiddenHeadMotionErrB = maxMatDiff(simH.previousHeadTransform(), simH.headTransform());
        hiddenResetErrMmB = maxRenderPosErrMm(simH, bundle.groom);

        std::cout << "Hidden-hair 600-tick solver reset check: "
                  << "tickedPath(queued=" << queuedWhileHidden << ", submitted=" << hiddenSubmittedTicksA
                  << ", resetErrMm=" << std::fixed << std::setprecision(4) << hiddenResetErrMmA
                  << ", headMatDiff=" << hiddenHeadMotionErrA << "), "
                  << "pausedPath(submitted=" << hiddenSubmittedTicksB
                  << ", resetErrMm=" << hiddenResetErrMmB
                  << ", headMatDiff=" << hiddenHeadMotionErrB << ")\n";

        if (hiddenSubmittedTicksA > 1u || hiddenResetErrMmA > 0.05 || hiddenHeadMotionErrA > 1e-5 ||
            hiddenSubmittedTicksB > 1u || hiddenResetErrMmB > 0.05 || hiddenHeadMotionErrB > 1e-5) {
            throw std::runtime_error("Hidden-hair 600-tick solver reset check failed");
        }

        // Path C: hide and immediately re-show strands BETWEEN two draws (no draw while hidden) on a scene
        // with clear eyes. While waitingForResetPose() is true, the hair composite must turn off at once
        // (never leaving Bloom/Display reading an unwritten Composited glint image) and match a clean
        // hidden frame bit-for-bit, plus reset temporal state.
        {
            const glm::vec3 glintSun = glm::normalize(glm::vec3(-0.18f, 0.58f, 0.79f));
            auto makeEyeScene = [&]() {
                Scene sc = buildHairTestScene(glintSun, false, nullptr, false, {}, 0.0f, true);
                sc.sun.strength = 6.5f;
                Light eyeKey{};
                eyeKey.position = {-0.12f, kHeadBindY + 0.14f, 0.45f};
                eyeKey.intensity = {4.5f, 4.2f, 3.8f};
                eyeKey.range = 3.0f;
                eyeKey.radius = 0.018f;
                sc.lights.push_back(eyeKey);
                return sc;
            };
            Options optE = makeCaptureOptions(640u, 360u);
            Camera camE;
            camE.eye = {0.0f, kHeadBindY + 0.008f, 0.42f};
            camE.verticalFov = 30.0f;
            camE.aimAt({0.0f, kHeadBindY + 0.008f, 0.072f});

            auto hasHairTaaPass = [](const FrameTime& ft) {
                for (const auto& p : ft.passes) if (p.name == "Hair TAA") return true;
                return false;
            };

            // Reference: same 6 frames with hair visible, then hidden cleanly on frame 6 (no unwritten glint).
            std::vector<uint8_t> hiddenEyeRgba;
            {
                Scene scHid = makeEyeScene();
                Renderer rHid(gpu, scHid, optE);
                HairSimGpu simHid(gpu, bundle.groom);
                FixedStepDriver drvHid;
                ScriptWind wZeroHid;
                drvHid.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wZeroHid, simHid);
                rHid.attachHair(&simHid, bundle.localMin, bundle.localMax);
                HairFrameConfig cfgHid{};
                cfgHid.activeStrandCount = 10000u;
                cfgHid.domSize = 256u;
                cfgHid.visible = true;
                rHid.setHairConfig(cfgHid);
                for (uint32_t f = 0; f < 6u; ++f) {
                    drvHid.stepTick(rig.pose(glm::mat4(1.0f), static_cast<float>(f + 1u) / 60.0f), wZeroHid, simHid);
                    rHid.draw(camE, nullptr, false, 1.0f / 60.0f);
                }
                cfgHid.visible = false;
                rHid.setHairConfig(cfgHid);
                rHid.draw(camE, nullptr, true, 1.0f / 60.0f);
                rHid.copyCapturedRgba(hiddenEyeRgba);
            }

            Scene scE = makeEyeScene();
            Renderer rE(gpu, scE, optE);
            HairSimGpu simE(gpu, bundle.groom);
            FixedStepDriver drvE;
            ScriptWind wZeroE;
            drvE.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wZeroE, simE);
            rE.attachHair(&simE, bundle.localMin, bundle.localMax);
            HairFrameConfig cfgE{};
            cfgE.activeStrandCount = 10000u;
            cfgE.domSize = 256u;
            cfgE.visible = true;
            rE.setHairConfig(cfgE);

            for (uint32_t f = 0; f < 6u; ++f) {
                drvE.stepTick(rig.pose(glm::mat4(1.0f), static_cast<float>(f + 1u) / 60.0f), wZeroE, simE);
                rE.draw(camE, nullptr, false, 1.0f / 60.0f);
            }
            if (!hasHairTaaPass(rE.timing)) {
                throw std::runtime_error("Clear-eye hide/show-between-draws test did not activate Hair TAA before toggle");
            }

            // Hide then re-show with NO draw in between -> simE enters waitingForResetPose() while graph had composite on.
            cfgE.visible = false;
            rE.setHairConfig(cfgE);
            cfgE.visible = true;
            rE.setHairConfig(cfgE);
            rE.draw(camE, nullptr, true, 1.0f / 60.0f);

            const bool waitFlag = simE.waitingForResetPose();
            const bool taaStillOn = hasHairTaaPass(rE.timing);
            const size_t waitProxies = rE.hairRenderer()->proxyInstances().size();
            const size_t waitNonFinite = rE.countNonFiniteHdr();
            std::vector<uint8_t> waitEyeRgba;
            rE.copyCapturedRgba(waitEyeRgba);
            uint64_t glintDiffPx = 0u;
            uint32_t glintMaxDiff = 0u;
            for (size_t i = 0; i < waitEyeRgba.size(); i += 4u) {
                const uint32_t d = std::max({static_cast<uint32_t>(std::abs(int(waitEyeRgba[i]) - int(hiddenEyeRgba[i]))),
                                             static_cast<uint32_t>(std::abs(int(waitEyeRgba[i + 1]) - int(hiddenEyeRgba[i + 1]))),
                                             static_cast<uint32_t>(std::abs(int(waitEyeRgba[i + 2]) - int(hiddenEyeRgba[i + 2])))});
                if (d > 0u) ++glintDiffPx;
                glintMaxDiff = std::max(glintMaxDiff, d);
            }
            std::cout << "Hide/show between draws (clear eyes, waitingForResetPose vs hidden): waiting=" << waitFlag
                      << ", hairTaaOn=" << taaStillOn << ", proxyInstances=" << waitProxies
                      << ", nonFiniteHdr=" << waitNonFinite << ", diffPx=" << glintDiffPx
                      << ", maxDiff=" << glintMaxDiff << "/255\n";
            if (!waitFlag || taaStillOn || waitProxies != 0u || waitNonFinite != 0u || glintDiffPx != 0u) {
                throw std::runtime_error("Hide/show between draws failed: waiting=" + std::to_string(waitFlag) +
                                         ", hairTaaOn=" + std::to_string(taaStillOn) +
                                         ", proxyInstances=" + std::to_string(waitProxies) +
                                         ", nonFiniteHdr=" + std::to_string(waitNonFinite) +
                                         ", diffPx=" + std::to_string(glintDiffPx) +
                                         ", maxDiff=" + std::to_string(glintMaxDiff));
            }
            drvE.stepTick(rig.pose(glm::mat4(1.0f), 8.0f / 60.0f), wZeroE, simE);
            rE.draw(camE, nullptr, false, 1.0f / 60.0f);
            if (!hasHairTaaPass(rE.timing) || rE.hairRenderer()->proxyInstances().size() != 1u) {
                throw std::runtime_error("Hide/show between draws did not restore Hair TAA and proxy after pose arrived");
            }
        }
    }

    // 10. Shadows-off DOM skip + pixel parity, ADR 0023 single allocation across zoom/scale steps,
    //     and margin-poison invariance on hair targets (still + right/bottom edge turn).
    uint64_t shadowsOffDomDiffPx = 0u, hairPoisonNanDiffPx = 0u, hairPoisonMagDiffPx = 0u;
    uint64_t hairPoisonEdgeNanDiffPx = 0u, hairPoisonEdgeMagDiffPx = 0u;
    uint32_t edgeLastColCovered = 0u, edgeLastRowCovered = 0u;
    double shadowsOffDomMs = 0.0;
    glm::uvec2 singleAllocExt{};
    uint32_t singleAllocCount = 0u;
    {
        auto renderShadowsOff = [&](uint32_t domSz, std::vector<uint8_t>& outRgba, double& outDomMs) {
            Scene scS = buildHairTestScene({0.85f, 0.42f, 0.30f}, false, nullptr);
            Options optS = makeCaptureOptions(640u, 360u);
            optS.settings.shadows = false;
            Renderer rS(gpu, scS, optS);
            HairSimGpu simS(gpu, bundle.groom);
            FixedStepDriver drvS;
            ScriptWind wZero;
            drvS.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wZero, simS);
            rS.attachHair(&simS, bundle.localMin, bundle.localMax);
            HairFrameConfig cfgS{};
            cfgS.activeStrandCount = 20000u;
            cfgS.domSize = domSz;
            rS.setHairConfig(cfgS);
            for (uint32_t f = 0; f < 6u; ++f) {
                drvS.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1u) / 60.0f), wZero, simS);
                rS.draw(cam, nullptr, f == 5u, 1.0f / 60.0f);
            }
            rS.copyCapturedRgba(outRgba);
            outDomMs = 0.0;
            for (const auto& p : rS.timing.passes) {
                if (p.name == "Hair DOM") outDomMs = p.gpuMs;
            }
        };
        std::vector<uint8_t> imgDom512, imgDom0;
        double dom0Ms = 0.0;
        renderShadowsOff(512u, imgDom512, shadowsOffDomMs);
        renderShadowsOff(0u, imgDom0, dom0Ms);
        for (size_t i = 0; i < imgDom512.size(); i += 4u) {
            if (imgDom512[i] != imgDom0[i] || imgDom512[i + 1] != imgDom0[i + 1] || imgDom512[i + 2] != imgDom0[i + 2])
                ++shadowsOffDomDiffPx;
        }
        std::cout << "Shadows-off DOM skip & parity (dom512 vs dom0): diffPx=" << shadowsOffDomDiffPx
                  << ", domPassMs=" << std::fixed << std::setprecision(4) << shadowsOffDomMs << " ms\n";
        if (shadowsOffDomDiffPx != 0u || shadowsOffDomMs > 0.01) {
            throw std::runtime_error("Shadows-off DOM check failed: diffPx=" + std::to_string(shadowsOffDomDiffPx) +
                                     ", domPassMs=" + std::to_string(shadowsOffDomMs));
        }

        // ADR 0023 single allocation: allocate once at the capped maximum extent (640x360), step through
        // near zoom, scale steps (1.0 -> 0.75 -> 0.50 -> 0.75 -> 1.0), and far camera (5 m), verifying
        // targetAllocationCount() stays 1 and no non-finite values appear.
        Scene scSh = buildHairTestScene({0.85f, 0.42f, 0.30f}, false, nullptr);
        Options optSh = makeCaptureOptions(640u, 360u);
        optSh.renderScale.automatic = false;
        optSh.renderScale.fixed = 1.0f;
        Renderer rSh(gpu, scSh, optSh);
        HairSimGpu simSh(gpu, bundle.groom);
        FixedStepDriver drvSh;
        ScriptWind wZero;
        drvSh.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wZero, simSh);
        rSh.attachHair(&simSh, bundle.localMin, bundle.localMax);
        HairFrameConfig cfgSh{};
        cfgSh.activeStrandCount = 10000u;
        cfgSh.domSize = 0u;
        rSh.setHairConfig(cfgSh);

        Camera nearCam;
        nearCam.eye = {0.0f, kHeadBindY, 0.25f};
        nearCam.verticalFov = 55.0f;
        nearCam.aimAt({0.0f, kHeadBindY, 0.0f});
        Camera farCam;
        farCam.eye = {0.0f, kHeadBindY, 5.0f};
        farCam.verticalFov = 45.0f;
        farCam.aimAt({0.0f, kHeadBindY, 0.0f});

        const std::array<float, 5> scales{1.0f, 0.75f, 0.50f, 0.75f, 1.0f};
        uint32_t tickIdx = 1u;
        for (float sc : scales) {
            rSh.setScaleMode(false, sc);
            for (uint32_t f = 0; f < 4u; ++f) {
                drvSh.stepTick(rig.pose(glm::mat4(1.0f), float(tickIdx++) / 60.0f), wZero, simSh);
                rSh.draw(f < 2u ? nearCam : farCam, nullptr, false, 1.0f / 60.0f);
            }
        }
        singleAllocExt = rSh.hairRenderer()->allocatedCropExtent();
        singleAllocCount = rSh.hairRenderer()->targetAllocationCount();
        const auto shRaw = rSh.hairRenderer()->countNonFiniteTargets();
        std::cout << "ADR 0023 hair single allocation across zoom & scale steps: allocs=" << singleAllocCount
                  << ", extent=" << singleAllocExt.x << "x" << singleAllocExt.y
                  << ", rawNonFinite=" << (shRaw.rawPixels + shRaw.historyPixels) << "\n";
        if (singleAllocCount != 1u || singleAllocExt.x != 640u || singleAllocExt.y != 360u ||
            shRaw.rawPixels != 0u || shRaw.historyPixels != 0u) {
            throw std::runtime_error("ADR 0023 single-allocation check failed: allocs=" +
                                     std::to_string(singleAllocCount) + ", extent=" +
                                     std::to_string(singleAllocExt.x) + "x" + std::to_string(singleAllocExt.y));
        }

        // Hair margin-poison invariance at scale 0.75 (clean vs nan vs magenta must be byte-identical).
        auto renderScaledPoison = [&](MarginPoison pm, std::vector<uint8_t>& outRgba) {
            Scene scP = buildHairTestScene({0.85f, 0.42f, 0.30f}, false, nullptr);
            Options optP = makeCaptureOptions(640u, 360u);
            optP.renderScale.automatic = false;
            optP.renderScale.fixed = 0.75f;
            optP.poisonMargin = pm;
            Renderer rP(gpu, scP, optP);
            HairSimGpu simP(gpu, bundle.groom);
            FixedStepDriver drvP;
            drvP.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wZero, simP);
            rP.attachHair(&simP, bundle.localMin, bundle.localMax);
            HairFrameConfig cfgP{};
            cfgP.activeStrandCount = 10000u;
            cfgP.domSize = 256u;
            rP.setHairConfig(cfgP);
            for (uint32_t f = 0; f < 8u; ++f) {
                drvP.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1u) / 60.0f), wZero, simP);
                rP.draw(cam, nullptr, f == 7u, 1.0f / 60.0f);
            }
            const auto pNf = rP.hairRenderer()->countNonFiniteTargets();
            if (rP.countNonFiniteHdr() != 0u || pNf.rawPixels != 0u || pNf.historyPixels != 0u) {
                throw std::runtime_error("Hair margin-poison check produced non-finite HDR/hair pixels");
            }
            rP.copyCapturedRgba(outRgba);
        };
        std::vector<uint8_t> imgClean, imgNan, imgMag;
        renderScaledPoison(MarginPoison::none, imgClean);
        renderScaledPoison(MarginPoison::nan, imgNan);
        renderScaledPoison(MarginPoison::magenta, imgMag);
        for (size_t i = 0; i < imgClean.size(); i += 4u) {
            if (imgClean[i] != imgNan[i] || imgClean[i + 1] != imgNan[i + 1] || imgClean[i + 2] != imgNan[i + 2])
                ++hairPoisonNanDiffPx;
            if (imgClean[i] != imgMag[i] || imgClean[i + 1] != imgMag[i + 1] || imgClean[i + 2] != imgMag[i + 2])
                ++hairPoisonMagDiffPx;
        }
        std::cout << "Hair margin-poison invariance (0.75x): nanDiffPx=" << hairPoisonNanDiffPx
                  << ", magentaDiffPx=" << hairPoisonMagDiffPx << "\n";
        if (hairPoisonNanDiffPx != 0u || hairPoisonMagDiffPx != 0u) {
            throw std::runtime_error("Hair margin-poison check failed: nanDiffPx=" +
                                     std::to_string(hairPoisonNanDiffPx) + ", magentaDiffPx=" +
                                     std::to_string(hairPoisonMagDiffPx));
        }

        // Edge-crossing out-and-back turn plus 4 near-still creep frames ending at scale 0.75
        // (active corner 480x270 inside 640x360): sweeps hair out past the right/bottom edges
        // (12 frames), back in (8 frames) with a 0.9 -> 0.75 scale drop on frames 18-19, then
        // creeps ~0.02 px/frame (4 frames). Covers current-frame targets and previous-frame reads
        // for both moving hair (Catmull-Rom history, scale-down shrink, moving tags, right-edge
        // bounce tiles) and nearly still hair (covered single-tap history, nearest tag, empty-pixel
        // fringe history and tag). Two previous-frame reads remain uncovered: the scale-drop read
        // for an empty pixel beside hair, and previous bounce tiles past the bottom edge. Reads
        // past the left and top edges are not covered because this turn places no hair near those
        // sides (optDepth does carry a poisoned margin there, and the wrapping history sampler
        // would reach the far margin).
        glm::uvec4 edgeTurnCrop{};
        auto renderEdgeTurnPoison = [&](MarginPoison pm, std::vector<uint8_t>& outRgba, glm::uvec4& outCrop,
                                        uint32_t* outLastCol, uint32_t* outLastRow) {
            Scene scE = buildHairTestScene({0.85f, 0.42f, 0.30f}, false, nullptr);
            Options optE = makeCaptureOptions(640u, 360u);
            optE.renderScale.automatic = false;
            optE.renderScale.fixed = 0.75f;
            optE.poisonMargin = pm;
            Renderer rE(gpu, scE, optE);
            HairSimGpu simE(gpu, bundle.groom);
            FixedStepDriver drvE;
            drvE.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wZero, simE);
            rE.attachHair(&simE, bundle.localMin, bundle.localMax);
            HairFrameConfig cfgE{};
            cfgE.activeStrandCount = 10000u;
            cfgE.domSize = 256u;
            rE.setHairConfig(cfgE);
            constexpr uint32_t kTurnFrames = 24u;
            constexpr float kCreepPx = 0.0101f; // t step moving the picture ~1 px at scale 0.75
            for (uint32_t f = 0; f < kTurnFrames; ++f) {
                float t{};
                if (f < 12u) t = static_cast<float>(f) / 11.0f;
                else if (f < 20u) t = 1.0f - static_cast<float>(f - 11u) / 11.0f;
                else t = (1.0f - 8.0f / 11.0f) - 0.02f * kCreepPx * static_cast<float>(f - 19u);
                rE.setScaleMode(false, f < 18u ? 0.9f : 0.75f);
                Camera turnCam;
                turnCam.eye = {0.0f, kHeadBindY, 0.85f};
                turnCam.verticalFov = 42.0f;
                turnCam.aimAt({-0.34f - 0.24f * t, kHeadBindY + 0.14f + 0.14f * t, 0.0f});
                drvE.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1u) / 60.0f), wZero, simE);
                rE.draw(turnCam, nullptr, f + 1u == kTurnFrames, 1.0f / 60.0f);
            }
            const auto eNf = rE.hairRenderer()->countNonFiniteTargets();
            if (rE.countNonFiniteHdr() != 0u || eNf.rawPixels != 0u || eNf.historyPixels != 0u) {
                throw std::runtime_error("Hair edge-turn margin-poison check produced non-finite HDR/hair pixels");
            }
            if (outLastCol) *outLastCol = eNf.rawLastColCovered;
            if (outLastRow) *outLastRow = eNf.rawLastRowCovered;
            outCrop = rE.hairRenderer()->lastCropRect();
            rE.copyCapturedRgba(outRgba);
        };
        std::vector<uint8_t> edgeClean, edgeNan, edgeMag;
        glm::uvec4 edgeCropNan{}, edgeCropMag{};
        renderEdgeTurnPoison(MarginPoison::none, edgeClean, edgeTurnCrop, &edgeLastColCovered, &edgeLastRowCovered);
        renderEdgeTurnPoison(MarginPoison::nan, edgeNan, edgeCropNan, nullptr, nullptr);
        renderEdgeTurnPoison(MarginPoison::magenta, edgeMag, edgeCropMag, nullptr, nullptr);
        for (size_t i = 0; i < edgeClean.size(); i += 4u) {
            if (edgeClean[i] != edgeNan[i] || edgeClean[i + 1] != edgeNan[i + 1] || edgeClean[i + 2] != edgeNan[i + 2])
                ++hairPoisonEdgeNanDiffPx;
            if (edgeClean[i] != edgeMag[i] || edgeClean[i + 1] != edgeMag[i + 1] || edgeClean[i + 2] != edgeMag[i + 2])
                ++hairPoisonEdgeMagDiffPx;
        }
        std::cout << "Hair margin-poison edge-turn invariance (0.75x, crop="
                  << edgeTurnCrop.x << "," << edgeTurnCrop.y << "+" << edgeTurnCrop.z << "x" << edgeTurnCrop.w
                  << ", lastColCovered=" << edgeLastColCovered << ", lastRowCovered=" << edgeLastRowCovered
                  << "): nanDiffPx=" << hairPoisonEdgeNanDiffPx
                  << ", magentaDiffPx=" << hairPoisonEdgeMagDiffPx << "\n";
        if (edgeTurnCrop.x + edgeTurnCrop.z != 480u || edgeTurnCrop.y + edgeTurnCrop.w != 270u ||
            edgeCropNan != edgeTurnCrop || edgeCropMag != edgeTurnCrop ||
            edgeLastColCovered == 0u || edgeLastRowCovered == 0u ||
            hairPoisonEdgeNanDiffPx != 0u || hairPoisonEdgeMagDiffPx != 0u) {
            throw std::runtime_error("Hair edge-turn margin-poison check failed: crop=" +
                                     std::to_string(edgeTurnCrop.x) + "," + std::to_string(edgeTurnCrop.y) + "+" +
                                     std::to_string(edgeTurnCrop.z) + "x" + std::to_string(edgeTurnCrop.w) +
                                     ", cropsMatch=" + std::to_string(edgeCropNan == edgeTurnCrop && edgeCropMag == edgeTurnCrop) +
                                     ", lastColCovered=" + std::to_string(edgeLastColCovered) +
                                     ", lastRowCovered=" + std::to_string(edgeLastRowCovered) +
                                     ", nanDiffPx=" + std::to_string(hairPoisonEdgeNanDiffPx) +
                                     ", magentaDiffPx=" + std::to_string(hairPoisonEdgeMagDiffPx));
        }
    }

    // 11. Emissive object placed AFTER a hidden object + hidden lamp zero-light check:
    //     Verifies LightPicker packs visible draw indices to match World::update (indirect.hlsli emissionWeight)
    //     and suppresses all light from hidden emissive objects.
    uint64_t lampAfterHiddenDiffPx = 0u, hiddenLampDiffPx = 0u;
    double lampVisibleLuma = 0.0, lampHiddenLuma = 0.0;
    {
        constexpr uint32_t kLW = 320u, kLH = 180u;
        auto makeLampScene = [&](bool includeHiddenDummy, bool hideLamp, bool includeLamp) {
            Scene s = buildHairTestScene({0.0f, -1.0f, 0.0f}, false, nullptr, false);
            s.sun = {22.0f, {0.0f, -1.0f, 0.0f}, {0.f, 0.f, 0.f}, 0.0f, 0.5f};
            s.environment.sun.irradiance = 0.0f;
            s.environment.moon.irradiance = 0.0f;
            s.environment.skyNight = s.environment.skyDay = {0.f, 0.f, 0.f};
            s.environment.groundNight = s.environment.groundDay = {0.f, 0.f, 0.f};
            s.lights.clear();
            // Closed matte diffuse dark box so the strip lamp is the sole light source.
            Mesh room{};
            room.objectCount = 1u;
            appendBox(room, {0.0f, 1.4f, -1.2f}, {3.0f, 2.0f, 0.05f}, 1u); // back wall
            appendBox(room, {0.0f, 1.4f,  2.4f}, {3.0f, 2.0f, 0.05f}, 1u); // behind camera
            appendBox(room, {0.0f, 0.0f,  0.6f}, {3.0f, 0.05f, 2.4f}, 1u); // floor
            appendBox(room, {0.0f, 2.6f,  0.6f}, {3.0f, 0.05f, 2.4f}, 1u); // ceiling
            appendBox(room, {-2.4f, 1.4f, 0.6f}, {0.05f, 2.0f, 2.4f}, 1u); // left wall
            appendBox(room, { 2.4f, 1.4f, 0.6f}, {0.05f, 2.0f, 2.4f}, 1u); // right wall
            s.meshes[0] = std::move(room);
            const glm::mat4 under = glm::translate(glm::mat4(1.0f), {0.0f, -20.0f, 0.0f});
            s.objects[1].transform = s.objects[1].previous = under;
            s.objects[2].transform = s.objects[2].previous = under;

            if (includeHiddenDummy) {
                Mesh dummy{};
                dummy.objectCount = 1u;
                appendBox(dummy, {0.0f, -10.0f, 5.0f}, {0.1f, 0.1f, 0.1f}, 1u);
                s.meshes.push_back(std::move(dummy));
                Object dObj{static_cast<uint32_t>(s.meshes.size() - 1u), glm::mat4(1.0f), glm::mat4(1.0f)};
                dObj.hidden = true;
                s.objects.push_back(dObj);
            }
            if (includeLamp) {
                Material lampMat = s.materials[1];
                lampMat.color = {0.05f, 0.05f, 0.05f};
                lampMat.emissiveColor = {28.0f, 24.0f, 18.0f};
                lampMat.emission = {1.0f, 1.0f};
                lampMat.emissiveMap = noTexture;
                s.materials.push_back(lampMat);
                const uint32_t lampMatIdx = static_cast<uint32_t>(s.materials.size() - 1u);

                // Long strip lamp whose ends (+/-1.1 m) extend far beyond its emitter radius (0.14 m),
                // so indirect.hlsli emissionWeight relies on exact instance-ID matching.
                Mesh lamp{};
                lamp.objectCount = 1u;
                appendBox(lamp, {0.0f, 1.55f, -0.55f}, {1.10f, 0.08f, 0.05f}, lampMatIdx);
                lamp.emitters.push_back({{0.0f, 1.55f, -0.55f}, 0.14f, {1.f, 1.f, 1.f}, 0.44f, lampMatIdx});
                s.meshes.push_back(std::move(lamp));
                Object lObj{static_cast<uint32_t>(s.meshes.size() - 1u), glm::mat4(1.0f), glm::mat4(1.0f)};
                lObj.hidden = hideLamp;
                s.objects.push_back(lObj);
            }
            return s;
        };

        Camera lCam;
        lCam.eye = {0.0f, 1.15f, 1.10f};
        lCam.verticalFov = 50.0f;
        lCam.aimAt({0.0f, 1.15f, -1.20f});
        Options lOpt = makeCaptureOptions(kLW, kLH);
        lOpt.settings.hours = 22.0f;

        auto renderLamp = [&](bool withHiddenDummy, bool hideLamp, bool includeLamp, std::vector<uint8_t>& outRgba) {
            Scene scL = makeLampScene(withHiddenDummy, hideLamp, includeLamp);
            Renderer rL(gpu, scL, lOpt);
            for (uint32_t f = 0; f < 16u; ++f) rL.draw(lCam, nullptr, f == 15u, 1.0f / 60.0f);
            rL.copyCapturedRgba(outRgba);
        };
        std::vector<uint8_t> imgRef, imgAfterHidden, imgNoLamp, imgHiddenLamp;
        renderLamp(false, false, true, imgRef);
        renderLamp(true, false, true, imgAfterHidden);
        renderLamp(false, false, false, imgNoLamp);
        renderLamp(false, true, true, imgHiddenLamp);

        double sumVis = 0.0, sumHid = 0.0;
        for (size_t i = 0; i < imgRef.size(); i += 4u) {
            sumVis += 0.2126 * imgRef[i] + 0.7152 * imgRef[i + 1] + 0.0722 * imgRef[i + 2];
            sumHid += 0.2126 * imgHiddenLamp[i] + 0.7152 * imgHiddenLamp[i + 1] + 0.0722 * imgHiddenLamp[i + 2];
            if (imgRef[i] != imgAfterHidden[i] || imgRef[i + 1] != imgAfterHidden[i + 1] || imgRef[i + 2] != imgAfterHidden[i + 2])
                ++lampAfterHiddenDiffPx;
            if (imgNoLamp[i] != imgHiddenLamp[i] || imgNoLamp[i + 1] != imgHiddenLamp[i + 1] || imgNoLamp[i + 2] != imgHiddenLamp[i + 2])
                ++hiddenLampDiffPx;
        }
        const double pxCnt = static_cast<double>(size_t(kLW) * kLH);
        lampVisibleLuma = sumVis / pxCnt;
        lampHiddenLuma = sumHid / pxCnt;
        std::cout << "Hidden-object emitter check: lampAfterHiddenDiffPx=" << lampAfterHiddenDiffPx
                  << ", hiddenLampDiffPx=" << hiddenLampDiffPx
                  << ", visibleLuma=" << std::fixed << std::setprecision(2) << lampVisibleLuma
                  << "/255, hiddenLuma=" << lampHiddenLuma << "/255\n";
        if (lampVisibleLuma < 20.0 || lampAfterHiddenDiffPx != 0u || hiddenLampDiffPx != 0u || lampHiddenLuma > 2.0) {
            throw std::runtime_error("Hidden-object emitter check failed: lampAfterHiddenDiffPx=" +
                                     std::to_string(lampAfterHiddenDiffPx) + ", hiddenLampDiffPx=" +
                                     std::to_string(hiddenLampDiffPx) + ", visibleLuma=" +
                                     std::to_string(lampVisibleLuma) + ", hiddenLuma=" + std::to_string(lampHiddenLuma));
        }
    }

    // 12. Dither-seed invariance when an earlier object is hidden: a stochastic-alpha masked quad
    //     placed after an off-screen object must render identically whether that object is hidden or not.
    uint64_t ditherAfterHiddenDiffPx = 0u;
    {
        constexpr uint32_t kDW = 256u, kDH = 144u;
        auto renderDither = [&](bool hidePrefix, std::vector<uint8_t>& outRgba) {
            Scene scD = buildHairTestScene({0.45f, 0.72f, 0.52f}, false, nullptr, false);
            const uint32_t halfAlphaTex = static_cast<uint32_t>(scD.textures.size());
            scD.textures.push_back(makeSolidBc7(TextureFormat::bc7Srgb, 210, 170, 130, 128));
            Material dMat = scD.materials[5];
            dMat.albedoMap = halfAlphaTex;
            dMat.flags = MaterialFlag::stochasticAlpha | SurfaceKind::hair;
            dMat.opacity = 1.0f;
            const uint32_t dMatIdx = static_cast<uint32_t>(scD.materials.size());
            scD.materials.push_back(dMat);

            Mesh offscreen{};
            offscreen.objectCount = 1u;
            appendBox(offscreen, {0.0f, -15.0f, 10.0f}, {0.1f, 0.1f, 0.1f}, 1u);
            scD.meshes.push_back(std::move(offscreen));
            Object prefObj{static_cast<uint32_t>(scD.meshes.size() - 1u), glm::mat4(1.0f), glm::mat4(1.0f)};
            prefObj.hidden = hidePrefix;
            scD.objects.push_back(prefObj);

            Mesh card{};
            card.masked = true;
            card.objectCount = 1u;
            appendBox(card, {0.0f, 1.35f, 0.25f}, {0.45f, 0.45f, 0.01f}, dMatIdx);
            scD.meshes.push_back(std::move(card));
            scD.objects.push_back({static_cast<uint32_t>(scD.meshes.size() - 1u), glm::mat4(1.0f), glm::mat4(1.0f)});

            Camera dCam;
            dCam.eye = {0.0f, 1.35f, 1.35f};
            dCam.verticalFov = 45.0f;
            dCam.aimAt({0.0f, 1.35f, 0.25f});
            Options dOpt = makeCaptureOptions(kDW, kDH);
            dOpt.settings.filter = false;
            Renderer rD(gpu, scD, dOpt);
            for (uint32_t f = 0; f < 4u; ++f) rD.draw(dCam, nullptr, f == 3u, 1.0f / 60.0f);
            rD.copyCapturedRgba(outRgba);
        };
        std::vector<uint8_t> imgVisiblePrefix, imgHiddenPrefix;
        renderDither(false, imgVisiblePrefix);
        renderDither(true, imgHiddenPrefix);
        for (size_t i = 0; i < imgVisiblePrefix.size(); i += 4u) {
            if (imgVisiblePrefix[i] != imgHiddenPrefix[i] ||
                imgVisiblePrefix[i + 1] != imgHiddenPrefix[i + 1] ||
                imgVisiblePrefix[i + 2] != imgHiddenPrefix[i + 2])
                ++ditherAfterHiddenDiffPx;
        }
        std::cout << "Hidden-prefix dither-seed invariance: diffPx=" << ditherAfterHiddenDiffPx << "\n";
        if (ditherAfterHiddenDiffPx != 0u) {
            throw std::runtime_error("Hidden-prefix dither-seed invariance failed: diffPx=" +
                                     std::to_string(ditherAfterHiddenDiffPx));
        }
    }

    return {
        {"poison_tripwire_detected_px", trippedRaw.historyPixels},
        {"poison_non_finite_raw", poisonGuideRaw.rawPixels + recRaw.rawPixels},
        {"poison_non_finite_history", poisonGuideRaw.historyPixels + recRaw.historyPixels},
        {"poison_non_finite_hdr", totalPoisonHdr},
        {"poison_recovered_mean_rgb_diff", meanAbsDiff},
        {"dom_texel_transitions_30f_wind", domTexelTransitions},
        {"render_scale_steps_observed", scaleStepsObserved},
        {"render_scale_steps_preserved", scaleStepsPreserved},
        {"render_scale_min_preserved_ratio", scaleStepMinPreservedRatio},
        {"render_scale_step_mean_age", scaleStepMeanAge},
        {"render_scale_step_max_age", scaleStepMaxAge},
        {"flyaway_crop_expanded", flyawayCropCovered},
        {"odd_column_wisp_covered_px", oddWispCoveredPx},
        {"odd_column_wisp_lit_px", oddWispLitPx},
        {"moving_shadow_old_px", oldShadowPx},
        {"moving_shadow_lag_mean", shadowLagMean},
        {"moving_shadow_lag_frac", shadowLagFrac},
        {"moving_shadow_new_px", newShadowPx},
        {"moving_shadow_new_lag_mean", newShadowLagMean},
        {"moving_shadow_teleport2m_lag_mean", teleportLagMean},
        {"moving_shadow_hide_lag_mean", hideLagMean},
        {"moving_shadow_detach_lag_mean", detachLagMean},
        {"shadows_off_dom_diff_px", shadowsOffDomDiffPx},
        {"shadows_off_dom_ms", shadowsOffDomMs},
        {"single_alloc_extent", {singleAllocExt.x, singleAllocExt.y}},
        {"single_alloc_count", singleAllocCount},
        {"hair_poison_nan_diff_px", hairPoisonNanDiffPx},
        {"hair_poison_magenta_diff_px", hairPoisonMagDiffPx},
        {"hair_poison_edge_nan_diff_px", hairPoisonEdgeNanDiffPx},
        {"hair_poison_edge_magenta_diff_px", hairPoisonEdgeMagDiffPx},
        {"hair_poison_edge_last_col_covered", edgeLastColCovered},
        {"hair_poison_edge_last_row_covered", edgeLastRowCovered},
        {"lamp_after_hidden_diff_px", lampAfterHiddenDiffPx},
        {"hidden_lamp_diff_px", hiddenLampDiffPx},
        {"lamp_visible_luma", lampVisibleLuma},
        {"lamp_hidden_luma", lampHiddenLuma},
        {"dither_after_hidden_diff_px", ditherAfterHiddenDiffPx},
        {"fallback_card_raster_det", fbRasterDet},
        {"fallback_card_raster_no_hide", fbRasterNoHide},
        {"fallback_card_raster_shown", fbRasterShown},
        {"fallback_card_raster_hidden", fbRasterHidden},
        {"fallback_card_mirror_det", fbMirrorDet},
        {"fallback_card_mirror_shown", fbMirrorShown},
        {"fallback_card_mirror_hidden", fbMirrorHidden},
        {"fallback_card_shadow_drop_det", fbShadowDropDet},
        {"fallback_card_shadow_drop_shown", fbShadowDropShown},
        {"fallback_card_shadow_drop_hidden", fbShadowDropHidden},
        {"fallback_brow_shown", browShown},
        {"fallback_lash_shown", lashShown},
        {"fallback_tie_shown", tieShown},
        {"hidden_600t_submitted_a", hiddenSubmittedTicksA},
        {"hidden_600t_reset_err_mm_a", hiddenResetErrMmA},
        {"hidden_600t_head_motion_err_a", hiddenHeadMotionErrA},
        {"hidden_600t_submitted_b", hiddenSubmittedTicksB},
        {"hidden_600t_reset_err_mm_b", hiddenResetErrMmB},
        {"hidden_600t_head_motion_err_b", hiddenHeadMotionErrB},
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
                // Disable sun shadows and indirect bounce during mask extraction so hair shadows or
                // bounce occlusion on skin/neck are not miscounted as hair silhouette pixels.
                {
                    Scene sc = buildHairTestScene(sideSun, true, nullptr, true, {0.16f, kHeadBindY - 0.02f, mirrorPlaneZ + 0.01f}, 180.0f);
                    Options maskOpt = opt;
                    maskOpt.settings.shadows = false;
                    maskOpt.settings.indirect = false;
                    Renderer r(gpu, sc, maskOpt);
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

                // Render 2: Exact virtual reflected camera showing the strands directly (shadows & indirect off for silhouette only).
                {
                    Scene scDir = buildHairTestScene(sideSun, false, nullptr, true);
                    Options maskOpt = opt;
                    maskOpt.settings.shadows = false;
                    maskOpt.settings.indirect = false;
                    Renderer rDir(gpu, scDir, maskOpt);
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

            // Flip directStrands horizontally (mirror reverses left-right!) and compute silhouette overlap IoU.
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

            // Compute image-diff silhouette masks (shadows off, L1 RGB sum > 24/765, i.e. mean channel diff > 8/255).
            // Note: indirect bounce darkening on adjacent skin is still much smaller than direct hair coverage.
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
    std::map<std::string, Stats> baseFrameStats;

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
        std::vector<double> hairSumSamples, totalFrameSamples, rendererPlusSharedSamples;

        const uint32_t totalF = opt.warmup + opt.frames;
        for (uint32_t f = 0; f < totalF; ++f) {
            if (sim) drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1u) / 60.0f), wind, *sim);
            r.draw(cam, nullptr, false, 1.0f / 60.0f);
            if (f >= opt.warmup) {
                double hairSum = 0.0;
                double nonSolverSum = 0.0;
                for (const auto& pt : r.timing.passes) {
                    passSamples[pt.name].push_back(pt.gpuMs);
                    for (const char* hp : hairPasses) {
                        if (pt.name == hp) hairSum += pt.gpuMs;
                    }
                    if (pt.name != "Deform") nonSolverSum += pt.gpuMs;
                }
                hairSumSamples.push_back(hairSum);
                totalFrameSamples.push_back(r.timing.gpuMs);
                rendererPlusSharedSamples.push_back(nonSolverSum);
            }
        }

        const std::string distKey = c.dist < 1.5f ? "0.7m" : "4.0m";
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
            if (!c.attachHair) baseStats[distKey][name] = st;
        }
        if (!c.attachHair) {
            baseFrameStats[distKey] = summarize(totalFrameSamples);
            printRow("Baseline frame GPU", baseFrameStats[distKey]);
        } else {
            const auto& base = baseStats[distKey];
            const double baseFrameMean = baseFrameStats[distKey].mean;
            const double baseDeformMean = base.contains("Deform") ? base.at("Deform").mean : 0.0;
            const double baseNonDeformMean = baseFrameMean - baseDeformMean;

            for (const char* hp : hairPasses) {
                if (passSamples.contains(hp)) printRow(hp, summarize(passSamples[hp]));
            }
            const Stats sumSt = summarize(hairSumSamples);
            auto deltaOf = [&](const char* name) {
                const double cur = passSamples.contains(name) ? summarize(passSamples[name]).mean : 0.0;
                const double b = base.contains(name) ? base.at(name).mean : 0.0;
                return cur - b;
            };
            const double deformDelta = deltaOf("Deform");
            const double instDelta = deltaOf("Instances");
            const double shDelta = deltaOf("Sun shadows");
            const double indDelta = deltaOf("Indirect");
            const double refDelta = deltaOf("Reflections");
            const double lightDelta = deltaOf("Lighting");
            // True per-frame summed incremental renderer cost (excluding solver/deform pass) and full frame delta.
            std::vector<double> incrNonDeform(rendererPlusSharedSamples.size());
            std::vector<double> incrFullFrame(totalFrameSamples.size());
            for (size_t i = 0; i < totalFrameSamples.size(); ++i) {
                incrNonDeform[i] = rendererPlusSharedSamples[i] - baseNonDeformMean;
                incrFullFrame[i] = totalFrameSamples[i] - baseFrameMean;
            }
            const Stats incrNonDeformSt = summarize(incrNonDeform);
            const Stats incrFullFrameSt = summarize(incrFullFrame);
            const Stats frameSt = summarize(totalFrameSamples);

            printRow("Hair passes sum (6 Hair *)", sumSt);
            printRow("Incremental renderer (excl. Deform)", incrNonDeformSt);
            printRow("Incremental full frame (incl. Deform)", incrFullFrameSt);
            std::cout << "  Shared pass mean deltas vs no-hair: Deform=" << std::showpos << std::setprecision(3)
                      << deformDelta << " ms (solver+expand+proxy+bounds), Instances=" << instDelta
                      << " ms, SunShadows=" << shDelta << " ms, Indirect=" << indDelta
                      << " ms, Reflections=" << refDelta << " ms, Lighting=" << lightDelta
                      << " ms (full frame GPU mean=" << std::noshowpos << frameSt.mean
                      << " ms, p99=" << frameSt.p99 << " ms)\n";
            row["hair_passes_sum"] = statsJson(sumSt);
            row["deform_delta_ms"] = deformDelta;
            row["instances_delta_ms"] = instDelta;
            row["sun_shadows_delta_ms"] = shDelta;
            row["indirect_delta_ms"] = indDelta;
            row["reflections_delta_ms"] = refDelta;
            row["lighting_delta_ms"] = lightDelta;
            row["incremental_renderer_excl_deform"] = statsJson(incrNonDeformSt);
            row["incremental_full_frame_incl_deform"] = statsJson(incrFullFrameSt);
            if (r.hairRenderer()) {
                const auto crop = r.hairRenderer()->lastCropRect();
                row["crop"] = {crop.x, crop.y, crop.z, crop.w};
                row["proxy_rebuilds"] = r.hairRenderer()->proxyRebuildCount();
                row["proxy_refits"] = r.hairRenderer()->proxyRefitCount();
            }
        }
        rows.push_back(std::move(row));
    }
    return rows;
}
nlohmann::json runReviewAuditSuite(Gpu& gpu, const fs::path& outDir) {
    std::cout << "\n=== Hair Renderer: Second-Reader Audit Captures & Measurements ===\n";
    fs::create_directories(outDir);
    nlohmann::json out = nlohmann::json::object();

    auto bundle = makeRenderTestGroom(3000u, 16u, 50000u, 5u);
    const glm::vec3 sideSun = glm::normalize(glm::vec3(0.85f, 0.42f, 0.30f));

    // --- Clear-layer eye glints behind a dense dark bang lock (check glint & bloom occlusion) ---
    {
        // Use the dense 16,000-strand dark lock hanging directly across the right eye cornea while the
        // left eye stays uncovered as a reference. A bright side-front sun + small key lantern creates a
        // crisp high-HDR Tokuyoshi catchlight + bloom halo on both corneas without over-exposing skin.
        glm::vec3 lockMin{}, lockMax{};
        GroomAsset eyeBangGroom = makeWispCrossingLockGroom(lockMin, lockMax);
        // Keep only the dense dark lock strands (16,000 strands) and shift it over the right eye (+0.024 m).
        eyeBangGroom.strands.resize(16000u);
        for (auto& gp : eyeBangGroom.guidePoints) gp.restPosition += glm::vec3(0.024f, 0.02f, -0.004f);
        for (auto& sp : eyeBangGroom.strandPoints) sp.restPosition += glm::vec3(0.024f, 0.02f, -0.004f);
        lockMin += glm::vec3(0.024f, 0.02f, -0.004f);
        lockMax += glm::vec3(0.024f, 0.02f, -0.004f);

        const glm::vec3 glintSun = glm::normalize(glm::vec3(-0.18f, 0.58f, 0.79f));
        Scene sc = buildHairTestScene(glintSun, false, nullptr, false, {}, 0.0f, true);
        sc.sun.strength = 6.5f;
        Light eyeKey{};
        eyeKey.position = {-0.12f, kHeadBindY + 0.14f, 0.45f};
        eyeKey.intensity = {4.5f, 4.2f, 3.8f};
        eyeKey.range = 3.0f;
        eyeKey.radius = 0.018f;
        sc.lights.push_back(eyeKey);
        Options opt = makeCaptureOptions(1280u, 720u);
        Renderer r(gpu, sc, opt);
        HairSimGpu sim(gpu, eyeBangGroom);
        RenderRig rig;
        ScriptWind wind;
        FixedStepDriver drv;
        drv.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, sim);
        r.attachHair(&sim, lockMin, lockMax);
        HairFrameConfig cfg{};
        cfg.activeStrandCount = static_cast<uint32_t>(eyeBangGroom.strands.size());
        cfg.domSize = 512u;
        r.setHairConfig(cfg);

        Camera cam;
        cam.eye = {0.0f, kHeadBindY + 0.008f, 0.42f};
        cam.verticalFov = 30.0f;
        cam.aimAt({0.0f, kHeadBindY + 0.008f, 0.072f});

        for (int f = 0; f < 24; ++f) {
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
            r.draw(cam, nullptr, f == 23, 1.0f / 60.0f);
        }
        std::vector<uint8_t> rgba;
        r.copyCapturedRgba(rgba);
        r.save((outDir / "finding1_eye_glint.png").string());
        auto crop3x = cropAndZoom(rgba, 1280u, 720u, 480u, 240u, 320u, 220u, 3u);
        savePng(outDir / "finding1_eye_glint_3x.png", 960u, 660u, crop3x.data());
        // Compare uncovered left eye catchlight peak vs bang-covered right eye catchlight peak.
        auto scanPeak = [&](uint32_t x0, uint32_t x1, uint32_t& outGt180) {
            uint32_t pk = 0u;
            outGt180 = 0u;
            for (uint32_t y = 320u; y < 385u; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    const size_t i = (size_t(y) * 1280u + x) * 4u;
                    const uint32_t mx = std::max({uint32_t(rgba[i]), uint32_t(rgba[i + 1]), uint32_t(rgba[i + 2])});
                    pk = std::max(pk, mx);
                    if (mx > 180u) ++outGt180;
                }
            }
            return pk;
        };
        uint32_t leftGt180 = 0u, rightGt180 = 0u;
        const uint32_t leftPeak = scanPeak(510u, 590u, leftGt180);
        const uint32_t rightPeak = scanPeak(690u, 770u, rightGt180);
        std::cout << "Eye glint behind bangs: uncoveredLeftEyePeak=" << leftPeak
                  << "/255 (px>180=" << leftGt180 << "), bangCoveredRightEyePeak=" << rightPeak
                  << "/255 (px>180=" << rightGt180 << ")\n";
        out["finding1_eye_glint"] = {
            {"uncovered_left_peak_rgb", leftPeak}, {"uncovered_left_px_gt_180", leftGt180},
            {"covered_right_peak_rgb", rightPeak}, {"covered_right_px_gt_180", rightGt180},
        };
    }

    // --- Still-camera shimmer (close 0.7 m): 64-frame still head, 8x consecutive diff on silhouette, bang tip & wisp ---
    {
        Scene sc = buildHairTestScene(sideSun, false, nullptr);
        Options opt = makeCaptureOptions(1920u, 1080u);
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
        r.setHairConfig(cfg);

        Camera cam;
        cam.eye = {0.06f, kHeadBindY - 0.01f, 0.70f};
        cam.verticalFov = 37.0f;
        cam.aimAt({0.0f, kHeadBindY - 0.03f, 0.0f});

        // 64 settling frames (4 full 16-frame jitter cycles) completely stationary.
        for (int f = 0; f < 64; ++f) {
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
            r.draw(cam, nullptr, false, 1.0f / 60.0f);
        }

        // Capture 64 consecutive still frames; crop 360x360 covering left silhouette, bang tips, and loose wisps.
        const uint32_t cx = 740u, cy = 260u, cw = 420u, ch = 420u;
        std::vector<uint8_t> minPx(size_t(cw) * ch * 3u, 255u), maxPx(size_t(cw) * ch * 3u, 0u);
        std::vector<uint8_t> prevCrop;
        std::vector<std::vector<uint8_t>> stripCells;
        std::vector<uint32_t> stripFnums;
        double maxStepHair = 0.0, sumStepHair = 0.0;
        uint64_t stepSamples = 0;
        for (uint32_t f = 0; f < 64u; ++f) {
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(65u + f) / 60.0f), wind, sim);
            r.draw(cam, nullptr, true, 1.0f / 60.0f);
            std::vector<uint8_t> rgba;
            r.copyCapturedRgba(rgba);
            auto sub = cropAndZoom(rgba, 1920u, 1080u, cx, cy, cw, ch, 1u);
            for (size_t p = 0; p < size_t(cw) * ch; ++p) {
                for (int c = 0; c < 3; ++c) {
                    const uint8_t v = sub[p * 4u + c];
                    minPx[p * 3u + c] = std::min(minPx[p * 3u + c], v);
                    maxPx[p * 3u + c] = std::max(maxPx[p * 3u + c], v);
                    if (!prevCrop.empty()) {
                        const double d = std::abs(int(v) - int(prevCrop[p * 4u + c]));
                        maxStepHair = std::max(maxStepHair, d);
                        sumStepHair += d;
                        ++stepSamples;
                    }
                }
            }
            if ((f % 4u) == 0u) {
                stripCells.push_back(resizeBilinear(sub, cw, ch, 320u, 320u));
                stripFnums.push_back(f);
            }
            prevCrop = std::move(sub);
        }
        uint32_t maxSwing = 0u, pxSwingGt8 = 0u, pxSwingGt16 = 0u;
        double sumSwing = 0.0;
        for (size_t p = 0; p < size_t(cw) * ch; ++p) {
            uint32_t pSw = 0u;
            for (int c = 0; c < 3; ++c) {
                const uint32_t sw = uint32_t(maxPx[p * 3u + c]) - uint32_t(minPx[p * 3u + c]);
                pSw = std::max(pSw, sw);
                sumSwing += sw;
            }
            maxSwing = std::max(maxSwing, pSw);
            if (pSw > 8u) ++pxSwingGt8;
            if (pSw > 16u) ++pxSwingGt16;
        }
        double stripMean = 0.0, stripMax = 0.0;
        saveContactStripAndDiff8x(outDir / "finding2_still64.png", outDir / "finding2_still64_diff8x.png",
                                  stripCells, stripFnums, 320u, 320u, 4u, stripMean, stripMax);
        const double meanStep = stepSamples ? sumStepHair / double(stepSamples) : 0.0;
        const double meanSwing = sumSwing / double(size_t(cw) * ch * 3u);
        std::cout << "Still-camera 64f close (0.7 m 35k): max1FrameStep=" << maxStepHair << "/255, mean1FrameStep="
                  << std::setprecision(4) << meanStep << "/255, max64fSwing=" << maxSwing
                  << "/255, mean64fSwing=" << meanSwing << "/255, pxSwing>8=" << pxSwingGt8
                  << ", pxSwing>16=" << pxSwingGt16 << "\n";
        out["finding2_still64"] = {
            {"max_1frame_step", maxStepHair}, {"mean_1frame_step", meanStep},
            {"max_64f_swing", maxSwing}, {"mean_64f_swing", meanSwing},
            {"px_swing_gt_8", pxSwingGt8}, {"px_swing_gt_16", pxSwingGt16},
        };
    }

    // --- Still-camera shimmer (follow 4.0 m): 64-frame still head with 20,000 strands & DOM 256 ---
    {
        Scene sc = buildHairTestScene(sideSun, false, nullptr);
        Options opt = makeCaptureOptions(1920u, 1080u);
        Renderer r(gpu, sc, opt);
        HairSimGpu sim(gpu, bundle.groom);
        RenderRig rig;
        ScriptWind wind;
        FixedStepDriver drv;
        drv.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, sim);
        r.attachHair(&sim, bundle.localMin, bundle.localMax);
        HairFrameConfig cfg{};
        cfg.activeStrandCount = 20000u;
        cfg.domSize = 256u;
        r.setHairConfig(cfg);

        Camera cam;
        cam.eye = {0.22f, kHeadBindY - 0.04f, 4.00f};
        cam.verticalFov = 48.0f;
        cam.aimAt({0.0f, kHeadBindY - 0.05f, 0.0f});

        for (int f = 0; f < 64; ++f) {
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
            r.draw(cam, nullptr, false, 1.0f / 60.0f);
        }

        // Crop 160x160 around the follow-distance head (~880..1040, 460..620) and inspect at 3x zoom.
        const uint32_t cx = 880u, cy = 460u, cw = 160u, ch = 160u;
        std::vector<uint8_t> minPx(size_t(cw) * ch * 3u, 255u), maxPx(size_t(cw) * ch * 3u, 0u);
        std::vector<uint8_t> prevCrop;
        std::vector<std::vector<uint8_t>> stripCells;
        std::vector<uint32_t> stripFnums;
        double maxStepHair = 0.0, sumStepHair = 0.0;
        uint64_t stepSamples = 0;
        for (uint32_t f = 0; f < 64u; ++f) {
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(65u + f) / 60.0f), wind, sim);
            r.draw(cam, nullptr, true, 1.0f / 60.0f);
            std::vector<uint8_t> rgba;
            r.copyCapturedRgba(rgba);
            auto sub = cropAndZoom(rgba, 1920u, 1080u, cx, cy, cw, ch, 1u);
            for (size_t p = 0; p < size_t(cw) * ch; ++p) {
                for (int c = 0; c < 3; ++c) {
                    const uint8_t v = sub[p * 4u + c];
                    minPx[p * 3u + c] = std::min(minPx[p * 3u + c], v);
                    maxPx[p * 3u + c] = std::max(maxPx[p * 3u + c], v);
                    if (!prevCrop.empty()) {
                        const double d = std::abs(int(v) - int(prevCrop[p * 4u + c]));
                        maxStepHair = std::max(maxStepHair, d);
                        sumStepHair += d;
                        ++stepSamples;
                    }
                }
            }
            if ((f % 4u) == 0u) {
                stripCells.push_back(cropAndZoom(rgba, 1920u, 1080u, cx, cy, cw, ch, 2u));
                stripFnums.push_back(f);
            }
            prevCrop = std::move(sub);
        }
        uint32_t maxSwing = 0u, pxSwingGt8 = 0u, pxSwingGt16 = 0u;
        uint32_t hairMaxSwing = 0u, hairPxGt8 = 0u, hairPxGt16 = 0u;
        double sumSwing = 0.0, hairSumSwing = 0.0;
        constexpr uint32_t kHairSubH = 105u; // Head + hair region excluding opaque mannequin shoulder edge below
        for (uint32_t py = 0; py < ch; ++py) {
            for (uint32_t px = 0; px < cw; ++px) {
                const size_t p = size_t(py) * cw + px;
                uint32_t pSw = 0u;
                for (int c = 0; c < 3; ++c) {
                    const uint32_t sw = uint32_t(maxPx[p * 3u + c]) - uint32_t(minPx[p * 3u + c]);
                    pSw = std::max(pSw, sw);
                    sumSwing += sw;
                    if (py < kHairSubH) hairSumSwing += sw;
                }
                maxSwing = std::max(maxSwing, pSw);
                if (pSw > 8u) ++pxSwingGt8;
                if (pSw > 16u) ++pxSwingGt16;
                if (py < kHairSubH) {
                    hairMaxSwing = std::max(hairMaxSwing, pSw);
                    if (pSw > 8u) ++hairPxGt8;
                    if (pSw > 16u) ++hairPxGt16;
                }
            }
        }
        double stripMean = 0.0, stripMax = 0.0;
        saveContactStripAndDiff8x(outDir / "finding2_follow_4.0m_still64.png",
                                  outDir / "finding2_follow_4.0m_still64_diff8x.png",
                                  stripCells, stripFnums, cw * 2u, ch * 2u, 4u, stripMean, stripMax);
        const double meanStep = stepSamples ? sumStepHair / double(stepSamples) : 0.0;
        const double meanSwing = sumSwing / double(size_t(cw) * ch * 3u);
        const double hairMeanSwing = hairSumSwing / double(size_t(cw) * kHairSubH * 3u);
        std::cout << "Still-camera 64f follow (4.0 m 20k): full160 max1FrameStep=" << maxStepHair
                  << "/255, mean1FrameStep=" << std::setprecision(4) << meanStep
                  << "/255, max64fSwing=" << maxSwing << "/255, mean64fSwing=" << meanSwing
                  << "/255, pxSwing>8=" << pxSwingGt8 << ", pxSwing>16=" << pxSwingGt16
                  << " | hairSubBox(160x105) max64fSwing=" << hairMaxSwing << "/255, mean64fSwing="
                  << hairMeanSwing << "/255, pxSwing>8=" << hairPxGt8 << ", pxSwing>16=" << hairPxGt16 << "\n";
        out["low7_follow_still64"] = {
            {"max_1frame_step", maxStepHair}, {"mean_1frame_step", meanStep},
            {"max_64f_swing", maxSwing}, {"mean_64f_swing", meanSwing},
            {"px_swing_gt_8", pxSwingGt8}, {"px_swing_gt_16", pxSwingGt16},
            {"hair_subbox_max_64f_swing", hairMaxSwing}, {"hair_subbox_mean_64f_swing", hairMeanSwing},
            {"hair_subbox_px_swing_gt_8", hairPxGt8}, {"hair_subbox_px_swing_gt_16", hairPxGt16},
        };
    }

    // --- Map-off proxy ray self-shadowing (domSize = 0 beyond 8 m vs domSize = 256 / 512) ---
    {
        auto renderDomMode = [&](float dist, float fov, uint32_t strands, uint32_t domSz,
                                 std::vector<uint8_t>& outImg, glm::uvec4& outCrop) {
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
            cfg.activeStrandCount = strands;
            cfg.domSize = domSz;
            r.setHairConfig(cfg);
            Camera cam;
            cam.eye = {0.06f * dist, kHeadBindY - 0.02f, dist};
            cam.verticalFov = fov;
            cam.aimAt({0.0f, kHeadBindY - 0.03f, 0.0f});
            for (int f = 0; f < 20; ++f) {
                drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
                r.draw(cam, nullptr, f == 19, 1.0f / 60.0f);
            }
            r.copyCapturedRgba(outImg);
            outCrop = r.hairRenderer()->lastCropRect();
        };

        std::vector<uint8_t> close512, close0, far79, far81;
        glm::uvec4 c512{}, c0{}, c79{}, c81{};
        renderDomMode(0.70f, 37.0f, 35000u, 512u, close512, c512);
        renderDomMode(0.70f, 37.0f, 35000u, 0u, close0, c0);
        saveSideBySide(outDir / "finding4_close_dom512_vs_dom0.png", close512, close0, 1280u, 720u);

        renderDomMode(7.90f, 48.0f, 10000u, 256u, far79, c79);
        renderDomMode(8.10f, 48.0f, 10000u, 0u, far81, c81);
        auto z79 = cropAndZoom(far79, 1280u, 720u, 580u, 290u, 120u, 140u, 4u);
        auto z81 = cropAndZoom(far81, 1280u, 720u, 580u, 290u, 120u, 140u, 4u);
        saveSideBySide(outDir / "finding4_switch_7.9m_dom256_vs_8.1m_dom0.png", z79, z81, 480u, 560u);

        // Compare mean brightness on the shaded left side of the close-up hair (x in 470..620, y in 160..420).
        auto meanLuma = [](const std::vector<uint8_t>& img, uint32_t w, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
            double s = 0.0;
            uint64_t n = 0;
            for (uint32_t y = y0; y < y1; ++y)
                for (uint32_t x = x0; x < x1; ++x) {
                    const size_t i = (size_t(y) * w + x) * 4u;
                    s += 0.2126 * img[i] + 0.7152 * img[i + 1] + 0.0722 * img[i + 2];
                    ++n;
                }
            return n ? s / double(n) : 0.0;
        };
        const double l512 = meanLuma(close512, 1280u, 490u, 180u, 610u, 420u);
        const double l0 = meanLuma(close0, 1280u, 490u, 180u, 610u, 420u);
        std::cout << "Map-off proxy self-shadow (domSize=0): shaded-side mean luma dom512=" << l512
                  << ", dom0=" << l0 << " (delta=" << (l0 - l512) << ")\n";
        out["finding4_dom0"] = {{"shaded_luma_dom512", l512}, {"shaded_luma_dom0", l0}};
    }

    // --- DOM resolution dependence (same 0.7 m hair at domSize=512 vs domSize=256) ---
    {
        auto renderDomRes = [&](uint32_t domSz, std::vector<uint8_t>& outImg) {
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
            cfg.domSize = domSz;
            r.setHairConfig(cfg);
            Camera cam;
            cam.eye = {0.06f, kHeadBindY - 0.01f, 0.70f};
            cam.verticalFov = 37.0f;
            cam.aimAt({0.0f, kHeadBindY - 0.03f, 0.0f});
            for (int f = 0; f < 20; ++f) {
                drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
                r.draw(cam, nullptr, f == 19, 1.0f / 60.0f);
            }
            r.copyCapturedRgba(outImg);
        };
        std::vector<uint8_t> d512, d256;
        renderDomRes(512u, d512);
        renderDomRes(256u, d256);
        saveSideBySide(outDir / "finding8_dom512_vs_dom256.png", d512, d256, 1280u, 720u);
        double l512 = 0.0, l256 = 0.0, absD = 0.0;
        double h512 = 0.0, h256 = 0.0, hAbsD = 0.0;
        uint64_t n = 0, hn = 0;
        for (uint32_t y = 120u; y < 560u; ++y) {
            for (uint32_t x = 440u; x < 840u; ++x) {
                const size_t i = (size_t(y) * 1280u + x) * 4u;
                const double a = 0.2126 * d512[i] + 0.7152 * d512[i + 1] + 0.0722 * d512[i + 2];
                const double b = 0.2126 * d256[i] + 0.7152 * d256[i + 1] + 0.0722 * d256[i + 2];
                l512 += a; l256 += b; absD += std::abs(a - b); ++n;
                if (a < 110.0 && b < 110.0) {
                    h512 += a; h256 += b; hAbsD += std::abs(a - b); ++hn;
                }
            }
        }
        l512 /= double(n); l256 /= double(n); absD /= double(n);
        if (hn) { h512 /= double(hn); h256 /= double(hn); hAbsD /= double(hn); }
        std::cout << "DOM 512 vs 256 resolution check: head-crop luma 512=" << l512 << ", 256=" << l256
                  << " (signed delta=" << (l256 - l512) << ", meanAbs=" << absD
                  << "); dark-hair-only 512=" << h512 << ", 256=" << h256
                  << " (signed delta=" << (h256 - h512) << ", meanAbs=" << hAbsD << ")\n";
        out["finding8_dom_res"] = {
            {"luma_512", l512}, {"luma_256", l256}, {"signed_delta", l256 - l512}, {"mean_abs_diff", absD},
            {"hair_luma_512", h512}, {"hair_luma_256", h256}, {"hair_signed_delta", h256 - h512}, {"hair_mean_abs_diff", hAbsD},
        };
    }

    // --- Zero active strands head-turn check: proxy head transform still tracks head turns ---
    {
        Scene sc = buildHairTestScene(sideSun, true, nullptr);
        Options opt = makeCaptureOptions(960u, 540u);
        Renderer r(gpu, sc, opt);
        HairSimGpu sim(gpu, bundle.groom);
        RenderRig rig;
        ScriptWind wind;
        FixedStepDriver drv;
        drv.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, sim);
        r.attachHair(&sim, bundle.localMin, bundle.localMax);
        HairFrameConfig cfg{};
        cfg.activeStrandCount = 0u;
        cfg.domSize = 0u;
        cfg.visible = true;
        r.setHairConfig(cfg);
        Camera cam;
        cam.eye = {-0.08f, kHeadBindY - 0.01f, 0.70f};
        cam.verticalFov = 42.0f;
        cam.aimAt({0.10f, kHeadBindY - 0.03f, -0.02f});

        for (int f = 0; f < 10; ++f) {
            const float yaw = glm::radians(6.5f * float(f));
            const glm::mat4 rot = glm::rotate(glm::mat4(1.0f), yaw, glm::vec3(0, 1, 0));
            rig.setHeadRotation(rot);
            const glm::mat4 headM = glm::translate(glm::mat4(1.0f), {0.0f, kHeadBindY, 0.0f}) * rot;
            sc.objects[1].previous = sc.objects[1].transform;
            sc.objects[1].transform = headM;
            drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
            r.draw(cam, nullptr, f == 9, 1.0f / 60.0f);
        }
        r.save((outDir / "finding15_zero_strands_head_turn.png").string());
        const glm::mat4 expectedHead = rig.modelJoints[RenderRig::kHeadJoint];
        const glm::mat4 actualHead = sim.headTransform();
        float maxMatDiff = 0.0f;
        for (int c = 0; c < 4; ++c)
            for (int row = 0; row < 4; ++row)
                maxMatDiff = std::max(maxMatDiff, std::abs(expectedHead[c][row] - actualHead[c][row]));
        std::cout << "Zero-strand head-turn proxy tracking (activeStrandCount=0): headTransform maxMatDiff=" << maxMatDiff << "\n";
        out["zero_strands_head_diff"] = maxMatDiff;
    }

    // --- Diagnostic reference captures: LOD widening cap, cuticle tilt, night local lights, vis width, backlit bulk ---
    {
        // Follow distance 4.0 m at 50k vs 20k vs 10k (illustrating 1.8x widening cap).
        auto renderFollowCount = [&](uint32_t cnt) {
            Scene sc = buildHairTestScene(sideSun, false, nullptr);
            Options opt = makeCaptureOptions(1920u, 1080u);
            Renderer r(gpu, sc, opt);
            HairSimGpu sim(gpu, bundle.groom);
            RenderRig rig;
            ScriptWind wind;
            FixedStepDriver drv;
            drv.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, sim);
            r.attachHair(&sim, bundle.localMin, bundle.localMax);
            HairFrameConfig cfg{};
            cfg.activeStrandCount = cnt;
            cfg.domSize = 256u;
            r.setHairConfig(cfg);
            Camera cam;
            cam.eye = {0.22f, kHeadBindY - 0.04f, 4.00f};
            cam.verticalFov = 48.0f;
            cam.aimAt({0.0f, kHeadBindY - 0.05f, 0.0f});
            for (int f = 0; f < 20; ++f) {
                drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
                r.draw(cam, nullptr, f == 19, 1.0f / 60.0f);
            }
            std::vector<uint8_t> rgba;
            r.copyCapturedRgba(rgba);
            return cropAndZoom(rgba, 1920u, 1080u, 870u, 450u, 180u, 180u, 3u);
        };
        auto f50 = renderFollowCount(50000u);
        auto f20 = renderFollowCount(20000u);
        auto f10 = renderFollowCount(10000u);
        saveSideBySide(outDir / "astra_finding9_follow_50k_vs_20k.png", f50, f20, 540u, 540u);
        saveSideBySide(outDir / "astra_finding9_follow_50k_vs_10k.png", f50, f10, 540u, 540u);

        // Cuticle tilt 2 deg (cooked default) vs 3.5 deg (hair.hlsli scalp default).
        auto renderTilt = [&](float tiltRad) {
            auto bCopy = bundle;
            for (auto& st : bCopy.groom.strands) st.cuticleTiltRad = tiltRad;
            Scene sc = buildHairTestScene(sideSun, false, nullptr);
            Options opt = makeCaptureOptions(1280u, 720u);
            Renderer r(gpu, sc, opt);
            HairSimGpu sim(gpu, bCopy.groom);
            RenderRig rig;
            ScriptWind wind;
            FixedStepDriver drv;
            drv.stepTick(rig.pose(glm::mat4(1.0f), 0.0f), wind, sim);
            r.attachHair(&sim, bCopy.localMin, bCopy.localMax);
            HairFrameConfig cfg{};
            cfg.activeStrandCount = 35000u;
            cfg.domSize = 512u;
            r.setHairConfig(cfg);
            Camera cam;
            cam.eye = {0.06f, kHeadBindY - 0.01f, 0.70f};
            cam.verticalFov = 37.0f;
            cam.aimAt({0.0f, kHeadBindY - 0.03f, 0.0f});
            for (int f = 0; f < 20; ++f) {
                drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
                r.draw(cam, nullptr, f == 19, 1.0f / 60.0f);
            }
            std::vector<uint8_t> rgba;
            r.copyCapturedRgba(rgba);
            return rgba;
        };
        auto t2 = renderTilt(0.034906585f);
        auto t35 = renderTilt(0.06108652f);
        saveSideBySide(outDir / "astra_finding16_tilt_2deg_vs_3.5deg.png", t2, t35, 1280u, 720u);

        // Lantern behind head at night lighting front bangs (no hair self-shadow on local lights).
        {
            Scene sc = buildHairTestScene(sideSun, false, nullptr);
            sc.sun.strength = 0.0f;
            Light lantern{};
            lantern.position = {0.0f, kHeadBindY + 0.08f, -0.45f};
            lantern.intensity = {12.0f, 7.5f, 3.2f};
            lantern.range = 4.0f;
            lantern.radius = 0.04f;
            sc.lights.push_back(lantern);
            Options opt = makeCaptureOptions(1280u, 720u);
            opt.settings.hours = 22.0f;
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
            r.setHairConfig(cfg);
            Camera cam;
            cam.eye = {0.06f, kHeadBindY - 0.01f, 0.70f};
            cam.verticalFov = 37.0f;
            cam.aimAt({0.0f, kHeadBindY - 0.03f, 0.0f});
            for (int f = 0; f < 20; ++f) {
                drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
                r.draw(cam, nullptr, f == 19, 1.0f / 60.0f);
            }
            r.save((outDir / "astra_finding20_lantern_behind_head.png").string());
        }
        // Close 4x zoom of thin loose wisp fringe showing 0.5 px vis ribbon vs 1.0 px optical-depth skirt.
        {
            glm::vec3 wMin{}, wMax{};
            GroomAsset wGroom = makeWispCrossingLockGroom(wMin, wMax);
            Scene sc = buildHairTestScene(sideSun, false, nullptr);
            Options opt = makeCaptureOptions(1280u, 720u);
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
            r.setHairConfig(cfg);
            Camera cam;
            cam.eye = {0.0f, kHeadBindY - 0.02f, 1.40f};
            cam.verticalFov = 36.0f;
            cam.aimAt({0.0f, kHeadBindY - 0.02f, 0.11f});
            for (int f = 0; f < 20; ++f) {
                drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
                r.draw(cam, nullptr, f == 19, 1.0f / 60.0f);
            }
            std::vector<uint8_t> rgba;
            r.copyCapturedRgba(rgba);
            auto zWisp = cropAndZoom(rgba, 1280u, 720u, 520u, 240u, 240u, 240u, 3u);
            savePng(outDir / "astra_finding18_vis_halfwidth_wisp_3x.png", 720u, 720u, zWisp.data());
        }

        // Backlit close-up showing forward multiple-scatter and deep bulk residual attenuation.
        {
            const glm::vec3 backSun = glm::normalize(glm::vec3(-0.18f, 0.62f, -0.76f));
            Scene sc = buildHairTestScene(backSun, false, nullptr);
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
            r.setHairConfig(cfg);
            Camera cam;
            cam.eye = {0.04f, kHeadBindY - 0.01f, 0.85f};
            cam.verticalFov = 37.0f;
            cam.aimAt({0.0f, kHeadBindY - 0.03f, 0.0f});
            for (int f = 0; f < 20; ++f) {
                drv.stepTick(rig.pose(glm::mat4(1.0f), float(f + 1) / 60.0f), wind, sim);
                r.draw(cam, nullptr, f == 19, 1.0f / 60.0f);
            }
            r.save((outDir / "astra_finding19_backlit_fwdphase_bulk.png").string());
        }

        std::cout << "Saved diagnostic look reference captures\n";
    }

    return out;
}

// Measure detached vs attached+hidden vs attached+offscreen vs attached+shown on a cooked scene (explicit
// named cameras ref-yard and ref-face) plus first attachHair() wall-clock time.
nlohmann::json runSceneStatesAndAttachBench(Gpu& gpu, const BenchOptions& opt) {
    std::cout << "\n=== Hair Renderer: Scene 3-State Cost, Shader-Half Parity (ref-yard & ref-face) & First Attach Timing ===\n";
    fs::create_directories(opt.outDir);

    fs::path scenePath = opt.fixturesDir;
    if (fs::is_directory(scenePath)) {
        if (fs::is_regular_file(scenePath / "yard.scene")) scenePath /= "yard.scene";
        else if (fs::is_regular_file(scenePath / "cooked" / "yard.scene")) scenePath = scenePath / "cooked" / "yard.scene";
    }
    if (!fs::is_regular_file(scenePath)) {
        throw std::runtime_error("strip-hair-render-states requires --fixtures pointing to a cooked .scene or directory: " +
                                 opt.fixturesDir.string());
    }
    const fs::path sceneDir = scenePath.parent_path();
    auto bundle = makeRenderTestGroom(3000u, 16u, 50000u, 5u);

    auto loadConfiguredScene = [&](float hours, const std::string& camName, Camera& outCam) -> Scene {
        Scene s = loadScene(scenePath);
        auto start = std::ranges::find(s.markers, "player-start", &Pose::name);
        const glm::vec3 origin = start != s.markers.end() ? start->position : glm::vec3(0.0f);

        // Apply standard daylight/sky schedule matching game/sky.cpp for realistic day/night cost.
        const float nightLevel = glm::smoothstep(5.5f, 6.5f, std::abs(hours - 12.0f));
        bool hasBand = false;
        for (size_t i = 0; i < s.materialNames.size(); ++i) {
            const auto& name = s.materialNames[i];
            if (name.starts_with("m.orbital-")) hasBand = true;
            if (name.starts_with("m.lantern-"))
                s.materials[i].emissiveColor *= nightLevel;
            if (name.starts_with("m.orbital-windows"))
                s.materials[i].emissiveColor = glm::mix(s.materials[i].emissiveColor,
                                                        s.materials[i].emissiveColor * glm::vec3(20.f, 64.f, 256.f),
                                                        nightLevel);
        }
        auto& env = s.environment;
        env.noon = {-0.73f, 0.78f, 0.32f};
        env.evening = {0.46f, 0.0f, -0.91f};
        env.daylight = {-0.106f, 0.31f};
        env.sun = {{1.0f, 0.91f, 0.775f}, 4.55f, 0.25f, 0.00465f};
        env.moon = {{0.48f, 0.69f, 1.0f}, 1.14f, 0.24f, 0.00465f};
        env.horizonTint = {1.0f, 0.29f, 0.072f};
        env.tintHeight = 0.75f;
        env.skyNight = {0.115f, 0.179f, 0.328f};
        env.skyDay = {0.38f, 0.55f, 0.83f};
        env.groundNight = {0.071f, 0.078f, 0.106f};
        env.groundDay = {0.31f, 0.24f, 0.15f};
        SkyDataBlob sky{};
        if (!hasBand) sky.orbitalBand = {glm::normalize(glm::vec3(0.31f, 0.417f, 0.85f)), 0.013f};
        sky.zenithNight = {0.004f, 0.012f, 0.054f};
        sky.zenithDay = {0.028f, 0.175f, 0.57f};
        sky.horizonNight = {0.105f, 0.193f, 0.345f};
        sky.horizonDay = {1.02f, 1.38f, 1.85f};
        sky.zenithDusk = {0.053f, 0.039f, 0.148f};
        sky.horizonDusk = {0.81f, 0.193f, 0.10f};
        sky.duskGlow = {2.0f, 0.69f, 0.146f};
        sky.fade = 4.55f;
        sky.duskFade = 4.3f;
        sky.nightDensity = 0.006f;
        sky.dayDensity = 0.0038f;
        sky.hazeStart = 14.0f;
        sky.hazeStrength = 0.69f;
        sky.starScale = 116.0f;
        sky.cloudScaleOffset = {1.14f, 1.65f, 7.72f, 2.43f};
        sky.cloudHeight = 0.09f;
        sky.distortion = 0.28f;
        sky.coverLow = 0.471f;
        sky.coverHigh = 0.657f;
        sky.opacity = 0.87f;
        sky.cloudShade = {0.49f, 0.67f, 0.91f};
        sky.cloudLight = {2.25f, 2.28f, 2.33f};
        sky.cloudNight = {0.045f, 0.087f, 0.16f};
        sky.duskShade = {0.21f, 0.074f, 0.143f};
        sky.duskLight = {2.34f, 0.63f, 0.19f};
        const auto bytes = std::as_bytes(std::span(&sky, 1));
        s.sky.assign(bytes.begin(), bytes.end());
        s.wind = {glm::normalize(glm::vec3(0.8f, 0.0f, 0.6f)), 0.75f, origin, 35.6f, 29.0f, 36.5f, 0.0f};

        // Load sibling character rig if present and place it at player-start (matching game/scene.cpp)
        // so skin & clear-eye shader pipelines match the real scene and ref-face camera is available.
        bool cameraFound = false;
        const fs::path rigFile = !opt.rigPath.empty() ? opt.rigPath : (sceneDir / "arata.rig");
        if (fs::is_regular_file(rigFile)) {
            Rig loadedRig = loadRig(s, rigFile);
            glm::quat rigRot = start != s.markers.end() ? start->rotation : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
            LocalPose pose;
            auto rigCam = std::ranges::find_if(loadedRig.cameras, [&](const RigCamera& c) {
                return c.view.pose.name == camName;
            });
            if (rigCam != loadedRig.cameras.end()) {
                if (rigCam->alignLight) {
                    const glm::vec3 sunDir = lightDirection(s, hours);
                    const glm::vec3 localFwd = rigCam->view.pose.rotation * glm::vec3(0.f, 0.f, -1.f);
                    if (std::hypot(sunDir.x, sunDir.z) > 1e-4f && std::hypot(localFwd.x, localFwd.z) > 1e-4f) {
                        const float sunAz = std::atan2(sunDir.x, sunDir.z);
                        const float worldFwdAz = sunAz - kPi + rigCam->lightAzimuth;
                        const float localFwdAz = std::atan2(localFwd.x, localFwd.z);
                        rigRot = glm::angleAxis(worldFwdAz - localFwdAz, glm::vec3(0.f, 1.f, 0.f));
                    }
                }
                outCam = Camera{};
                if (rigCam->view.verticalFov > 0.f) outCam.verticalFov = rigCam->view.verticalFov;
                outCam.eye = origin + rigRot * rigCam->view.pose.position;
                const glm::quat wRot = glm::normalize(rigRot * rigCam->view.pose.rotation);
                const glm::vec3 fwd = wRot * glm::vec3(0.f, 0.f, -1.f);
                const glm::vec3 up = wRot * glm::vec3(0.f, 1.f, 0.f);
                outCam.aimAt(outCam.eye + fwd);
                const glm::vec3 right{std::cos(outCam.yaw), 0.f, std::sin(outCam.yaw)};
                outCam.roll = std::atan2(glm::dot(up, right), glm::dot(up, glm::cross(right, fwd)));
                if (!rigCam->pose.empty()) pose = rigCam->pose;
                cameraFound = true;
            }
            glm::mat4 rigTransform = glm::mat4_cast(rigRot);
            rigTransform[3] = glm::vec4(origin, 1.0f);
            for (size_t i = 0; i < loadedRig.objectCount; ++i) {
                s.objects.at(loadedRig.firstObject + i).transform =
                    s.objects.at(loadedRig.firstObject + i).previous = rigTransform;
            }
            if (!loadedRig.skeleton.empty()) {
                std::vector<glm::mat4> worldJoints(loadedRig.skeleton.size(), glm::mat4(1.0f));
                for (size_t i = 0; i < loadedRig.skeleton.size(); ++i) {
                    const glm::mat4 local = (i < pose.size() ? pose[i] : loadedRig.skeleton[i].rest).matrix();
                    worldJoints[i] = (loadedRig.skeleton[i].parent == UINT32_MAX)
                        ? local
                        : worldJoints[loadedRig.skeleton[i].parent] * local;
                    s.joints[loadedRig.firstJoint + i] = worldJoints[i] * loadedRig.skeleton[i].inverseBind;
                }
            }
        }
        if (!cameraFound) {
            auto foundCam = std::ranges::find_if(s.cameras, [&](const auto& c) { return c.pose.name == camName; });
            if (foundCam == s.cameras.end()) {
                throw std::runtime_error("Required parity/bench camera missing from scene/rig: " + camName);
            }
            outCam = Camera{};
            if (foundCam->verticalFov > 0.0f) outCam.verticalFov = foundCam->verticalFov;
            outCam.eye = foundCam->pose.position;
            const glm::vec3 fwd = foundCam->pose.rotation * glm::vec3(0.0f, 0.0f, -1.0f);
            const glm::vec3 up = foundCam->pose.rotation * glm::vec3(0.0f, 1.0f, 0.0f);
            outCam.aimAt(outCam.eye + fwd);
            const glm::vec3 right{std::cos(outCam.yaw), 0.0f, std::sin(outCam.yaw)};
            outCam.roll = std::atan2(glm::dot(up, right), glm::dot(up, glm::cross(right, fwd)));
        }
        return s;
    };

    nlohmann::json result = nlohmann::json::object();
    const std::string yardCamName = "ref-yard";

    // 1. Measure first attachHair() wall-clock time on a fresh Renderer (compiles up to 7 hair variants).
    {
        Camera cam{};
        Scene s = loadConfiguredScene(7.5f, yardCamName, cam);
        Options rOpt = makeCaptureOptions(1920u, 1080u);
        rOpt.settings.hours = 7.5f;
        Renderer r(gpu, s, rOpt);
        for (int f = 0; f < 5; ++f) r.draw(cam, nullptr, false, 1.0f / 60.0f);

        HairSimGpu sim(gpu, bundle.groom);
        RenderRig rig;
        ScriptWind wZero;
        FixedStepDriver drv;
        const glm::vec3 fwd = cam.forward();
        const glm::mat4 groomRoot = glm::translate(glm::mat4(1.0f), cam.eye + fwd * 4.0f - glm::vec3(0.0f, kHeadBindY, 0.0f));
        drv.stepTick(rig.pose(groomRoot, 0.0f), wZero, sim);

        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        r.attachHair(&sim, bundle.localMin, bundle.localMax);
        const auto t1 = Clock::now();
        HairFrameConfig cfg{};
        cfg.activeStrandCount = 20000u;
        cfg.domSize = 256u;
        r.setHairConfig(cfg);
        drv.stepTick(rig.pose(groomRoot, 1.0f / 60.0f), wZero, sim);
        const auto t2 = Clock::now();
        r.draw(cam, nullptr, false, 1.0f / 60.0f);
        const auto t3 = Clock::now();

        // Also measure visible=true -> false -> true graph switch (zero pipeline rebuild).
        cfg.visible = false;
        r.setHairConfig(cfg);
        const auto t4 = Clock::now();
        r.draw(cam, nullptr, false, 1.0f / 60.0f);
        const auto t5 = Clock::now();
        cfg.visible = true;
        r.setHairConfig(cfg);
        drv.stepTick(rig.pose(groomRoot, 2.0f / 60.0f), wZero, sim);
        const auto t6 = Clock::now();
        r.draw(cam, nullptr, false, 1.0f / 60.0f);
        const auto t7 = Clock::now();

        const double attachMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double firstDrawMs = std::chrono::duration<double, std::milli>(t3 - t2).count();
        const double hideSwitchMs = std::chrono::duration<double, std::milli>(t5 - t4).count();
        const double showSwitchMs = std::chrono::duration<double, std::milli>(t7 - t6).count();
        std::cout << "First attach on cooked yard (" << yardCamName << "): attachHair=" << std::fixed << std::setprecision(2)
                  << attachMs << " ms, firstDraw=" << firstDrawMs << " ms, hideToggleDraw=" << hideSwitchMs
                  << " ms, showToggleDraw=" << showSwitchMs << " ms\n";
        result["camera"] = yardCamName;
        result["first_attach"] = {
            {"attach_hair_ms", attachMs}, {"first_draw_ms", firstDrawMs},
            {"hide_toggle_draw_ms", hideSwitchMs}, {"show_toggle_draw_ms", showSwitchMs},
        };
    }

    auto compareExact = [](const std::vector<uint8_t>& ref, const std::vector<uint8_t>& cmp,
                           double& outRefLuma, double& outMeanDiff, uint32_t& outMaxDiff, uint64_t& outDiffPx) {
        double lumaSum = 0.0, sumAbs = 0.0;
        outDiffPx = 0u;
        outMaxDiff = 0u;
        for (size_t i = 0; i < ref.size(); i += 4u) {
            lumaSum += 0.2126 * ref[i + 0] + 0.7152 * ref[i + 1] + 0.0722 * ref[i + 2];
            const uint32_t dr = static_cast<uint32_t>(std::abs(int(cmp[i + 0]) - int(ref[i + 0])));
            const uint32_t dg = static_cast<uint32_t>(std::abs(int(cmp[i + 1]) - int(ref[i + 1])));
            const uint32_t db = static_cast<uint32_t>(std::abs(int(cmp[i + 2]) - int(ref[i + 2])));
            const uint32_t dm = std::max({dr, dg, db});
            if (dm > 0u) ++outDiffPx;
            outMaxDiff = std::max(outMaxDiff, dm);
            sumAbs += static_cast<double>(dr + dg + db);
        }
        outRefLuma = lumaSum / static_cast<double>(ref.size() / 4u);
        outMeanDiff = sumAbs / (static_cast<double>(ref.size() / 4u) * 3.0);
    };

    // 2. Benchmark detached vs attached_hidden vs attached_offscreen vs attached_shown on named camera ref-yard
    //    at Day 7.5 and Night 22.0, checking hidden==detached and offscreen==detached pixel parity plus composite skip.
    const uint32_t warmup = opt.warmup;
    const uint32_t frames = opt.frames;
    struct StateRun { const char* name; bool attach; bool visible; bool offscreen; };
    const std::array<StateRun, 4> states{{
        {"detached", false, false, false},
        {"attached_hidden", true, false, false},
        {"attached_offscreen", true, true, true},
        {"attached_shown", true, true, false},
    }};

    for (float hours : {7.5f, 22.0f}) {
        const std::string timeTag = hours < 12.0f ? "day_7.5" : "night_22.0";
        nlohmann::json tObj = nlohmann::json::object();
        std::vector<uint8_t> detachedRgba, hiddenRgba, offscreenRgba;
        for (const auto& st : states) {
            Camera cam{};
            Scene s = loadConfiguredScene(hours, yardCamName, cam);
            Options rOpt = makeCaptureOptions(1920u, 1080u);
            rOpt.settings.hours = hours;
            Renderer r(gpu, s, rOpt);
            std::unique_ptr<HairSimGpu> sim;
            RenderRig rig;
            ScriptWind wZero;
            FixedStepDriver drv;
            const glm::vec3 fwd = cam.forward();
            const glm::mat4 groomRoot = st.offscreen
                ? glm::translate(glm::mat4(1.0f), cam.eye - fwd * 40.0f - glm::vec3(0.0f, 15.0f, 0.0f))
                : glm::translate(glm::mat4(1.0f), cam.eye + fwd * 4.0f - glm::vec3(0.0f, kHeadBindY, 0.0f));
            if (st.attach) {
                sim = std::make_unique<HairSimGpu>(gpu, bundle.groom);
                drv.stepTick(rig.pose(groomRoot, 0.0f), wZero, *sim);
                r.attachHair(sim.get(), bundle.localMin, bundle.localMax);
                HairFrameConfig cfg{};
                cfg.activeStrandCount = 20000u;
                cfg.domSize = 256u;
                cfg.visible = st.visible;
                r.setHairConfig(cfg);
            }
            std::vector<double> gpuSamples;
            gpuSamples.reserve(frames);
            std::map<std::string, std::vector<double>> passSamples;
            const uint32_t totalF = warmup + frames;
            for (uint32_t f = 0; f < totalF; ++f) {
                if (st.attach && st.visible) drv.stepTick(rig.pose(groomRoot, static_cast<float>(f + 1u) / 60.0f), wZero, *sim);
                r.draw(cam, nullptr, f + 1u == totalF, 1.0f / 60.0f);
                if (f >= warmup) {
                    gpuSamples.push_back(r.timing.gpuMs);
                    for (const auto& p : r.timing.passes) passSamples[p.name].push_back(p.gpuMs);
                }
            }
            if (std::string_view(st.name) == "detached") r.copyCapturedRgba(detachedRgba);
            if (std::string_view(st.name) == "attached_hidden") r.copyCapturedRgba(hiddenRgba);
            if (st.offscreen) {
                r.copyCapturedRgba(offscreenRgba);
                const auto cr = r.hairRenderer()->lastCropRect();
                if (cr.z != 0u || cr.w != 0u) {
                    throw std::runtime_error("attached_offscreen crop was non-empty: " +
                                             std::to_string(cr.z) + "x" + std::to_string(cr.w));
                }
                if (passSamples.contains("Hair TAA")) {
                    throw std::runtime_error("attached_offscreen still ran Hair TAA composite pass when crop was empty");
                }
            }
            const auto pngPath = opt.outDir / (timeTag + "_" + st.name + ".png");
            r.save(pngPath.string());
            auto sorted = gpuSamples;
            std::sort(sorted.begin(), sorted.end());
            const double median = sorted.empty() ? 0.0 :
                (sorted.size() % 2 == 1 ? sorted[sorted.size() / 2]
                                        : 0.5 * (sorted[sorted.size() / 2 - 1] + sorted[sorted.size() / 2]));
            const auto stats = summarize(gpuSamples);
            nlohmann::json passMed = nlohmann::json::object();
            for (const auto& [name, vals] : passSamples) {
                auto ps = vals;
                std::sort(ps.begin(), ps.end());
                passMed[name] = ps.empty() ? 0.0 : ps[ps.size() / 2];
            }
            std::cout << "  [" << timeTag << " / " << yardCamName << " / " << st.name << "] median="
                      << std::fixed << std::setprecision(4) << median << " ms, mean=" << stats.mean
                      << " ms, p99=" << stats.p99 << " ms\n";
            tObj[st.name] = {
                {"median_ms", median}, {"mean_ms", stats.mean}, {"p99_ms", stats.p99},
                {"passes_median_ms", passMed}, {"png", pngPath.string()},
            };
        }

        double detLuma = 0.0, hidMean = 0.0, offMean = 0.0;
        uint32_t hidMax = 0u, offMax = 0u;
        uint64_t hidDiffPx = 0u, offDiffPx = 0u;
        compareExact(detachedRgba, hiddenRgba, detLuma, hidMean, hidMax, hidDiffPx);
        compareExact(detachedRgba, offscreenRgba, detLuma, offMean, offMax, offDiffPx);
        std::cout << "  [" << timeTag << " / " << yardCamName << " hidden-vs-detached parity] diffPx=" << hidDiffPx
                  << ", maxDiff=" << hidMax << "/255\n";
        std::cout << "  [" << timeTag << " / " << yardCamName << " shader-half parity] detachedMeanLuma="
                  << std::fixed << std::setprecision(2) << detLuma << "/255, meanAbsDiff="
                  << std::setprecision(6) << offMean << "/255, maxDiff=" << offMax << "/255, diffPx=" << offDiffPx << "\n";
        tObj["hidden_vs_detached_parity"] = {{"mean_abs_diff", hidMean}, {"max_diff", hidMax}, {"diff_px", hidDiffPx}};
        tObj["shader_half_parity"] = {
            {"camera", yardCamName}, {"detached_mean_luma", detLuma},
            {"mean_abs_diff", offMean}, {"max_diff", offMax}, {"diff_px", offDiffPx},
        };
        if (detLuma < 5.0) {
            throw std::runtime_error("Shader-half parity rendered dark/occluded scene on " + timeTag);
        }
        if (hidDiffPx != 0u) {
            throw std::runtime_error("attached_hidden differed from detached on " + timeTag + ": diffPx=" + std::to_string(hidDiffPx));
        }
        if (offDiffPx != 0u) {
            throw std::runtime_error("Shader-half parity failed on " + yardCamName + " " + timeTag + ": diffPx=" + std::to_string(offDiffPx));
        }
        result[timeTag] = std::move(tObj);
    }

    // 3. Close face shader-half parity on named camera ref-face (exercises skin_light and eye_optics hair halves).
    nlohmann::json faceParity = nlohmann::json::object();
    for (float hours : {7.5f, 22.0f}) {
        const std::string timeTag = hours < 12.0f ? "day_7.5" : "night_22.0";
        auto runFace = [&](bool offscreen, std::vector<uint8_t>& outRgba, double& skinMs, double& eyeMs) {
            Camera cam{};
            Scene s = loadConfiguredScene(hours, "ref-face", cam);
            Options rOpt = makeCaptureOptions(960u, 540u);
            rOpt.settings.hours = hours;
            Renderer r(gpu, s, rOpt);
            std::unique_ptr<HairSimGpu> sim;
            RenderRig rig;
            ScriptWind wZero;
            FixedStepDriver drv;
            const glm::vec3 fwd = cam.forward();
            const glm::mat4 groomRoot = glm::translate(glm::mat4(1.0f), cam.eye - fwd * 40.0f - glm::vec3(0.0f, 15.0f, 0.0f));
            if (offscreen) {
                sim = std::make_unique<HairSimGpu>(gpu, bundle.groom);
                drv.stepTick(rig.pose(groomRoot, 0.0f), wZero, *sim);
                r.attachHair(sim.get(), bundle.localMin, bundle.localMax);
                HairFrameConfig cfg{};
                cfg.activeStrandCount = 20000u;
                cfg.domSize = 256u;
                cfg.visible = true;
                r.setHairConfig(cfg);
            }
            for (uint32_t f = 0; f < 16u; ++f) {
                if (offscreen) drv.stepTick(rig.pose(groomRoot, float(f + 1u) / 60.0f), wZero, *sim);
                r.draw(cam, nullptr, f == 15u, 1.0f / 60.0f);
            }
            r.copyCapturedRgba(outRgba);
            skinMs = eyeMs = 0.0;
            for (const auto& p : r.timing.passes) {
                if (p.name == "Skin light") skinMs = p.gpuMs;
                if (p.name == "Clear eyes") eyeMs = p.gpuMs;
            }
        };
        std::vector<uint8_t> faceDet, faceOff;
        double skinMs = 0.0, eyeMs = 0.0, dSkin = 0.0, dEye = 0.0;
        runFace(false, faceDet, dSkin, dEye);
        runFace(true, faceOff, skinMs, eyeMs);
        double detLuma = 0.0, meanD = 0.0;
        uint32_t maxD = 0u;
        uint64_t diffPx = 0u;
        compareExact(faceDet, faceOff, detLuma, meanD, maxD, diffPx);
        std::cout << "  [" << timeTag << " / ref-face shader-half parity] detachedMeanLuma="
                  << std::fixed << std::setprecision(2) << detLuma << "/255, skinMs=" << std::setprecision(3) << skinMs
                  << ", eyeMs=" << eyeMs << ", maxDiff=" << maxD << "/255, diffPx=" << diffPx << "\n";
        faceParity[timeTag] = {
            {"detached_mean_luma", detLuma}, {"skin_ms", skinMs}, {"eye_ms", eyeMs},
            {"mean_abs_diff", meanD}, {"max_diff", maxD}, {"diff_px", diffPx},
        };
        if (detLuma < 5.0 || diffPx != 0u) {
            throw std::runtime_error("ref-face shader-half parity failed on " + timeTag +
                                     ": detLuma=" + std::to_string(detLuma) + ", diffPx=" + std::to_string(diffPx));
        }
    }
    result["ref_face_parity"] = std::move(faceParity);

    // 4. Clean-card Shadows-off timing (domSize=512 vs domSize=0 on 1920x1080 Day 7.5 with shadows disabled).
    {
        auto runShadowsOffBench = [&](uint32_t domSz, std::vector<uint8_t>& outRgba, const std::string& pngName) -> nlohmann::json {
            Camera cam{};
            Scene s = loadConfiguredScene(7.5f, yardCamName, cam);
            Options rOpt = makeCaptureOptions(1920u, 1080u);
            rOpt.settings.hours = 7.5f;
            rOpt.settings.shadows = false;
            Renderer r(gpu, s, rOpt);
            HairSimGpu sim(gpu, bundle.groom);
            RenderRig rig;
            ScriptWind wZero;
            FixedStepDriver drv;
            const glm::mat4 groomRoot =
                glm::translate(glm::mat4(1.0f), cam.eye + cam.forward() * 1.4f - glm::vec3(0.0f, kHeadBindY, 0.0f));
            drv.stepTick(rig.pose(groomRoot, 0.0f), wZero, sim);
            r.attachHair(&sim, bundle.localMin, bundle.localMax);
            HairFrameConfig cfg{};
            cfg.activeStrandCount = 35000u;
            cfg.domSize = domSz;
            cfg.visible = true;
            r.setHairConfig(cfg);
            std::vector<double> gpuSamples;
            gpuSamples.reserve(frames);
            std::map<std::string, std::vector<double>> passSamples;
            const uint32_t totalF = warmup + frames;
            for (uint32_t f = 0; f < totalF; ++f) {
                drv.stepTick(rig.pose(groomRoot, static_cast<float>(f + 1u) / 60.0f), wZero, sim);
                r.draw(cam, nullptr, f + 1u == totalF, 1.0f / 60.0f);
                if (f >= warmup) {
                    gpuSamples.push_back(r.timing.gpuMs);
                    for (const auto& p : r.timing.passes) passSamples[p.name].push_back(p.gpuMs);
                }
            }
            r.copyCapturedRgba(outRgba);
            const auto pngPath = opt.outDir / pngName;
            r.save(pngPath.string());
            auto sorted = gpuSamples;
            std::sort(sorted.begin(), sorted.end());
            const double median = sorted.empty() ? 0.0 :
                (sorted.size() % 2 == 1 ? sorted[sorted.size() / 2]
                                        : 0.5 * (sorted[sorted.size() / 2 - 1] + sorted[sorted.size() / 2]));
            nlohmann::json passMed = nlohmann::json::object();
            for (const auto& [name, vals] : passSamples) {
                auto ps = vals;
                std::sort(ps.begin(), ps.end());
                passMed[name] = ps.empty() ? 0.0 : ps[ps.size() / 2];
            }
            return {{"median_ms", median}, {"passes_median_ms", passMed}, {"png", pngPath.string()}};
        };
        std::vector<uint8_t> img512, img0;
        auto m512 = runShadowsOffBench(512u, img512, "day_7.5_shadows_off_dom512.png");
        auto m0 = runShadowsOffBench(0u, img0, "day_7.5_shadows_off_dom0.png");
        double luma = 0.0, meanD = 0.0;
        uint32_t maxD = 0u;
        uint64_t diffPx = 0u;
        compareExact(img0, img512, luma, meanD, maxD, diffPx);
        std::cout << "  [day_7.5 / " << yardCamName << " shadows-off dom512 vs dom0] dom512="
                  << std::fixed << std::setprecision(4) << m512["median_ms"].get<double>()
                  << " ms, dom0=" << m0["median_ms"].get<double>() << " ms, diffPx=" << diffPx << "\n";
        if (diffPx != 0u) {
            throw std::runtime_error("Shadows-off dom512 vs dom0 differed: diffPx=" + std::to_string(diffPx));
        }
        result["shadows_off_dom_skip"] = {
            {"dom512", std::move(m512)}, {"dom0", std::move(m0)},
            {"diff_px", diffPx}, {"max_diff", maxD},
        };
    }
    return result;
}

// Bundled materials.scene shader-half parity (skin & clear eyes) run in "all" mode with zero private assets.
nlohmann::json runBundledMaterialsParity(Gpu& gpu) {
    const fs::path matPath = executableDirectory() / "fixtures" / "materials.scene";
    if (!fs::is_regular_file(matPath)) {
        throw std::runtime_error("Bundled materials.scene missing for shader-half parity: " + matPath.string());
    }
    auto bundle = makeRenderTestGroom(1000u, 16u, 10000u, 5u);
    nlohmann::json out = nlohmann::json::object();
    for (const std::string& camName : {std::string("skin"), std::string("eye")}) {
        auto runCam = [&](bool offscreen, std::vector<uint8_t>& outRgba) {
            Scene s = loadScene(matPath);
            auto found = std::ranges::find_if(s.cameras, [&](const auto& c) { return c.pose.name == camName; });
            if (found == s.cameras.end()) {
                throw std::runtime_error("Required camera missing in materials.scene: " + camName);
            }
            Camera cam{};
            if (found->verticalFov > 0.f) cam.verticalFov = found->verticalFov;
            cam.eye = found->pose.position;
            const glm::vec3 fwd = found->pose.rotation * glm::vec3(0.f, 0.f, -1.f);
            const glm::vec3 up = found->pose.rotation * glm::vec3(0.f, 1.f, 0.f);
            cam.aimAt(cam.eye + fwd);
            const glm::vec3 right{std::cos(cam.yaw), 0.f, std::sin(cam.yaw)};
            cam.roll = std::atan2(glm::dot(up, right), glm::dot(up, glm::cross(right, fwd)));

            Options rOpt = makeCaptureOptions(640u, 360u);
            rOpt.settings.hours = 7.5f;
            Renderer r(gpu, s, rOpt);
            std::unique_ptr<HairSimGpu> sim;
            RenderRig rig;
            ScriptWind wZero;
            FixedStepDriver drv;
            const glm::mat4 groomRoot = glm::translate(glm::mat4(1.0f), cam.eye - cam.forward() * 40.0f - glm::vec3(0.0f, 15.0f, 0.0f));
            if (offscreen) {
                sim = std::make_unique<HairSimGpu>(gpu, bundle.groom);
                drv.stepTick(rig.pose(groomRoot, 0.0f), wZero, *sim);
                r.attachHair(sim.get(), bundle.localMin, bundle.localMax);
                HairFrameConfig cfg{};
                cfg.activeStrandCount = 10000u;
                cfg.domSize = 256u;
                cfg.visible = true;
                r.setHairConfig(cfg);
            }
            for (uint32_t f = 0; f < 12u; ++f) {
                if (offscreen) drv.stepTick(rig.pose(groomRoot, float(f + 1u) / 60.0f), wZero, *sim);
                r.draw(cam, nullptr, f == 11u, 1.0f / 60.0f);
            }
            r.copyCapturedRgba(outRgba);
        };
        std::vector<uint8_t> det, off;
        runCam(false, det);
        runCam(true, off);
        uint64_t diffPx = 0u;
        double lumaSum = 0.0;
        for (size_t i = 0; i < det.size(); i += 4u) {
            lumaSum += 0.2126 * det[i] + 0.7152 * det[i + 1] + 0.0722 * det[i + 2];
            if (det[i] != off[i] || det[i + 1] != off[i + 1] || det[i + 2] != off[i + 2]) ++diffPx;
        }
        const double meanLuma = lumaSum / static_cast<double>(det.size() / 4u);
        std::cout << "  [materials.scene / " << camName << " shader-half parity] meanLuma=" << std::fixed
                  << std::setprecision(2) << meanLuma << "/255, diffPx=" << diffPx << "\n";
        out[camName] = {{"mean_luma", meanLuma}, {"diff_px", diffPx}};
        if (meanLuma < 5.0 || diffPx != 0u) {
            throw std::runtime_error("materials.scene shader-half parity failed on " + camName +
                                     ": diffPx=" + std::to_string(diffPx));
        }
    }
    return out;
}
// Generic 64-frame still-camera rest strips (close & follow) on any cooked scene + rig + groom.
nlohmann::json runCookedGroomRestStrips(Gpu& gpu, const BenchOptions& opt) {
    std::cout << "\n=== Hair Renderer: Cooked Groom 64-Frame Still-Camera Rest Strips (Close & Follow) ===\n";
    if (opt.rigPath.empty() || opt.groomPath.empty() || !fs::is_regular_file(opt.rigPath) || !fs::is_regular_file(opt.groomPath)) {
        throw std::runtime_error("strip-hair-render-groom requires --rig FILE and --groom FILE");
    }
    fs::path scenePath = opt.fixturesDir;
    if (fs::is_directory(scenePath)) {
        if (fs::is_regular_file(scenePath / "yard.scene")) scenePath /= "yard.scene";
        else if (fs::is_regular_file(scenePath / "cooked" / "yard.scene")) scenePath = scenePath / "cooked" / "yard.scene";
    }
    if (!fs::is_regular_file(scenePath)) {
        throw std::runtime_error("strip-hair-render-groom requires --fixtures pointing to a cooked .scene or directory");
    }
    fs::create_directories(opt.outDir);

    const GroomAsset groom = loadGroom(opt.groomPath);
    glm::vec3 gLo(std::numeric_limits<float>::infinity());
    glm::vec3 gHi(-std::numeric_limits<float>::infinity());
    auto grow = [&](glm::vec3 p) {
        if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
            gLo = glm::min(gLo, p);
            gHi = glm::max(gHi, p);
        }
    };
    for (const auto& p : groom.strandPoints) grow(p.restPosition);
    for (const auto& p : groom.guidePoints) grow(p.restPosition);
    for (const auto& v : groom.proxyOpaque.vertices) grow(v.position);
    for (const auto& v : groom.proxyMasked.vertices) grow(v.position);
    if (!std::isfinite(gLo.x)) { gLo = {-0.26f, -0.34f, -0.26f}; gHi = {0.26f, 0.24f, 0.26f}; }

    auto configureSkyAndWind = [](Scene& s, float hours) {
        auto start = std::ranges::find(s.markers, "player-start", &Pose::name);
        const glm::vec3 origin = start != s.markers.end() ? start->position : glm::vec3(0.0f);
        const float nightLevel = glm::smoothstep(5.5f, 6.5f, std::abs(hours - 12.0f));
        bool hasBand = false;
        for (size_t i = 0; i < s.materialNames.size(); ++i) {
            const auto& name = s.materialNames[i];
            if (name.starts_with("m.orbital-")) hasBand = true;
            if (name.starts_with("m.lantern-")) s.materials[i].emissiveColor *= nightLevel;
            if (name.starts_with("m.orbital-windows"))
                s.materials[i].emissiveColor = glm::mix(s.materials[i].emissiveColor,
                                                        s.materials[i].emissiveColor * glm::vec3(20.f, 64.f, 256.f),
                                                        nightLevel);
        }
        auto& env = s.environment;
        env.noon = {-0.73f, 0.78f, 0.32f};
        env.evening = {0.46f, 0.0f, -0.91f};
        env.daylight = {-0.106f, 0.31f};
        env.sun = {{1.0f, 0.91f, 0.775f}, 4.55f, 0.25f, 0.00465f};
        env.moon = {{0.48f, 0.69f, 1.0f}, 1.14f, 0.24f, 0.00465f};
        env.horizonTint = {1.0f, 0.29f, 0.072f};
        env.tintHeight = 0.75f;
        env.skyNight = {0.115f, 0.179f, 0.328f};
        env.skyDay = {0.38f, 0.55f, 0.83f};
        env.groundNight = {0.071f, 0.078f, 0.106f};
        env.groundDay = {0.31f, 0.24f, 0.15f};
        SkyDataBlob sky{};
        if (!hasBand) sky.orbitalBand = {glm::normalize(glm::vec3(0.31f, 0.417f, 0.85f)), 0.013f};
        sky.zenithNight = {0.004f, 0.012f, 0.054f};
        sky.zenithDay = {0.028f, 0.175f, 0.57f};
        sky.horizonNight = {0.105f, 0.193f, 0.345f};
        sky.horizonDay = {1.02f, 1.38f, 1.85f};
        sky.zenithDusk = {0.053f, 0.039f, 0.148f};
        sky.horizonDusk = {0.81f, 0.193f, 0.10f};
        sky.duskGlow = {2.0f, 0.69f, 0.146f};
        sky.fade = 4.55f;
        sky.duskFade = 4.3f;
        sky.nightDensity = 0.006f;
        sky.dayDensity = 0.0038f;
        sky.hazeStart = 14.0f;
        sky.hazeStrength = 0.69f;
        sky.starScale = 116.0f;
        sky.cloudScaleOffset = {1.14f, 1.65f, 7.72f, 2.43f};
        sky.cloudHeight = 0.09f;
        sky.distortion = 0.28f;
        sky.coverLow = 0.471f;
        sky.coverHigh = 0.657f;
        sky.opacity = 0.87f;
        sky.cloudShade = {0.49f, 0.67f, 0.91f};
        sky.cloudLight = {2.25f, 2.28f, 2.33f};
        sky.cloudNight = {0.045f, 0.087f, 0.16f};
        sky.duskShade = {0.21f, 0.074f, 0.143f};
        sky.duskLight = {2.34f, 0.63f, 0.19f};
        const auto bytes = std::as_bytes(std::span(&sky, 1));
        s.sky.assign(bytes.begin(), bytes.end());
        s.wind = {glm::normalize(glm::vec3(0.8f, 0.0f, 0.6f)), 0.75f, origin, 35.6f, 29.0f, 36.5f, 0.0f};
    };

    auto runOne = [&](const std::string& tag, bool isClose) -> nlohmann::json {
        Scene s = loadScene(scenePath);
        configureSkyAndWind(s, 7.5f);
        auto start = std::ranges::find(s.markers, "player-start", &Pose::name);
        const Pose startPose = start != s.markers.end() ? *start : Pose{};
        Rig rig = loadRig(s, opt.rigPath);

        // Pose rig at rest; align to sun for close rig camera (matching game/scene.cpp).
        glm::quat rigRot = startPose.rotation;
        Camera cam{};
        LocalPose staticPose;
        if (isClose) {
            auto rigCam = std::ranges::find_if(rig.cameras, [](const RigCamera& c) {
                return c.view.pose.name == "ref-face";
            });
            if (rigCam == rig.cameras.end() && !rig.cameras.empty()) rigCam = rig.cameras.begin();
            if (rigCam != rig.cameras.end()) {
                if (rigCam->alignLight) {
                    const glm::vec3 sunDir = lightDirection(s, 7.5f);
                    const glm::vec3 localFwd = rigCam->view.pose.rotation * glm::vec3(0.f, 0.f, -1.f);
                    if (std::hypot(sunDir.x, sunDir.z) > 1e-4f && std::hypot(localFwd.x, localFwd.z) > 1e-4f) {
                        const float sunAz = std::atan2(sunDir.x, sunDir.z);
                        const float worldFwdAz = sunAz - kPi + rigCam->lightAzimuth;
                        const float localFwdAz = std::atan2(localFwd.x, localFwd.z);
                        rigRot = glm::angleAxis(worldFwdAz - localFwdAz, glm::vec3(0.f, 1.f, 0.f));
                    }
                }
                const glm::vec3 wPos = startPose.position + rigRot * rigCam->view.pose.position;
                const glm::quat wRot = glm::normalize(rigRot * rigCam->view.pose.rotation);
                cam.eye = wPos;
                const glm::vec3 fwd = wRot * glm::vec3(0.f, 0.f, -1.f);
                const glm::vec3 up = wRot * glm::vec3(0.f, 1.f, 0.f);
                cam.aimAt(cam.eye + fwd);
                const glm::vec3 right{std::cos(cam.yaw), 0.f, std::sin(cam.yaw)};
                cam.roll = std::atan2(glm::dot(up, right), glm::dot(up, glm::cross(right, fwd)));
                if (rigCam->view.verticalFov > 0.f) cam.verticalFov = rigCam->view.verticalFov;
                if (!rigCam->pose.empty()) staticPose = rigCam->pose;
            }
        }

        glm::mat4 rigTransform = glm::mat4_cast(rigRot);
        rigTransform[3] = glm::vec4(startPose.position, 1.f);
        for (size_t i = 0; i < rig.objectCount; ++i) {
            s.objects.at(rig.firstObject + i).transform =
                s.objects.at(rig.firstObject + i).previous = rigTransform;
        }
        const size_t jc = rig.skeleton.size();
        std::vector<glm::mat4> modelJoints(jc, glm::mat4(1.f));
        for (size_t i = 0; i < jc; ++i) {
            const glm::mat4 local = (i < staticPose.size() ? staticPose[i] : rig.skeleton[i].rest).matrix();
            modelJoints[i] = (rig.skeleton[i].parent == UINT32_MAX) ? local : modelJoints[rig.skeleton[i].parent] * local;
            s.joints[rig.firstJoint + i] = modelJoints[i] * rig.skeleton[i].inverseBind;
        }
        const glm::vec3 headPos = glm::vec3((rigTransform * modelJoints.at(groom.rootJoint))[3]);
        if (!isClose) {
            // Follow distance (3.45 m, 48 deg FOV matching Player::follow) behind resting character.
            const glm::vec3 back = rigRot * glm::vec3(0.f, 0.f, -1.f);
            const glm::vec3 pivot = startPose.position + glm::vec3(0.f, 1.04f, 0.f);
            const float pitch = 0.14f;
            const glm::vec3 dir = glm::normalize(back * std::cos(pitch) + glm::vec3(0.f, 1.f, 0.f) * std::sin(pitch));
            cam.eye = pivot + dir * 3.45f;
            cam.aimAt(pivot);
            cam.verticalFov = 48.0f;
        } else if (rig.cameras.empty()) {
            cam.eye = headPos + glm::vec3(0.f, 0.0f, 0.90f);
            cam.aimAt(headPos);
            cam.verticalFov = 28.0f;
        }

        Options rOpt = makeCaptureOptions(1920u, 1080u);
        rOpt.settings.hours = 7.5f;
        Renderer r(gpu, s, rOpt);
        HairSimGpu sim(gpu, groom);
        FixedStepDriver drv;
        ScriptWind wZero;
        auto skinSpan = std::span<const glm::mat4>(s.joints).subspan(rig.firstJoint, jc);
        const uint32_t fallbackObj = (groom.fallbackMeshIndex != UINT32_MAX && groom.fallbackMeshIndex < rig.objectCount)
            ? static_cast<uint32_t>(rig.firstObject + groom.fallbackMeshIndex) : UINT32_MAX;
        drv.stepTick({rigTransform, skinSpan, modelJoints, 0u, 0.f}, wZero, sim);
        r.attachHair(&sim, gLo, gHi, fallbackObj);

        HairFrameConfig cfg{};
        cfg.activeStrandCount = isClose ? 35000u : 20000u;
        cfg.domSize = isClose ? 512u : 256u;
        cfg.domStride = 8u;
        cfg.visible = true;
        r.setHairConfig(cfg);

        // Settle 90 frames at rest under gravity (zero wind) before capturing the 64-frame strip.
        for (uint32_t f = 0; f < 90u; ++f) {
            drv.stepTick({rigTransform, skinSpan, modelJoints, 0u, float(f + 1u) / 60.0f}, wZero, sim);
            r.draw(cam, nullptr, false, 1.0f / 60.0f);
        }

        const glm::uvec4 hc = r.hairRenderer()->lastCropRect();
        const uint32_t wantW = isClose ? 640u : 192u;
        const uint32_t wantH = isClose ? 512u : 192u;
        const uint32_t zoom = isClose ? 1u : 2u;
        const int midX = static_cast<int>(hc.x + hc.z / 2u);
        const int midY = static_cast<int>(hc.y + hc.w / 2u);
        const uint32_t cx = static_cast<uint32_t>(std::clamp(midX - int(wantW / 2u), 0, int(1920u - wantW)));
        // For close face views anchor near the top of the hair crop so the crown, hairline, and bangs stay in frame.
        const uint32_t cy = isClose
            ? static_cast<uint32_t>(std::clamp(int(hc.y), 0, int(1080u - wantH)))
            : static_cast<uint32_t>(std::clamp(midY - int(wantH / 2u), 0, int(1080u - wantH)));

        std::vector<uint8_t> minPx(size_t(wantW) * wantH * 3u, 255u), maxPx(size_t(wantW) * wantH * 3u, 0u);
        std::vector<uint8_t> prevCrop;
        std::vector<std::vector<uint8_t>> stripCells;
        std::vector<uint32_t> stripFnums;
        double maxStep = 0.0, sumStep = 0.0;
        uint64_t stepSamples = 0;

        for (uint32_t f = 0; f < 64u; ++f) {
            drv.stepTick({rigTransform, skinSpan, modelJoints, 0u, float(91u + f) / 60.0f}, wZero, sim);
            r.draw(cam, nullptr, true, 1.0f / 60.0f);
            std::vector<uint8_t> rgba;
            r.copyCapturedRgba(rgba);
            auto sub = cropAndZoom(rgba, 1920u, 1080u, cx, cy, wantW, wantH, 1u);
            for (size_t p = 0; p < size_t(wantW) * wantH; ++p) {
                for (int c = 0; c < 3; ++c) {
                    const uint8_t v = sub[p * 4u + c];
                    minPx[p * 3u + c] = std::min(minPx[p * 3u + c], v);
                    maxPx[p * 3u + c] = std::max(maxPx[p * 3u + c], v);
                    if (!prevCrop.empty()) {
                        const double d = std::abs(int(v) - int(prevCrop[p * 4u + c]));
                        maxStep = std::max(maxStep, d);
                        sumStep += d;
                        ++stepSamples;
                    }
                }
            }
            if ((f % 4u) == 0u) {
                stripCells.push_back(cropAndZoom(rgba, 1920u, 1080u, cx, cy, wantW, wantH, zoom));
                stripFnums.push_back(f);
            }
            prevCrop = std::move(sub);
        }

        uint32_t maxSwing = 0u, pxGt8 = 0u, pxGt16 = 0u;
        double sumSwing = 0.0;
        for (size_t p = 0; p < size_t(wantW) * wantH; ++p) {
            uint32_t pSw = 0u;
            for (int c = 0; c < 3; ++c) {
                const uint32_t sw = uint32_t(maxPx[p * 3u + c]) - uint32_t(minPx[p * 3u + c]);
                pSw = std::max(pSw, sw);
                sumSwing += sw;
            }
            maxSwing = std::max(maxSwing, pSw);
            if (pSw > 8u) ++pxGt8;
            if (pSw > 16u) ++pxGt16;
        }

        double stripMean = 0.0, stripMax = 0.0;
        saveContactStripAndDiff8x(opt.outDir / (tag + "_still64.png"),
                                  opt.outDir / (tag + "_still64_diff8x.png"),
                                  stripCells, stripFnums, wantW * zoom, wantH * zoom, 4u, stripMean, stripMax);
        const double meanStep = stepSamples ? sumStep / double(stepSamples) : 0.0;
        const double meanSwing = sumSwing / double(size_t(wantW) * wantH * 3u);
        std::cout << "  [" << tag << "] crop=(" << cx << "," << cy << "," << wantW << "x" << wantH
                  << ") max1FrameStep=" << maxStep << "/255, mean1FrameStep=" << std::fixed << std::setprecision(4)
                  << meanStep << "/255, max64fSwing=" << maxSwing << "/255, mean64fSwing=" << meanSwing
                  << "/255, pxSwing>8=" << pxGt8 << ", pxSwing>16=" << pxGt16 << "\n";
        return {
            {"crop", {cx, cy, wantW, wantH}},
            {"max_1frame_step", maxStep}, {"mean_1frame_step", meanStep},
            {"max_64f_swing", maxSwing}, {"mean_64f_swing", meanSwing},
            {"px_swing_gt_8", pxGt8}, {"px_swing_gt_16", pxGt16},
        };
    };

    nlohmann::json out = nlohmann::json::object();
    out["close_still64"] = runOne("real_groom_close", true);
    out["follow_still64"] = runOne("real_groom_follow", false);
    return out;
}
} // namespace

nlohmann::json runHairRenderSuite(Gpu& gpu, const BenchOptions& opt, const std::string& mode) {
    nlohmann::json report = nlohmann::json::object();
    if (mode == "all" || mode == "validate") {
        report["validate_poison"] = runValidateAndPoison(gpu, opt.outDir / "hair-render");
    }
    if (mode == "all") {
        report["materials_shader_half_parity"] = runBundledMaterialsParity(gpu);
        const bool hasYard = fs::is_regular_file(opt.fixturesDir) ||
                             fs::is_regular_file(opt.fixturesDir / "yard.scene") ||
                             fs::is_regular_file(opt.fixturesDir / "cooked" / "yard.scene");
        if (hasYard) {
            report["scene_states"] = runSceneStatesAndAttachBench(gpu, opt);
        }
    }
    if (mode == "all" || mode == "views") {
        report["views_and_strips"] = runVisualViewsAndStrips(gpu, opt.outDir / "hair-render");
    }
    if (mode == "all" || mode == "cost") {
        report["cost_1080p"] = runCleanCostTable(gpu, opt);
    }
    if (mode == "audit") {
        report["audit"] = runReviewAuditSuite(gpu, opt.outDir / "audit");
    }
    if (mode == "states") {
        report["scene_states"] = runSceneStatesAndAttachBench(gpu, opt);
    }
    if (mode == "groom") {
        report["cooked_groom_strips"] = runCookedGroomRestStrips(gpu, opt);
    }
    return report;
}
} // namespace bench
