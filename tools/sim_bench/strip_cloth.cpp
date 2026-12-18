#include "bench_vk.hpp"
#include "cloth_sim.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>

namespace bench {
namespace {

constexpr float kPi = 3.14159265359f;

// 12-joint character skeleton matching build_outfit_body_capsules():
// 0=root, 1=hips, 2=spine, 3=chest, 4=neck, 5=head, 6=arm.L, 7=arm.R, 8=thigh.L, 9=shin.L, 10=thigh.R, 11=shin.R
struct PoseState {
    glm::mat4 root{1.f};
    std::vector<glm::mat4> skinJoints;
};

struct MotionWind final : WindField {
    bool gust = false;
    float gustStart = 0.30f;
    float gustDuration = 2.00f;
    float gustPeak = 6.0f;

    WindSample sample(glm::vec3 worldPos, float seconds) const override {
        if (!gust) return {{0.f, 0.f, 0.f}, 1.225f};
        // Crossing front gust: travels across the character over 2.0 s peaking at 6.0 m/s.
        const float t = seconds - gustStart - worldPos.x * 0.06f;
        if (t <= 0.f || t >= gustDuration) return {{0.f, 0.f, 0.f}, 1.225f};
        const float env = 0.5f * (1.f - std::cos(2.f * kPi * t / gustDuration));
        return {{gustPeak * 0.42f * env, 0.f, -gustPeak * 0.907f * env}, 1.225f};
    }
};

glm::mat4 pivotRotX(glm::vec3 pivot, float rad) {
    return glm::translate(glm::mat4(1.f), pivot)
         * glm::rotate(glm::mat4(1.f), rad, glm::vec3(1.f, 0.f, 0.f))
         * glm::translate(glm::mat4(1.f), -pivot);
}

glm::mat4 pivotRotY(glm::vec3 pivot, float rad) {
    return glm::translate(glm::mat4(1.f), pivot)
         * glm::rotate(glm::mat4(1.f), rad, glm::vec3(0.f, 1.f, 0.f))
         * glm::translate(glm::mat4(1.f), -pivot);
}

PoseState buildCharacterPose(glm::vec3 rootPos, float pelvisDrop, float torsoPitch, float torsoYaw,
                             float thighL, float kneeL, float thighR, float kneeR) {
    PoseState ps;
    ps.root = glm::translate(glm::mat4(1.f), rootPos);
    ps.skinJoints.assign(12u, glm::mat4(1.f));

    const glm::mat4 drop = glm::translate(glm::mat4(1.f), {0.f, -pelvisDrop, 0.f});
    // Straight-backed martial stance: forward lean pivots cleanly at the hips (y = 0.900) so jacket shoulder-to-sash distance holds.
    const glm::mat4 mHips = drop * pivotRotX({0.f, 0.900f, 0.f}, torsoPitch);
    const glm::mat4 mSpine = mHips * pivotRotY({0.f, 1.045f, 0.f}, torsoYaw);
    const glm::mat4 mChest = mSpine * pivotRotY({0.f, 1.240f, 0.f}, torsoYaw * 0.5f);

    const glm::vec3 hipL{0.098f, 0.900f, 0.f}, kneeLP{0.100f, 0.500f, 0.005f};
    const glm::vec3 hipR{-0.098f, 0.900f, 0.f}, kneeRP{-0.100f, 0.500f, 0.005f};

    // Positive thigh angle pitches thigh forward (+Z), positive knee bends shin backward (-Z).
    const glm::mat4 mThighL = drop * pivotRotX(hipL, -thighL);
    const glm::mat4 mShinL = mThighL * pivotRotX(kneeLP, kneeL);
    const glm::mat4 mThighR = drop * pivotRotX(hipR, -thighR);
    const glm::mat4 mShinR = mThighR * pivotRotX(kneeRP, kneeR);

    // Subtle arm counter-swing for leg stride.
    const glm::mat4 mArmL = mChest * pivotRotX({0.265f, 1.410f, -0.010f}, thighL * 0.45f);
    const glm::mat4 mArmR = mChest * pivotRotX({-0.265f, 1.410f, -0.010f}, thighR * 0.45f);

    ps.skinJoints[0] = glm::mat4(1.f);
    ps.skinJoints[1] = mHips;
    ps.skinJoints[2] = mSpine;
    ps.skinJoints[3] = mChest;
    ps.skinJoints[4] = mChest;
    ps.skinJoints[5] = mChest;
    ps.skinJoints[6] = mArmL;
    ps.skinJoints[7] = mArmR;
    ps.skinJoints[8] = mThighL;
    ps.skinJoints[9] = mShinL;
    ps.skinJoints[10] = mThighR;
    ps.skinJoints[11] = mShinR;
    return ps;
}

enum class MotionKind { runStartStop, jumpLanding, deepSquat, gust };

struct MotionSpec {
    MotionKind kind;
    const char* name;
    uint32_t totalTicks;
    bool gustWind;
};

PoseState evalMotionPose(MotionKind kind, uint32_t tick) {
    const float t = static_cast<float>(tick) / 60.f;
    switch (kind) {
    case MotionKind::runStartStop: {
        // 0.0-0.3 s stand; 0.3-2.3 s sprint (thighs +-50 deg @ 3.0 steps/s = 1.5 cycles/leg/s);
        // 2.3-2.65 s stop in one stride; 2.65-3.5 s settle at rest.
        float amp = 0.f;
        float speed = 0.f;
        float runT = 0.f;
        if (t >= 0.30f && t < 2.30f) {
            runT = t - 0.30f;
            amp = std::min(1.f, runT / 0.25f);
            speed = 4.2f * amp;
        } else if (t >= 2.30f && t < 2.65f) {
            runT = t - 0.30f;
            const float u = (t - 2.30f) / 0.35f;
            amp = 0.5f * (1.f + std::cos(kPi * u));
            speed = 4.2f * amp;
        }
        // Integrate smooth forward root Z position analytically.
        float rootZ = 0.f;
        if (t > 0.30f) {
            const float u1 = std::min(t - 0.30f, 0.25f);
            rootZ += 0.5f * 4.2f * (u1 * u1 / 0.25f);
            if (t > 0.55f) rootZ += 4.2f * std::min(t - 0.55f, 1.75f);
            if (t > 2.30f) {
                const float u2 = std::min(t - 2.30f, 0.35f);
                rootZ += 4.2f * (0.5f * u2 + 0.5f * (0.35f / kPi) * std::sin(kPi * u2 / 0.35f));
            }
        }
        const float ph = 2.f * kPi * 1.5f * runT; // 3.0 steps/s = 1.5 cycles/leg/s
        const float maxThigh = 50.f * kPi / 180.f;
        const float thighL = maxThigh * amp * std::sin(ph);
        const float thighR = -maxThigh * amp * std::sin(ph);
        const float kneeL = (62.f * kPi / 180.f) * amp * std::max(0.f, -std::sin(ph) * 0.75f + 0.35f);
        const float kneeR = (62.f * kPi / 180.f) * amp * std::max(0.f, std::sin(ph) * 0.75f + 0.35f);
        const float bob = 0.025f * amp * (1.f - std::cos(2.f * ph));
        const float pitch = 0.12f * amp;
        const float yaw = -0.10f * amp * std::sin(ph);
        (void)speed;
        return buildCharacterPose({0.f, 0.f, rootZ}, bob, pitch, yaw, thighL, kneeL, thighR, kneeR);
    }
    case MotionKind::jumpLanding: {
        // 0.0-0.2 s stand; 0.2-0.5 s crouch; 0.5-0.65 s launch; 0.65-1.25 s 0.6 s flight;
        // 1.25-1.35 s land & stop dead; 1.35-2.2 s settle.
        float rootY = 0.f;
        float drop = 0.f, thigh = 0.f, knee = 0.f, pitch = 0.f;
        if (t < 0.20f) {
            // Stand
        } else if (t < 0.50f) {
            const float u = (t - 0.20f) / 0.30f;
            const float k = 0.5f * (1.f - std::cos(kPi * u));
            drop = 0.20f * k;
            thigh = 0.85f * k;
            knee = 1.05f * k;
            pitch = 0.22f * k;
        } else if (t < 0.65f) {
            const float u = (t - 0.50f) / 0.15f;
            const float k = 1.f - u;
            drop = 0.20f * k;
            thigh = 0.85f * k;
            knee = 1.05f * k;
            pitch = 0.22f * k;
        } else if (t < 1.25f) {
            const float tf = t - 0.65f; // 0.6 s flight: y = v0*tf - 0.5*g*tf^2 with v0 = 0.5*9.81*0.6 = 2.943
            const float v0 = 0.5f * 9.81f * 0.60f;
            rootY = std::max(0.f, v0 * tf - 0.5f * 9.81f * tf * tf);
            const float tuck = std::sin(kPi * tf / 0.60f);
            thigh = 0.45f * tuck;
            knee = 0.70f * tuck;
            pitch = 0.08f * tuck;
        } else if (t < 1.45f) {
            // Impact absorption and stop dead.
            const float u = (t - 1.25f) / 0.20f;
            const float k = std::sin(kPi * u);
            drop = 0.14f * k;
            thigh = 0.62f * k;
            knee = 0.78f * k;
            pitch = 0.15f * k;
        }
        return buildCharacterPose({0.f, rootY, 0.f}, drop, pitch, 0.f, thigh, knee, thigh, knee);
    }
    case MotionKind::deepSquat: {
        // 0.0-0.2 s stand; 0.2-0.7 s down in 0.5 s until thighs horizontal (90 deg);
        // 0.7-1.7 s hold 1.0 s; 1.7-2.2 s up in 0.5 s; 2.2-2.8 s settle.
        float k = 0.f;
        if (t >= 0.20f && t < 0.70f) k = 0.5f * (1.f - std::cos(kPi * (t - 0.20f) / 0.50f));
        else if (t >= 0.70f && t < 1.70f) k = 1.f;
        else if (t >= 1.70f && t < 2.20f) k = 0.5f * (1.f + std::cos(kPi * (t - 1.70f) / 0.50f));
        const float drop = 0.36f * k;
        const float thigh = (90.f * kPi / 180.f) * k;
        const float knee = (92.f * kPi / 180.f) * k;
        const float pitch = (20.f * kPi / 180.f) * k;
        return buildCharacterPose({0.f, 0.f, 0.f}, drop, pitch, 0.f, thigh, knee, thigh, knee);
    }
    case MotionKind::gust:
    default:
        return buildCharacterPose({0.f, 0.f, 0.f}, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f);
    }
}

// --- Software Z-Buffered Debug Renderer for Contact Sheets & 8x Diff Strips ---

struct SwFrame {
    uint32_t w{}, h{};
    std::vector<uint8_t> rgba;
    std::vector<float> depth;

    SwFrame(uint32_t width, uint32_t height)
        : w(width), h(height), rgba(size_t(width) * height * 4u, 0u), depth(size_t(width) * height, 1e30f) {}

    void clear(uint8_t r, uint8_t g, uint8_t b) {
        for (size_t i = 0; i < size_t(w) * h; ++i) {
            rgba[i * 4 + 0] = r; rgba[i * 4 + 1] = g; rgba[i * 4 + 2] = b; rgba[i * 4 + 3] = 255u;
            depth[i] = 1e30f;
        }
    }
};

// Minimal 5x7 bitmap font for frame labels (0-9, F, -, space).
const uint8_t* glyph5x7(char c) {
    static const uint8_t k0[7]{0x0E,0x11,0x13,0x15,0x19,0x11,0x0E};
    static const uint8_t k1[7]{0x04,0x0C,0x04,0x04,0x04,0x04,0x0E};
    static const uint8_t k2[7]{0x0E,0x11,0x01,0x06,0x08,0x10,0x1F};
    static const uint8_t k3[7]{0x1F,0x02,0x04,0x02,0x01,0x11,0x0E};
    static const uint8_t k4[7]{0x02,0x06,0x0A,0x12,0x1F,0x02,0x02};
    static const uint8_t k5[7]{0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E};
    static const uint8_t k6[7]{0x06,0x08,0x10,0x1E,0x11,0x11,0x0E};
    static const uint8_t k7[7]{0x1F,0x01,0x02,0x04,0x08,0x08,0x08};
    static const uint8_t k8[7]{0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E};
    static const uint8_t k9[7]{0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C};
    static const uint8_t kF[7]{0x1F,0x10,0x10,0x1E,0x10,0x10,0x10};
    static const uint8_t kBlank[7]{0,0,0,0,0,0,0};
    switch (c) {
    case '0': return k0; case '1': return k1; case '2': return k2; case '3': return k3; case '4': return k4;
    case '5': return k5; case '6': return k6; case '7': return k7; case '8': return k8; case '9': return k9;
    case 'F': return kF;
    default: return kBlank;
    }
}

void stampLabel(SwFrame& fb, uint32_t x0, uint32_t y0, const std::string& text) {
    const uint32_t boxW = static_cast<uint32_t>(text.size()) * 6u + 4u;
    const uint32_t boxH = 11u;
    for (uint32_t dy = 0; dy < boxH && y0 + dy < fb.h; ++dy) {
        for (uint32_t dx = 0; dx < boxW && x0 + dx < fb.w; ++dx) {
            const size_t idx = (size_t(y0 + dy) * fb.w + (x0 + dx)) * 4u;
            fb.rgba[idx + 0] = static_cast<uint8_t>(fb.rgba[idx + 0] / 3u);
            fb.rgba[idx + 1] = static_cast<uint8_t>(fb.rgba[idx + 1] / 3u);
            fb.rgba[idx + 2] = static_cast<uint8_t>(fb.rgba[idx + 2] / 3u);
        }
    }
    for (size_t ci = 0; ci < text.size(); ++ci) {
        const uint8_t* g = glyph5x7(text[ci]);
        for (uint32_t r = 0; r < 7u; ++r) {
            for (uint32_t c = 0; c < 5u; ++c) {
                if ((g[r] & (1u << (4u - c))) == 0u) continue;
                const uint32_t px = x0 + 2u + static_cast<uint32_t>(ci) * 6u + c;
                const uint32_t py = y0 + 2u + r;
                if (px < fb.w && py < fb.h) {
                    const size_t idx = (size_t(py) * fb.w + px) * 4u;
                    fb.rgba[idx + 0] = 245u; fb.rgba[idx + 1] = 245u; fb.rgba[idx + 2] = 245u; fb.rgba[idx + 3] = 255u;
                }
            }
        }
    }
}

void rasterizeTriangle(SwFrame& fb, const glm::mat4& vp,
                       glm::vec3 p0, glm::vec3 p1, glm::vec3 p2,
                       glm::vec3 n0, glm::vec3 n1, glm::vec3 n2,
                       glm::vec3 baseColor, glm::vec3 lightDir, glm::vec3 eyePos) {
    const glm::vec4 c0 = vp * glm::vec4(p0, 1.f);
    const glm::vec4 c1 = vp * glm::vec4(p1, 1.f);
    const glm::vec4 c2 = vp * glm::vec4(p2, 1.f);
    if (c0.w <= 0.05f || c1.w <= 0.05f || c2.w <= 0.05f) return;

    const glm::vec3 s0{(c0.x / c0.w * 0.5f + 0.5f) * fb.w, (0.5f - c0.y / c0.w * 0.5f) * fb.h, c0.z / c0.w};
    const glm::vec3 s1{(c1.x / c1.w * 0.5f + 0.5f) * fb.w, (0.5f - c1.y / c1.w * 0.5f) * fb.h, c1.z / c1.w};
    const glm::vec3 s2{(c2.x / c2.w * 0.5f + 0.5f) * fb.w, (0.5f - c2.y / c2.w * 0.5f) * fb.h, c2.z / c2.w};

    const float area = (s1.x - s0.x) * (s2.y - s0.y) - (s2.x - s0.x) * (s1.y - s0.y);
    if (std::abs(area) < 1e-4f) return;
    const float invArea = 1.f / area;

    const int minX = std::max(0, static_cast<int>(std::floor(std::min({s0.x, s1.x, s2.x}))));
    const int maxX = std::min(static_cast<int>(fb.w) - 1, static_cast<int>(std::ceil(std::max({s0.x, s1.x, s2.x}))));
    const int minY = std::max(0, static_cast<int>(std::floor(std::min({s0.y, s1.y, s2.y}))));
    const int maxY = std::min(static_cast<int>(fb.h) - 1, static_cast<int>(std::ceil(std::max({s0.y, s1.y, s2.y}))));
    if (minX > maxX || minY > maxY) return;

    // Flat-faceted crease accent blended slightly with smooth normal so knife pleats stay unmistakably readable.
    glm::vec3 faceN = glm::cross(p1 - p0, p2 - p0);
    const float fnLen = glm::length(faceN);
    faceN = fnLen > 1e-9f ? faceN / fnLen : glm::vec3(0.f, 0.f, 1.f);

    for (int y = minY; y <= maxY; ++y) {
        const float py = static_cast<float>(y) + 0.5f;
        for (int x = minX; x <= maxX; ++x) {
            const float px = static_cast<float>(x) + 0.5f;
            const float w0 = ((s1.x - px) * (s2.y - py) - (s2.x - px) * (s1.y - py)) * invArea;
            const float w1 = ((s2.x - px) * (s0.y - py) - (s0.x - px) * (s2.y - py)) * invArea;
            const float w2 = 1.f - w0 - w1;
            if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue;

            const float z = w0 * s0.z + w1 * s1.z + w2 * s2.z;
            const size_t pIdx = static_cast<size_t>(y) * fb.w + static_cast<size_t>(x);
            if (z < 0.f || z >= fb.depth[pIdx]) continue;
            fb.depth[pIdx] = z;

            const glm::vec3 worldP = w0 * p0 + w1 * p1 + w2 * p2;
            glm::vec3 n = w0 * n0 + w1 * n1 + w2 * n2;
            const float nLen = glm::length(n);
            n = nLen > 1e-6f ? n / nLen : faceN;
            // Blend 35% geometric facet normal so knife-pleat fold lines read razor-sharp in lighting.
            n = glm::normalize(n * 0.65f + faceN * 0.35f);
            const glm::vec3 viewDir = glm::normalize(eyePos - worldP);
            if (glm::dot(n, viewDir) < 0.f) n = -n;

            const float ndl = std::max(0.f, glm::dot(n, lightDir));
            const float rim = std::pow(1.f - std::max(0.f, glm::dot(n, viewDir)), 2.5f) * 0.16f;
            const float hemi = 0.22f + 0.12f * (n.y * 0.5f + 0.5f);
            const glm::vec3 col = glm::clamp(baseColor * (hemi + 0.80f * ndl) + glm::vec3(rim), 0.f, 1.f);
            fb.rgba[pIdx * 4 + 0] = static_cast<uint8_t>(std::round(std::pow(col.r, 1.f / 2.2f) * 255.f));
            fb.rgba[pIdx * 4 + 1] = static_cast<uint8_t>(std::round(std::pow(col.g, 1.f / 2.2f) * 255.f));
            fb.rgba[pIdx * 4 + 2] = static_cast<uint8_t>(std::round(std::pow(col.b, 1.f / 2.2f) * 255.f));
            fb.rgba[pIdx * 4 + 3] = 255u;
        }
    }
}

void drawTaperedCapsule(SwFrame& fb, const glm::mat4& vp, const WorldCapsule& c,
                        glm::vec3 lightDir, glm::vec3 eyePos) {
    const glm::vec3 ab = c.b - c.a;
    const float len = glm::length(ab);
    const glm::vec3 axis = len > 1e-5f ? ab / len : glm::vec3(0.f, 1.f, 0.f);
    const glm::vec3 ref = std::abs(axis.x) < 0.85f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 0.f, 1.f);
    const glm::vec3 u = glm::normalize(glm::cross(axis, ref));
    const glm::vec3 v = glm::cross(axis, u);
    const glm::vec3 skinCol{0.84f, 0.52f, 0.36f}; // Warm bright skin tone so any leg poke-through stands out!

    constexpr int segs = 12;
    constexpr int rings = 4;
    auto capPt = [&](int ri, int si, glm::vec3& outP, glm::vec3& outN) {
        const float phi = (static_cast<float>(si) / segs) * 2.f * kPi;
        const glm::vec3 radDir = std::cos(phi) * u + std::sin(phi) * v;
        if (ri <= rings) {
            const float th = -0.5f * kPi + (static_cast<float>(ri) / rings) * 0.5f * kPi;
            outN = glm::normalize(std::cos(th) * radDir + std::sin(th) * axis);
            outP = c.a + outN * c.radiusA;
        } else {
            const float th = (static_cast<float>(ri - rings - 1) / rings) * 0.5f * kPi;
            outN = glm::normalize(std::cos(th) * radDir + std::sin(th) * axis);
            outP = c.b + outN * c.radiusB;
        }
    };
    const int totalRings = rings * 2 + 1;
    for (int ri = 0; ri < totalRings; ++ri) {
        for (int si = 0; si < segs; ++si) {
            const int sn = (si + 1) % segs;
            glm::vec3 p00, n00, p10, n10, p01, n01, p11, n11;
            capPt(ri, si, p00, n00);
            capPt(ri, sn, p10, n10);
            capPt(ri + 1, si, p01, n01);
            capPt(ri + 1, sn, p11, n11);
            rasterizeTriangle(fb, vp, p00, p01, p10, n00, n01, n10, skinCol, lightDir, eyePos);
            rasterizeTriangle(fb, vp, p10, p01, p11, n10, n01, n11, skinCol, lightDir, eyePos);
        }
    }
}

void renderSceneFrame(SwFrame& fb, const glm::mat4& root, std::span<const Vertex> localVerts,
                      std::span<const uint32_t> indices, std::span<const WorldCapsule> capsules,
                      bool sideView) {
    fb.clear(228u, 232u, 238u);
    const glm::vec3 rootPos = glm::vec3(root[3]);
    const glm::vec3 target = rootPos + glm::vec3(0.f, 0.88f, 0.f);
    // Front-quarter (~28 deg off +Z) and side profile (~84 deg off +Z) cameras.
    const glm::vec3 eye = sideView
        ? (target + glm::vec3(2.25f, 0.14f, 0.24f))
        : (target + glm::vec3(1.05f, 0.18f, 2.05f));
    const glm::mat4 view = glm::lookAt(eye, target, glm::vec3(0.f, 1.f, 0.f));
    const glm::mat4 proj = glm::perspective(glm::radians(40.f), float(fb.w) / float(fb.h), 0.1f, 20.f);
    const glm::mat4 vp = proj * view;
    const glm::vec3 lightDir = glm::normalize(sideView ? glm::vec3(0.75f, 0.65f, 0.40f) : glm::vec3(0.55f, 0.65f, 0.55f));

    for (const auto& cap : capsules) drawTaperedCapsule(fb, vp, cap, lightDir, eye);

    const glm::mat3 root3 = glm::mat3(root);
    // Distinct matte garment colors: 0 = indigo trousers, 1 = ivory jacket, 2 = crimson sash tail.
    const glm::vec3 matColors[3]{
        {0.10f, 0.17f, 0.36f}, // Indigo pleated trousers
        {0.76f, 0.72f, 0.64f}, // Sleeveless ivory jacket
        {0.62f, 0.12f, 0.14f}, // Crimson hanging sash end
    };
    for (size_t k = 0; k + 2 < indices.size(); k += 3) {
        const Vertex& v0 = localVerts[indices[k + 0]];
        const Vertex& v1 = localVerts[indices[k + 1]];
        const Vertex& v2 = localVerts[indices[k + 2]];
        const glm::vec3 p0 = glm::vec3(root * glm::vec4(v0.position, 1.f));
        const glm::vec3 p1 = glm::vec3(root * glm::vec4(v1.position, 1.f));
        const glm::vec3 p2 = glm::vec3(root * glm::vec4(v2.position, 1.f));
        const glm::vec3 n0 = root3 * v0.normal;
        const glm::vec3 n1 = root3 * v1.normal;
        const glm::vec3 n2 = root3 * v2.normal;
        const glm::vec3 col = matColors[std::min(v0.material, 2u)];
        rasterizeTriangle(fb, vp, p0, p1, p2, n0, n1, n2, col, lightDir, eye);
    }
}

void saveContactSheet(const fs::path& path, const std::vector<SwFrame>& cells, uint32_t cols) {
    if (cells.empty()) return;
    const uint32_t cw = cells[0].w, ch = cells[0].h;
    const uint32_t rows = (static_cast<uint32_t>(cells.size()) + cols - 1u) / cols;
    const uint32_t sw = cols * cw, sh = rows * ch;
    std::vector<uint8_t> out(size_t(sw) * sh * 4u, 24u);
    for (size_t i = 0; i < out.size(); i += 4) out[i + 3] = 255u;

    for (size_t ci = 0; ci < cells.size(); ++ci) {
        const uint32_t gx = static_cast<uint32_t>(ci) % cols;
        const uint32_t gy = static_cast<uint32_t>(ci) / cols;
        for (uint32_t y = 0; y < ch; ++y) {
            const uint8_t* src = &cells[ci].rgba[size_t(y) * cw * 4u];
            uint8_t* dst = &out[(size_t(gy * ch + y) * sw + gx * cw) * 4u];
            std::memcpy(dst, src, size_t(cw) * 4u);
        }
    }
    savePng(path, sw, sh, out.data());
}

// --- Full-Outfit GPU Invariant Evaluator (Ruling 2: one-sided extension + panel path + compression/area) ---

struct FullMetrics {
    float maxWarpExt{};            // Peak positive warp extension (||f1|| - 1)
    float maxWeftExt{};            // Peak positive weft extension (||f2|| - 1)
    float maxNonContactExt{};      // Peak extension on triangles NOT contact-adjacent on tick t or t-1
    float maxContactExt{};         // Peak extension on triangles contact-adjacent on tick t or t-1
    uint32_t maxConsecOver2{};     // Max consecutive ticks any triangle stayed > +2% extension
    uint32_t extViolations{};      // Count of Ruling 2 extension violations (>2% non-contact, >4% contact, >3 ticks, or stuck >2% after contact releases)
    float maxPanelExt{};           // Peak mesh path extension from pinned edge to hem along trouser pleats & jacket panels
    uint32_t worstPanelIdx{};
    float maxWarpComp{};           // Peak warp compression (1 - ||f1||), reported fact
    float maxWeftComp{};           // Peak weft compression (1 - ||f2||), reported fact
    uint32_t worstCompTri{};
    uint32_t worstCompTick{};
    float minAreaRatio{1e9f};      // Min material-frame area ratio ||f1 x f2|| (pass/fail >= 0.50)
    uint32_t simTurnovers{};       // Count of single-tick triangle normal reversals / zero-area collapses
    float maxCapPen{};
    float maxCreaseDriftDeg{};
    uint32_t flippedCreases{};
    float minLayer1Over0{1e9f};
    float minLayer2Over1{1e9f};
    float maxThickRelErr{};
    uint32_t invertedTris{};
    uint32_t nonFiniteCount{};
};

struct PanelPath {
    uint32_t layer{};
    std::vector<uint32_t> verts;
    float restLength{};
};

struct LayerAuditTopo {
    std::vector<std::vector<uint32_t>> layerTris; // [0..2]
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> edgeTris;
    std::vector<std::pair<uint32_t, uint32_t>> outerLiningPairs;
    std::vector<float> restThickness;
    std::vector<uint32_t> rTriParent;
    std::vector<glm::vec3> rTriRestLocalN;
    std::vector<PanelPath> panelPaths; // Vertical mesh paths from pinned edge to hem
};

LayerAuditTopo buildAuditTopo(const ClothAsset& asset, std::span<const Vertex> restVerts,
                              std::span<const uint32_t> renderIndices) {
    LayerAuditTopo t;
    t.layerTris.resize(3u);
    std::vector<std::vector<uint32_t>> vertNbrs(asset.particles.size());
    for (uint32_t ti = 0; ti < asset.triangles.size(); ++ti) {
        const auto& tr = asset.triangles[ti];
        const uint32_t lyr = std::min(asset.particles[tr.indices[0]].layer, 2u);
        t.layerTris[lyr].push_back(ti);
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = tr.indices[k], b = tr.indices[(k + 1) % 3];
            t.edgeTris[{std::min(a, b), std::max(a, b)}].push_back(ti);
            vertNbrs[a].push_back(b);
            vertNbrs[b].push_back(a);
        }
    }
    for (auto& nb : vertNbrs) {
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }
    // Trace every vertical warp/pleat line from each pinned vertex down to the free hem on the same layer.
    for (uint32_t v0 = 0; v0 < asset.particles.size(); ++v0) {
        if (asset.particles[v0].invMass > 0.f) continue;
        const uint32_t lyr = asset.particles[v0].layer;
        PanelPath path{};
        path.layer = lyr;
        path.verts.push_back(v0);
        uint32_t cur = v0;
        for (uint32_t step = 0; step < 256u; ++step) {
            uint32_t bestNext = UINT32_MAX;
            float bestScore = 0.65f; // Require predominantly vertical downward step (-dy / len > 0.65)
            const glm::vec3 pc = asset.particles[cur].restPosition;
            for (uint32_t nb : vertNbrs[cur]) {
                if (asset.particles[nb].layer != lyr) continue;
                const glm::vec3 d = asset.particles[nb].restPosition - pc;
                const float len = glm::length(d);
                if (len < 1e-4f || d.y >= -0.005f) continue;
                const float score = -d.y / len;
                if (score > bestScore) {
                    bestScore = score;
                    bestNext = nb;
                }
            }
            if (bestNext == UINT32_MAX) break;
            path.restLength += glm::distance(pc, asset.particles[bestNext].restPosition);
            path.verts.push_back(bestNext);
            cur = bestNext;
        }
        if (path.verts.size() >= 4u && path.restLength >= 0.15f && asset.particles[path.verts.back()].invMass > 0.f) {
            t.panelPaths.push_back(std::move(path));
        }
    }
    // Pair consecutive +1/-1 bindings targeting the same simIndex & bary.
    std::vector<uint32_t> rvToSimTri(restVerts.size(), 0u);
    for (const auto& rb : asset.renderBindings) {
        if (rb.renderVertex < restVerts.size()) rvToSimTri[rb.renderVertex] = rb.simIndex;
    }
    for (size_t i = 0; i + 1 < asset.renderBindings.size(); ++i) {
        const auto& a = asset.renderBindings[i];
        const auto& b = asset.renderBindings[i + 1];
        if ((a.flags & clothBindHemEdge) == 0u && (b.flags & clothBindHemEdge) == 0u
            && a.simIndex == b.simIndex && a.thicknessSign > 0.f && b.thicknessSign < 0.f) {
            t.outerLiningPairs.push_back({a.renderVertex, b.renderVertex});
            t.restThickness.push_back(glm::distance(restVerts[a.renderVertex].position, restVerts[b.renderVertex].position));
            ++i;
        }
    }
    const size_t rTriCount = renderIndices.size() / 3u;
    t.rTriParent.resize(rTriCount, 0u);
    t.rTriRestLocalN.resize(rTriCount, glm::vec3(0.f, 0.f, 1.f));
    for (size_t ti = 0; ti < rTriCount; ++ti) {
        const uint32_t ia = renderIndices[ti * 3 + 0];
        const uint32_t ib = renderIndices[ti * 3 + 1];
        const uint32_t ic = renderIndices[ti * 3 + 2];
        const uint32_t st = rvToSimTri[ia];
        t.rTriParent[ti] = st;
        const auto& tr = asset.triangles[st];
        const glm::mat3 Q0 = clothTriangleFrame(asset.particles[tr.indices[0]].restPosition,
                                                asset.particles[tr.indices[1]].restPosition,
                                                asset.particles[tr.indices[2]].restPosition);
        const glm::vec3 fn = glm::cross(restVerts[ib].position - restVerts[ia].position,
                                        restVerts[ic].position - restVerts[ia].position);
        const float l = glm::length(fn);
        t.rTriRestLocalN[ti] = glm::transpose(Q0) * (l > 1e-10f ? fn / l : glm::vec3(0.f, 0.f, 1.f));
    }
    return t;
}

void closestTriPt(glm::vec3 p, glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3& q, float& b1, float& b2) {
    const glm::vec3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = glm::dot(ab, ap), d2 = glm::dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) { q = a; b1 = 0.f; b2 = 0.f; return; }
    const glm::vec3 bp = p - b;
    const float d3 = glm::dot(ab, bp), d4 = glm::dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) { q = b; b1 = 1.f; b2 = 0.f; return; }
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
        const float v = d1 / std::max(1e-12f, d1 - d3);
        q = a + v * ab; b1 = v; b2 = 0.f; return;
    }
    const glm::vec3 cp = p - c;
    const float d5 = glm::dot(ab, cp), d6 = glm::dot(ac, cp);
    if (d6 >= 0.f && d5 <= d6) { q = c; b1 = 0.f; b2 = 1.f; return; }
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) {
        const float w = d2 / std::max(1e-12f, d2 - d6);
        q = a + w * ac; b1 = 0.f; b2 = w; return;
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.f && (d4 - d3) >= 0.f && (d5 - d6) >= 0.f) {
        const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
        q = b + w * (c - b); b1 = 1.f - w; b2 = w; return;
    }
    const float denom = 1.f / std::max(1e-12f, va + vb + vc);
    b1 = vb * denom; b2 = vc * denom;
    q = a + ab * b1 + ac * b2;
}

struct MotionAuditState {
    std::vector<uint8_t> prevContactVert;
    std::vector<uint32_t> triConsecOver2;
    std::vector<glm::vec3> prevFaceN;
    bool allowContactExemption = true;
};

FullMetrics auditGpuTick(const ClothAsset& asset, const LayerAuditTopo& topo, const ClothSimConfig& cfg,
                         std::span<const glm::vec4> posCurr, std::span<const WorldCapsule> caps,
                         std::span<const Vertex> renderVerts, std::span<const uint32_t> renderIndices,
                         const glm::mat4& root, uint32_t tick, MotionAuditState& st, bool checkCreasesAndLayers) {
    FullMetrics m{};
    const size_t pCount = asset.particles.size();
    const size_t tCount = asset.triangles.size();
    if (st.prevContactVert.size() != pCount) st.prevContactVert.assign(pCount, 0u);
    if (st.triConsecOver2.size() != tCount) st.triConsecOver2.assign(tCount, 0u);

    for (const auto& p : posCurr) {
        if (!std::isfinite(p.x + p.y + p.z)) ++m.nonFiniteCount;
    }
    for (const auto& v : renderVerts) {
        if (!std::isfinite(v.position.x + v.position.y + v.position.z + v.normal.x + v.normal.y + v.normal.z
                           + v.tangent.x + v.tangent.y + v.tangent.z + v.tangent.w)) {
            ++m.nonFiniteCount;
        }
    }

    // Track body capsule penetration AND which vertices are in active body/layer contact on this tick.
    std::vector<uint8_t> currContactVert(pCount, 0u);
    for (uint32_t i = 0; i < pCount; ++i) {
        if (asset.particles[i].invMass <= 0.f) continue;
        const glm::vec3 p = glm::vec3(posCurr[i]);
        const float contactMargin = asset.particles[i].thickness + cfg.collisionMargin
                                  + static_cast<float>(asset.particles[i].layer) * 0.004f + 0.0015f;
        for (const auto& cap : caps) {
            bool hitBare = false;
            const glm::vec3 pushed = projectTaperedCapsule(p, cap, 0.f, &hitBare);
            if (hitBare) m.maxCapPen = std::max(m.maxCapPen, glm::length(pushed - p));
            bool hitContact = false;
            (void)projectTaperedCapsule(p, cap, contactMargin, &hitContact);
            if (hitContact) currContactVert[i] = 1u;
        }
    }

    // Panel path length check (pinned edge to hem along trouser pleat lines & jacket panels, <= +2% NO exception).
    for (uint32_t pi = 0; pi < topo.panelPaths.size(); ++pi) {
        const auto& pp = topo.panelPaths[pi];
        float curLen = 0.f;
        for (size_t k = 0; k + 1 < pp.verts.size(); ++k) {
            curLen += glm::distance(glm::vec3(posCurr[pp.verts[k]]), glm::vec3(posCurr[pp.verts[k + 1]]));
        }
        const float pExt = (curLen - pp.restLength) / std::max(1e-6f, pp.restLength);
        if (pExt > m.maxPanelExt) {
            m.maxPanelExt = pExt;
            m.worstPanelIdx = pi;
        }
    }

    if (!renderVerts.empty()) {
        for (size_t k = 0; k < topo.outerLiningPairs.size(); ++k) {
            const auto [oRv, iRv] = topo.outerLiningPairs[k];
            const float d = glm::distance(renderVerts[oRv].position, renderVerts[iRv].position);
            const float rel = std::abs(d - topo.restThickness[k]) / std::max(1e-6f, topo.restThickness[k]);
            m.maxThickRelErr = std::max(m.maxThickRelErr, rel);
        }
        const glm::mat3 invRoot3 = glm::mat3(glm::inverse(root));
        for (size_t ti = 0; ti * 3 + 2 < renderIndices.size(); ++ti) {
            const auto& va = renderVerts[renderIndices[ti * 3 + 0]];
            const auto& vb = renderVerts[renderIndices[ti * 3 + 1]];
            const auto& vc = renderVerts[renderIndices[ti * 3 + 2]];
            const glm::vec3 fn = glm::cross(vb.position - va.position, vc.position - va.position);
            const float area = 0.5f * glm::length(fn);
            const auto& tr = asset.triangles[topo.rTriParent[ti]];
            const glm::mat3 Q1 = clothTriangleFrame(glm::vec3(posCurr[tr.indices[0]]),
                                                    glm::vec3(posCurr[tr.indices[1]]),
                                                    glm::vec3(posCurr[tr.indices[2]]));
            const glm::vec3 expectedLocalN = invRoot3 * (Q1 * topo.rTriRestLocalN[ti]);
            if (area <= 1e-10f || glm::dot(fn, expectedLocalN) <= 0.f) ++m.invertedTris;
        }
    }

    // Face normals (also reused for turnover check and exact Bærentzen-Aanæs layer check).
    std::vector<glm::vec3> faceN(tCount);
    for (uint32_t ti = 0; ti < tCount; ++ti) {
        const auto& tr = asset.triangles[ti];
        const glm::vec3 p0(posCurr[tr.indices[0]]), p1(posCurr[tr.indices[1]]), p2(posCurr[tr.indices[2]]);
        const glm::vec3 fn = glm::cross(p1 - p0, p2 - p0);
        const float l = glm::length(fn);
        faceN[ti] = l > 1e-9f ? fn / l : glm::vec3(0.f, 0.f, 1.f);
    }

    if (checkCreasesAndLayers) {
        for (const auto& hng : asset.hinges) {
            if ((hng.flags & clothPressedCrease) == 0u) continue;
            const auto ev = evaluateClothHinge(hng, glm::vec3(posCurr[hng.a]), glm::vec3(posCurr[hng.b]),
                                               glm::vec3(posCurr[hng.c]), glm::vec3(posCurr[hng.d]));
            if (!ev.valid) continue;
            m.maxCreaseDriftDeg = std::max(m.maxCreaseDriftDeg, std::abs(ev.C) * (180.f / kPi));
            if (std::abs(hng.restAngle) > 0.1f && (ev.phi * hng.restAngle) <= 0.f) ++m.flippedCreases;
        }

        // Exact Bærentzen-Aanæs pseudonormal check over overlapping proxy particles (also flags layer-contact verts).
        std::vector<glm::vec3> vNrm(pCount, glm::vec3(0.f));
        for (uint32_t ti = 0; ti < tCount; ++ti) {
            const auto& tr = asset.triangles[ti];
            for (int k = 0; k < 3; ++k) {
                const uint32_t a = tr.indices[k], b = tr.indices[(k + 1) % 3], c = tr.indices[(k + 2) % 3];
                const glm::vec3 ea = glm::vec3(posCurr[b]) - glm::vec3(posCurr[a]);
                const glm::vec3 eb = glm::vec3(posCurr[c]) - glm::vec3(posCurr[a]);
                const float la = glm::length(ea), lb = glm::length(eb);
                const float ang = (la > 1e-7f && lb > 1e-7f)
                    ? std::acos(std::clamp(glm::dot(ea, eb) / (la * lb), -1.f, 1.f)) : 1.f;
                vNrm[a] += faceN[ti] * ang;
            }
        }
        for (auto& n : vNrm) { const float l = glm::length(n); n = l > 1e-8f ? n / l : glm::vec3(0.f, 0.f, 1.f); }

        std::vector<glm::vec3> triMin(tCount), triMax(tCount);
        for (uint32_t ti = 0; ti < tCount; ++ti) {
            const auto& tr = asset.triangles[ti];
            const glm::vec3 p0(posCurr[tr.indices[0]]), p1(posCurr[tr.indices[1]]), p2(posCurr[tr.indices[2]]);
            triMin[ti] = glm::min(glm::min(p0, p1), p2);
            triMax[ti] = glm::max(glm::max(p0, p1), p2);
        }

        auto signedLayerDist = [&](glm::vec3 p, uint32_t targetLyr) -> float {
            float bestD2 = 1e30f;
            uint32_t bestTi = UINT32_MAX;
            glm::vec3 bestQ{};
            float bestB1 = 0.f, bestB2 = 0.f;
            for (uint32_t ti : topo.layerTris[targetLyr]) {
                const glm::vec3 clamped = glm::clamp(p, triMin[ti], triMax[ti]);
                const glm::vec3 bd = p - clamped;
                if (glm::dot(bd, bd) >= bestD2) continue;
                const auto& tr = asset.triangles[ti];
                glm::vec3 q{}; float b1 = 0.f, b2 = 0.f;
                closestTriPt(p, glm::vec3(posCurr[tr.indices[0]]), glm::vec3(posCurr[tr.indices[1]]),
                             glm::vec3(posCurr[tr.indices[2]]), q, b1, b2);
                const float d2 = glm::dot(p - q, p - q);
                if (d2 < bestD2) { bestD2 = d2; bestTi = ti; bestQ = q; bestB1 = b1; bestB2 = b2; }
            }
            if (bestTi == UINT32_MAX) return 1.f;
            const auto& tr = asset.triangles[bestTi];
            const float b0 = 1.f - bestB1 - bestB2;
            constexpr float eps = 1e-4f;
            glm::vec3 n = faceN[bestTi];
            if (b0 <= eps && bestB1 <= eps) n = vNrm[tr.indices[2]];
            else if (bestB1 <= eps && bestB2 <= eps) n = vNrm[tr.indices[0]];
            else if (bestB2 <= eps && b0 <= eps) n = vNrm[tr.indices[1]];
            else if (b0 <= eps || bestB1 <= eps || bestB2 <= eps) {
                const uint32_t eA = (bestB2 <= eps) ? tr.indices[0] : ((b0 <= eps) ? tr.indices[1] : tr.indices[2]);
                const uint32_t eB = (bestB2 <= eps) ? tr.indices[1] : ((b0 <= eps) ? tr.indices[2] : tr.indices[0]);
                auto it = topo.edgeTris.find({std::min(eA, eB), std::max(eA, eB)});
                if (it != topo.edgeTris.end()) {
                    glm::vec3 ns{0.f};
                    for (uint32_t ati : it->second) ns += faceN[ati];
                    const float l = glm::length(ns);
                    if (l > 1e-8f) n = ns / l;
                }
            }
            const glm::vec3 delta = p - bestQ;
            const float ds = glm::dot(delta, n);
            const float dLat = glm::length(delta - ds * n);
            return dLat < 0.025f ? ds : 1.f;
        };

        for (const auto& pc : asset.proxyContacts) {
            if (asset.particles[pc.particleIndex].invMass <= 0.f) continue;
            const uint32_t pLyr = asset.particles[pc.particleIndex].layer;
            const float sd = signedLayerDist(glm::vec3(posCurr[pc.particleIndex]), pc.targetLayer);
            if (sd <= pc.clearance + 0.0015f) currContactVert[pc.particleIndex] = 1u;
            if (pLyr == 1u && pc.targetLayer == 0u) m.minLayer1Over0 = std::min(m.minLayer1Over0, sd);
            if (pLyr == 2u && pc.targetLayer == 1u) m.minLayer2Over1 = std::min(m.minLayer2Over1, sd);
        }
    }

    // Evaluate Ruling 2 one-sided extension, contact-adjacent exemption, compression report, and material-frame area / turnover.
    const bool havePrevN = (st.prevFaceN.size() == tCount);
    for (uint32_t ti = 0; ti < tCount; ++ti) {
        const auto& tri = asset.triangles[ti];
        const uint32_t i0 = tri.indices[0], i1 = tri.indices[1], i2 = tri.indices[2];
        const glm::vec3 p0(posCurr[i0]), p1(posCurr[i1]), p2(posCurr[i2]);
        const auto ev = evaluateClothStrain(tri, p0, p1, p2);

        const float wExt = std::max(0.f, ev.warpC);
        const float fExt = std::max(0.f, ev.weftC);
        const float triExt = std::max(wExt, fExt);
        m.maxWarpExt = std::max(m.maxWarpExt, wExt);
        m.maxWeftExt = std::max(m.maxWeftExt, fExt);

        const bool contactAdj = (currContactVert[i0] | currContactVert[i1] | currContactVert[i2]
                               | st.prevContactVert[i0] | st.prevContactVert[i1] | st.prevContactVert[i2]) != 0u;
        if (st.allowContactExemption && contactAdj) {
            m.maxContactExt = std::max(m.maxContactExt, triExt);
        } else {
            m.maxNonContactExt = std::max(m.maxNonContactExt, triExt);
        }

        if (triExt > 0.02f) {
            st.triConsecOver2[ti] += 1u;
            m.maxConsecOver2 = std::max(m.maxConsecOver2, st.triConsecOver2[ti]);
            if (!st.allowContactExemption || !contactAdj || triExt > 0.04f || st.triConsecOver2[ti] > 3u) {
                ++m.extViolations;
            }
        } else {
            st.triConsecOver2[ti] = 0u;
        }

        const float wComp = std::max(0.f, -ev.warpC);
        const float fComp = std::max(0.f, -ev.weftC);
        if (wComp > m.maxWarpComp) { m.maxWarpComp = wComp; if (wComp >= m.maxWeftComp) { m.worstCompTri = ti; m.worstCompTick = tick; } }
        if (fComp > m.maxWeftComp) { m.maxWeftComp = fComp; if (fComp >= m.maxWarpComp) { m.worstCompTri = ti; m.worstCompTick = tick; } }

        const glm::vec3 e1 = p1 - p0, e2 = p2 - p0;
        const glm::vec3 f1 = e1 * tri.dmInvCol0.x + e2 * tri.dmInvCol0.y;
        const glm::vec3 f2 = e1 * tri.dmInvCol1.x + e2 * tri.dmInvCol1.y;
        const float areaR = glm::length(glm::cross(f1, f2));
        m.minAreaRatio = std::min(m.minAreaRatio, areaR);
        if (areaR < 1e-4f || (havePrevN && glm::dot(faceN[ti], st.prevFaceN[ti]) < -0.5f)) {
            ++m.simTurnovers;
        }
    }

    st.prevContactVert = std::move(currContactVert);
    st.prevFaceN = std::move(faceN);
    return m;
}

} // namespace

nlohmann::json runClothStripBench(Gpu& gpu, const BenchOptions& opt) {
    std::cout << "\n=== 5. Production Cloth Solver: GPU/CPU Parity, Poison, Strips & Clean Timing ===\n";

    const fs::path clothPath = fs::exists(opt.fixturesDir / "outfit" / "test_cloth.cloth")
        ? (opt.fixturesDir / "outfit" / "test_cloth.cloth")
        : (opt.fixturesDir / "test_cloth.cloth");
    const fs::path modelPath = clothPath.parent_path() / "test_cloth_render.model";
    if (!fs::exists(clothPath))
        throw std::runtime_error("Missing outfit cloth fixture: " + clothPath.string());

    ClothAsset cloth;
    {
        cooked::Reader r(clothPath);
        cooked::cloth(r, cloth);
        r.finish();
    }
    cooked::Model renderModel;
    if (fs::exists(modelPath)) {
        cooked::Reader r(modelPath);
        cooked::model(r, renderModel);
        r.finish();
    } else {
        // Fallback minimal render buffer if run against standard preset without render model.
        uint32_t maxV = 0;
        for (const auto& rb : cloth.renderBindings) maxV = std::max(maxV, rb.renderVertex + 1u);
        renderModel.solid.vertices.resize(std::max(1u, maxV));
    }

    const auto& restVerts = renderModel.solid.vertices;
    const auto& renderIndices = renderModel.solid.indices;
    const uint32_t pCount = static_cast<uint32_t>(cloth.particles.size());
    const uint32_t rCount = static_cast<uint32_t>(restVerts.size());

    std::cout << "Loaded " << clothPath << ": " << pCount << " particles, "
              << cloth.triangles.size() << " sim tris, " << cloth.hinges.size() << " hinges, "
              << rCount << " render verts, " << (renderIndices.size() / 3u) << " render tris, "
              << cloth.proxyContacts.size() << " proxy contacts\n";

    ClothSimConfig cfg{};
    ClothGpuSolver gpuSolver(gpu, cloth, renderIndices, cfg);
    ClothCpuSolver cpuSolver(cloth, renderIndices, cfg);

    // Caller-owned destination vertex & previous-position buffers (matching World::vertices / previousPositions).
    Buffer vertBuf, prevPosBuf, posReadback, vertReadback, prevReadback, faultReadback;
    vertBuf.upload(gpu, std::as_bytes(std::span(restVerts)),
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    std::vector<glm::vec4> initPrev(rCount, glm::vec4(0.f));
    prevPosBuf.upload(gpu, std::as_bytes(std::span(initPrev)),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    posReadback.create(gpu, size_t(pCount) * sizeof(glm::vec4), VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
    vertReadback.create(gpu, size_t(rCount) * sizeof(Vertex), VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
    prevReadback.create(gpu, size_t(rCount) * sizeof(glm::vec4), VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
    faultReadback.create(gpu, 16u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);

    const size_t solverVramBytes = gpuSolver.gpuMemoryBytes();
    const size_t renderBufBytes = static_cast<size_t>(vertBuf.bytes + prevPosBuf.bytes);
    const size_t totalClothVramBytes = solverVramBytes + renderBufBytes;
    std::cout << std::fixed << std::setprecision(2)
              << "Cloth VRAM: solver=" << (solverVramBytes / 1048576.0)
              << " MiB + render_dst=" << (renderBufBytes / 1048576.0)
              << " MiB = total " << (totalClothVramBytes / 1048576.0) << " MiB (limit <= 8.00 MiB)\n";

    BenchCmd runner(gpu);
    constexpr float dt = 1.f / 60.f;
    const bool shortValidateRun = (opt.frames <= 10u);

    auto makeXferTarget = [&](const glm::mat4& root, float alpha, bool histValid) -> ClothGpuTransferTarget {
        return {vertBuf.handle, vertBuf.bytes, prevPosBuf.handle, prevPosBuf.bytes, {}, root, alpha, histValid};
    };

    // =========================================================================
    // 1. GPU vs CPU Parity over ALL 30 ticks of Run Start (starting at sprint ramp!)
    // =========================================================================
    double maxParityMm = 0.0, meanParityMm = 0.0, maxRenderParityMm = 0.0;
    uint32_t worstParityTick = 0u, worstParityVert = 0u;
    {
        MotionWind calm;
        constexpr uint32_t kStartTick = 18u; // t = 0.30 s (right where sprint begins!)
        constexpr uint32_t kParityTicks = 30u;
        PoseState pPrev = evalMotionPose(MotionKind::runStartStop, kStartTick);
        SimPose spInit{pPrev.root, pPrev.skinJoints, pPrev.skinJoints, 0u, kStartTick * dt};
        cpuSolver.reset(spInit);
        {
            auto cmd = runner.begin();
            gpuSolver.recordReset(cmd, spInit);
            runner.finish("cloth parity reset");
        }

        std::vector<Vertex> cpuVerts = restVerts;
        std::vector<glm::vec4> cpuPrev(rCount, glm::vec4(0.f));

        for (uint32_t k = 1; k <= kParityTicks; ++k) {
            const uint32_t tk = kStartTick + k;
            PoseState pCur = evalMotionPose(MotionKind::runStartStop, tk);
            SimPose sp0{pPrev.root, pPrev.skinJoints, pPrev.skinJoints, 0u, (tk - 1u) * dt};
            SimPose sp1{pCur.root, pCur.skinJoints, pCur.skinJoints, 0u, tk * dt};
            cpuSolver.step(dt, sp0, sp1, calm);
            gpuSolver.prepareTick(dt, sp0, sp1, calm);
            auto cmd = runner.begin();
            gpuSolver.recordStep(cmd);
            gpuSolver.recordReadbackPositions(cmd, posReadback);
            if (k == kParityTicks) {
                gpuSolver.recordTransfer(cmd, makeXferTarget(pCur.root, 1.f, k > 1));
                VkBufferCopy vc{0u, 0u, vertBuf.bytes};
                vkCmdCopyBuffer(cmd, vertBuf.handle, vertReadback.handle, 1u, &vc);
            }
            runner.finish("cloth parity step");

            const auto* gpuPos = static_cast<const glm::vec4*>(posReadback.read());
            const auto cpuPos = cpuSolver.positions();
            double sumMm = 0.0;
            for (uint32_t i = 0; i < pCount; ++i) {
                const double dMm = static_cast<double>(glm::distance(glm::vec3(gpuPos[i]), cpuPos[i])) * 1000.0;
                if (dMm > maxParityMm) {
                    maxParityMm = dMm;
                    worstParityTick = k;
                    worstParityVert = i;
                }
                sumMm += dMm;
            }
            if (k == kParityTicks) {
                meanParityMm = sumMm / std::max(1u, pCount);
                cpuSolver.transfer({cpuVerts, cpuPrev, {}, pCur.root, 1.f, k > 1});
                const auto* gpuVerts = static_cast<const Vertex*>(vertReadback.read());
                for (uint32_t i = 0; i < rCount; ++i) {
                    const double dMm = static_cast<double>(glm::distance(gpuVerts[i].position, cpuVerts[i].position)) * 1000.0;
                    maxRenderParityMm = std::max(maxRenderParityMm, dMm);
                }
            }
            pPrev = std::move(pCur);
        }

        std::cout << std::setprecision(4)
                  << "GPU vs CPU parity (all 30 ticks run start): max_sim=" << maxParityMm
                  << " mm (tick " << worstParityTick << " v=" << worstParityVert
                  << ", limit <= 0.2000 mm), end_mean_sim=" << meanParityMm
                  << " mm, end_max_render=" << maxRenderParityMm << " mm\n";
    }

    // =========================================================================
    // 2. GPU Bad-Position Poison Test (NaN injected -> finite transfer + reset by next tick)
    // =========================================================================
    uint32_t gpuPoisonNonFinite = 0u;
    double gpuPoisonResetMaxErrMm = 0.0;
    {
        MotionWind calm;
        PoseState p0 = evalMotionPose(MotionKind::runStartStop, 0u);
        SimPose sp0{p0.root, p0.skinJoints, p0.skinJoints, 0u, 0.f};
        SimPose sp1{p0.root, p0.skinJoints, p0.skinJoints, 0u, dt};
        uint32_t victim = 0u;
        for (uint32_t i = 0; i < pCount; ++i) {
            if (cloth.particles[i].invMass > 0.f) { victim = i; break; }
        }
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        {
            auto cmd = runner.begin();
            gpuSolver.recordReset(cmd, sp0);
            gpuSolver.recordPoisonParticle(cmd, victim, {qnan, qnan, qnan});
            gpuSolver.recordTransfer(cmd, makeXferTarget(p0.root, 1.f, true));
            VkBufferCopy vc{0u, 0u, vertBuf.bytes}, pc{0u, 0u, prevPosBuf.bytes};
            vkCmdCopyBuffer(cmd, vertBuf.handle, vertReadback.handle, 1u, &vc);
            vkCmdCopyBuffer(cmd, prevPosBuf.handle, prevReadback.handle, 1u, &pc);
            runner.finish("cloth gpu poison transfer");
        }
        const auto* gv = static_cast<const Vertex*>(vertReadback.read());
        const auto* gp = static_cast<const glm::vec4*>(prevReadback.read());
        for (uint32_t i = 0; i < rCount; ++i) {
            if (!std::isfinite(gv[i].position.x + gv[i].position.y + gv[i].position.z
                               + gv[i].normal.x + gv[i].normal.y + gv[i].normal.z
                               + gv[i].tangent.x + gv[i].tangent.y + gv[i].tangent.z + gv[i].tangent.w
                               + gp[i].x + gp[i].y + gp[i].z + gp[i].w)) {
                ++gpuPoisonNonFinite;
            }
        }
        // Next tick must reset entire garment to posed rest!
        gpuSolver.prepareTick(dt, sp0, sp1, calm);
        {
            auto cmd = runner.begin();
            gpuSolver.recordStep(cmd);
            gpuSolver.recordReadbackPositions(cmd, posReadback);
            gpuSolver.recordReadbackFaultState(cmd, faultReadback);
            runner.finish("cloth gpu poison recovery");
        }
        const auto* gpos = static_cast<const glm::vec4*>(posReadback.read());
        for (uint32_t i = 0; i < pCount; ++i) {
            gpuPoisonResetMaxErrMm = std::max(gpuPoisonResetMaxErrMm,
                static_cast<double>(glm::distance(glm::vec3(gpos[i]), cloth.particles[i].restPosition)) * 1000.0);
        }
        std::cout << "GPU poison check: non_finite_written=" << gpuPoisonNonFinite
                  << ", next_tick_reset_err=" << gpuPoisonResetMaxErrMm << " mm\n";
    }

    // =========================================================================
    // 3. Full-Motion GPU Invariants (Still + 4 Motions) & 8 Contact Sheets (16 PNGs)
    // =========================================================================
    nlohmann::json motionReports = nlohmann::json::object();
    const LayerAuditTopo auditTopo = buildAuditTopo(cloth, restVerts, renderIndices);
    std::cout << "Traced " << auditTopo.panelPaths.size() << " vertical pin-to-hem panel/pleat paths\n";

    // 3a. Still settling audit on GPU (12 s = 720 ticks: first-tick pop, 2 s settle, 10 s drift < 0.01 mm/tick).
    {
        const uint32_t stillTicks = shortValidateRun ? 8u : 720u;
        MotionWind calm;
        PoseState p0 = evalMotionPose(MotionKind::gust, 0u);
        SimPose sp0{p0.root, p0.skinJoints, p0.skinJoints, 0u, 0.f};
        {
            auto cmd = runner.begin();
            gpuSolver.recordReset(cmd, sp0);
            runner.finish("cloth reset still");
        }
        FullMetrics worst{};
        worst.minLayer1Over0 = 1e9f;
        worst.minLayer2Over1 = 1e9f;
        worst.minAreaRatio = 1e9f;
        MotionAuditState auditState{};
        auditState.allowContactExemption = false; // Still has zero exemption (>2% anywhere fails)
        float firstTickMaxMm = 0.f, maxDriftAfter2sMm = 0.f, meanDriftAfter2sMm = 0.f;
        float maxSettleDistMm = 0.f, meanSettleDistMm = 0.f, endCreaseDeg = 0.f;
        uint32_t totalFlips = 0u;
        std::vector<glm::vec3> prevPos(pCount), restPos(pCount);
        for (uint32_t i = 0; i < pCount; ++i) prevPos[i] = restPos[i] = cloth.particles[i].restPosition;
        std::vector<WorldCapsule> wCaps;
        evaluateColliders(cloth.colliders, p0.skinJoints, p0.root, wCaps, true);

        for (uint32_t tick = 1; tick <= stillTicks; ++tick) {
            SimPose sA{p0.root, p0.skinJoints, p0.skinJoints, 0u, (tick - 1u) * dt};
            SimPose sB{p0.root, p0.skinJoints, p0.skinJoints, 0u, tick * dt};
            gpuSolver.prepareTick(dt, sA, sB, calm);
            auto cmd = runner.begin();
            gpuSolver.recordStep(cmd);
            gpuSolver.recordReadbackPositions(cmd, posReadback);
            runner.finish("cloth still");

            const auto* gPos = static_cast<const glm::vec4*>(posReadback.read());
            float tickMaxMm = 0.f;
            double tickSumMm = 0.0;
            uint32_t freeN = 0u;
            for (uint32_t i = 0; i < pCount; ++i) {
                const glm::vec3 cur(gPos[i]);
                if (cloth.particles[i].invMass > 0.f) {
                    const float dMm = glm::distance(cur, prevPos[i]) * 1000.f;
                    tickMaxMm = std::max(tickMaxMm, dMm);
                    tickSumMm += dMm;
                    ++freeN;
                }
                prevPos[i] = cur;
            }
            if (tick == 1u) firstTickMaxMm = tickMaxMm;
            if (tick > 120u) {
                maxDriftAfter2sMm = std::max(maxDriftAfter2sMm, tickMaxMm);
                meanDriftAfter2sMm = std::max(meanDriftAfter2sMm, static_cast<float>(tickSumMm / std::max(1u, freeN)));
            }
            const bool checkFull = (tick <= 12u || tick % 20u == 0u || tick == stillTicks);
            const auto fm = auditGpuTick(cloth, auditTopo, cfg, std::span(gPos, pCount), wCaps,
                                         {}, {}, p0.root, tick, auditState, checkFull);
            worst.maxWarpExt = std::max(worst.maxWarpExt, fm.maxWarpExt);
            worst.maxWeftExt = std::max(worst.maxWeftExt, fm.maxWeftExt);
            worst.maxNonContactExt = std::max(worst.maxNonContactExt, fm.maxNonContactExt);
            worst.maxConsecOver2 = std::max(worst.maxConsecOver2, fm.maxConsecOver2);
            worst.extViolations += fm.extViolations;
            if (fm.maxPanelExt > worst.maxPanelExt) { worst.maxPanelExt = fm.maxPanelExt; worst.worstPanelIdx = fm.worstPanelIdx; }
            if (fm.maxWarpComp > worst.maxWarpComp) { worst.maxWarpComp = fm.maxWarpComp; if (fm.maxWarpComp >= worst.maxWeftComp) { worst.worstCompTri = fm.worstCompTri; worst.worstCompTick = fm.worstCompTick; } }
            if (fm.maxWeftComp > worst.maxWeftComp) { worst.maxWeftComp = fm.maxWeftComp; if (fm.maxWeftComp >= worst.maxWarpComp) { worst.worstCompTri = fm.worstCompTri; worst.worstCompTick = fm.worstCompTick; } }
            worst.minAreaRatio = std::min(worst.minAreaRatio, fm.minAreaRatio);
            worst.simTurnovers += fm.simTurnovers;
            worst.maxCapPen = std::max(worst.maxCapPen, fm.maxCapPen);
            worst.nonFiniteCount += fm.nonFiniteCount;
            if (checkFull) {
                worst.minLayer1Over0 = std::min(worst.minLayer1Over0, fm.minLayer1Over0);
                worst.minLayer2Over1 = std::min(worst.minLayer2Over1, fm.minLayer2Over1);
                totalFlips += fm.flippedCreases;
            }
            if (tick == stillTicks) {
                endCreaseDeg = fm.maxCreaseDriftDeg;
                double sumSettle = 0.0;
                uint32_t cntFree = 0u;
                for (uint32_t i = 0; i < pCount; ++i) {
                    if (cloth.particles[i].invMass <= 0.f) continue;
                    const float sdMm = glm::distance(prevPos[i], restPos[i]) * 1000.f;
                    maxSettleDistMm = std::max(maxSettleDistMm, sdMm);
                    sumSettle += sdMm;
                    ++cntFree;
                }
                meanSettleDistMm = static_cast<float>(sumSettle / std::max(1u, cntFree));
            }
        }
        std::cout << std::setprecision(3)
                  << "  motion " << std::left << std::setw(16) << "still" << std::right
                  << " ext(W+/F+)=" << (worst.maxWarpExt * 100.f) << "%/" << (worst.maxWeftExt * 100.f) << "%"
                  << " panel=" << (worst.maxPanelExt * 100.f) << "%"
                  << " comp=" << (std::max(worst.maxWarpComp, worst.maxWeftComp) * 100.f) << "%(T" << worst.worstCompTri << "@t" << worst.worstCompTick << ")"
                  << " minArea=" << worst.minAreaRatio << "(turn=" << worst.simTurnovers << ")"
                  << " extViol=" << worst.extViolations
                  << " pen=" << (worst.maxCapPen * 1000.f) << "mm"
                  << " endCrease=" << endCreaseDeg << "deg(flips=" << totalFlips << ")"
                  << " L1/0=" << (worst.minLayer1Over0 * 1000.f) << "mm L2/1=" << (worst.minLayer2Over1 * 1000.f) << "mm"
                  << " first=" << firstTickMaxMm << "mm drift2-12s=" << std::setprecision(5) << maxDriftAfter2sMm
                  << "mm/t settle(max/mean)=" << std::setprecision(2) << maxSettleDistMm << "/" << meanSettleDistMm << "mm\n";
        motionReports["still"] = {
            {"ticks", stillTicks},
            {"max_warp_ext", worst.maxWarpExt},
            {"max_weft_ext", worst.maxWeftExt},
            {"max_panel_ext", worst.maxPanelExt},
            {"max_warp_comp", worst.maxWarpComp},
            {"max_weft_comp", worst.maxWeftComp},
            {"worst_comp_tri", worst.worstCompTri},
            {"worst_comp_tick", worst.worstCompTick},
            {"min_area_ratio", worst.minAreaRatio},
            {"sim_turnovers", worst.simTurnovers},
            {"ext_violations", worst.extViolations},
            {"max_capsule_pen_mm", worst.maxCapPen * 1000.f},
            {"end_max_crease_drift_deg", endCreaseDeg},
            {"total_flipped_creases", totalFlips},
            {"min_layer1_over_0_mm", worst.minLayer1Over0 * 1000.f},
            {"min_layer2_over_1_mm", worst.minLayer2Over1 * 1000.f},
            {"first_tick_mm", firstTickMaxMm},
            {"max_drift_2_12s_mm", maxDriftAfter2sMm},
            {"mean_drift_2_12s_mm", meanDriftAfter2sMm},
            {"max_settle_dist_mm", maxSettleDistMm},
            {"mean_settle_dist_mm", meanSettleDistMm},
            {"non_finite", worst.nonFiniteCount},
        };
    }

    const std::array<MotionSpec, 4> motions{{
        {MotionKind::runStartStop, "run_start_stop", 210u, false},
        {MotionKind::jumpLanding,  "jump_landing",   132u, false},
        {MotionKind::deepSquat,    "deep_squat",     168u, false},
        {MotionKind::gust,         "gust",           228u, true},
    }};

    const fs::path stripDir = opt.outDir / "strips";
    if (!shortValidateRun && !renderIndices.empty()) {
        fs::create_directories(stripDir);
    }

    for (const auto& ms : motions) {
        const uint32_t ticksToRun = shortValidateRun ? 8u : ms.totalTicks;
        MotionWind wind;
        wind.gust = ms.gustWind;

        PoseState pPrev = evalMotionPose(ms.kind, 0u);
        SimPose spInit{pPrev.root, pPrev.skinJoints, pPrev.skinJoints, 0u, 0.f};
        {
            auto cmd = runner.begin();
            gpuSolver.recordReset(cmd, spInit);
            runner.finish(std::string("cloth reset ") + ms.name);
        }

        FullMetrics worst{};
        worst.minLayer1Over0 = 1e9f;
        worst.minLayer2Over1 = 1e9f;
        worst.minAreaRatio = 1e9f;
        MotionAuditState auditState{};
        auditState.allowContactExemption = (ms.kind != MotionKind::gust); // Still & gust have NO exemption
        float endCreaseDriftDeg = 0.f;
        uint32_t totalFlippedCreases = 0u;
        uint32_t endFlippedCreases = 0u;
        float restDiffMaxPx = 0.f;

        const bool captureStrips = !shortValidateRun && !renderIndices.empty();
        constexpr uint32_t kCellW = 200u, kCellH = 260u;
        std::vector<SwFrame> frontCells, sideCells, frontDiffs, sideDiffs;
        SwFrame prevFront(kCellW, kCellH), prevSide(kCellW, kCellH);
        bool havePrevFrame = false;

        std::vector<WorldCapsule> wCaps;
        for (uint32_t tick = 0; tick <= ticksToRun; ++tick) {
            PoseState pCur = evalMotionPose(ms.kind, tick);
            if (tick > 0u) {
                SimPose sp0{pPrev.root, pPrev.skinJoints, pPrev.skinJoints, 0u, (tick - 1u) * dt};
                SimPose sp1{pCur.root, pCur.skinJoints, pCur.skinJoints, 0u, tick * dt};
                gpuSolver.prepareTick(dt, sp0, sp1, wind);
            }
            auto cmd = runner.begin();
            if (tick > 0u) gpuSolver.recordStep(cmd);
            gpuSolver.recordTransfer(cmd, makeXferTarget(pCur.root, 1.f, tick > 0u));
            gpuSolver.recordReadbackPositions(cmd, posReadback);
            VkBufferCopy vc{0u, 0u, vertBuf.bytes};
            vkCmdCopyBuffer(cmd, vertBuf.handle, vertReadback.handle, 1u, &vc);
            runner.finish(std::string("cloth motion ") + ms.name);

            evaluateColliders(cloth.colliders, pCur.skinJoints, pCur.root, wCaps, tick == 0u);
            const auto* gPos = static_cast<const glm::vec4*>(posReadback.read());
            const auto* gVerts = static_cast<const Vertex*>(vertReadback.read());

            const bool isLast = (tick == ticksToRun);
            const auto fm = auditGpuTick(cloth, auditTopo, cfg, std::span(gPos, pCount), wCaps,
                                         std::span(gVerts, rCount), renderIndices, pCur.root, tick, auditState, true);
            worst.maxWarpExt = std::max(worst.maxWarpExt, fm.maxWarpExt);
            worst.maxWeftExt = std::max(worst.maxWeftExt, fm.maxWeftExt);
            worst.maxNonContactExt = std::max(worst.maxNonContactExt, fm.maxNonContactExt);
            worst.maxContactExt = std::max(worst.maxContactExt, fm.maxContactExt);
            worst.maxConsecOver2 = std::max(worst.maxConsecOver2, fm.maxConsecOver2);
            worst.extViolations += fm.extViolations;
            if (fm.maxPanelExt > worst.maxPanelExt) { worst.maxPanelExt = fm.maxPanelExt; worst.worstPanelIdx = fm.worstPanelIdx; }
            if (fm.maxWarpComp > worst.maxWarpComp) { worst.maxWarpComp = fm.maxWarpComp; if (fm.maxWarpComp >= worst.maxWeftComp) { worst.worstCompTri = fm.worstCompTri; worst.worstCompTick = fm.worstCompTick; } }
            if (fm.maxWeftComp > worst.maxWeftComp) { worst.maxWeftComp = fm.maxWeftComp; if (fm.maxWeftComp >= worst.maxWarpComp) { worst.worstCompTri = fm.worstCompTri; worst.worstCompTick = fm.worstCompTick; } }
            worst.minAreaRatio = std::min(worst.minAreaRatio, fm.minAreaRatio);
            worst.simTurnovers += fm.simTurnovers;
            worst.maxCapPen = std::max(worst.maxCapPen, fm.maxCapPen);
            worst.maxThickRelErr = std::max(worst.maxThickRelErr, fm.maxThickRelErr);
            worst.invertedTris = std::max(worst.invertedTris, fm.invertedTris);
            worst.nonFiniteCount += fm.nonFiniteCount;
            worst.minLayer1Over0 = std::min(worst.minLayer1Over0, fm.minLayer1Over0);
            worst.minLayer2Over1 = std::min(worst.minLayer2Over1, fm.minLayer2Over1);
            totalFlippedCreases += fm.flippedCreases;
            if (isLast) {
                endCreaseDriftDeg = fm.maxCreaseDriftDeg;
                endFlippedCreases = fm.flippedCreases;
            }

            if (captureStrips) {
                SwFrame fFront(kCellW, kCellH), fSide(kCellW, kCellH);
                renderSceneFrame(fFront, pCur.root, std::span(gVerts, rCount), renderIndices, wCaps, false);
                renderSceneFrame(fSide, pCur.root, std::span(gVerts, rCount), renderIndices, wCaps, true);

                if (tick % 2u == 0u) {
                    SwFrame dFront(kCellW, kCellH), dSide(kCellW, kCellH);
                    dFront.clear(0u, 0u, 0u);
                    dSide.clear(0u, 0u, 0u);
                    if (havePrevFrame) {
                        for (size_t i = 0; i < size_t(kCellW) * kCellH * 4u; i += 4u) {
                            for (size_t ch = 0; ch < 3u; ++ch) {
                                const int df = std::abs(int(fFront.rgba[i + ch]) - int(prevFront.rgba[i + ch]));
                                const int ds = std::abs(int(fSide.rgba[i + ch]) - int(prevSide.rgba[i + ch]));
                                dFront.rgba[i + ch] = static_cast<uint8_t>(std::min(255, df * 8));
                                dSide.rgba[i + ch] = static_cast<uint8_t>(std::min(255, ds * 8));
                                if (tick >= ticksToRun - 6u) {
                                    restDiffMaxPx = std::max(restDiffMaxPx, static_cast<float>(std::max(df, ds)));
                                }
                            }
                            dFront.rgba[i + 3u] = 255u;
                            dSide.rgba[i + 3u] = 255u;
                        }
                    }
                    std::ostringstream lbl;
                    lbl << 'F' << std::setw(3) << std::setfill('0') << tick;
                    SwFrame fFrontLab = fFront, fSideLab = fSide;
                    stampLabel(fFrontLab, 4u, 4u, lbl.str());
                    stampLabel(fSideLab, 4u, 4u, lbl.str());
                    stampLabel(dFront, 4u, 4u, lbl.str());
                    stampLabel(dSide, 4u, 4u, lbl.str());
                    frontCells.push_back(std::move(fFrontLab));
                    sideCells.push_back(std::move(fSideLab));
                    frontDiffs.push_back(std::move(dFront));
                    sideDiffs.push_back(std::move(dSide));
                }
                prevFront = std::move(fFront);
                prevSide = std::move(fSide);
                havePrevFrame = true;
            }
            pPrev = std::move(pCur);
        }

        if (captureStrips) {
            constexpr uint32_t kCols = 12u;
            saveContactSheet(stripDir / (std::string(ms.name) + "_front.png"), frontCells, kCols);
            saveContactSheet(stripDir / (std::string(ms.name) + "_front_diff8x.png"), frontDiffs, kCols);
            saveContactSheet(stripDir / (std::string(ms.name) + "_side.png"), sideCells, kCols);
            saveContactSheet(stripDir / (std::string(ms.name) + "_side_diff8x.png"), sideDiffs, kCols);
        }

        std::cout << std::setprecision(3)
                  << "  motion " << std::left << std::setw(16) << ms.name << std::right
                  << " ext(W+/F+)=" << (worst.maxWarpExt * 100.f) << "%/" << (worst.maxWeftExt * 100.f) << "%"
                  << " nonC=" << (worst.maxNonContactExt * 100.f) << "%"
                  << " C=" << (worst.maxContactExt * 100.f) << "%(run=" << worst.maxConsecOver2 << ",viol=" << worst.extViolations << ")"
                  << " panel=" << (worst.maxPanelExt * 100.f) << "%"
                  << " comp=" << (std::max(worst.maxWarpComp, worst.maxWeftComp) * 100.f) << "%(T" << worst.worstCompTri << "@t" << worst.worstCompTick << ")"
                  << " minArea=" << worst.minAreaRatio << "(turn=" << worst.simTurnovers << ")"
                  << " pen=" << (worst.maxCapPen * 1000.f) << "mm"
                  << " endCrease=" << endCreaseDriftDeg << "deg(flips=" << totalFlippedCreases << ",end=" << endFlippedCreases << ")"
                  << " L1/0=" << (worst.minLayer1Over0 * 1000.f) << "mm"
                  << " L2/1=" << (worst.minLayer2Over1 * 1000.f) << "mm"
                  << " thickErr=" << (worst.maxThickRelErr * 100.f) << "%"
                  << " invTri=" << worst.invertedTris
                  << " nans=" << worst.nonFiniteCount << "\n";

        motionReports[ms.name] = {
            {"ticks", ticksToRun},
            {"max_warp_ext", worst.maxWarpExt},
            {"max_weft_ext", worst.maxWeftExt},
            {"max_non_contact_ext", worst.maxNonContactExt},
            {"max_contact_ext", worst.maxContactExt},
            {"max_consec_over_2pct", worst.maxConsecOver2},
            {"ext_violations", worst.extViolations},
            {"max_panel_ext", worst.maxPanelExt},
            {"worst_panel_idx", worst.worstPanelIdx},
            {"max_warp_comp", worst.maxWarpComp},
            {"max_weft_comp", worst.maxWeftComp},
            {"worst_comp_tri", worst.worstCompTri},
            {"worst_comp_tick", worst.worstCompTick},
            {"min_area_ratio", worst.minAreaRatio},
            {"sim_turnovers", worst.simTurnovers},
            {"max_capsule_pen_mm", worst.maxCapPen * 1000.f},
            {"end_max_crease_drift_deg", endCreaseDriftDeg},
            {"total_flipped_creases", totalFlippedCreases},
            {"end_flipped_creases", endFlippedCreases},
            {"min_layer1_over_0_mm", worst.minLayer1Over0 * 1000.f},
            {"min_layer2_over_1_mm", worst.minLayer2Over1 * 1000.f},
            {"max_thickness_rel_err", worst.maxThickRelErr},
            {"inverted_render_tris", worst.invertedTris},
            {"non_finite", worst.nonFiniteCount},
            {"rest_tail_max_diff_px", restDiffMaxPx},
        };
    }

    // =========================================================================
    // 4. Clean-Card Per-Stage GPU Timing Breakdown (full outfit during active sprint!)
    // =========================================================================
    const uint32_t substeps = std::max(1u, cfg.substeps);
    const uint32_t totalQueries = 2u + substeps * 9u + 3u;
    TimerPool timers(gpu, totalQueries);

    std::vector<double> tSetup, tPredict, tPreCol, tPdRhs, tPdFactor, tHinge, tExtLim, tProxy, tPostCol, tInteg, tXferPos, tNormals, tTotal;
    {
        MotionWind wind;
        PoseState pPrev = evalMotionPose(MotionKind::runStartStop, 18u);
        SimPose spInit{pPrev.root, pPrev.skinJoints, pPrev.skinJoints, 0u, 18u * dt};
        {
            auto cmd = runner.begin();
            gpuSolver.recordReset(cmd, spInit);
            runner.finish("cloth timing reset");
        }

        const uint32_t totalFrames = opt.warmup + opt.frames;
        for (uint32_t f = 0; f < totalFrames; ++f) {
            const uint32_t tk = 18u + ((f + 1u) % 120u); // Active sprint cycle so collisions & layering work hard!
            PoseState pCur = evalMotionPose(MotionKind::runStartStop, tk);
            SimPose sp0{pPrev.root, pPrev.skinJoints, pPrev.skinJoints, 0u, f * dt};
            SimPose sp1{pCur.root, pCur.skinJoints, pCur.skinJoints, 0u, (f + 1u) * dt};
            gpuSolver.prepareTick(dt, sp0, sp1, wind);

            auto cmd = runner.begin();
            timers.reset(cmd);
            ClothGpuTimers gt{timers.pool, 0u, &timers.writtenMask};
            gpuSolver.recordStep(cmd, &gt);
            gpuSolver.recordTransfer(cmd, makeXferTarget(pCur.root, 1.f, f > 0u), &gt);
            runner.finish("cloth timing frame");

            if (f >= opt.warmup) {
                auto ts = timers.read(totalQueries, "cloth timing");
                double dSetup = timers.deltaMs(ts, 0u, 1u);
                double dPred = 0.0, dPreC = 0.0, dPdR = 0.0, dPdF = 0.0, dHng = 0.0, dExt = 0.0, dPrx = 0.0, dPostC = 0.0, dInt = 0.0;
                uint32_t base = 1u;
                for (uint32_t s = 0; s < substeps; ++s) {
                    dPred  += timers.deltaMs(ts, base + 0u, base + 1u);
                    dPreC  += timers.deltaMs(ts, base + 1u, base + 2u);
                    dPdR   += timers.deltaMs(ts, base + 2u, base + 3u);
                    dPdF   += timers.deltaMs(ts, base + 3u, base + 4u);
                    dHng   += timers.deltaMs(ts, base + 4u, base + 5u);
                    dExt   += timers.deltaMs(ts, base + 5u, base + 6u);
                    dPrx   += timers.deltaMs(ts, base + 6u, base + 7u);
                    dPostC += timers.deltaMs(ts, base + 7u, base + 8u);
                    dInt   += timers.deltaMs(ts, base + 8u, base + 9u);
                    base += 9u;
                }
                const uint32_t xBase = 2u + substeps * 9u;
                const double dXfP = timers.deltaMs(ts, xBase + 0u, xBase + 1u);
                const double dNrm = timers.deltaMs(ts, xBase + 1u, xBase + 2u);
                const double dTot = timers.deltaMs(ts, 0u, xBase + 2u);

                tSetup.push_back(dSetup);
                tPredict.push_back(dPred);
                tPreCol.push_back(dPreC);
                tPdRhs.push_back(dPdR);
                tPdFactor.push_back(dPdF);
                tHinge.push_back(dHng);
                tExtLim.push_back(dExt);
                tProxy.push_back(dPrx);
                tPostCol.push_back(dPostC);
                tInteg.push_back(dInt);
                tXferPos.push_back(dXfP);
                tNormals.push_back(dNrm);
                tTotal.push_back(dTot);
            }
            pPrev = std::move(pCur);
        }
    }

    auto sSetup = summarize(tSetup);
    auto sPred = summarize(tPredict);
    auto sPreC = summarize(tPreCol);
    auto sPdR = summarize(tPdRhs);
    auto sPdF = summarize(tPdFactor);
    auto sHng = summarize(tHinge);
    auto sExt = summarize(tExtLim);
    auto sPrx = summarize(tProxy);
    auto sPostC = summarize(tPostCol);
    auto sInt = summarize(tInteg);
    auto sXfP = summarize(tXferPos);
    auto sNrm = summarize(tNormals);
    auto sTot = summarize(tTotal);

    std::cout << "\n--- Production Cloth GPU Stage Breakdown (" << pCount << "p, " << rCount << " rv, "
              << substeps << " substeps, global PD + " << cfg.extensionLimitSweeps << "x ext-limit) ---\n";
    printRow("  1. tick_setup (skin + fault)", sSetup);
    printRow("  2. predict (gravity + wind)", sPred);
    printRow("  3. pre_collide (swept caps)", sPreC);
    printRow("  4. pd_tri_rhs (local + CSR)", sPdR);
    printRow("  5. pd_factor (5-pass block)", sPdF);
    printRow("  6. hinges (fused colored GS)", sHng);
    printRow("  7. ext_limit (1-sided fused)", sExt);
    printRow("  8. proxy_layers (L1+L2)", sPrx);
    printRow("  9. post_collide (swept+teth)", sPostC);
    printRow(" 10. integrate (vel+fault)", sInt);
    printRow(" 11. transfer_pos (pair+hem)", sXfP);
    printRow(" 12. normals_tangents (CSR)", sNrm);
    printRow(" TOTAL cloth solve + transfer", sTot);

    return {
        {"particles", pCount},
        {"sim_triangles", cloth.triangles.size()},
        {"hinges", cloth.hinges.size()},
        {"render_verts", rCount},
        {"render_triangles", renderIndices.size() / 3u},
        {"proxy_contacts", cloth.proxyContacts.size()},
        {"solver_vram_bytes", solverVramBytes},
        {"render_dst_vram_bytes", renderBufBytes},
        {"total_vram_bytes", totalClothVramBytes},
        {"parity_30ticks", {
            {"max_sim_mm", maxParityMm},
            {"worst_tick", worstParityTick},
            {"worst_vert", worstParityVert},
            {"mean_sim_mm", meanParityMm},
            {"max_render_mm", maxRenderParityMm},
        }},
        {"gpu_poison", {
            {"non_finite_written", gpuPoisonNonFinite},
            {"next_tick_reset_max_err_mm", gpuPoisonResetMaxErrMm},
        }},
        {"motions", motionReports},
        {"timings", {
            {"tick_setup", statsJson(sSetup)},
            {"predict", statsJson(sPred)},
            {"pre_collide", statsJson(sPreC)},
            {"pd_tri_rhs", statsJson(sPdR)},
            {"pd_factor", statsJson(sPdF)},
            {"hinge", statsJson(sHng)},
            {"ext_limit", statsJson(sExt)},
            {"proxy_layers", statsJson(sPrx)},
            {"post_collide", statsJson(sPostC)},
            {"integrate", statsJson(sInt)},
            {"transfer_pos", statsJson(sXfP)},
            {"normals_tangents", statsJson(sNrm)},
            {"total", statsJson(sTot)},
        }},
    };
}

} // namespace bench
