#pragma once
// Deterministic travelling wind field shared by C++ (simulation/tests) and HLSL (GPU deformation).
// Units: metres, +Y up, simulation seconds wrapped modulo 100 s (6,000 ticks at 60 Hz).
#ifdef __cplusplus
#include <glm/glm.hpp>
#include <algorithm>
#include <cmath>
namespace tatara {
using float2 = glm::vec2;
using float3 = glm::vec3;
using float4 = glm::vec4;
#endif

// 64-byte uniform layout matching HLSL constant buffer packing.
struct WindField {
    float4 directionStrength; // xyz: unit horizontal direction d, w: strength S in [0, 1]
    float4 originTime;        // xyz: world origin O, w: wrapped seconds in [0, 100)
    float4 gustPhase;         // x: gTime, y: hTime, z: treeQTime, w: treeRTime (turns in [0, 1))
    float4 clothPhase;        // x: clothQTime, y: clothRTime, z: reserved, w: reserved
};

#ifdef __cplusplus
inline float windWrap(float turns) {
    return turns - std::floor(turns);
}
inline float windSin(float turns) {
    return std::sin(6.283185307179586f * windWrap(turns));
}
inline float windCos(float turns) {
    return std::cos(6.283185307179586f * windWrap(turns));
}

inline WindField makeWindField(glm::vec3 direction, float strength, glm::vec3 origin, double seconds) {
    glm::vec2 h{direction.x, direction.z};
    const float len = glm::length(h);
    const glm::vec3 d = len > 1e-6f ? glm::vec3(h.x / len, 0.f, h.y / len) : glm::vec3(0.8f, 0.f, 0.6f);
    const float s = std::isfinite(strength) ? std::clamp(strength, 0.f, 1.f) : 0.f;
    // All component frequencies are integral hundredths of a hertz -> exact 100 s period.
    double t = std::isfinite(seconds) ? std::fmod(seconds, 100.0) : 0.0;
    if (t < 0.0) t += 100.0;
    auto wrapTurns = [](double turns) {
        double w = std::fmod(turns, 1.0);
        if (w < 0.0) w += 1.0;
        return static_cast<float>(w);
    };
    WindField out{};
    out.directionStrength = {d.x, 0.f, d.z, s};
    out.originTime = {origin.x, origin.y, origin.z, static_cast<float>(t)};
    out.gustPhase = {wrapTurns(-0.10 * t), wrapTurns(-0.16 * t + 0.37),
                     wrapTurns(0.32 * t), wrapTurns(2.30 * t)};
    out.clothPhase = {wrapTurns(0.42 * t), wrapTurns(0.94 * t), 0.f, 0.f};
    return out;
}
#else
float windWrap(float turns) {
    return turns - floor(turns);
}
float windSin(float turns) {
    return sin(6.283185307179586 * windWrap(turns));
}
float windCos(float turns) {
    return cos(6.283185307179586 * windWrap(turns));
}
#endif

// Unit-scaled gust vector U in xyz and positive gust amplitude A in w.
// Wind velocity in metres/second is 4 * U (advecting at 4 m/s along d).
inline float4 windGust(WindField w, float3 worldPos) {
    const float S = w.directionStrength.w;
    if (S <= 0.f) return float4(0.f, 0.f, 0.f, 0.f);
    const float3 d = float3(w.directionStrength.x, 0.f, w.directionStrength.z);
    const float3 c = float3(-d.z, 0.f, d.x);
    const float3 rel = worldPos - float3(w.originTime.x, w.originTime.y, w.originTime.z);
    const float x = rel.x * d.x + rel.z * d.z;
    const float z = rel.x * c.x + rel.z * c.z;
    const float g = x * 0.025f + w.gustPhase.x;
    const float h = (0.8f * x + 0.6f * z) * 0.05f + w.gustPhase.y;
    const float A = S * (0.65f + 0.24f * windSin(g) + 0.11f * windSin(h));
    const float H = S * (0.12f * windCos(h));
    const float3 U = d * A + c * H;
    return float4(U.x, U.y, U.z, A);
}

inline float3 windVelocity(WindField w, float3 worldPos) {
    const float4 u = windGust(w, worldPos);
    return float3(u.x, u.y, u.z) * 4.f;
}

// World-space displacement for cedar boughs and needle sprays.
// b is the preconditioned weight in [0, 1] (0 on pinned trunks); phi is branch phase in [0, 1);
// attenuation is placement distance fade in [0, 1]; flutterVis fades high-frequency needle flutter by pixel footprint.
inline float3 windTreeDisplacement(WindField w, float3 worldRest, float b, float phi,
                                   float attenuation, float flutterVis) {
    const float S = w.directionStrength.w;
    if (S <= 0.f || b <= 0.f || attenuation <= 0.f) return float3(0.f, 0.f, 0.f);
    const float3 d = float3(w.directionStrength.x, 0.f, w.directionStrength.z);
    const float3 c = float3(-d.z, 0.f, d.x);
    const float3 rel = worldRest - float3(w.originTime.x, w.originTime.y, w.originTime.z);
    const float x = rel.x * d.x + rel.z * d.z;
    const float z = rel.x * c.x + rel.z * c.z;
    const float g = x * 0.025f + w.gustPhase.x;
    const float h = (0.8f * x + 0.6f * z) * 0.05f + w.gustPhase.y;
    const float A = S * (0.65f + 0.24f * windSin(g) + 0.11f * windSin(h));
    const float H = S * (0.12f * windCos(h));
    const float3 U = d * A + c * H;
    const float q = w.gustPhase.z - 0.08f * x + phi;
    const float r = w.gustPhase.w - 0.575f * x + 0.11f * z + 2.f * phi;
    const float3 sway = U * 0.100f + (d * (0.055f * windSin(q)) + c * (0.018f * windCos(q))) * A;
    const float3 flutter = c * (0.005f * A * windSin(r) * flutterVis);
    return (sway * b + flutter * (b * b)) * attenuation;
}

// World-space displacement for hanging cloth tuned as a gentle sway and ripple about a straight vertical hang.
// Top attachment (weight == 0) remains strictly pinned; hem swings gently with travelling gusts.
inline float3 windClothDisplacement(WindField w, float3 worldRest, float weight, float phi,
                                    float attenuation) {
    const float S = w.directionStrength.w;
    if (S <= 0.f || weight <= 0.f || attenuation <= 0.f) return float3(0.f, 0.f, 0.f);
    const float3 d = float3(w.directionStrength.x, 0.f, w.directionStrength.z);
    const float3 c = float3(-d.z, 0.f, d.x);
    const float3 rel = worldRest - float3(w.originTime.x, w.originTime.y, w.originTime.z);
    const float x = rel.x * d.x + rel.z * d.z;
    const float z = rel.x * c.x + rel.z * c.z;
    const float g = x * 0.025f + w.gustPhase.x;
    const float h = (0.8f * x + 0.6f * z) * 0.05f + w.gustPhase.y;
    const float A = S * (0.65f + 0.24f * windSin(g) + 0.11f * windSin(h));
    const float H = S * (0.12f * windCos(h));
    const float3 U = d * A + c * H;
    const float q = w.clothPhase.x - 0.105f * x + phi - 0.45f * weight;
    const float r = w.clothPhase.y - 0.235f * x + phi - 0.70f * weight;
    const float cq = windCos(q);
    const float3 sway = U * 0.035f
                      + d * (0.032f * A * windSin(q))
                      + c * (A * (0.018f * cq + 0.010f * windSin(r)))
                      + float3(0.f, 0.008f * A * (1.f - cq), 0.f);
    return sway * (weight * attenuation);
}

// Analytical upper bound on world-space vertex sway speed (metres/second) at unit
// weight and fade, derived from the amplitudes and angular frequencies above:
//   |dA/dt| <= 2*pi*(0.24*0.10 + 0.11*0.16)*S = 0.2614*S, |dH/dt| <= 2*pi*0.12*0.16*S = 0.1206*S.
//   Tree sway + flutter peak: <= 0.160*S m/s (measured dense peak ~0.120 sway, ~0.146 with flutter).
//   Cloth sway peak:          <= 0.158*S m/s.
inline float windMaxSpeed(WindField w, bool isCloth) {
    const float S = w.directionStrength.w;
    if (S <= 0.f) return 0.f;
    return (isCloth ? 0.158f : 0.160f) * S;
}

#ifdef __cplusplus
inline float windMaxF(float a, float b) { return std::max(a, b); }
inline float windClampF(float x, float lo, float hi) { return std::clamp(x, lo, hi); }
#else
float windMaxF(float a, float b) { return max(a, b); }
float windClampF(float x, float lo, float hi) { return clamp(x, lo, hi); }
#endif

// Effective EMA length N for a slow wind-deformed caster so the EMA lag
// (N - 1) * step stays within ~35% of the physical penumbra width 2 * d * tan(sunRadius).
// Capped at 16 (one complete 4x4 stratified sun-disk cycle; ~31 effective EMA samples)
// so wide foliage penumbras average cleanly without lagging behind gust cycles.
inline float windHistoryLimit(float dWind, float tanRho, float dirtyStep) {
    const float penumbra = 2.f * windMaxF(dWind, 0.f) * tanRho;
    const float lagFrames = 0.35f * penumbra / windMaxF(dirtyStep, 1e-5f);
    return windClampF(1.f + lagFrames, 4.f, 16.f);
}

#ifdef __cplusplus
} // namespace tatara
#endif
