#pragma once

struct ShadowState {
    float4 previousSun;    // xyz = previous sun direction, w = angular delta (radians)
    float4 projInfo;       // x = fx (px/rad), y = fy (px/rad), z = tan(sunRadius), w = unused
    float4 prevSizeJitter; // xy = previous render dimensions, zw = previous jitter (px)
    uint4 flags;           // x = dirtyBoxCount, y = sunMoved, z = scaleChanged, w = unused
};

struct ShadowCasterBox {
    float4 minPos; // xyz = world AABB min, w = bounding radius
    float4 maxPos; // xyz = world AABB max, w = <=0 fast dirty, >0 slow wind speed bound (m/frame)
};

[[vk::binding(58)]] ConstantBuffer<ShadowState> shadowState;
[[vk::binding(59)]] StructuredBuffer<ShadowCasterBox> shadowDirtyBoxes;

static const float shadowNearZ = 0.045;
static const float shadowMaxHalf = 60000.0;
static const float shadowContactMeters = 0.1;

bool isFiniteF(float x) {
    return isfinite(x);
}

float linearViewZ(float depth) {
    return (isFiniteF(depth) && depth > 1e-7) ? (shadowNearZ / depth) : 0.0;
}

uint pcgShadowHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

uint packShadowRaw(float vis, float hitDist) {
    float v = isFiniteF(vis) ? saturate(vis) : 1.0;
    float d = isFiniteF(hitDist) ? clamp(hitDist, 0.0, shadowMaxHalf) : 0.0;
    return (f32tof16(v) & 0xffffu) | (f32tof16(d) << 16u);
}

float2 unpackShadowRaw(uint packed) {
    float v = f16tof32(packed & 0xffffu);
    float d = f16tof32(packed >> 16u);
    if (!isFiniteF(v)) v = 1.0;
    if (!isFiniteF(d)) d = 0.0;
    return float2(saturate(v), clamp(d, 0.0, shadowMaxHalf));
}

// Encode a continuous moving-shadow TAA transition strength cut in (0, 1]
// into shadowHistory.z in (-1, -0.125], and a single-frame hard-edge clean flip
// at z = -0.0625. Normal moving history uses z <= -1, and stationary trusted
// history uses z >= 1.
bool isHardShadowCut(float n) {
    return isFiniteF(n) && n < 0.0 && n > -0.10;
}

float decodeShadowCut(float n) {
    return (isFiniteF(n) && n < 0.0 && n > -1.0) ? saturate((1.0 + n) * (1.0 / 0.875)) : 0.0;
}

float encodeShadowCutN(float cut) {
    return cut > 0.01 ? (-1.0 + 0.875 * saturate(cut)) : -1.0;
}

float decayShadowCut(float prevCut) {
    return prevCut > 0.93 ? 0.875 : (prevCut > 0.60 ? 0.4375 : 0.0);
}

// Pack filtered sun visibility s in [0, 1] and 16-level cut strength into R32F.
// cut == 0 stores s directly; cut > 0 stores -(2*k + s) for integer k in 1..16;
// hardCut (single-frame hard-edge clean flip) uses k = 17.
float packShadowOut(float s, float cut, bool hardCut = false) {
    float vis = isFiniteF(s) ? saturate(s) : 1.0;
    if (hardCut) return -(34.0 + vis);
    float k = round(saturate(cut) * 16.0);
    return k >= 1.0 ? -(2.0 * k + vis) : vis;
}

struct ShadowGuide {
    bool valid;
    float z;
    float3 normal;
    bool skinned;
    bool unreliable;
};

uint packOct7(float3 n) {
    float3 unit = safeNormalize(n, float3(0, 1, 0));
    float l1 = abs(unit.x) + abs(unit.y) + abs(unit.z);
    float3 p = l1 > 1e-8 ? unit / l1 : float3(0, 1, 0);
    float2 oct = p.z >= 0 ? p.xy : (1.0 - abs(p.yx)) * select(p.xy >= 0, 1.0, -1.0);
    uint u = uint(round(saturate(oct.x * 0.5 + 0.5) * 127.0));
    uint v = uint(round(saturate(oct.y * 0.5 + 0.5) * 127.0));
    return (u & 127u) | ((v & 127u) << 7u);
}

float3 unpackOct7(uint bits) {
    float2 oct = float2(bits & 127u, (bits >> 7u) & 127u) * (2.0 / 127.0) - 1.0;
    float3 n = float3(oct.x, oct.y, 1.0 - abs(oct.x) - abs(oct.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0, -t, t);
    return safeNormalize(n, float3(0, 1, 0));
}

// 16-bit log view depth (0 = invalid/sky, 1..65535 = 0.045 m .. 94.37 km),
// 7+7-bit octahedral geometric normal, skinned bit, unreliable-geometry bit.
uint packShadowGuide(float z, float3 normal, bool skinned, bool unreliable) {
    if (!isFiniteF(z) || z <= 0.0) return 0u;
    float t = saturate(log2(max(z, shadowNearZ) / shadowNearZ) / 21.0);
    uint q = 1u + uint(round(t * 65534.0));
    uint oct = packOct7(normal);
    return (q & 0xffffu) | (oct << 16u) | (skinned ? (1u << 30u) : 0u) | (unreliable ? (1u << 31u) : 0u);
}

ShadowGuide unpackShadowGuide(uint packed) {
    ShadowGuide g;
    uint q = packed & 0xffffu;
    g.valid = q != 0u;
    g.z = g.valid ? shadowNearZ * exp2(21.0 * float(q - 1u) / 65534.0) : 0.0;
    g.normal = g.valid ? unpackOct7((packed >> 16u) & 0x3fffu) : float3(0, 1, 0);
    g.skinned = (packed & (1u << 30u)) != 0u;
    g.unreliable = (packed & (1u << 31u)) != 0u;
    return g;
}

float3 relWorldPointFromZ(int2 pixel, float z) {
    return z * worldRay((float2(pixel) + 0.5) * frame.size.zw);
}

float3 worldPointFromZ(int2 pixel, float z) {
    return frame.eyeHours.xyz + relWorldPointFromZ(pixel, z);
}

// Deterministic 64-frame nested stratified sequence aligned to four 16-frame
// G-buffer jitter cycles: one sample per 4x4 stratum per 16 frames, one per
// 8x8 stratum per 64 frames, quad-scrambled across opposite disk quadrants.
float2 sunSampleUV(uint2 pixel, uint frameNumber) {
    static const uint perm16[16] = {
        0u, 10u, 5u, 15u, 2u, 8u, 7u, 13u,
        1u, 11u, 4u, 14u, 3u, 9u, 6u, 12u
    };
    uint f = frameNumber & 63u;
    uint a = f & 15u;
    uint b = f >> 4u;
    uint2 B = uint2(b & 1u, b >> 1u);
    uint2 quad = pixel >> 1u;
    uint qh = pcgShadowHash(quad.x * 1973u + quad.y * 9277u + 1337u);
    uint k = perm16[(a + (qh & 15u)) & 15u];
    uint2 h = uint2(k & 3u, k >> 2u);
    uint2 C = 2u * ((h + 2u * B) & 3u) + B;
    uint2 quadFlip = uint2(pixel.x & 1u, pixel.y & 1u) << 2u;
    uint2 S = uint2((qh >> 4u) & 7u, (qh >> 7u) & 7u) ^ quadFlip;
    uint sh = pcgShadowHash(pixel.x * 374761393u + pixel.y * 668265263u + f * 2246822519u);
    float2 xi = float2(sh & 0xffffu, sh >> 16u) * (1.0 / 65536.0);
    return (float2(C ^ S) + xi) * (1.0 / 8.0);
}

// Shirley-Chiu area-preserving concentric square-to-disk mapping.
float3 concentricDisk(float3 n, float2 u) {
    float2 o = 2.0 * u - 1.0;
    if (o.x == 0.0 && o.y == 0.0) return float3(0, 0, 0);
    float r, phi;
    if (abs(o.x) > abs(o.y)) {
        r = o.x;
        phi = (PI * 0.25) * (o.y / o.x);
    } else {
        r = o.y;
        phi = (PI * 0.5) - (PI * 0.25) * (o.x / o.y);
    }
    float sine, cosine;
    sincos(phi, sine, cosine);
    float3 x = safeNormalize(cross(abs(n.y) > 0.99 ? float3(0, 0, 1) : float3(0, 1, 0), n), float3(1, 0, 0));
    float3 y = cross(n, x);
    return r * (x * cosine + y * sine);
}

float3 sunSampleDirection(uint2 pixel, uint frameNumber) {
    float3 l = frame.sun.xyz;
    float3 delta = frame.skyLight.w * concentricDisk(l, sunSampleUV(pixel, frameNumber));
    return safeNormalize(l + delta, l);
}

float geometricEdgeWeightFast(float zA, float3 nA, float3 pA, bool unA,
                              float zB, float3 nB, float3 pB, bool unB) {
    float3 delta = pB - pA;
    float dist = length(delta);
    float h = max(zA, zB) / max(1.0, min(shadowState.projInfo.x, shadowState.projInfo.y));
    float tau = 0.30 * h + 0.035 * dist + 1.12e-4 * (zA + zB);
    float planeErr = max(abs(dot(nA, delta)), abs(dot(nB, delta)));
    float wp = 1.0 - smoothstep(tau, 2.0 * tau, planeErr);
    float nd = dot(nA, nB);
    // cos(35 deg) = 0.81915, cos(12 deg) = 0.97815
    float wn = smoothstep(0.81915, 0.97815, nd);
    if (unA || unB) wn = max(wn, 0.25 * smoothstep(0.5, 0.9, nd));
    return wp * wn;
}

float geometricEdgeWeight(ShadowGuide a, float3 pa, ShadowGuide b, float3 pb) {
    if (!a.valid || !b.valid || a.skinned != b.skinned) return 0.0;
    return geometricEdgeWeightFast(a.z, a.normal, pa, a.unreliable, b.z, b.normal, pb, b.unreliable);
}

// Returns (dirtyStep, dMatch) for the highest-priority dirty box whose sun-ray
// interval [tEnter, tExit] brackets dA or dB. Boxes are uploaded sorted with
// fast casters (maxPos.w <= 0) first and slow wind casters in descending order
// of speed bound, so the first bracketing hit is guaranteed worst-case and we
// can exit the loop immediately:
//   dirtyStep == 0.0   : static / not dirty (eligible to freeze at n = 64)
//   dirtyStep in (0,1) : slow wind-deformed caster (world-space metres/frame bound)
//   dirtyStep >= 1.0   : fast skinned or rigidly moving caster (immediate response)
//   dMatch             : blocker distance of the matching caster (metres)
float2 receiverDirtyStepAtDistances(float3 p, float3 l, float tanRho, float dA, float dB) {
    uint count = shadowState.flags.x;
    if (count == 0u || (dA <= 0.0 && dB <= 0.0)) return float2(0.0, 0.0);
    float dMax = max(dA, dB);
    float dMin = (dA > 0.0 && dB > 0.0) ? min(dA, dB) : dMax;
    float3 invL = rcp(select(abs(l) > 1e-6, l, float3(1e-6, 1e-6, 1e-6)));
    [loop] for (uint i = 0u; i < count; ++i) {
        ShadowCasterBox box = shadowDirtyBoxes[i];
        float3 center = 0.5 * (box.minPos.xyz + box.maxPos.xyz);
        float radius = box.minPos.w;
        float tCenter = dot(center - p, l);
        float tFar = tCenter + radius;
        if (tFar < -0.05) continue;
        float pad = max(0.0, tFar) * tanRho + 0.05;
        float rBound = radius + 1.74 * pad + 0.35;
        if (tCenter + rBound < dMin || tCenter - rBound > dMax) continue;
        float3 emin = box.minPos.xyz - pad;
        float3 emax = box.maxPos.xyz + pad;
        float3 t0 = (emin - p) * invL;
        float3 t1 = (emax - p) * invL;
        float3 tmin = min(t0, t1);
        float3 tmax = max(t0, t1);
        float tEnter = max(max(tmin.x, tmin.y), max(tmin.z, 0.0));
        float tExit = min(min(tmax.x, tmax.y), tmax.z);
        if (tEnter <= tExit) {
            float lo = max(0.0, tEnter - 0.35);
            float hi = tExit + 0.35;
            bool hitA = dA > 0.0 && dA >= lo && dA <= hi;
            bool hitB = dB > 0.0 && dB >= lo && dB <= hi;
            if (hitA || hitB) {
                float step = box.maxPos.w;
                return float2(step <= 0.0 ? 1.0 : step, hitA ? dA : dB);
            }
        }
    }
    return float2(0.0, 0.0);
}

// Effective EMA length N for a slow wind-deformed caster so the EMA lag
// (N - 1) * step stays within ~35% of the physical penumbra width 2 * d * tan(sunRadius).
// Capped at 16 (one complete 4x4 stratified sun-disk cycle; ~31 effective EMA samples)
// so wide foliage penumbras average cleanly without lagging behind gust cycles.
float windHistoryLimit(float dWind, float tanRho, float dirtyStep) {
    float penumbra = 2.0 * max(dWind, 0.0) * tanRho;
    float lagFrames = 0.35 * penumbra / max(dirtyStep, 1e-5);
    return clamp(1.0 + lagFrames, 4.0, 16.0);
}
