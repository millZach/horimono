#pragma once
// Shared Christensen-Burley separable diffusion and dual-lobe GGX helpers for skin.
#ifdef TATARA_COOKED
[[vk::binding(39)]] StructuredBuffer<float4> skinLut;
[[vk::binding(41)]] Texture2D<float4> skinDMap;
[[vk::binding(43)]] Texture2D<float4> skinXMap;
[[vk::binding(45)]] Texture2D<float4> skinSharpMap;

static const uint SKIN_GGX_BASE = 514u;
static const uint SKIN_EBAR_BASE = 514u + 4096u;
static const uint SKIN_WIDE_BASE = 514u + 4096u + 64u;

float3 skinBurleyD(int profile) {
    if (profile == Profile::skinFine) return float3(0.000750, 0.000216, 0.000093);
    if (profile == Profile::skin) return float3(0.001235, 0.000354, 0.000146);
    return float3(0.000560, 0.000560, 0.000560); // eyeGlobe sclera
}

float skinScatterWeight(int profile) {
    if (profile == Profile::skinFine) return 0.127;
    if (profile == Profile::skin) return 0.245;
    return 0.072; // eyeGlobe sclera
}

float3 skinSmoothNormalAt(int2 q, int profile) {
    if (isSkinProfile(profile)) {
        float4 em = emissionMap[q];
        if (em.b > 0.5) return decodeOct(em.rg);
        return decodeOctUnorm(float2(baseMap[q].a, opticsMap[q].x));
    }
    return normalize(normalMap[q].xyz);
}

void skinBurleyWeights1D(float dpx, uint tableBase, float maxD, out float w[7]) {
    float x = clamp(dpx, 0.0, maxD) * (256.0 / maxD);
    uint i0 = min(255u, uint(x));
    uint i1 = i0 + 1u;
    float f = x - float(i0);
    float4 a = lerp(skinLut[tableBase + i0 * 2u], skinLut[tableBase + i1 * 2u], f);
    float4 b = lerp(skinLut[tableBase + i0 * 2u + 1u], skinLut[tableBase + i1 * 2u + 1u], f);
    w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w;
    w[4] = b.x; w[5] = b.y; w[6] = b.z;
}

void skinBurleyWeightsRGB(float3 dpx, uint tableBase, float maxD, out float3 w[7]) {
    float wr[7], wg[7], wb[7];
    skinBurleyWeights1D(dpx.r, tableBase, maxD, wr);
    skinBurleyWeights1D(dpx.g, tableBase, maxD, wg);
    skinBurleyWeights1D(dpx.b, tableBase, maxD, wb);
    [unroll] for (int i = 0; i < 7; ++i) w[i] = float3(wr[i], wg[i], wb[i]);
}

void skinDirAlbedo(float mu, float roughness, float f0, out float e1, out float e2, out float e, out float ebar) {
    float fr = saturate(roughness) * 63.0;
    float fm = saturate(mu) * 63.0;
    uint r0 = min(62u, uint(fr)), r1 = r0 + 1u;
    uint m0 = min(62u, uint(fm)), m1 = m0 + 1u;
    float tr = fr - float(r0), tm = fm - float(m0);
    float4 v00 = skinLut[SKIN_GGX_BASE + r0 * 64u + m0];
    float4 v01 = skinLut[SKIN_GGX_BASE + r0 * 64u + m1];
    float4 v10 = skinLut[SKIN_GGX_BASE + r1 * 64u + m0];
    float4 v11 = skinLut[SKIN_GGX_BASE + r1 * 64u + m1];
    float4 v = lerp(lerp(v00, v01, tm), lerp(v10, v11, tm), tr);
    e1 = f0 * v.x + v.y;
    e2 = f0 * v.z + v.w;
    e = 0.65 * e1 + 0.35 * e2;
    float2 ab = lerp(skinLut[SKIN_EBAR_BASE + r0].xy, skinLut[SKIN_EBAR_BASE + r1].xy, tr);
    ebar = f0 * ab.x + ab.y;
}

float skinDualGGX(float3 n, float3 v, float3 l, float r, float f0) {
    float nv = max(.001, dot(n, v));
    float nl = saturate(dot(n, l));
    float3 hVec = v + l;
    float hLen2 = dot(hVec, hVec);
    if (nl <= 0 || hLen2 < 1e-8) return 0;
    float3 h = hVec * rsqrt(hLen2);
    float nh = saturate(dot(n, h));
    float vh = saturate(dot(v, h));
    float k = 1 - vh;
    float k2 = k * k;
    float F = f0 + (1 - f0) * (k2 * k2 * k);

    float r1 = max(.26, .90 * r);
    float r2 = min(1.0, sqrt(r * r + .24));
    float a1 = r1 * r1; a1 *= a1;
    float a2 = r2 * r2; a2 *= a2;
    float q1 = nh * nh * (a1 - 1) + 1;
    float q2 = nh * nh * (a2 - 1) + 1;
    float d1 = a1 / (PI * q1 * q1);
    float d2 = a2 / (PI * q2 * q2);
    float v1 = .5 / max(1e-5, nl * sqrt(nv * nv * (1 - a1) + a1) + nv * sqrt(nl * nl * (1 - a1) + a1));
    float v2 = .5 / max(1e-5, nl * sqrt(nv * nv * (1 - a2) + a2) + nv * sqrt(nl * nl * (1 - a2) + a2));
    return F * (0.65 * d1 * v1 + 0.35 * d2 * v2);
}

// 13-tap separable Christensen-Burley gather with profile, smooth-normal bisector
// curvature gating (vanishing on circular arcs such as the nose bridge and lips),
// and intervening-sample discontinuity rejection.
float3 skinBurleyAxisSet(Texture2D<float4> src, int2 pixel, int2 axis, int profile,
                         float3 P, float3 Up, float viewZ, float3 dpx,
                         uint tableBase, float maxD, int offsets[6]) {
    float3 center = src[pixel].rgb;
    float3 w[7];
    skinBurleyWeightsRGB(dpx, tableBase, maxD, w);
    bool centerOk = isFinite3(center);
    float3 sum = centerOk ? center * w[0] : 0;
    float3 total = centerOk ? w[0] : 0;
    int2 limit = int2(frame.size.xy) - 1;
    float sigma = max(0.0012, 1.8 * viewZ / max(1.0, frame.projInfo.x));

    [unroll] for (int dir = -1; dir <= 1; dir += 2) {
        int prevOff = 0;
        [loop] for (int k = 0; k < 6; ++k) {
            float3 wk = w[k + 1];
            if (max(wk.r, max(wk.g, wk.b)) < 1e-4) break;
            int off = offsets[k];
            // On sparse jumps, probe the midpoint for profile, sclera and bisector-depth
            // continuity so hair strands, lids or finger gaps cannot be bridged across.
            if (off - prevOff > 1) {
                int midOff = (off + prevOff) / 2;
                int2 mq = pixel + axis * (dir * midOff);
                if (any(mq < 0) || any(mq > limit)) break;
                float md = depthMap[mq];
                if (md == 0 || surfaceProfile(motionMap[mq].w) != profile) break;
                if (isEyeGlobeProfile(profile) && baseMap[mq].a <= 0.25) break;
                float3 Um = skinSmoothNormalAt(mq, profile);
                float cm = dot(Up, Um);
                if (cm <= -0.3) break;
                float3 M = worldPoint((mq + .5) * frame.size.zw, md);
                float3 bSumM = Up + Um;
                float hm = dot(bSumM, bSumM) > 1e-6 ? abs(dot(M - P, normalize(bSumM))) : length(M - P);
                if (hm > 4.0 * sigma) break;
            }
            int2 q = pixel + axis * (dir * off);
            if (any(q < 0) || any(q > limit)) break;
            float dq = depthMap[q];
            if (dq == 0 || surfaceProfile(motionMap[q].w) != profile) break;
            if (isEyeGlobeProfile(profile) && baseMap[q].a <= 0.25) break;
            float3 Uq = skinSmoothNormalAt(q, profile);
            float c = dot(Up, Uq);
            if (c <= -0.3) break;
            float3 Q = worldPoint((q + .5) * frame.size.zw, dq);
            float3 bSum = Up + Uq;
            float h = dot(bSum, bSum) > 1e-6 ? abs(dot(Q - P, normalize(bSum))) : length(Q - P);
            if (h > 4.0 * sigma) break;
            float gate = smoothstep(-0.3, 0.35, c) * exp2(-(h / sigma) * (h / sigma));
            float3 sc = src[q].rgb;
            // Reject invalid or zero-weight taps by selection so NaN/Inf can never spread.
            if (gate > 0.0 && isFinite3(sc)) {
                sum += sc * (wk * gate);
                total += wk * gate;
            }
            prevOff = off;
        }
    }
    return any(total > 1e-6) ? clampHalfPos3(sum / max(total, 1e-6)) : 0;
}

float3 skinBurleyAxis(Texture2D<float4> src, int2 pixel, int2 axis, int profile, float3 P, float3 Up, float viewZ) {
    float3 dpx = skinBurleyD(profile) * (frame.projInfo.x / max(0.05, viewZ));
    float maxD = max(dpx.r, max(dpx.g, dpx.b));
    if (maxD < 0.02) return src[pixel].rgb;
    bool wide = maxD > 3.5;
    int offsets[6];
    if (wide) {
        offsets[0] = 1; offsets[1] = 3; offsets[2] = 6; offsets[3] = 11; offsets[4] = 19; offsets[5] = 33;
    } else {
        offsets[0] = 1; offsets[1] = 2; offsets[2] = 3; offsets[3] = 5; offsets[4] = 8; offsets[5] = 12;
    }
    return skinBurleyAxisSet(src, pixel, axis, profile, P, Up, viewZ, dpx,
                             wide ? SKIN_WIDE_BASE : 0u, wide ? 12.0 : 4.0, offsets);
}
#endif
