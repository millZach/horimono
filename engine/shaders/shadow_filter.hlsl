#include "scene.hlsli"
#include "shadow_common.hlsli"
[[vk::binding(14)]] [[vk::image_format("r32f")]] RWTexture2D<float> shadowOut;
[[vk::binding(53)]] Texture2D<uint> shadowGuideMap;
[[vk::binding(57)]] Texture2D<float4> shadowHistoryMap;

// Pre-decoded per-texel filter tile: decodes guide depth, normal, and
// camera-relative world position once per texel instead of up to 24x per pixel.
struct FilterTile {
    float H;        // saturated finite visibility, or -1 if non-finite
    float D;        // clamped blocker distance
    float z;        // linear view depth (0 if invalid/sky)
    uint flags;     // bit 0: valid, bit 1: skinned, bit 2: unreliable, bits 4..8: cutQ (0..16)
    float3 normal;
    float3 relPos;
};
groupshared FilterTile filterTile[12][12];

float tileCut(uint flags) {
    return float((flags >> 4u) & 31u) * (1.0 / 16.0);
}

float neighborCut(int2 tc, uint skinMask, float centerZ, float3 centerNormal) {
    float zTol = 0.05 * centerZ + 0.02;
    float best = 0.0;
    uint fL = filterTile[tc.y][tc.x - 1].flags;
    if ((fL & 3u) == skinMask && abs(filterTile[tc.y][tc.x - 1].z - centerZ) <= zTol &&
        dot(filterTile[tc.y][tc.x - 1].normal, centerNormal) > 0.9) best = max(best, tileCut(fL));
    uint fR = filterTile[tc.y][tc.x + 1].flags;
    if ((fR & 3u) == skinMask && abs(filterTile[tc.y][tc.x + 1].z - centerZ) <= zTol &&
        dot(filterTile[tc.y][tc.x + 1].normal, centerNormal) > 0.9) best = max(best, tileCut(fR));
    uint fU = filterTile[tc.y - 1][tc.x].flags;
    if ((fU & 3u) == skinMask && abs(filterTile[tc.y - 1][tc.x].z - centerZ) <= zTol &&
        dot(filterTile[tc.y - 1][tc.x].normal, centerNormal) > 0.9) best = max(best, tileCut(fU));
    uint fD = filterTile[tc.y + 1][tc.x].flags;
    if ((fD & 3u) == skinMask && abs(filterTile[tc.y + 1][tc.x].z - centerZ) <= zTol &&
        dot(filterTile[tc.y + 1][tc.x].normal, centerNormal) > 0.9) best = max(best, tileCut(fD));
    return best;
}

// Penumbra-adaptive edge-stopping spatial reconstruction driven by blocker
// distance, receiver-plane incidence foreshortening, and residual uncertainty
// var / |n|. Keeps contact shadows sharp and exits early on confident uniform regions.
[numthreads(8, 8, 1)]
void shadowFilterCS(uint3 id : SV_DispatchThreadID, uint3 thread : SV_GroupThreadID, uint3 group : SV_GroupID) {
    int2 size = int2(frame.size.xy);
    int2 limit = size - 1;
    int2 origin = int2(group.xy) * 8 - 2;
    uint flat = thread.y * 8u + thread.x;
    for (uint i = flat; i < 144u; i += 64u) {
        uint ty = i / 12u;
        uint tx = i - ty * 12u;
        int2 q = clamp(origin + int2(tx, ty), 0, limit);
        float4 h = shadowHistoryMap[q];
        ShadowGuide g = unpackShadowGuide(shadowGuideMap[q]);
        bool hOk = isFinite4(h);
        FilterTile t;
        t.H = hOk ? saturate(h.x) : -1.0;
        t.D = hOk ? clamp(h.w, 0.0, shadowMaxHalf) : 0.0;
        t.z = g.z;
        uint cutQ = hOk ? uint(round(decodeShadowCut(h.z) * 16.0)) : 0u;
        t.flags = (g.valid ? 1u : 0u) | (g.skinned ? 2u : 0u) | (g.unreliable ? 4u : 0u) | ((cutQ & 31u) << 4u);
        t.normal = g.normal;
        t.relPos = g.valid ? relWorldPointFromZ(q, g.z) : float3(0, 0, 0);
        filterTile[ty][tx] = t;
    }
    GroupMemoryBarrierWithGroupSync();

    int2 pixel = int2(id.xy);
    if (any(pixel >= size)) return;

    int2 tc = int2(thread.xy) + 2;
    FilterTile center = filterTile[tc.y][tc.x];
    float4 centerHist = shadowHistoryMap[pixel];
    float centerH = center.H >= 0.0 ? center.H : 1.0;
    float outCut = tileCut(center.flags);
    bool centerHard = isHardShadowCut(centerHist.z);
    bool centerValid = (center.flags & 1u) != 0u;

    if (!centerValid || (frame.controls.y & Effect::filter) == 0 || center.H < 0.0 || !isFinite4(centerHist)) {
        shadowOut[pixel] = packShadowOut(centerH, outCut);
        return;
    }

    float conf = clamp(abs(centerHist.z), 1.0, 64.0);
    float var = max(0.0, centerHist.y - centerH * centerH);
    float se = sqrt(var / conf);
    float D = center.D;

    // Fast exit for confident interior sunlit or deep-umbra regions (both still and moving).
    if (conf >= 3.0 && se < 0.015 && (centerH > 0.995 || centerH < 0.005)) {
        float hL = filterTile[tc.y][tc.x - 1].H;
        float hR = filterTile[tc.y][tc.x + 1].H;
        float hU = filterTile[tc.y - 1][tc.x].H;
        float hD = filterTile[tc.y + 1][tc.x].H;
        bool flatLit = (centerH > 0.995) && (hL > 0.995) && (hR > 0.995) && (hU > 0.995) && (hD > 0.995);
        bool flatDark = (centerH < 0.005) &&
                        (hL >= 0.0 && hL < 0.005) && (hR >= 0.0 && hR < 0.005) &&
                        (hU >= 0.0 && hU < 0.005) && (hD >= 0.0 && hD < 0.005);
        if (flatLit || flatDark) {
            shadowOut[pixel] = packShadowOut(centerH, outCut);
            return;
        }
    }

    uint skinMask = center.flags & 3u;
    float tanRho = shadowState.projInfo.z;
    float pxPerMeter = max(1.0, shadowState.projInfo.y) / max(center.z, shadowNearZ);
    float rWorld = D * tanRho;
    float rPx = rWorld * pxPerMeter;

    // Contact shadows stay crisp; disable wide filtering when blocker is within 0.1 m.
    if (D < shadowContactMeters || rPx < 0.25) {
        outCut = max(outCut, neighborCut(tc, skinMask, center.z, center.normal) * 0.875);
        shadowOut[pixel] = packShadowOut(centerH, outCut, centerHard && (centerH < 0.02 || centerH > 0.98));
        return;
    }

    // Tighten spatial footprint as temporal confidence grows, keeping a bounded
    // penumbra-proportional residual (<= 2.2 px) on wide soft shadows so broken
    // alpha-tested foliage converges cleanly without blurring contact edges.
    float fresh = saturate((16.0 - conf) / 15.0);
    float residGate = max(0.50, smoothstep(0.005, 0.030, se));
    float sigmaFrac = lerp(0.28 * residGate, 0.40, fresh);
    float sigmaPxCap = lerp(2.20, 1.75, fresh);
    float sigmaPx = min(rPx * sigmaFrac, sigmaPxCap);
    if (sigmaPx < 0.18) {
        outCut = max(outCut, neighborCut(tc, skinMask, center.z, center.normal) * 0.875);
        shadowOut[pixel] = packShadowOut(centerH, outCut, centerHard && (centerH < 0.02 || centerH > 0.98));
        return;
    }

    float3 sunDir = frame.sun.xyz;
    float3 crossNL = cross(center.normal, sunDir);
    float3 bAxis = dot(crossNL, crossNL) > 1e-8
        ? normalize(crossNL)
        : safeNormalize(cross(abs(center.normal.y) > 0.99 ? float3(1, 0, 0) : float3(0, 1, 0), center.normal), float3(1, 0, 0));
    float3 tAxis = cross(bAxis, center.normal);
    float cInc = max(abs(dot(center.normal, sunDir)), 0.25);

    float sigmaWorld = max(sigmaPx / pxPerMeter, 1e-4);
    float sigmaCapWorld = sigmaPxCap / pxPerMeter;
    float tapScale = tanRho * max(sigmaFrac, 0.15);
    int radius = sigmaPx > 0.85 ? 2 : 1;
    bool centerUnreliable = (center.flags & 4u) != 0u;

    float sum = centerH;
    float total = 1.0;

    [loop] for (int dy = -radius; dy <= radius; ++dy) {
        [loop] for (int dx = -radius; dx <= radius; ++dx) {
            if ((dx == 0 && dy == 0) || (abs(dx) == 2 && abs(dy) == 2)) continue;
            FilterTile tap = filterTile[tc.y + dy][tc.x + dx];
            if (tap.H < 0.0 || (tap.flags & 3u) != skinMask) continue;
            float wg = geometricEdgeWeightFast(center.z, center.normal, center.relPos, centerUnreliable,
                                               tap.z, tap.normal, tap.relPos, (tap.flags & 4u) != 0u);
            if (wg <= 1e-4) continue;

            float effSigma = sigmaWorld;
            if (tap.D > 0.0) {
                if (tap.D < shadowContactMeters) continue;
                float tapSigma = clamp(tap.D * tapScale, 1e-4, sigmaCapWorld);
                effSigma = min(effSigma, tapSigma);
            }

            float3 delta = tap.relPos - center.relPos;
            float ub = dot(bAxis, delta);
            float ut = cInc * dot(tAxis, delta);
            float qEff2 = (ub * ub + ut * ut) / (effSigma * effSigma);

            float ws = exp(-0.5 * qEff2);
            float w = wg * ws;
            if (w > 1e-4) {
                sum += tap.H * w;
                total += w;
                float tapCut = tileCut(tap.flags);
                if (tapCut > 0.0 && w > 0.05) outCut = max(outCut, tapCut * saturate(w * 2.0));
            }
        }
    }

    float outS = saturate(sum / total);
    shadowOut[pixel] = packShadowOut(outS, outCut, centerHard && (outS < 0.02 || outS > 0.98));
}
