#include "scene.hlsli"
#include "shadow_common.hlsli"
[[vk::binding(14)]] [[vk::image_format("r32f")]] RWTexture2D<float> shadowOut;
[[vk::binding(42)]] Texture2D<uint> shadowGuideMap;
[[vk::binding(46)]] Texture2D<float4> shadowHistoryMap;

struct FilterTile {
    float4 hist;
    uint guide;
};
groupshared FilterTile filterTile[12][12];

// Penumbra-adaptive edge-stopping spatial reconstruction driven by blocker
// distance, receiver-plane incidence foreshortening, and residual uncertainty
// var / |n|. Keeps contact shadows sharp and exits early on confident regions.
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
        filterTile[ty][tx].hist = shadowHistoryMap[q];
        filterTile[ty][tx].guide = shadowGuideMap[q];
    }
    GroupMemoryBarrierWithGroupSync();

    int2 pixel = int2(id.xy);
    if (any(pixel >= size)) return;

    int2 tc = int2(thread.xy) + 2;
    FilterTile center = filterTile[tc.y][tc.x];
    ShadowGuide guide = unpackShadowGuide(center.guide);
    float centerH = isFiniteF(center.hist.x) ? saturate(center.hist.x) : 1.0;
    bool shadowCut = isFiniteF(center.hist.z) && center.hist.z < -0.25 && center.hist.z > -0.75;

    if (!guide.valid || (frame.controls.y & Effect::filter) == 0 || !isFinite4(center.hist)) {
        shadowOut[pixel] = shadowCut ? -(1.0 + centerH) : centerH;
        return;
    }

    float conf = clamp(abs(center.hist.z), 1.0, 64.0);
    float var = max(0.0, center.hist.y - centerH * centerH);
    float se = sqrt(var / conf);
    float D = clamp(center.hist.w, 0.0, shadowMaxHalf);

    // Fast exit for confident unoccluded/umbra pixels with no nearby blocker.
    if (D <= 0.0 && se < 0.015 && conf >= 8.0 && (centerH > 0.992 || centerH < 0.008)) {
        shadowOut[pixel] = shadowCut ? -(1.0 + centerH) : centerH;
        return;
    }

    float tanRho = shadowState.projInfo.z;
    float pxPerMeter = max(1.0, shadowState.projInfo.y) / max(guide.z, shadowNearZ);
    float rWorld = D * tanRho;
    float rPx = rWorld * pxPerMeter;

    // Contact shadows stay crisp; disable wide filtering when blocker is within 0.1 m.
    if (D < shadowContactMeters || rPx < 0.25) {
        shadowOut[pixel] = shadowCut ? -(1.0 + centerH) : centerH;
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
        shadowOut[pixel] = shadowCut ? -(1.0 + centerH) : centerH;
        return;
    }

    float3 p = worldPointFromZ(pixel, guide.z);
    float3 sunDir = frame.sun.xyz;
    float3 crossNL = cross(guide.normal, sunDir);
    float3 bAxis = dot(crossNL, crossNL) > 1e-8
        ? normalize(crossNL)
        : safeNormalize(cross(abs(guide.normal.y) > 0.99 ? float3(1, 0, 0) : float3(0, 1, 0), guide.normal), float3(1, 0, 0));
    float3 tAxis = cross(bAxis, guide.normal);
    float cInc = max(abs(dot(guide.normal, sunDir)), 0.25);

    float sigmaWorld = max(sigmaPx / pxPerMeter, 1e-4);
    float invSigma2 = rcp(sigmaWorld * sigmaWorld);
    float sigmaCapWorld = sigmaPxCap / pxPerMeter;
    int radius = sigmaPx > 0.85 ? 2 : 1;

    float sum = centerH;
    float total = 1.0;

    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            if (dx == 0 && dy == 0) continue;
            FilterTile tap = filterTile[tc.y + dy][tc.x + dx];
            if (!isFinite4(tap.hist)) continue;
            ShadowGuide ng = unpackShadowGuide(tap.guide);
            if (!ng.valid || ng.skinned != guide.skinned) continue;
            int2 q = clamp(pixel + int2(dx, dy), 0, limit);
            float3 pq = worldPointFromZ(q, ng.z);
            float wg = geometricEdgeWeight(guide, p, ng, pq);
            if (wg <= 1e-4) continue;

            float3 delta = pq - p;
            float ub = dot(bAxis, delta);
            float ut = cInc * dot(tAxis, delta);
            float qi2 = (ub * ub + ut * ut) * invSigma2;

            // Require compatible penumbra footprint at the neighbour endpoint so
            // a contact shadow never bleeds into a distant leaf penumbra.
            float qEff2 = qi2;
            float tapD = clamp(tap.hist.w, 0.0, shadowMaxHalf);
            if (tapD > 0.0) {
                if (tapD < shadowContactMeters) continue;
                float tapSigma = clamp(tapD * tanRho * max(sigmaFrac, 0.15), 1e-4, sigmaCapWorld);
                float3 crossJL = cross(ng.normal, sunDir);
                float3 bj = dot(crossJL, crossJL) > 1e-8 ? normalize(crossJL) : bAxis;
                float3 tj = cross(bj, ng.normal);
                float cj = max(abs(dot(ng.normal, sunDir)), 0.25);
                float jb = dot(bj, delta);
                float jt = cj * dot(tj, delta);
                float qj2 = (jb * jb + jt * jt) / (tapSigma * tapSigma);
                qEff2 = max(qi2, qj2);
            }

            float ws = exp(-0.5 * qEff2);
            float w = wg * ws;
            if (w > 1e-4) {
                sum += saturate(tap.hist.x) * w;
                total += w;
            }
        }
    }

    float outS = saturate(sum / total);
    shadowOut[pixel] = shadowCut ? -(1.0 + outS) : outS;
}
