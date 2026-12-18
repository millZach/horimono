#include "scene.hlsli"
#include "shadow_common.hlsli"
[[vk::binding(40)]] Texture2D<uint> shadowRawMap;
[[vk::binding(42)]] Texture2D<uint> shadowGuideMap;
[[vk::binding(43)]] Texture2D<uint> previousShadowGuideMap;
[[vk::binding(44)]] Texture2D<float4> previousShadowHistoryMap;
[[vk::binding(45)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> shadowHistoryOut;

struct TileSample {
    uint raw;
    uint guide;
};
groupshared TileSample resolveTile[10][10];

// Temporal visibility accumulation with 3x3 same-surface statistics,
// cone-supported blocker propagation, strict freeze eligibility (n in [1,64])
// separate from uncertain/post-motion history (n < 0), and NaN-safe selection.
[numthreads(8, 8, 1)]
void shadowResolveCS(uint3 id : SV_DispatchThreadID, uint3 thread : SV_GroupThreadID, uint3 group : SV_GroupID) {
    int2 size = int2(frame.size.xy);
    int2 limit = size - 1;
    int2 origin = int2(group.xy) * 8 - 1;
    uint flat = thread.y * 8u + thread.x;
    for (uint i = flat; i < 100u; i += 64u) {
        uint ty = i / 10u;
        uint tx = i - ty * 10u;
        int2 q = clamp(origin + int2(tx, ty), 0, limit);
        resolveTile[ty][tx].raw = shadowRawMap[q];
        resolveTile[ty][tx].guide = shadowGuideMap[q];
    }
    GroupMemoryBarrierWithGroupSync();

    int2 pixel = int2(id.xy);
    if (any(pixel >= size)) return;

    int2 tc = int2(thread.xy) + 1;
    TileSample centerTile = resolveTile[tc.y][tc.x];
    ShadowGuide guide = unpackShadowGuide(centerTile.guide);
    float2 centerRaw = unpackShadowRaw(centerTile.raw);
    float v = centerRaw.x;
    float dCenter = centerRaw.y;

    if (!guide.valid) {
        shadowHistoryOut[pixel] = float4(1.0, 1.0, 64.0, 0.0);
        return;
    }
    if ((frame.controls.y & Effect::filter) == 0) {
        shadowHistoryOut[pixel] = float4(v, v * v, 1.0, dCenter);
        return;
    }

    float3 p = worldPointFromZ(pixel, guide.z);
    float3 sunDir = frame.sun.xyz;
    float tanRho = shadowState.projInfo.z;
    float hCenter = guide.z / max(1.0, min(shadowState.projInfo.x, shadowState.projInfo.y));

    // Estimate per-pixel on-surface depth slope for jitter-tolerant temporal depth validation.
    ShadowGuide gL = unpackShadowGuide(resolveTile[tc.y][tc.x - 1].guide);
    ShadowGuide gR = unpackShadowGuide(resolveTile[tc.y][tc.x + 1].guide);
    ShadowGuide gU = unpackShadowGuide(resolveTile[tc.y - 1][tc.x].guide);
    ShadowGuide gD = unpackShadowGuide(resolveTile[tc.y + 1][tc.x].guide);
    float dzX = 0.0;
    if (gL.valid && gR.valid && gL.skinned == guide.skinned && gR.skinned == guide.skinned)
        dzX = min(abs(gR.z - guide.z), abs(guide.z - gL.z));
    else if (gR.valid && gR.skinned == guide.skinned) dzX = abs(gR.z - guide.z);
    else if (gL.valid && gL.skinned == guide.skinned) dzX = abs(guide.z - gL.z);
    float dzY = 0.0;
    if (gU.valid && gD.valid && gU.skinned == guide.skinned && gD.skinned == guide.skinned)
        dzY = min(abs(gD.z - guide.z), abs(guide.z - gU.z));
    else if (gD.valid && gD.skinned == guide.skinned) dzY = abs(gD.z - guide.z);
    else if (gU.valid && gU.skinned == guide.skinned) dzY = abs(guide.z - gU.z);
    float dzSlope = min(1.25 * (dzX + dzY), 0.20 * guide.z);

    // 3x3 same-surface current statistics and cone-supported blocker propagation.
    float sumV = 0.0, sumV2 = 0.0, sumW = 0.0, sumW2 = 0.0;
    float dProp = dCenter > 0.0 ? dCenter : shadowMaxHalf + 1.0;
    bool contactVeto = (dCenter > 0.0 && dCenter < shadowContactMeters);
    [unroll] for (int dy = -1; dy <= 1; ++dy) {
        [unroll] for (int dx = -1; dx <= 1; ++dx) {
            TileSample ts = resolveTile[tc.y + dy][tc.x + dx];
            ShadowGuide ng = unpackShadowGuide(ts.guide);
            if (!ng.valid) continue;
            int2 q = clamp(pixel + int2(dx, dy), 0, limit);
            float3 pq = (dx == 0 && dy == 0) ? p : worldPointFromZ(q, ng.z);
            float w = (dx == 0 && dy == 0) ? 1.0 : geometricEdgeWeight(guide, p, ng, pq);
            if (w <= 1e-4) continue;
            float2 sr = unpackShadowRaw(ts.raw);
            sumV += w * sr.x;
            sumV2 += w * sr.x * sr.x;
            sumW += w;
            sumW2 += w * w;
            if ((dx != 0 || dy != 0) && sr.y > 0.0 && w > 0.1) {
                if (sr.y < shadowContactMeters && w > 0.25) contactVeto = true;
                float3 lj = sunSampleDirection(uint2(q), frame.controls.x);
                float3 bj = pq + sr.y * lj;
                float3 X = bj - p;
                float s = dot(X, sunDir);
                float perp = length(X - s * sunDir);
                if (s > 0.0 && perp <= s * tanRho + 0.5 * hCenter) {
                    dProp = min(dProp, s);
                }
            }
        }
    }
    if (dProp > shadowMaxHalf) dProp = 0.0;
    float invW = sumW > 1e-5 ? rcp(sumW) : 1.0;
    float meanM = sumW > 1e-5 ? saturate(sumV * invW) : v;
    float varS = sumW > 1e-5 ? max(0.0, sumV2 * invW - meanM * meanM) : 0.0;
    float nEff = sumW2 > 1e-6 ? (sumW * sumW / sumW2) : 1.0;

    float3 motion = motionMap[pixel].xyz;
    float expectedPrevZ = abs(motion.z);
    float travel = isFinite3(motion) ? length(motion.xy * frame.size.xy) : 1e6;
    bool dirty = receiverInDirtyCasterShadow(p, sunDir, tanRho);
    bool sunMoved = (shadowState.flags.y != 0u);
    bool scaleChanged = (shadowState.flags.z != 0u);
    bool historyAllowed = (frame.controls.w != 0u) && !sunMoved && isFinite3(motion);
    bool stationary = historyAllowed && !dirty && !scaleChanged && (travel <= 0.035);

    if (stationary) {
        ShadowGuide pg = unpackShadowGuide(previousShadowGuideMap[pixel]);
        float4 ph = previousShadowHistoryMap[pixel];
        bool match = pg.valid && pg.skinned == guide.skinned && isFinite4(ph) &&
                     dot(pg.normal, guide.normal) > 0.86603 && // cos(30 deg)
                     abs(pg.z - expectedPrevZ) <= max(0.015 * expectedPrevZ, dzSlope + 0.005);
        if (match) {
            float H = saturate(ph.x);
            float H2 = clamp(ph.y, H * H, 1.0);
            float nPrev = clamp(ph.z, -64.0, 64.0);
            float D = clamp(ph.w, 0.0, shadowMaxHalf);

            if (nPrev >= 1.0) {
                // Strictly clean stationary run: exact arithmetic mean to n = 64, then hold.
                if (nPrev >= 64.0) {
                    shadowHistoryOut[pixel] = float4(H, H2, 64.0, D);
                    return;
                }
                float nNext = min(64.0, nPrev + 1.0);
                float alpha = 1.0 / nNext;
                float HNext = lerp(H, v, alpha);
                float H2Next = lerp(H2, v * v, alpha);
                float DNext = D;
                if (contactVeto) {
                    DNext = dProp > 0.0 ? min(dProp, shadowContactMeters * 0.9) : shadowContactMeters * 0.5;
                } else if (dProp > 0.0) {
                    DNext = D > 0.0 ? lerp(D, 0.5 * (min(D, dProp) + dProp), max(alpha, 0.05)) : dProp;
                } else if (HNext > 0.995 && meanM > 0.995) {
                    DNext = 0.0;
                }
                shadowHistoryOut[pixel] = float4(saturate(HNext), saturate(H2Next), nNext, clamp(DNext, 0.0, shadowMaxHalf));
                return;
            }
            if (nPrev < 0.0) {
                // Uncertain/post-motion/scale-resampled history: smooth ramp, never freeze.
                float conf = min(48.0, max(1.0, abs(nPrev)) + 1.0);
                float alpha = 1.0 / conf;
                float HNext = lerp(H, v, alpha);
                float H2Next = lerp(H2, v * v, alpha);
                float DNext = D;
                if (contactVeto) {
                    DNext = dProp > 0.0 ? min(dProp, shadowContactMeters * 0.9) : shadowContactMeters * 0.5;
                } else if (dProp > 0.0) {
                    DNext = D > 0.0 ? lerp(D, dProp, max(alpha, 0.1)) : dProp;
                } else if (HNext > 0.99 && meanM > 0.99) {
                    DNext = 0.0;
                }
                shadowHistoryOut[pixel] = float4(saturate(HNext), saturate(H2Next), -conf, clamp(DNext, 0.0, shadowMaxHalf));
                return;
            }
        }
        // Stationary pixel with rejected/missing previous frame starts a fresh clean cycle.
        shadowHistoryOut[pixel] = float4(v, v * v, 1.0, clamp(dProp, 0.0, shadowMaxHalf));
        return;
    }

    // Moving, dirty-caster, sun-moved, or scale-changed path.
    float2 prevUV = (float2(pixel) + 0.5) * frame.size.zw + motion.xy;
    if (sunMoved) {
        float nOut = -1.0;
        if (frame.controls.w != 0u && isFinite3(motion) && all(prevUV > 0.0) && all(prevUV < 1.0)) {
            uint2 prevDims;
            previousShadowHistoryMap.GetDimensions(prevDims.x, prevDims.y);
            int2 q = clamp(int2(prevUV * float2(prevDims)), 0, int2(prevDims) - 1);
            float prevH = previousShadowHistoryMap[q].x;
            if (isFiniteF(prevH) && abs(saturate(prevH) - meanM) > 0.12) nOut = -0.5;
        }
        shadowHistoryOut[pixel] = float4(v, v * v, nOut, clamp(dProp, 0.0, shadowMaxHalf));
        return;
    }
    if (!historyAllowed || any(prevUV <= 0.0) || any(prevUV >= 1.0)) {
        float nInit = (!dirty && !sunMoved && !scaleChanged && travel <= 0.035) ? 1.0 : -1.0;
        shadowHistoryOut[pixel] = float4(v, v * v, nInit, clamp(dProp, 0.0, shadowMaxHalf));
        return;
    }

    uint2 prevDims;
    previousShadowHistoryMap.GetDimensions(prevDims.x, prevDims.y);
    int2 prevLimit = int2(prevDims) - 1;
    float2 prevPos = prevUV * float2(prevDims) - 0.5;
    int2 base = int2(floor(prevPos));
    float2 fracUV = frac(prevPos);

    float sumH = 0.0, sumH2 = 0.0, sumN = 0.0, totalW = 0.0;
    float sumD = 0.0, totalWD = 0.0;
    float zTol = max(0.03 * expectedPrevZ, dzSlope + 0.015);

    [unroll] for (int oy = 0; oy <= 1; ++oy) {
        [unroll] for (int ox = 0; ox <= 1; ++ox) {
            int2 q = base + int2(ox, oy);
            if (any(q < 0) || any(q > prevLimit)) continue;
            ShadowGuide pg = unpackShadowGuide(previousShadowGuideMap[q]);
            if (!pg.valid || pg.skinned != guide.skinned) continue;
            if (dot(pg.normal, guide.normal) <= 0.81915) continue; // cos(35 deg)
            if (abs(pg.z - expectedPrevZ) > zTol) continue;
            float4 ph = previousShadowHistoryMap[q];
            if (!isFinite4(ph)) continue;
            float w = (ox != 0 ? fracUV.x : 1.0 - fracUV.x) * (oy != 0 ? fracUV.y : 1.0 - fracUV.y);
            if (w <= 0.0) continue;
            float phH = saturate(ph.x);
            float phH2 = clamp(ph.y, phH * phH, 1.0);
            float phConf = clamp(abs(ph.z), 1.0, 64.0);
            sumH += w * phH;
            sumH2 += w * phH2;
            sumN += w * phConf;
            totalW += w;
            // Never bilinearly interpolate zero-valued misses with valid blocker distances.
            if (ph.w > 0.0) {
                sumD += w * clamp(ph.w, 0.0, shadowMaxHalf);
                totalWD += w;
            }
        }
    }

    if (totalW < 0.1) {
        shadowHistoryOut[pixel] = float4(v, v * v, -1.0, clamp(dProp, 0.0, shadowMaxHalf));
        return;
    }

    float HPrev = saturate(sumH / totalW);
    float H2Prev = clamp(sumH2 / totalW, HPrev * HPrev, 1.0);
    float confPrev = sumN / totalW;
    if (scaleChanged) confPrev = min(confPrev, 8.0);
    float DPrev = totalWD > 0.01 ? (sumD / totalWD) : 0.0;

    float e2 = max(varS, 0.01) / max(nEff - 1.0, 1.0)
             + max(H2Prev - HPrev * HPrev, 0.0) / max(confPrev, 1.0)
             + 0.0004;
    float e = sqrt(e2);
    if (dirty && abs(HPrev - meanM) > max(0.20, 1.8 * e)) {
        bool cleanTransition = (nEff >= 4.0) && (varS < 0.08) && (abs(HPrev - meanM) > 0.35);
        shadowHistoryOut[pixel] = float4(v, v * v, cleanTransition ? -0.5 : -1.0, clamp(dProp, 0.0, shadowMaxHalf));
        return;
    }
    if (nEff >= 3.5 && abs(HPrev - meanM) > 3.0 * e) {
        shadowHistoryOut[pixel] = float4(v, v * v, -1.0, clamp(dProp, 0.0, shadowMaxHalf));
        return;
    }

    float clampK = dirty ? 1.25 : 2.0;
    HPrev = clamp(HPrev, saturate(meanM - clampK * e), saturate(meanM + clampK * e));
    float maxConf = dirty ? 2.0 : (scaleChanged ? 8.0 : 6.0);
    float confNext = min(confPrev + 1.0, maxConf);
    float alpha = 1.0 / confNext;
    float HNext = lerp(HPrev, v, alpha);
    float H2Next = lerp(H2Prev, v * v, alpha);

    float DNext = DPrev;
    if (contactVeto) {
        DNext = dProp > 0.0 ? min(dProp, shadowContactMeters * 0.9) : shadowContactMeters * 0.5;
    } else if (dProp > 0.0) {
        DNext = DPrev > 0.0 ? lerp(DPrev, dProp, max(alpha, 0.25)) : dProp;
    } else if (HNext > 0.98 && meanM > 0.98) {
        DNext = 0.0;
    }
    shadowHistoryOut[pixel] = float4(saturate(HNext), saturate(H2Next), -confNext, clamp(DNext, 0.0, shadowMaxHalf));
}
