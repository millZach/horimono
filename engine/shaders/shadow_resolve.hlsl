#include "scene.hlsli"
#include "shadow_common.hlsli"
[[vk::binding(51)]] Texture2D<uint> shadowRawMap;
[[vk::binding(53)]] Texture2D<uint> shadowGuideMap;
[[vk::binding(54)]] Texture2D<uint> previousShadowGuideMap;
[[vk::binding(55)]] Texture2D<float4> previousShadowHistoryMap;
[[vk::binding(56)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> shadowHistoryOut;

// Pre-decoded tile (40 B/texel, 4 KB/group) so exp2, oct-decode and worldRay
// run once per texel instead of 9-13x per pixel.
struct ResolveTile {
    float2 raw;     // (visibility, blocker distance)
    float z;        // linear view depth (0 if invalid/sky)
    uint flags;     // bit 0: valid, bit 1: skinned, bit 2: unreliable
    float3 normal;
    float3 relPos;
};
groupshared ResolveTile resolveTile[10][10];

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
        ShadowGuide g = unpackShadowGuide(shadowGuideMap[q]);
        ResolveTile t;
        t.raw = unpackShadowRaw(shadowRawMap[q]);
        t.z = g.z;
        t.flags = (g.valid ? 1u : 0u) | (g.skinned ? 2u : 0u) | (g.unreliable ? 4u : 0u);
        t.normal = g.normal;
        t.relPos = g.valid ? relWorldPointFromZ(q, g.z) : float3(0, 0, 0);
        resolveTile[ty][tx] = t;
    }
    GroupMemoryBarrierWithGroupSync();

    int2 pixel = int2(id.xy);
    if (any(pixel >= size)) return;

    int2 tc = int2(thread.xy) + 1;
    uint centerFlags = resolveTile[tc.y][tc.x].flags;
    float2 centerRaw = resolveTile[tc.y][tc.x].raw;
    float v = centerRaw.x;
    float dCenter = centerRaw.y;

    if ((centerFlags & 1u) == 0u) {
        shadowHistoryOut[pixel] = float4(1.0, 1.0, 64.0, 0.0);
        return;
    }
    if ((frame.controls.y & Effect::filter) == 0) {
        shadowHistoryOut[pixel] = float4(v, v * v, 1.0, dCenter);
        return;
    }

    float centerZ = resolveTile[tc.y][tc.x].z;
    float3 centerNormal = resolveTile[tc.y][tc.x].normal;
    float3 centerRelPos = resolveTile[tc.y][tc.x].relPos;
    bool centerSkinned = (centerFlags & 2u) != 0u;
    bool centerUnreliable = (centerFlags & 4u) != 0u;
    uint skinMask = centerFlags & 3u;

    float3 sunDir = frame.sun.xyz;
    float tanRho = shadowState.projInfo.z;
    float3 worldP = frame.eyeHours.xyz + centerRelPos;
    float3 motion = motionMap[pixel].xyz;
    bool motionFinite = isFinite3(motion);
    float expectedPrevZ = abs(motion.z);
    float travel = motionFinite ? length(motion.xy * frame.size.xy) : 1e6;
    bool sunMoved = (shadowState.flags.y != 0u);
    bool scaleChanged = (shadowState.flags.z != 0u);
    bool historyAllowed = (frame.controls.w != 0u) && !sunMoved && motionFinite;
    bool stillMotion = historyAllowed && !scaleChanged && (travel <= 0.035);

    // Scalar-only cardinal LDS reads for depth slope and fast uniform interior detection.
    bool okL = (resolveTile[tc.y][tc.x - 1].flags & 3u) == skinMask;
    bool okR = (resolveTile[tc.y][tc.x + 1].flags & 3u) == skinMask;
    bool okU = (resolveTile[tc.y - 1][tc.x].flags & 3u) == skinMask;
    bool okD = (resolveTile[tc.y + 1][tc.x].flags & 3u) == skinMask;
    float dzL = abs(centerZ - resolveTile[tc.y][tc.x - 1].z);
    float dzR = abs(resolveTile[tc.y][tc.x + 1].z - centerZ);
    float dzU = abs(centerZ - resolveTile[tc.y - 1][tc.x].z);
    float dzD = abs(resolveTile[tc.y + 1][tc.x].z - centerZ);
    float dzX = (okL && okR) ? min(dzR, dzL) : (okR ? dzR : (okL ? dzL : 0.0));
    float dzY = (okU && okD) ? min(dzD, dzU) : (okD ? dzD : (okU ? dzU : 0.0));
    float dzSlope = min(1.25 * (dzX + dzY), 0.20 * centerZ);

    // Single stationary history fetch: frozen n=64 pixels exit before touching 3x3 math
    // unless a moving caster's dirty box brackets either current or previous blocker distance.
    // Slow wind-deformed casters reuse the exact integer fetch and skip bilinear reprojection.
    bool statMatch = false;
    bool stationary = stillMotion;
    bool statSlowDirty = false;
    float2 statDirty = float2(0.0, 0.0);
    float4 statHist = 0.0;
    if (stillMotion) {
        ShadowGuide pg = unpackShadowGuide(previousShadowGuideMap[pixel]);
        float4 ph = previousShadowHistoryMap[pixel];
        statMatch = pg.valid && pg.skinned == centerSkinned && isFinite4(ph) &&
                    dot(pg.normal, centerNormal) > 0.86603 && // cos(30 deg)
                    abs(pg.z - expectedPrevZ) <= max(0.015 * expectedPrevZ, dzSlope + 0.005);
        float statDPrev = statMatch ? clamp(ph.w, 0.0, shadowMaxHalf) : 0.0;
        statDirty = receiverDirtyStepAtDistances(worldP, sunDir, tanRho, dCenter, statDPrev);
        bool statFastDirty = statDirty.x >= 1.0;
        statSlowDirty = statDirty.x > 0.0 && !statFastDirty;
        stationary = !statFastDirty && !statSlowDirty;
        if (statMatch && !statFastDirty) {
            float H = saturate(ph.x);
            float H2 = clamp(ph.y, H * H, 1.0);
            float nPrev = clamp(ph.z, -64.0, 64.0);
            float D = statDPrev;
            if (stationary && nPrev >= 64.0) {
                shadowHistoryOut[pixel] = float4(H, H2, 64.0, D);
                return;
            }
            statHist = float4(H, H2, nPrev, D);
        }
    }

    float2 rL = resolveTile[tc.y][tc.x - 1].raw;
    float2 rR = resolveTile[tc.y][tc.x + 1].raw;
    float2 rU = resolveTile[tc.y - 1][tc.x].raw;
    float2 rD = resolveTile[tc.y + 1][tc.x].raw;
    bool uniformLit = (v > 0.999 && dCenter == 0.0) &&
                      (rL.x > 0.999 && rL.y == 0.0) && (rR.x > 0.999 && rR.y == 0.0) &&
                      (rU.x > 0.999 && rU.y == 0.0) && (rD.x > 0.999 && rD.y == 0.0);
    bool uniformDark = (v < 0.001 && dCenter >= shadowContactMeters) &&
                       (rL.x < 0.001 && rL.y >= shadowContactMeters) &&
                       (rR.x < 0.001 && rR.y >= shadowContactMeters) &&
                       (rU.x < 0.001 && rU.y >= shadowContactMeters) &&
                       (rD.x < 0.001 && rD.y >= shadowContactMeters);

    float meanM = v;
    float varS = 0.0;
    float nEff = 9.0;
    float minV = v;
    float maxV = v;
    float dProp = dCenter;
    bool contactVeto = (dCenter > 0.0 && dCenter < shadowContactMeters);

    if (!uniformLit && !uniformDark) {
        float hCenter = centerZ / max(1.0, min(shadowState.projInfo.x, shadowState.projInfo.y));
        float sumV = v, sumV2 = v * v, sumW = 1.0, sumW2 = 1.0;
        dProp = dCenter > 0.0 ? dCenter : shadowMaxHalf + 1.0;
        [loop] for (int dy = -1; dy <= 1; ++dy) {
            [loop] for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                ResolveTile ts = resolveTile[tc.y + dy][tc.x + dx];
                if ((ts.flags & 3u) != skinMask) continue;
                float w = geometricEdgeWeightFast(centerZ, centerNormal, centerRelPos, centerUnreliable,
                                                  ts.z, ts.normal, ts.relPos, (ts.flags & 4u) != 0u);
                if (w <= 1e-4) continue;
                sumV += w * ts.raw.x;
                sumV2 += w * ts.raw.x * ts.raw.x;
                sumW += w;
                sumW2 += w * w;
                if (w > 0.1) {
                    minV = min(minV, ts.raw.x);
                    maxV = max(maxV, ts.raw.x);
                }
                if (ts.raw.y > 0.0 && w > 0.1) {
                    if (ts.raw.y < shadowContactMeters && w > 0.25) contactVeto = true;
                    float3 delta = ts.relPos - centerRelPos;
                    float proj = dot(delta, sunDir);
                    float s = proj + ts.raw.y;
                    float3 perpVec = delta - proj * sunDir;
                    float maxPerp = 2.0 * s * tanRho + 0.5 * hCenter;
                    if (s > 0.0 && dot(perpVec, perpVec) <= maxPerp * maxPerp) {
                        dProp = min(dProp, s);
                    }
                }
            }
        }
        if (dProp > shadowMaxHalf) dProp = 0.0;
        float invW = rcp(sumW);
        meanM = saturate(sumV * invW);
        varS = max(0.0, sumV2 * invW - meanM * meanM);
        nEff = sumW * sumW / sumW2;
    }

    if (statSlowDirty) {
        if (statMatch) {
            float H = statHist.x;
            float H2 = statHist.y;
            float nPrev = statHist.z;
            float D = statHist.w;
            float decayedCut = nPrev < 0.0 ? decayShadowCut(decodeShadowCut(nPrev)) : 0.0;
            float dWind = statDirty.y > 0.0 ? statDirty.y : (dCenter > 0.0 ? dCenter : (dProp > 0.0 ? dProp : D));
            float nMax = windHistoryLimit(dWind, tanRho, statDirty.x);
            float confPrev = clamp(abs(nPrev), 1.0, 64.0);
            float confNext = min(confPrev + 1.0, nMax);
            float alpha = 1.0 / confNext;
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
            float nOut = decayedCut > 0.01 ? encodeShadowCutN(decayedCut) : -confNext;
            shadowHistoryOut[pixel] = float4(saturate(HNext), saturate(H2Next), nOut, clamp(DNext, 0.0, shadowMaxHalf));
            return;
        }
        shadowHistoryOut[pixel] = float4(v, v * v, -1.0, clamp(dProp, 0.0, shadowMaxHalf));
        return;
    }

    if (stationary) {
        if (statMatch) {
            float H = statHist.x;
            float H2 = statHist.y;
            float nPrev = statHist.z;
            float D = statHist.w;
            if (nPrev >= 1.0) {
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
                float decayedCut = decayShadowCut(decodeShadowCut(nPrev));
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
                float nOut = decayedCut > 0.01 ? encodeShadowCutN(decayedCut) : -conf;
                shadowHistoryOut[pixel] = float4(saturate(HNext), saturate(H2Next), nOut, clamp(DNext, 0.0, shadowMaxHalf));
                return;
            }
        }
        shadowHistoryOut[pixel] = float4(v, v * v, 1.0, clamp(dProp, 0.0, shadowMaxHalf));
        return;
    }

    // Moving, dirty-caster, sun-moved, or scale-changed path.
    float2 prevUV = (float2(pixel) + 0.5) * frame.size.zw + motion.xy;
    if (sunMoved) {
        float nOut = -1.0;
        if (frame.controls.w != 0u && motionFinite && all(prevUV > 0.0) && all(prevUV < 1.0)) {
            uint2 prevDims;
            previousShadowHistoryMap.GetDimensions(prevDims.x, prevDims.y);
            int2 q = clamp(int2(prevUV * float2(prevDims)), 0, int2(prevDims) - 1);
            float4 prevH4 = previousShadowHistoryMap[q];
            float decayedCut = decayShadowCut(decodeShadowCut(prevH4.z));
            float cutOut = decayedCut;
            if (isFiniteF(prevH4.x) && abs(saturate(prevH4.x) - meanM) > 0.12) {
                cutOut = max(cutOut, smoothstep(5.5, 7.8, nEff));
            }
            if (cutOut > 0.01) nOut = encodeShadowCutN(cutOut);
        }
        shadowHistoryOut[pixel] = float4(v, v * v, nOut, clamp(dProp, 0.0, shadowMaxHalf));
        return;
    }
    if (!historyAllowed || any(prevUV <= 0.0) || any(prevUV >= 1.0)) {
        shadowHistoryOut[pixel] = float4(v, v * v, -1.0, clamp(dProp, 0.0, shadowMaxHalf));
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
    float maxPrevCut = 0.0;
    float sumPrevCut = 0.0;
    float zTol = max(0.03 * expectedPrevZ, dzSlope + 0.015);

    [unroll] for (int oy = 0; oy <= 1; ++oy) {
        [unroll] for (int ox = 0; ox <= 1; ++ox) {
            int2 q = base + int2(ox, oy);
            if (any(q < 0) || any(q > prevLimit)) continue;
            ShadowGuide pg = unpackShadowGuide(previousShadowGuideMap[q]);
            if (!pg.valid || pg.skinned != centerSkinned) continue;
            if (dot(pg.normal, centerNormal) <= 0.81915) continue; // cos(35 deg)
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
            float tapCut = decodeShadowCut(ph.z);
            sumPrevCut += w * tapCut;
            if (w > 0.15) maxPrevCut = max(maxPrevCut, tapCut);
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
    float dTest = dCenter > 0.0 ? dCenter : dProp;
    float2 dirtyInfo = receiverDirtyStepAtDistances(worldP, sunDir, tanRho, dTest, DPrev);
    bool fastDirty = dirtyInfo.x >= 1.0;
    bool slowDirty = dirtyInfo.x > 0.0 && !fastDirty;
    float decayedCut = decayShadowCut(maxPrevCut);
    float surfaceCut = smoothstep(5.5, 7.8, nEff);

    float varH = max(H2Prev - HPrev * HPrev, 0.0);
    float eDirty = sqrt(max(varS, 0.01) / max(nEff - 1.0, 1.0) + 0.0004);
    float varSample = slowDirty ? max(varS, max(varH, 0.01)) : max(varS, 0.01);
    float e2 = varSample / max(nEff - 1.0, 1.0)
             + varH / max(confPrev, 1.0)
             + 0.0004;
    float e = sqrt(e2);
    float prevCutAvg = sumPrevCut / totalW;
    bool cleanFlip = fastDirty && prevCutAvg < 0.35 && surfaceCut > 0.95 &&
                     ((HPrev > 0.80 && v < 0.05) || (HPrev < 0.20 && v > 0.95));
    if (fastDirty && abs(HPrev - meanM) > max(0.22, 1.8 * eDirty)) {
        float cutNow = abs(HPrev - meanM) > 0.30 ? max(decayedCut, surfaceCut) : decayedCut;
        float nOut = cleanFlip ? -0.0625 : encodeShadowCutN(cutNow);
        shadowHistoryOut[pixel] = float4(v, v * v, nOut, clamp(dProp, 0.0, shadowMaxHalf));
        return;
    }
    if (nEff >= 3.5 && abs(HPrev - meanM) > 3.0 * e) {
        shadowHistoryOut[pixel] = float4(v, v * v, encodeShadowCutN(decayedCut), clamp(dProp, 0.0, shadowMaxHalf));
        return;
    }

    float clampK = fastDirty ? 1.25 : 2.0;
    float clampE = fastDirty ? eDirty : e;
    float loH = saturate(meanM - clampK * clampE);
    float hiH = saturate(meanM + clampK * clampE);
    if (fastDirty && (maxV - minV) < 0.01) {
        loH = max(loH, minV);
        hiH = min(hiH, maxV);
    }
    float cutOut = decayedCut;
    HPrev = clamp(HPrev, loH, hiH);

    float baseMaxConf = scaleChanged ? 8.0 : 6.0;
    float maxConf = baseMaxConf;
    if (fastDirty) {
        maxConf = 2.0;
    } else if (slowDirty) {
        float dWindMove = dirtyInfo.y > 0.0 ? dirtyInfo.y : (dTest > 0.0 ? dTest : DPrev);
        maxConf = min(windHistoryLimit(dWindMove, tanRho, dirtyInfo.x), baseMaxConf);
    }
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
    float nOut = cutOut > 0.01 ? encodeShadowCutN(cutOut) : -confNext;
    shadowHistoryOut[pixel] = float4(saturate(HNext), saturate(H2Next), nOut, clamp(DNext, 0.0, shadowMaxHalf));
}
