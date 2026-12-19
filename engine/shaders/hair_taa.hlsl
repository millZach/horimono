// Cropped premultiplied hair temporal anti-aliasing and pre-bloom composite over opaque Resolved HDR.
// Hair never writes into opaque depth or opaque TAA history (ADR 0014).
#define TATARA_HAIR 1
#include "ray.hlsli"

[[vk::binding(12, 1)]] Texture2D<float4> hairRawTex;
[[vk::binding(14, 1)]] Texture2D<float4> hairMotionTex;
[[vk::binding(15, 1)]] Texture2D<float4> hairHistPrevTex;
[[vk::binding(16, 1)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hairHistCurrOut;
[[vk::binding(17, 1)]] Texture2D<float4> hairHistCurrTex;
[[vk::binding(18, 1)]] Texture2D<uint> hairTagPrevTex;
[[vk::binding(19, 1)]] [[vk::image_format("r32ui")]] RWTexture2D<uint> hairTagCurrOut;
[[vk::binding(20, 1)]] Texture2D<float4> opaqueResolvedTex;
[[vk::binding(21, 1)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> compositedOut;
[[vk::binding(23, 1)]] Texture2D<float4> opticsGlintIn;
[[vk::binding(24, 1)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> opticsGlintOut;

uint packHairTag(float linZ, uint age) {
    uint zHalf = (isfinite(linZ) && linZ > 0.0) ? (f32tof16(clamp(linZ, 0.05, maxHalf)) & 0xffffu) : 0u;
    return zHalf | (min(age, 63u) << 16u);
}

float unpackTagDepth(uint tag) {
    uint zHalf = tag & 0xffffu;
    return zHalf != 0u ? f16tof32(zHalf) : 0.0;
}

uint unpackTagAge(uint tag) {
    return (tag >> 16u) & 63u;
}

float4 safePremul(float4 v) {
    bool ok = isFinite4(v);
    return float4(select(ok, clamp(v.rgb, 0.0, maxHalf), 0.0),
                  select(ok, saturate(v.a), 0.0));
}

// 5-tap Catmull-Rom premultiplied RGBA sample clamped inside the previous crop rect.
// Uses a 0.51 texel inset whenever prevCropSize < prevAlloc so 8-bit TMU fixed-point rounding
// never pulls from a poisoned allocation margin (ADR 0023).
// Sets valid = false if any raw tap is non-finite so poisoned history resets immediately (like temporal.hlsl).
float4 samplePrevHairCatmullRom(float2 prevLocalPx, float2 prevCropSize, float2 prevAlloc, float2 prevAllocInv, out bool valid) {
    float2 minPx = float2(0.5, 0.5);
    float2 inset = select(prevCropSize < prevAlloc, float2(0.51, 0.51), float2(0.5, 0.5));
    float2 maxPx = max(minPx, prevCropSize - inset);
    float2 p = clamp(prevLocalPx, minPx, maxPx) - 0.5;
    float2 f = frac(p);
    float2 left = -0.5 * f * (1.0 - f) * (1.0 - f);
    float2 right = -0.5 * f * f * (1.0 - f);
    float2 middle = 1.0 - left - right;
    float2 shift = f * (0.5 + f * (2.0 - 1.5 * f)) / middle;
    float2 center = floor(p) + 0.5 + shift;

    float2 cUv = clamp(center, minPx, maxPx) * prevAllocInv;
    float4 sC = hairHistPrevTex.SampleLevel(repeatSampler, cUv, 0);
    valid = isFinite4(sC);
    float4 sum = safePremul(sC) * (middle.x * middle.y);
    [unroll] for (int i = 0; i < 2; ++i) {
        float2 side = i == 0 ? left : right;
        float2 d = (i == 0 ? -1.0 : 2.0) - shift;
        float2 xUv = clamp(center + float2(d.x, 0.0), minPx, maxPx) * prevAllocInv;
        float2 yUv = clamp(center + float2(0.0, d.y), minPx, maxPx) * prevAllocInv;
        float4 sX = hairHistPrevTex.SampleLevel(repeatSampler, xUv, 0);
        float4 sY = hairHistPrevTex.SampleLevel(repeatSampler, yUv, 0);
        valid = valid && isFinite4(sX) && isFinite4(sY);
        sum += safePremul(sX) * (side.x * middle.y);
        sum += safePremul(sY) * (side.y * middle.x);
    }
    float norm = 1.0 - (1.0 - middle.x) * (1.0 - middle.y);
    float4 outVal = sum / max(norm, 1e-4);
    valid = valid && isFinite4(outVal);
    return safePremul(outVal);
}

// Integrate each quadrant of the new pixel with one bilinear tap on scale-down
// (crop-space equivalent of temporal.hlsl's shrinkHistory).
float4 shrinkPrevHairHistory(float2 prevLocalPx, float2 prevCropSize, float2 prevAlloc, float2 prevAllocInv, out bool valid) {
    float2 minPx = float2(0.5, 0.5);
    float2 inset = select(prevCropSize < prevAlloc, float2(0.51, 0.51), float2(0.5, 0.5));
    float2 maxPx = max(minPx, prevCropSize - inset);
    float2 center = floor(prevLocalPx) + 0.5;
    float2 radius = 0.5 * float2(hairParams.prevRenderSize.xy) * frame.size.zw;
    float2 a = clamp(center - saturate(1.0 - frac(prevLocalPx) / radius), minPx, maxPx) * prevAllocInv;
    float2 b = clamp(center + saturate(1.0 - (1.0 - frac(prevLocalPx)) / radius), minPx, maxPx) * prevAllocInv;
    float4 t0 = hairHistPrevTex.SampleLevel(repeatSampler, a, 0);
    float4 t1 = hairHistPrevTex.SampleLevel(repeatSampler, b, 0);
    float4 t2 = hairHistPrevTex.SampleLevel(repeatSampler, float2(a.x, b.y), 0);
    float4 t3 = hairHistPrevTex.SampleLevel(repeatSampler, float2(b.x, a.y), 0);
    valid = isFinite4(t0) && isFinite4(t1) && isFinite4(t2) && isFinite4(t3);
    return safePremul(0.25 * (safePremul(t0) + safePremul(t1) + safePremul(t2) + safePremul(t3)));
}

[numthreads(8, 8, 1)]
void hairTaaCS(uint3 id : SV_DispatchThreadID) {
    uint2 cropSize = hairParams.cropRect.zw;
    if (id.x >= cropSize.x || id.y >= cropSize.y) return;
    int2 localPix = int2(id.xy);
    int2 fullPix = int2(hairParams.cropRect.xy) + localPix;

    float4 curr = safePremul(hairRawTex.Load(int3(localPix, 0)));
    float4 mot = hairMotionTex.Load(int3(localPix, 0));
    bool motOk = isFinite4(mot);
    float2 motionXY = motOk ? clamp(mot.xy, -64.0, 64.0) : float2(0.0, 0.0);
    float currZ = (motOk && mot.z > 0.0) ? mot.z : 0.0;
    float expectedPrevZ = (motOk && mot.w > 0.0) ? mot.w : currZ;

    bool taaEnabled = (frame.controls.z == View::lit) &&
                      ((frame.controls.y & Effect::filter) != 0u) &&
                      (frame.controls.w != 0u) &&
                      ((hairParams.proxyCounts.w & 2u) == 0u) &&
                      (hairParams.prevCropRect.z > 0u) &&
                      (hairParams.prevCropRect.w > 0u);

    if (!taaEnabled) {
        hairHistCurrOut[localPix] = curr;
        hairTagCurrOut[localPix] = curr.a > 1e-4 ? packHairTag(currZ, 1u) : 0u;
        return;
    }

    float2 prevCropMin = float2(hairParams.prevCropRect.xy);
    float2 prevCropSize = float2(hairParams.prevCropRect.zw);
    float2 prevAlloc = max(float2(1.0, 1.0), float2(hairParams.allocExtents.zw));
    float2 prevAllocInv = 1.0 / prevAlloc;
    float2 prevRenderDim = float2(max(1u, hairParams.prevRenderSize.x), max(1u, hairParams.prevRenderSize.y));
    float2 currUv = (float2(fullPix) + 0.5) * frame.size.zw;
    int2 prevCropMax = int2(hairParams.prevCropRect.zw) - 1;
    int2 cropMax = int2(cropSize) - 1;

    // Empty current pixel: zero immediately on moving hair or clear background so fast head turns
    // and wind gusts never leave a ghost trail; when one jitter phase misses a still silhouette,
    // bang tip or loose wisp, preserve history bounded by the 3x3 neighborhood like temporal.hlsl.
    if (curr.a <= 1e-4) {
        float maxNeighA = 0.0;
        float3 maxNeighRgb = 0.0;
        float2 neighMot = float2(0.0, 0.0);
        float minTravel = 1e9;
        [unroll] for (int dy = -1; dy <= 1; ++dy) {
            [unroll] for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int2 q = clamp(localPix + int2(dx, dy), int2(0, 0), cropMax);
                float4 nr = safePremul(hairRawTex.Load(int3(q, 0)));
                if (nr.a > 1e-4) {
                    maxNeighA = max(maxNeighA, nr.a);
                    maxNeighRgb = max(maxNeighRgb, nr.rgb);
                    float4 nm = hairMotionTex.Load(int3(q, 0));
                    if (isFinite4(nm)) {
                        float tr = length(nm.xy * frame.size.xy);
                        if (tr < minTravel) {
                            minTravel = tr;
                            neighMot = nm.xy;
                        }
                    }
                }
            }
        }
        if (maxNeighA <= 1e-4 || minTravel >= 0.45) {
            hairHistCurrOut[localPix] = float4(0.0, 0.0, 0.0, 0.0);
            hairTagCurrOut[localPix] = 0u;
            return;
        }
        float2 prevLocal = (currUv + neighMot) * prevRenderDim - prevCropMin;
        if (any(prevLocal < 0.0) || any(prevLocal >= prevCropSize)) {
            hairHistCurrOut[localPix] = float4(0.0, 0.0, 0.0, 0.0);
            hairTagCurrOut[localPix] = 0u;
            return;
        }
        float4 prevH;
        bool prevHValid = true;
        if (any(hairParams.prevRenderSize.xy > uint2(frame.size.xy))) {
            prevH = shrinkPrevHairHistory(prevLocal, prevCropSize, prevAlloc, prevAllocInv, prevHValid);
        } else {
            float2 inset = select(prevCropSize < prevAlloc, float2(0.51, 0.51), float2(0.5, 0.5));
            float2 prevUv = clamp(prevLocal, float2(0.5, 0.5), max(float2(0.5, 0.5), prevCropSize - inset)) * prevAllocInv;
            float4 rawPrev = hairHistPrevTex.SampleLevel(repeatSampler, prevUv, 0);
            prevHValid = isFinite4(rawPrev);
            prevH = safePremul(rawPrev);
        }
        if (!prevHValid || prevH.a <= 1e-4) {
            hairHistCurrOut[localPix] = float4(0.0, 0.0, 0.0, 0.0);
            hairTagCurrOut[localPix] = 0u;
            return;
        }
        // Bound history by the 3x3 neighborhood and blend gently toward 0 on a missed jitter phase
        // while keeping the previous depth tag so the next covered jitter phase does not reset age.
        float clampedA = min(prevH.a, maxNeighA);
        float3 clampedRgb = min(prevH.rgb * (clampedA / max(prevH.a, 1e-4)), maxNeighRgb);
        float blendMin = clamp(hairParams.domInfo.z, 0.04, 0.5);
        float wMiss = max(blendMin, frame.jitter.z);
        float4 outFringe = safePremul(float4(clampedRgb, clampedA) * (1.0 - wMiss));
        int2 pNearMiss = clamp(int2(floor(prevLocal)), int2(0, 0), prevCropMax);
        uint prevTag = hairTagPrevTex.Load(int3(pNearMiss, 0));
        hairHistCurrOut[localPix] = outFringe;
        hairTagCurrOut[localPix] = outFringe.a > 1e-4 ? prevTag : 0u;
        return;
    }

    // Covered pixel: reproject in normalized screen UVs into previous cropped hair history
    // (preserves history seamlessly across render-scale steps, matching temporal.hlsl).
    float2 motionPx = motionXY * frame.size.xy;
    float travel = length(motionPx);
    float2 prevLocal = (currUv + motionXY) * prevRenderDim - prevCropMin;
    if (any(prevLocal < 0.0) || any(prevLocal >= prevCropSize)) {
        hairHistCurrOut[localPix] = curr;
        hairTagCurrOut[localPix] = packHairTag(currZ, 1u);
        return;
    }

    // Check previous cropped hair tag depth/age using temporal.hlsl's depth tolerance (0.025 * max(1, z)).
    // When nearly stationary, require the nearest previous pixel to match so a departing foreground
    // wisp does not leak through a neighboring dark lock pixel.
    int2 pNear = clamp(int2(floor(prevLocal)), int2(0, 0), prevCropMax);
    int2 pBase = clamp(int2(floor(prevLocal - 0.5)), int2(0, 0), prevCropMax);
    float depthTol = 0.025 * max(1.0, expectedPrevZ);
    bool depthMatch = false;
    uint bestAge = 0u;
    if (travel < 0.25) {
        uint tag = hairTagPrevTex.Load(int3(pNear, 0));
        float pz = unpackTagDepth(tag);
        if (pz > 0.0 && abs(pz - expectedPrevZ) <= depthTol) {
            depthMatch = true;
            bestAge = unpackTagAge(tag);
        }
    } else {
        [unroll] for (int oy = 0; oy <= 1; ++oy) {
            [unroll] for (int ox = 0; ox <= 1; ++ox) {
                int2 pq = clamp(pBase + int2(ox, oy), int2(0, 0), prevCropMax);
                uint tag = hairTagPrevTex.Load(int3(pq, 0));
                float pz = unpackTagDepth(tag);
                if (pz > 0.0 && abs(pz - expectedPrevZ) <= depthTol) {
                    depthMatch = true;
                    bestAge = max(bestAge, unpackTagAge(tag));
                }
            }
        }
    }

    if (!depthMatch) {
        hairHistCurrOut[localPix] = curr;
        hairTagCurrOut[localPix] = packHairTag(currZ, 1u);
        return;
    }

    // Gather 3x3 premultiplied neighborhood stats (RGB and alpha) following temporal.hlsl's
    // neighborhood variance clamp so subpixel jitter averages cleanly instead of snapping to 1 frame.
    float3 meanRgb = 0, sqRgb = 0;
    float meanA = 0, sqA = 0;
    float3 minRgb = curr.rgb, maxRgb = curr.rgb;
    float minA = curr.a, maxA = curr.a;
    float3 recenteredRgb = 0;
    float recenteredA = 0;
    float totalW = 0;
    float2 jitterPx = frame.jitter.xy * frame.size.xy;
    uint validN = 0u;

    [unroll] for (int dy = -1; dy <= 1; ++dy) {
        [unroll] for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(localPix + int2(dx, dy), int2(0, 0), cropMax);
            float4 s = safePremul(hairRawTex.Load(int3(q, 0)));
            minRgb = min(minRgb, s.rgb);
            maxRgb = max(maxRgb, s.rgb);
            minA = min(minA, s.a);
            maxA = max(maxA, s.a);
            meanRgb += s.rgb;
            sqRgb += s.rgb * s.rgb;
            meanA += s.a;
            sqA += s.a * s.a;
            ++validN;
            float2 off = float2(dx, dy) - jitterPx;
            float w = saturate(1.0 - dot(off, off));
            if (w > 0.0) {
                float w2 = w * w;
                recenteredRgb += s.rgb * w2;
                recenteredA += s.a * w2;
                totalW += w2;
            }
        }
    }

    float invN = 1.0 / float(max(1u, validN));
    meanRgb *= invN;
    sqRgb *= invN;
    meanA *= invN;
    sqA *= invN;
    float3 sigmaRgb = sqrt(max(0.0, sqRgb - meanRgb * meanRgb));
    float sigmaA = sqrt(max(0.0, sqA - meanA * meanA));

    float3 currCenteredRgb = totalW > 0.0 ? recenteredRgb / totalW : meanRgb;
    float currCenteredA = totalW > 0.0 ? recenteredA / totalW : meanA;
    float4 currFiltered = safePremul(float4(currCenteredRgb, currCenteredA));

    float4 hist;
    bool histValid = true;
    if (any(hairParams.prevRenderSize.xy > uint2(frame.size.xy))) {
        hist = shrinkPrevHairHistory(prevLocal, prevCropSize, prevAlloc, prevAllocInv, histValid);
    } else if (travel > 0.035 || any(hairParams.prevRenderSize.xy < uint2(frame.size.xy))) {
        hist = samplePrevHairCatmullRom(prevLocal, prevCropSize, prevAlloc, prevAllocInv, histValid);
    } else {
        float2 inset = select(prevCropSize < prevAlloc, float2(0.51, 0.51), float2(0.5, 0.5));
        float2 prevUv = clamp(prevLocal, float2(0.5, 0.5), max(float2(0.5, 0.5), prevCropSize - inset)) * prevAllocInv;
        float4 rawHist = hairHistPrevTex.SampleLevel(repeatSampler, prevUv, 0);
        histValid = isFinite4(rawHist);
        hist = safePremul(rawHist);
    }

    if (!histValid) {
        hairHistCurrOut[localPix] = currFiltered;
        hairTagCurrOut[localPix] = packHairTag(currZ, 1u);
        return;
    }

    float moving = saturate(travel * 2.0);
    float gamma = lerp(3.0, 1.4, moving);
    float marginA = (meanA + 0.04) * lerp(0.12, 0.02, moving);
    float loA = saturate(max(minA, meanA - gamma * sigmaA) - marginA);
    float hiA = saturate(min(maxA, meanA + gamma * sigmaA) + marginA);
    float clampedA = clamp(hist.a, loA, hiA);
    float3 histRgb = hist.a > 1e-4 ? hist.rgb * (clampedA / hist.a) : hist.rgb;

    float3 marginRgb = (meanRgb + 0.004) * lerp(0.15, 0.02, moving);
    float3 loRgb = max(minRgb, meanRgb - gamma * sigmaRgb) - marginRgb;
    float3 hiRgb = min(maxRgb, meanRgb + gamma * sigmaRgb) + marginRgb;
    histRgb = clamp(histRgb, max(0.0, loRgb), max(0.0, hiRgb));

    uint nextAge = min(bestAge + 1u, 32u);
    float blendMin = clamp(hairParams.domInfo.z, 0.04, 0.5);
    float blendMax = clamp(hairParams.domInfo.w, blendMin, 1.0);
    float weight = max(1.0 / float(nextAge), lerp(blendMin, blendMax, saturate(travel * (1.0 / 3.0))));
    weight = max(weight, frame.jitter.z);

    float4 resolved = safePremul(lerp(float4(histRgb, clampedA), currFiltered, weight));
    hairHistCurrOut[localPix] = resolved;
    hairTagCurrOut[localPix] = packHairTag(currZ, nextAge);
}

// Composite temporally resolved premultiplied hair over linear opaque Resolved HDR before Bloom,
// and write hair-attenuated clear-layer eye glints into Composited glint inside clearBounds.
[numthreads(8, 8, 1)]
void hairCompositeCS(uint3 id : SV_DispatchThreadID) {
    int2 pix = int2(id.xy);
    if (any(pix >= int2(frame.size.xy))) return;

    float4 bg = opaqueResolvedTex.Load(int3(pix, 0));
    float3 bgRgb = isFinite3(bg.rgb) ? clamp(bg.rgb, -maxHalf, maxHalf) : 0.0;
    float bgA = isfinite(bg.a) ? clamp(bg.a, -maxHalf, maxHalf) : 0.0;

    float hairAlpha = 0.0;
    float3 outRgb = bgRgb;
    bool active = (hairParams.proxyCounts.w & 1u) != 0u &&
                  (frame.controls.z == View::lit || frame.controls.z == View::indirect);
    if (active) {
        int2 localPix = pix - int2(hairParams.cropRect.xy);
        if (localPix.x >= 0 && localPix.y >= 0 &&
            localPix.x < int(hairParams.cropRect.z) && localPix.y < int(hairParams.cropRect.w)) {
            float4 h = safePremul(hairHistCurrTex.Load(int3(localPix, 0)));
            if (h.a > 1e-5) {
                hairAlpha = h.a;
                outRgb = clampHalfPos3(h.rgb + (1.0 - h.a) * max(0.0, bgRgb));
            }
        }
    }
    compositedOut[pix] = float4(outRgb, bgA);

#ifdef TATARA_COOKED
    if ((hairParams.proxyCounts.w & 8u) != 0u && inClearBounds(pix)) {
        float4 gl = opticsGlintIn.Load(int3(pix, 0));
        if (isFinite4(gl)) {
            float atten = saturate(1.0 - hairAlpha);
            opticsGlintOut[pix] = float4(clampHalfPos3(gl.rgb * atten), saturate(gl.a * atten));
        } else {
            opticsGlintOut[pix] = float4(0.0, 0.0, 0.0, 0.0);
        }
    }
#endif
}
