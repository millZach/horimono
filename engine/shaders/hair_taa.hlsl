// Cropped premultiplied hair temporal anti-aliasing and pre-bloom composite over opaque Resolved HDR.
// Hair never writes into opaque depth or opaque TAA history (ADR 0014).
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
float4 samplePrevHairCatmullRom(float2 prevLocalPx, float2 prevCropSize, float2 prevAllocInv) {
    float2 minPx = float2(0.5, 0.5);
    float2 maxPx = max(minPx, prevCropSize - 0.5);
    float2 p = clamp(prevLocalPx, minPx, maxPx) - 0.5;
    float2 f = frac(p);
    float2 left = -0.5 * f * (1.0 - f) * (1.0 - f);
    float2 right = -0.5 * f * f * (1.0 - f);
    float2 middle = 1.0 - left - right;
    float2 shift = f * (0.5 + f * (2.0 - 1.5 * f)) / middle;
    float2 center = floor(p) + 0.5 + shift;

    float2 cUv = clamp(center, minPx, maxPx) * prevAllocInv;
    float4 sum = safePremul(hairHistPrevTex.SampleLevel(repeatSampler, cUv, 0)) * (middle.x * middle.y);
    [unroll] for (int i = 0; i < 2; ++i) {
        float2 side = i == 0 ? left : right;
        float2 d = (i == 0 ? -1.0 : 2.0) - shift;
        float2 xUv = clamp(center + float2(d.x, 0.0), minPx, maxPx) * prevAllocInv;
        float2 yUv = clamp(center + float2(0.0, d.y), minPx, maxPx) * prevAllocInv;
        sum += safePremul(hairHistPrevTex.SampleLevel(repeatSampler, xUv, 0)) * (side.x * middle.y);
        sum += safePremul(hairHistPrevTex.SampleLevel(repeatSampler, yUv, 0)) * (side.y * middle.x);
    }
    float norm = 1.0 - (1.0 - middle.x) * (1.0 - middle.y);
    return safePremul(sum / max(norm, 1e-4));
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
    float2 prevAllocInv = 1.0 / max(float2(1.0, 1.0), float2(hairParams.allocExtents.zw));
    int2 prevCropMax = int2(hairParams.prevCropRect.zw) - 1;
    int2 cropMax = int2(cropSize) - 1;

    // Empty current pixel: zero immediately on moving hair or departed lock bulk so fast head turns
    // and wind gusts never leave a ghost trail; gently average tiny jitter-only wisp fringes at rest.
    if (curr.a <= 1e-4) {
        float maxNeighA = 0.0;
        float2 neighMot = float2(0.0, 0.0);
        float minTravel = 1e9;
        [unroll] for (int dy = -1; dy <= 1; ++dy) {
            [unroll] for (int dx = -1; dx <= 1; ++dx) {
                if (dx == 0 && dy == 0) continue;
                int2 q = clamp(localPix + int2(dx, dy), int2(0, 0), cropMax);
                float4 nr = hairRawTex.Load(int3(q, 0));
                if (isFinite4(nr) && nr.a > 1e-4) {
                    maxNeighA = max(maxNeighA, nr.a);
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
        float2 prevLocal = (float2(fullPix) + 0.5 + neighMot * frame.size.xy) - prevCropMin;
        if (any(prevLocal < 0.0) || any(prevLocal >= prevCropSize)) {
            hairHistCurrOut[localPix] = float4(0.0, 0.0, 0.0, 0.0);
            hairTagCurrOut[localPix] = 0u;
            return;
        }
        float2 prevUv = clamp(prevLocal, float2(0.5, 0.5), max(float2(0.5, 0.5), prevCropSize - 0.5)) * prevAllocInv;
        float4 prevH = safePremul(hairHistPrevTex.SampleLevel(repeatSampler, prevUv, 0));
        // Only hold a quiet jitter fringe (prev alpha < 0.25); bulk lock departures drop cleanly to zero.
        if (prevH.a >= 0.25 || prevH.a <= 1e-4) {
            hairHistCurrOut[localPix] = float4(0.0, 0.0, 0.0, 0.0);
            hairTagCurrOut[localPix] = 0u;
            return;
        }
        float wDrop = max(0.18, hairParams.domInfo.z * 2.0);
        float4 outFringe = safePremul(prevH * (1.0 - wDrop));
        hairHistCurrOut[localPix] = outFringe;
        hairTagCurrOut[localPix] = 0u;
        return;
    }

    // Covered pixel: reproject into previous cropped hair history.
    float2 motionPx = motionXY * frame.size.xy;
    float travel = length(motionPx);
    float2 prevLocal = (float2(fullPix) + 0.5 + motionPx) - prevCropMin;
    if (any(prevLocal < 0.0) || any(prevLocal >= prevCropSize)) {
        hairHistCurrOut[localPix] = curr;
        hairTagCurrOut[localPix] = packHairTag(currZ, 1u);
        return;
    }

    // Check previous cropped hair tag depth/age: when nearly stationary, require the exact nearest
    // previous pixel to match depth so a 1-px foreground wisp departing a dark lock never leaks
    // through a neighboring lock pixel's depth match.
    int2 pNear = clamp(int2(floor(prevLocal)), int2(0, 0), prevCropMax);
    int2 pBase = clamp(int2(floor(prevLocal - 0.5)), int2(0, 0), prevCropMax);
    float depthTol = max(0.012 * expectedPrevZ, 0.008);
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

    // Gather 3x3 premultiplied neighborhood stats for tight variance clipping.
    float3 meanRgb = 0, sqRgb = 0;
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
    float3 sigmaRgb = sqrt(max(0.0, sqRgb - meanRgb * meanRgb));

    // Gently recenter subpixel sample on dense interior, preserve crisp center alpha on thin wisps.
    float3 currCenteredRgb = totalW > 0.0 ? lerp(curr.rgb, recenteredRgb / totalW, 0.5) : curr.rgb;
    float currCenteredA = totalW > 0.0 ? lerp(curr.a, recenteredA / totalW, 0.35) : curr.a;
    float4 currFiltered = safePremul(float4(currCenteredRgb, currCenteredA));

    float4 hist;
    if (travel > 0.035) {
        hist = samplePrevHairCatmullRom(prevLocal, prevCropSize, prevAllocInv);
    } else {
        float2 prevUv = clamp(prevLocal, float2(0.5, 0.5), max(float2(0.5, 0.5), prevCropSize - 0.5)) * prevAllocInv;
        hist = safePremul(hairHistPrevTex.SampleLevel(repeatSampler, prevUv, 0));
    }

    float moving = saturate(travel * (1.0 / 2.5));
    // Clamp alpha tightly to current coverage envelope (prevents trails while smoothing +/-12% tent phase),
    // scaling premultiplied RGB proportionally before color clipping so hues stay pure.
    float loA = max(minA, curr.a * lerp(0.75, 0.85, moving) - 0.015 * (1.0 - moving));
    float hiA = min(maxA, curr.a * lerp(1.25, 1.15, moving) + 0.015 * (1.0 - moving));
    float clampedA = clamp(hist.a, loA, hiA);
    float3 histRgb = hist.a > 1e-4 ? hist.rgb * (clampedA / hist.a) : hist.rgb;

    float gamma = lerp(1.8, 0.9, moving);
    float3 margin = (meanRgb + 0.002) * lerp(0.10, 0.02, moving);
    float3 loRgb = max(minRgb, meanRgb - gamma * sigmaRgb) - margin;
    float3 hiRgb = min(maxRgb, meanRgb + gamma * sigmaRgb) + margin;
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

// Composite temporally resolved premultiplied hair over linear opaque Resolved HDR before Bloom.
[numthreads(8, 8, 1)]
void hairCompositeCS(uint3 id : SV_DispatchThreadID) {
    int2 pix = int2(id.xy);
    if (any(pix >= int2(frame.size.xy))) return;

    float4 bg = opaqueResolvedTex.Load(int3(pix, 0));
    float3 bgRgb = isFinite3(bg.rgb) ? clamp(bg.rgb, -maxHalf, maxHalf) : 0.0;
    float bgA = isfinite(bg.a) ? clamp(bg.a, -maxHalf, maxHalf) : 0.0;

    bool active = (hairParams.proxyCounts.w & 1u) != 0u &&
                  (frame.controls.z == View::lit || frame.controls.z == View::indirect);
    if (active) {
        int2 localPix = pix - int2(hairParams.cropRect.xy);
        if (localPix.x >= 0 && localPix.y >= 0 &&
            localPix.x < int(hairParams.cropRect.z) && localPix.y < int(hairParams.cropRect.w)) {
            float4 h = safePremul(hairHistCurrTex.Load(int3(localPix, 0)));
            if (h.a > 1e-5) {
                float3 comp = h.rgb + (1.0 - h.a) * max(0.0, bgRgb);
                compositedOut[pix] = float4(clampHalfPos3(comp), bgA);
                return;
            }
        }
    }
    compositedOut[pix] = float4(bgRgb, bgA);
}
