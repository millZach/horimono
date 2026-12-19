#include "scene.hlsli"
[[vk::binding(12)]] Texture2D<float4> hdr;
[[vk::binding(20)]] Texture2D<float4> lastFrame;
[[vk::binding(21)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> resolvedOut;
#ifdef TATARA_COOKED
[[vk::binding(46)]] Texture2D<float4> opticsTrans;
#endif

float3 sceneHdrAt(int2 q) {
    float3 c = clampHalfPos3(hdr[q].rgb);
#ifdef TATARA_COOKED
    if (inClearBounds(q)) {
        float4 o = opticsTrans[q];
        if (isFinite4(o))
            c = clampHalfPos3(o.rgb + (1.0 - saturate(o.a)) * c);
    }
#endif
    return c;
}

float2 withinImage(float2 uv, float2 texel) {
    return clamp(uv, .5*texel, 1-.5*texel);
}

float4 finiteResolved(float4 v) {
    return float4(all(isfinite(v.rgb)) ? clamp(v.rgb, -maxHalf, maxHalf) : 0,
                  isfinite(v.a) ? clamp(v.a, -maxHalf, maxHalf) : 0);
}

// A five-tap Catmull-Rom reconstruction avoids repeatedly blurring the
// moving history. Combine the two central weights on each axis in hardware
// and renormalize the cross after omitting the four small corner terms.
float3 historyColor(float2 uv, float2 activeDims, float2 allocDims, float2 allocInv) {
    float2 pixel = uv * activeDims - .5;
    float2 f = frac(pixel);
    float2 left = -.5 * f * (1-f) * (1-f);
    float2 right = -.5 * f*f * (1-f);
    float2 middle = 1 - left - right;
    float2 shift = f*(.5 + f*(2 - 1.5*f)) / middle;
    float2 center = floor(pixel) + .5 + shift;
    float3 sum = lastFrame.SampleLevel(repeatSampler, activePxUV(center, activeDims, allocDims, allocInv), 0).rgb
                 * middle.x * middle.y;
    [unroll] for (int i = 0; i < 2; ++i) {
        float2 side = i == 0 ? left : right;
        float2 d = (i == 0 ? -1 : 2) - shift;
        float2 x = activePxUV(center + float2(d.x, 0), activeDims, allocDims, allocInv);
        float2 y = activePxUV(center + float2(0, d.y), activeDims, allocDims, allocInv);
        sum += lastFrame.SampleLevel(repeatSampler, x, 0).rgb * side.x * middle.y;
        sum += lastFrame.SampleLevel(repeatSampler, y, 0).rgb * side.y * middle.x;
    }
    return sum / (1 - (1-middle.x)*(1-middle.y));
}

// Integrate each quadrant of the new pixel with one bilinear tap.
// During automatic scaling each half-width covers at most one source texel.
float3 shrinkHistory(float2 uv, float2 activeDims, float2 allocDims, float2 allocInv) {
    float2 pixel = uv * activeDims;
    float2 center = floor(pixel) + .5;
    float2 radius = .5 * activeDims * frame.size.zw;
    float2 a = activePxUV(center - saturate(1 - frac(pixel) / radius), activeDims, allocDims, allocInv);
    float2 b = activePxUV(center + saturate(1 - (1 - frac(pixel)) / radius), activeDims, allocDims, allocInv);
    return .25 * (lastFrame.SampleLevel(repeatSampler, a, 0).rgb +
                  lastFrame.SampleLevel(repeatSampler, b, 0).rgb +
                  lastFrame.SampleLevel(repeatSampler, float2(a.x, b.y), 0).rgb +
                  lastFrame.SampleLevel(repeatSampler, float2(b.x, a.y), 0).rgb);
}

// Reproject the history in unjittered pixel space. The history alpha holds
// view depth, allowing disocclusions to start fresh even on a moving mesh.
[numthreads(8, 8, 1)]
void temporalCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float4 current = hdr[pixel];
    if (frame.controls.z != View::lit) {
        resolvedOut[pixel] = finiteResolved(current);
        return;
    }
    current.rgb = sceneHdrAt(pixel);
    float4 motionFull = motionMap[pixel];
    float3 motion = motionFull.xyz;
    float2 uv = (pixel + .5) * frame.size.zw;
    if (current.a == 0) {
        float3 direction = worldRay(uv);
        float4 prev = mul(frame.previousVP, float4(direction, 0));
        motion.xy = .5 * prev.xy / max(.001, prev.w) + .5 - (uv - frame.jitter.xy);
    }
    float reflected = reflectionMap[pixel].a;
    bool polished = isfinite(reflected) && reflected != 0;
    bool skinned = polished ? reflected < 0 : motion.z < 0;
    motion.z = abs(motion.z);
    if (polished) {
        uint packed = mirrorMap[pixel].x;
        motion.xy = f16tof32(uint2(packed, packed >> 16));
        // A skinned hit moves independently of the plane.
        if (skinned) {
            current.a -= reflected;
            motion.z -= reflected;
        }
    }
    if (skinned) current.a = -current.a;
    float2 prevUV = uv + motion.xy;
    if ((frame.controls.y & Effect::filter) == 0 || frame.controls.w == 0 ||
        !all(isfinite(motion)) || !isfinite(current.a) || any(prevUV <= 0) || any(prevUV >= 1)) {
        resolvedOut[pixel] = finiteResolved(current);
        return;
    }

    float travel = length(motion.xy * frame.size.xy);
    // Reproject in normalized coordinates. On a scale change the previous
    // active corner has its own dimensions inside the shared backing image.
    float2 prevDims = frame.prevSize.xy;
    float2 allocDims = frame.allocSize.xy;
    float2 allocInv = frame.allocSize.zw;
    float2 historyUV = activeTexUV(prevUV, prevDims, allocDims, allocInv);
#ifdef TATARA_COOKED
    // The outer taps of the Catmull-Rom filter can carry a silhouette
    // into the background even when the centre sample is clear. Check
    // signed coverage across its full 4x4 footprint before mixing colours.
    // On stochastic hair card edges and holes, preserve a bounded bilinear
    // composite history instead of flashing single-frame alpha samples.
    bool mixed = false;
    float2 prevPx = prevUV * prevDims;
    [unroll] for (int y = -1; y <= 1; y += 2) {
        [unroll] for (int x = -1; x <= 1; x += 2) {
            float2 tap = activePxUV(prevPx + float2(x, y), prevDims, allocDims, allocInv);
            float4 z = lastFrame.GatherAlpha(repeatSampler, tap);
            mixed |= any(!isfinite(z)) || any((z < 0) != skinned);
        }
    }
    bool centerHair = isHairProfile(surfaceProfile(motionFull.w));
    bool nearHair = centerHair;
    float2 hairVel = motion.xy;
    if (!centerHair && (mixed || skinned)) {
        float bestZ = 1e9;
        [unroll] for (int hy = -1; hy <= 1; ++hy) {
            [unroll] for (int hx = -1; hx <= 1; ++hx) {
                int2 hq = clamp(pixel + int2(hx, hy), 0, int2(frame.size.xy) - 1);
                float4 hm = motionMap[hq];
                if (all(isfinite(hm.xyz)) && isHairProfile(surfaceProfile(hm.w))) {
                    float hz = abs(hm.z);
                    if (hz < bestZ) {
                        bestZ = hz;
                        hairVel = hm.xy;
                        nearHair = true;
                    }
                }
            }
        }
    }
    bool hairComposite = false;
    if (mixed) {
        if (!nearHair) {
            resolvedOut[pixel] = finiteResolved(current);
            return;
        }
        float2 hPrevUV = uv + hairVel;
        if (!all(isfinite(hPrevUV)) || any(hPrevUV <= 0) || any(hPrevUV >= 1)) {
            resolvedOut[pixel] = finiteResolved(current);
            return;
        }
        prevUV = hPrevUV;
        historyUV = activeTexUV(prevUV, prevDims, allocDims, allocInv);
        travel = length(hairVel * frame.size.xy);
        hairComposite = true;
    } else if (nearHair) {
        hairComposite = true;
    }
#endif
    float4 history = (travel <= 0.001 && all(prevDims == frame.size.xy))
                   ? lastFrame[pixel]
                   : lastFrame.SampleLevel(repeatSampler, historyUV, 0);
    bool centerValid = all(isfinite(current.rgb));
    float3 low = centerValid ? current.rgb : maxHalf, high = centerValid ? current.rgb : 0;
    float3 mean = 0, squares = 0, centeredColor = 0;
    float totalWeight = 0;
    uint validCount = 0;
    float2 shift = frame.jitter.xy * frame.size.xy;
#ifdef TATARA_COOKED
    bool nearClear = frame.clearBounds.x < frame.clearBounds.z &&
                     pixel.x + 1 >= int(frame.clearBounds.x) &&
                     pixel.y + 1 >= int(frame.clearBounds.y) &&
                     pixel.x - 1 < int(frame.clearBounds.z) &&
                     pixel.y - 1 < int(frame.clearBounds.w);
    [branch] if (nearClear) {
        [unroll] for (int y = -1; y <= 1; ++y) {
            [unroll] for (int x = -1; x <= 1; ++x) {
                int2 q = clamp(pixel + int2(x,y), 0, int2(frame.size.xy) - 1);
                float3 sampleColor = sceneHdrAt(q);
                if (all(isfinite(sampleColor))) {
                    low = min(low, sampleColor);
                    high = max(high, sampleColor);
                    float2 offset = float2(x,y) - shift;
                    float w = saturate(1 - dot(offset,offset));
                    if (w > 0) {
                        centeredColor += sampleColor * (w*w);
                        totalWeight += w*w;
                    }
                    mean += sampleColor;
                    squares += sampleColor * sampleColor;
                    ++validCount;
                }
            }
        }
    } else
#endif
    {
        [unroll] for (int y = -1; y <= 1; ++y) {
            [unroll] for (int x = -1; x <= 1; ++x) {
                int2 q = clamp(pixel + int2(x,y), 0, int2(frame.size.xy) - 1);
                float3 sampleColor = hdr[q].rgb;
                if (all(isfinite(sampleColor))) {
                    low = min(low, sampleColor);
                    high = max(high, sampleColor);
                    float2 offset = float2(x,y) - shift;
                    float w = saturate(1 - dot(offset,offset));
                    if (w > 0) {
                        centeredColor += sampleColor * (w*w);
                        totalWeight += w*w;
                    }
                    mean += sampleColor;
                    squares += sampleColor * sampleColor;
                    ++validCount;
                }
            }
        }
    }
    if (validCount == 0) {
        resolvedOut[pixel] = finiteResolved(float4(0, 0, 0, current.a));
        return;
    }
    if (validCount == 9) {
        mean /= 9;
        squares /= 9;
    } else {
        mean /= validCount;
        squares /= validCount;
    }
    float3 sigma = sqrt(max(0, squares - mean * mean));
    // A compact reconstruction kernel recentres each subpixel sample
    // without widening edges that already fall at the pixel centre.
    current.rgb = totalWeight > 0 ? centeredColor / totalWeight : mean;
    float moving = saturate(travel * 2);
    float shadowSample = shadowMap[pixel];
    float shadowK = (isfinite(shadowSample) && shadowSample < -1.5) ? floor(-shadowSample * 0.5) : 0.0;
    float shadowCut = saturate(shadowK * (1.0 / 16.0));
    bool hardShadowCut = shadowK > 16.5;
    float3 radius = lerp(3.0, 1.4, moving) * sigma;
    float3 margin = (mean + .04) * lerp(.21, .02, moving) * (1.0 - shadowCut);
    low = max(low, mean - radius) - margin;
    high = min(high, mean + radius) + margin;
    float3 prior = history.rgb;
#ifdef TATARA_COOKED
    if (!hairComposite)
#endif
    {
        if (any(prevDims > frame.size.xy))
            prior = shrinkHistory(prevUV, prevDims, allocDims, allocInv);
        else if (travel > .035 || any(prevDims < frame.size.xy))
            prior = historyColor(prevUV, prevDims, allocDims, allocInv);
    }
    bool historyValid = all(isfinite(prior)) && isfinite(history.w);
    float3 clampedPrior = historyValid ? clamp(prior, low, high) : current.rgb;
#ifdef TATARA_COOKED
    if (hairComposite) {
        // Keep multi-frame stochastic strand coverage intact when still or slow;
        // tighten back to the 3x3 neighbourhood clamp during motion to avoid trails.
        float clampAmt = smoothstep(0.05, 0.45, moving);
        float3 hairPrior = historyValid ? lerp(prior, clampedPrior, clampAmt) : current.rgb;
        float weight = max(1.0 / (frame.controls.x + 1), lerp(.0625, .24, moving));
        weight = max(weight, frame.jitter.z);
        float3 outHair = historyValid ? lerp(hairPrior, current.rgb, weight) : current.rgb;
        resolvedOut[pixel] = finiteResolved(float4(outHair, current.a));
        return;
    }
#endif
    // Distant skyline geometry (> 1 km, e.g. thin orbital truss/craft) has sub-pixel rails
    // whose 3x3 neighbourhood misses on many jitter phases. Preserve accumulated sub-pixel
    // coverage when still/slow (camera cuts already invalidate all history via controls.w == 0).
    bool isFarOrSkyCur = (current.a == 0.0 || current.a > 1000.0);
    bool isFarOrSkyHist = (history.w == 0.0 || history.w > 1000.0);
    bool farSkyGeo = isFarOrSkyCur && isFarOrSkyHist && !skinned && !polished &&
                     (current.a > 1000.0 || history.w > 1000.0);
    float skyClampAmt = smoothstep(0.05, 0.5, moving);
    prior = (farSkyGeo && historyValid) ? lerp(prior, clampedPrior, skyClampAmt) : clampedPrior;
    float weight = max(1.0 / (frame.controls.x + 1), lerp(.042, .19, moving));
    // Avoid holding on to the first, noisy result after a camera cut.
    // At a silhouette a changing representative is expected, so retain
    // the temporal coverage there even if its lighting history is short.
    float indirectZ = indirectMap[pixel / 2].w;
    if (isfinite(indirectZ) && indirectZ != 0) {
        uint age = f32tof16(indirectZ) & 7u;
        if (age < 7) {
            float3 contrast = sigma / (mean + .04);
            float flatness = saturate(1 - 9 * max(contrast.x, max(contrast.y, contrast.z)));
            weight = max(weight, flatness / (age + 2));
        }
    }
    float tolerance = .025 * max(1, motion.z);
    if (!historyValid) {
        weight = 1;
    } else if (!farSkyGeo && travel > .035 && abs(abs(history.w) - motion.z) > tolerance) {
        // Bilinear depth straddles silhouettes. Only treat the surface as
        // newly revealed if none of the four underlying samples match.
        float4 depths = lastFrame.GatherAlpha(repeatSampler, historyUV);
        weight = any(and(isfinite(depths), abs(abs(depths) - motion.z) <= tolerance)) ? .42 : 1;
        // Newly exposed pixels have no temporal coverage. Reconstruct
        // their unjittered location from this frame instead.
        float2 centeredLogical = uv + frame.jitter.xy;
        float2 centeredUV = activeTexUV(centeredLogical, frame.size.xy, allocDims, allocInv);
        float3 recentered = hdr.SampleLevel(repeatSampler, centeredUV, 0).rgb;
        if (all(isfinite(recentered))) {
#ifdef TATARA_COOKED
            int2 cpx = clamp(int2(centeredLogical * frame.size.xy), 0, int2(frame.size.xy) - 1);
            if (inClearBounds(cpx)) {
                float4 o = opticsTrans[cpx];
                if (isFinite4(o)) recentered = clampHalfPos3(o.rgb + (1.0 - saturate(o.a)) * clampHalfPos3(recentered));
            }
#endif
            current.rgb = lerp(current.rgb, recentered, .8);
        }
    }
    weight = max(weight, frame.jitter.z);
    // Reflected objects can move independently of the reflecting surface.
    // Trust shiny surfaces less during travel to avoid dragging their image.
    if (polished) weight = max(weight, moving * .29);
    weight = max(weight, hardShadowCut ? 1.0 : shadowCut * 0.85);
    float3 outColor = weight >= 1 ? current.rgb : lerp(prior, current.rgb, weight);
    resolvedOut[pixel] = finiteResolved(float4(outColor, current.a));
}
