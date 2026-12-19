#include "scene.hlsli"

[[vk::binding(22)]] Texture2D<float4> resolved;
[[vk::binding(TATARA_BINDING_EYE_HISTOGRAM)]] RWStructuredBuffer<uint> eyeHistogram;
[[vk::binding(TATARA_BINDING_EYE_EXPOSURE)]] RWStructuredBuffer<EyeExposure> eyeExposure;

groupshared uint localHist[eyeHistogramBins];

uint histogramBin(float y) {
    float logY = y > 0.0 ? clamp(log2(y), eyeMinLogLum, eyeMaxLogLum) : eyeMinLogLum;
    float norm = (logY - eyeMinLogLum) / (eyeMaxLogLum - eyeMinLogLum);
    return min(eyeHistogramBins - 1u, uint(floor(norm * float(eyeHistogramBins - 1u) + 0.5)));
}

void meterPixel(uint2 p, uint2 activeSize) {
    if (p.x >= activeSize.x || p.y >= activeSize.y) return;
    float3 c = resolved[p].rgb;
    if (!all(isfinite(c))) return;
    float y = max(0.0, dot(max(c, 0.0), float3(0.2126, 0.7152, 0.0722)));
    uint bin = histogramBin(y);
    float2 ndc = (float2(p) + 0.5) * frame.size.zw * 2.0 - 1.0;
    float r = saturate(length(ndc) * 0.70710678);
    float centerW = lerp(1.0, 0.5, r);
    float skyW = (depthMap[p] == 0.0) ? eyeSkyWeight : 1.0;
    uint weight = max(1u, uint(floor(centerW * skyW * 40.0 + 0.5)));
    InterlockedAdd(localHist[bin], weight);
}

// Each 16x16 group meters a 512x512 active-corner tile at eighth-resolution
// (eyeMeterStride = 8 in X and Y, 4x4 samples per thread -> 12 workgroups at
// 1080p) into shared memory before flushing nonzero bins to the 256-bin histogram.
[numthreads(16, 16, 1)]
void eyeHistogramCS(uint3 groupId : SV_GroupID, uint3 localId : SV_GroupThreadID, uint groupIndex : SV_GroupIndex) {
    localHist[groupIndex] = 0u;
    GroupMemoryBarrierWithGroupSync();

    uint2 activeSize = uint2(frame.size.xy);
    uint2 tileOrigin = groupId.xy * (64u * eyeMeterStride) + localId.xy * eyeMeterStride;
    [unroll] for (uint sy = 0u; sy < 4u; ++sy) {
        uint oy = tileOrigin.y + sy * (16u * eyeMeterStride);
        if (oy >= activeSize.y) break;
        uint py = min(oy + (eyeMeterStride / 2u), activeSize.y - 1u);
        [unroll] for (uint sx = 0u; sx < 4u; ++sx) {
            uint ox = tileOrigin.x + sx * (16u * eyeMeterStride);
            if (ox >= activeSize.x) break;
            uint px = min(ox + (eyeMeterStride / 2u), activeSize.x - 1u);
            meterPixel(uint2(px, py), activeSize);
        }
    }

    GroupMemoryBarrierWithGroupSync();
    uint count = localHist[groupIndex];
    if (count > 0u) InterlockedAdd(eyeHistogram[groupIndex], count);
}

[numthreads(256, 1, 1)]
void eyeAdaptCS(uint groupIndex : SV_GroupIndex) {
    localHist[groupIndex] = eyeHistogram[groupIndex];
    GroupMemoryBarrierWithGroupSync();
    eyeHistogram[groupIndex] = 0u;

    if (groupIndex != 0u) return;
    // Hold the last lit exposure while any non-lit debug view is open.
    if (frame.eyeParams1.w != 0.0) return;

    uint totalMass = 0u;
    for (uint i = 0u; i < eyeHistogramBins; ++i) totalMass += localHist[i];

    float baseStops = frame.eyeParams0.x;
    float anchorLog2 = frame.eyeParams0.y;
    float minOff = frame.eyeParams0.z;
    float maxOff = frame.eyeParams0.w;

    float meanLog2 = anchorLog2;
    if (totalMass > 0u) {
        float totalF = float(totalMass);
        float lowCut = totalF * eyeLowPercent;
        float highCut = totalF * eyeHighPercent;
        uint cum = 0u;
        float weightedSum = 0.0;
        float keptMass = 0.0;
        for (uint i = 0u; i < eyeHistogramBins; ++i) {
            uint c = localHist[i];
            if (c == 0u) continue;
            float startF = float(cum);
            cum += c;
            float endF = float(cum);
            float kept = max(0.0, min(endF, highCut) - max(startF, lowCut));
            if (kept > 0.0) {
                weightedSum += kept * eyeBinLog2(i);
                keptMass += kept;
            }
        }
        if (keptMass > 0.0) meanLog2 = weightedSum / keptMass;
    }

    float targetStops = eyeTargetStops(baseStops, anchorLog2, meanLog2, minOff, maxOff);
    // Snap exposure on first frame, explicit camera cut, teleport, or time jump,
    // without snapping when only a renderer toggle changes (ADR 0022).
    bool snap = (frame.eyeParams1.z != 0.0);
    float prevStops = eyeExposure[0].adaptedStops;
    if (!isfinite(prevStops)) snap = true;
    float adaptedStops = eyeSmoothStops(prevStops, targetStops, frame.eyeParams1.y, snap);

    EyeExposure outState;
    outState.exposure = exp2(adaptedStops);
    outState.adaptedStops = adaptedStops;
    outState.meanLog2 = meanLog2;
    outState.targetStops = targetStops;
    eyeExposure[0] = outState;
}
