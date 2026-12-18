#include "indirect.hlsli"
#include "filter.hlsli"
[[vk::binding(11)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hdrOut;

// Sun visibility is temporally accumulated and filtered in its own passes
// before lighting (ADR 0021).
float filteredSun(int2 p) {
    float s = shadowMap[p];
    float decoded = -s - 2.0 * floor(-s * 0.5);
    return select(isfinite(s), saturate(s < 0 ? decoded : s), 1.0);
}

// Reconstruct the half-size ray samples using full-size depth and normal.
float3 indirectAt(int2 p, float3 position) {
    if ((frame.controls.y & Effect::indirect) == 0) return 0;
    int2 cell = p / 2;
    if ((frame.controls.y & Effect::filter) == 0) {
        float3 raw = indirectMap[cell].rgb;
        return all(isfinite(raw)) ? clamp(raw, 0, maxHalf) : 0;
    }
    float3 n = safeNormalize(normalMap[p].xyz);
    float depth = depthMap[p];
    float3 total = 0;
    float weight = 0;
    [unroll] for (int y = -1; y <= 1; ++y) {
        [unroll] for (int x = -1; x <= 1; ++x) {
            int2 tap = clamp(cell + int2(x,y), 0, (int2(frame.size.xy) - 1) / 2);
            int2 q = indirectPixel(tap);
            float4 sample = indirectMap[tap];
            float3 qn = normalMap[q].xyz;
            bool ok = all(bool3(isfinite(dot(sample, sample)), sample.w != 0, isfinite(dot(qn, qn))));
            float2 distance = q - p;
            float delta = abs(depthMap[q] - depth);
            float w = saturate(dot(n, select(ok, qn, 0.0)));
            w = select(ok, w*w*w*w * exp2(-.135 * dot(distance, distance) - delta * 7300), 0.0);
            total += select(ok, sample.rgb, 0.0) * w;
            weight += w;
        }
    }
    // Thin surfaces may have no matching neighbour. Trace their own
    // radiance instead of borrowing the background or leaving a black gap.
    if (weight < .025 || !all(isfinite(total))) {
        float3 traced = traceIndirect(p, position, n, safeNormalize(frame.eyeHours.xyz - position, n));
        return all(isfinite(traced)) ? clamp(traced, 0, maxHalf) : 0;
    }
    return clamp(total / weight, 0, maxHalf);
}

[numthreads(8, 8, 1)]
void lightingCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float depth = depthMap[pixel];
    float2 uv = (pixel + .5) * frame.size.zw;
    if (depth == 0) {
        float3 skyColor = sky(safeNormalize(worldRay(uv), float3(0, 1, 0)));
        hdrOut[pixel] = frame.controls.z == View::indirect ? 0
                      : float4(all(isfinite(skyColor)) ? clamp(skyColor, 0, maxHalf) : 0, 0);
        return;
    }
    float3 p = worldPoint(uv, depth);
    float3 v = safeNormalize(frame.eyeHours.xyz - p, float3(0, 0, 1));
    Surface s = loadSurface(pixel);
    float3 indirect = indirectAt(pixel,p);
    if (frame.controls.z == View::indirect) {
        float3 ind = indirectDiffuse(s, indirect, v);
        hdrOut[pixel] = float4(all(isfinite(ind)) ? clamp(ind, 0, maxHalf) : 0, 0);
        return;
    }
    float3 color = illuminate(s, p, v, filteredSun(pixel), indirect, pixel);
    float3 reflected = filteredReflection(pixel, normalMap[pixel]);
    float3 F = fresnel(lerp(s.reflectance, s.albedo, s.metallic), dot(s.normal, v));
    color += F * reflected * (1 - smoothstep(.32, .65, s.roughness));
    float distance = length(frame.eyeHours.xyz - p);
    float3 outColor = aerial(color, -v, distance);
    float outW = mul(frame.vp, float4(p, 1)).w;
    hdrOut[pixel] = float4(all(isfinite(outColor)) ? clamp(outColor, 0, maxHalf) : 0,
                           isfinite(outW) ? clamp(outW, -maxHalf, maxHalf) : 0);
}
