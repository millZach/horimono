#include "indirect.hlsli"
#include "filter.hlsli"
[[vk::binding(11)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hdrOut;

// Sun visibility is temporally accumulated and filtered in its own passes
// before lighting (ADR 0021).
float filteredSun(int2 p) {
    return shadowMap[p];
}

// Reconstruct the half-size ray samples using full-size depth and normal.
float3 indirectAt(int2 p, float3 position) {
    if ((frame.controls.y & Effect::indirect) == 0) return 0;
    int2 cell = p / 2;
    if ((frame.controls.y & Effect::filter) == 0) return indirectMap[cell].rgb;
    float3 n = normalize(normalMap[p].xyz);
    float depth = depthMap[p];
    float3 total = 0;
    float weight = 0;
    [unroll] for (int y = -1; y <= 1; ++y) {
        [unroll] for (int x = -1; x <= 1; ++x) {
            int2 tap = clamp(cell + int2(x,y), 0, (int2(frame.size.xy) - 1) / 2);
            int2 q = indirectPixel(tap);
            float2 distance = q - p;
            float delta = abs(depthMap[q] - depth);
            float w = saturate(dot(n, normalMap[q].xyz));
            w = w*w*w*w * exp2(-.135 * dot(distance, distance) - delta * 7300);
            total += indirectMap[tap].rgb * w;
            weight += w;
        }
    }
    // Thin surfaces may have no matching neighbour. Trace their own
    // radiance instead of borrowing the background or leaving a black gap.
    if (weight < .025) return traceIndirect(p,position,n,normalize(frame.eyeHours.xyz - position));
    return total / weight;
}

[numthreads(8, 8, 1)]
void lightingCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float depth = depthMap[pixel];
    float2 uv = (pixel + .5) * frame.size.zw;
    if (depth == 0) {
        hdrOut[pixel] = frame.controls.z == View::indirect ? 0 : float4(sky(normalize(worldRay(uv))), 0);
        return;
    }
    float3 p = worldPoint(uv, depth);
    float3 v = normalize(frame.eyeHours.xyz - p);
    Surface s = loadSurface(pixel);
    float3 indirect = indirectAt(pixel,p);
    if (frame.controls.z == View::indirect) {
        hdrOut[pixel] = float4(indirectDiffuse(s,indirect,v),0);
        return;
    }
    float3 color = illuminate(s, p, v, filteredSun(pixel), indirect, pixel);
    float3 reflected = filteredReflection(pixel, normalMap[pixel]);
    float3 F = fresnel(lerp(s.reflectance, s.albedo, s.metallic), dot(s.normal, v));
    color += F * reflected * (1 - smoothstep(.32, .65, s.roughness));
    float distance = length(frame.eyeHours.xyz - p);
    hdrOut[pixel] = float4(aerial(color, -v, distance), mul(frame.vp, float4(p, 1)).w);
}
