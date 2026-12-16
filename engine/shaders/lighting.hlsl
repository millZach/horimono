#include "light.hlsli"
#include "filter.hlsli"
[[vk::binding(11)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hdrOut;

[numthreads(8, 8, 1)]
void lightingCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float depth = depthMap[pixel];
    float3 p = worldPoint((pixel + .5) * frame.size.zw, depth);
    float3 v = normalize(frame.eyeHours.xyz - p);
    if (depth == 1) {
        hdrOut[pixel] = float4(sky(-v), 0);
        return;
    }
    Surface s = loadSurface(pixel);
    float3 color = illuminate(s, p, v, shadowMap[pixel], ambientAt(pixel), pixel);
    float3 reflected = filteredReflection(pixel, normalMap[pixel]);
    float3 F = fresnel(lerp(s.reflectance, s.albedo, s.metallic), dot(s.normal, v));
    color += F * reflected * (1 - smoothstep(.32, .65, s.roughness));
    float distance = length(frame.eyeHours.xyz - p);
    hdrOut[pixel] = float4(haze(color, -v, distance), mul(frame.vp, float4(p, 1)).w);
}
