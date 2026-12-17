#include "ray.hlsli"
[[vk::binding(14)]] [[vk::image_format("r32f")]] RWTexture2D<float> shadowOut;

[numthreads(8, 8, 1)]
void shadowCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float depth = depthMap[pixel];
    float shadow = 1;
    if (depth > 0) {
        float3 p = worldPoint((pixel + .5) * frame.size.zw, depth);
        float3 l = frame.sun.xyz;
        float3 n = safeNormalize(normalMap[pixel].xyz);
        if (opticsMap[pixel].y > 0 && dot(n,l) < 0) n = -n;
        float3 delta = frame.skyLight.w * disk(l, sample2D(pixel, 1));
        float3 v = safeNormalize(frame.eyeHours.xyz - p, n);
        shadow = .5 * (visibility(p,n,normalize(l+delta),v) + visibility(p,n,normalize(l-delta),v));
    }
    shadowOut[pixel] = shadow;
}
