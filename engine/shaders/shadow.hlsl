#include "ray.hlsli"
[[vk::binding(14)]] [[vk::image_format("r32f")]] RWTexture2D<float> shadowOut;

[numthreads(8, 8, 1)]
void shadowCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float depth = depthMap[pixel];
    float shadow = 1;
    if (depth < 1) {
        float3 p = worldPoint((pixel + .5) * frame.size.zw, depth);
        shadow = visibility(p, normalize(normalMap[pixel].xyz), frame.sun.xyz);
    }
    shadowOut[pixel] = shadow;
}
