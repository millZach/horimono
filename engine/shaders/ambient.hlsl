#include "ray.hlsli"
[[vk::binding(16)]] [[vk::image_format("r32f")]] RWTexture2D<float> ambientOut;

[numthreads(8, 8, 1)]
void ambientCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy * 2 >= frame.size.xy)) return;
    int2 pixel = ambientPixel(id.xy);
    float depth = depthMap[pixel];
    float visibility = 0;
    if (depth < 1 && (frame.controls.y & Effect::ambient)) {
        float3 p = worldPoint((pixel + .5) * frame.size.zw, depth);
        float3 n = normalize(normalMap[pixel].xyz);
        visibility = traceAmbient(pixel,p,n);
    }
    ambientOut[id.xy] = visibility;
}
