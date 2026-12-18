#include "indirect.hlsli"
[[vk::binding(16)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> bounceOut;

[numthreads(8, 8, 1)]
void indirectCS(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy * 2 >= frame.size.xy)) return;
    int2 pixel = indirectPixel(id.xy);
    float depth = depthMap[pixel];
    float4 result = 0;
    if (depth > 0 && (frame.controls.y & Effect::indirect)) {
        float3 p = worldPoint((pixel + .5) * frame.size.zw, depth);
        float3 n = safeNormalize(normalMap[pixel].xyz);
        float bias = .00125;
#ifdef TATARA_COOKED
        if (isEyeGlobeProfile(surfaceProfile(motionMap[pixel].w))) bias = .00010;
#endif
        float3 incomingLight = traceIndirect(id.xy, p, n, safeNormalize(frame.eyeHours.xyz - p, n), bias);
        float z = mul(frame.vp, float4(p, 1)).w;
        if (all(isfinite(incomingLight)) && isfinite(z) && z > 0) {
            float signedZ = clamp(motionMap[pixel].z < 0 ? -z : z, -maxHalf, maxHalf);
            result = float4(clamp(incomingLight, 0, maxHalf), signedZ);
        }
    }
    bounceOut[id.xy] = result;
}
