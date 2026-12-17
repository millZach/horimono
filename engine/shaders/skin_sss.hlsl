#include "scene.hlsli"
#include "skin.hlsli"
[[vk::binding(42)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> skinXOut;

[numthreads(8, 8, 1)]
void skinBlurXCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    int profile = surfaceProfile(motionMap[pixel].w);
    if (!isScatterProfile(profile)) return;
    float depth = depthMap[pixel];
    if (depth == 0) return;
    if (isEyeGlobeProfile(profile) && baseMap[pixel].a <= 0.25) {
        skinXOut[pixel] = float4(clampHalfPos3(skinDMap[pixel].rgb), 1);
        return;
    }

    float2 uv = (pixel + .5) * frame.size.zw;
    float3 P = worldPoint(uv, depth);
    float3 Up = skinSmoothNormalAt(pixel, profile);
    float viewZ = mul(frame.vp, float4(P, 1)).w;
    float3 blurred = skinBurleyAxis(skinDMap, pixel, int2(1, 0), profile, P, Up, viewZ);
    skinXOut[pixel] = float4(clampHalfPos3(blurred), 1);
}
