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
        float3 l0 = safeNormalize(l + delta, l), l1 = safeNormalize(l - delta, l);
#ifdef TATARA_COOKED
        float4 motion = motionMap[pixel];
        int profile = surfaceProfile(motion.w);
        float receiverW = 2.0 * abs(isfinite(motion.z) ? motion.z : 1.0) / max(1.0, frame.projInfo.x);
        float tanSun = frame.skyLight.w;
        if (isHairProfile(profile)) {
            shadow = .5 * (sunVisibility(p, n, l0, v, .00025, receiverW, tanSun, true)
                         + sunVisibility(p, n, l1, v, .00025, receiverW, tanSun, true));
        } else if (isSkinProfile(profile)) {
            float3 g = decodeOctUnorm(float2(baseMap[pixel].a, opticsMap[pixel].x));
            float v0 = dot(n, l0) <= 0 ? 0 : sunVisibility(p, g, l0, v, .00022, receiverW, tanSun);
            float v1 = dot(n, l1) <= 0 ? 0 : sunVisibility(p, g, l1, v, .00022, receiverW, tanSun);
            shadow = .5 * (v0 + v1);
        } else if (isEyeGlobeProfile(profile)) {
            shadow = .5 * (sunVisibility(p, n, l0, v, .00005, receiverW, tanSun)
                         + sunVisibility(p, n, l1, v, .00005, receiverW, tanSun));
        } else {
            shadow = .5 * (sunVisibility(p, n, l0, v, .00125, receiverW, tanSun)
                         + sunVisibility(p, n, l1, v, .00125, receiverW, tanSun));
        }
#else
        shadow = .5 * (visibility(p, n, l0, v) + visibility(p, n, l1, v));
#endif
    }
    shadowOut[pixel] = shadow;
}
