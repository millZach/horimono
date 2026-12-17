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
        float3 n = normalize(normalMap[pixel].xyz);
        if (opticsMap[pixel].y > 0 && dot(n,l) < 0) n = -n;
        float3 delta = frame.skyLight.w * disk(l, sample2D(pixel, 1));
        float3 v = normalize(frame.eyeHours.xyz - p);
#ifdef TATARA_COOKED
        int profile = surfaceProfile(motionMap[pixel].w);
        if (isSkinProfile(profile)) {
            // Facial brows sit 0.35-0.54 mm above skin; use a tighter local bias on skin.
            float3 g = decodeOctUnorm(float2(baseMap[pixel].a, opticsMap[pixel].x));
            float3 l0 = normalize(l + delta), l1 = normalize(l - delta);
            float v0 = (frame.controls.y & Effect::shadows) == 0 ? 1 :
                       (dot(g, l0) <= 0 || dot(n, l0) <= 0 ? 0 :
                        (occluded(rayOrigin(p, g, v, .00022), l0, rayLimit) ? 0 : 1));
            float v1 = (frame.controls.y & Effect::shadows) == 0 ? 1 :
                       (dot(g, l1) <= 0 || dot(n, l1) <= 0 ? 0 :
                        (occluded(rayOrigin(p, g, v, .00022), l1, rayLimit) ? 0 : 1));
            shadow = .5 * (v0 + v1);
        } else if (isEyeGlobeProfile(profile)) {
            // Recessed iris sits ~2 mm behind lid margins; use 0.05 mm bias to preserve lid/lash shadow.
            shadow = .5 * (visibility(p, n, normalize(l + delta), v, .00005)
                         + visibility(p, n, normalize(l - delta), v, .00005));
        } else {
            shadow = .5 * (visibility(p,n,normalize(l+delta),v) + visibility(p,n,normalize(l-delta),v));
        }
#else
        shadow = .5 * (visibility(p,n,normalize(l+delta),v) + visibility(p,n,normalize(l-delta),v));
#endif
    }
    shadowOut[pixel] = shadow;
}
