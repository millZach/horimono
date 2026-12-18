#include "ray.hlsli"
#include "shadow_common.hlsli"
[[vk::binding(50)]] [[vk::image_format("r32ui")]] RWTexture2D<uint> shadowRawOut;
[[vk::binding(52)]] [[vk::image_format("r32ui")]] RWTexture2D<uint> shadowGuideOut;

// Isolated sun visibility query returning continuous transmittance in [0, 1]
// and nearest attenuating blocker distance in metres (0 on miss).
// On cooked scenes, multilayer fractional hair transmittance accumulates inside
// shadowTransmittanceDist() while keeping opaque and ordinary MASK hits exact.
float2 traceSun(float3 p, float3 n, float3 l, float3 toSource,
                float baseBias = .00125, float receiverWidth = 0.0,
                float tanAngularRadius = 0.0, bool twoSided = false) {
    if ((frame.controls.y & Effect::shadows) == 0) return float2(1.0, 0.0);
    if (!twoSided && dot(n, l) <= 0.0) return float2(0.0, 0.0);
#ifdef TATARA_HAIR
    float2 domUv;
    float domZ;
    bool useHairDom = inHairDomBox(p, domUv, domZ);
    uint rayMask = useHairDom ? 0x01 : 0x03;
#endif
    RayDesc ray;
    ray.Origin = twoSided ? p + (dot(n, l) >= 0.0 ? n : -n) * offsetFor(p, baseBias)
                          : rayOrigin(p, n, toSource, baseBias);
    ray.Direction = l;
    ray.TMin = 0.0;
    ray.TMax = rayLimit;
#ifdef TATARA_HAIR
    float2 res;
#ifdef TATARA_COOKED
    float rw = receiverWidth > 0.0 ? receiverWidth : 2.0 * length(frame.eyeHours.xyz - p) / max(1.0, frame.projInfo.x);
    float tanR = tanAngularRadius > 0.0 ? tanAngularRadius : frame.skyLight.w;
    res = shadowTransmittanceDist(ray, rw, tanR, rayMask);
#else
    Hit hit = trace(ray, RAY_FLAG_NONE, rayMask);
    res = !hit.found ? float2(1.0, 0.0) : float2(0.0, clamp(hit.distance, 1e-4, shadowMaxHalf));
#endif
    if (useHairDom) {
        float3 dom = sampleHairDomFull(p + n * 0.0003, 0.0002);
        res.x *= dom.x;
        if (dom.x < 0.99 && dom.z > 0.0)
            res.y = res.y > 0.0 ? min(res.y, dom.z) : clamp(dom.z, 1e-4, shadowMaxHalf);
    }
    return res;
#else
#ifdef TATARA_COOKED
    float rw = receiverWidth > 0.0 ? receiverWidth : 2.0 * length(frame.eyeHours.xyz - p) / max(1.0, frame.projInfo.x);
    float tanR = tanAngularRadius > 0.0 ? tanAngularRadius : frame.skyLight.w;
    return shadowTransmittanceDist(ray, rw, tanR);
#else
    Hit hit = trace(ray, RAY_FLAG_NONE);
    if (!hit.found) return float2(1.0, 0.0);
    return float2(0.0, clamp(hit.distance, 1e-4, shadowMaxHalf));
#endif
#endif
}

float3 reconstructGeometricNormal(int2 pixel, int2 limit, float3 p, float z, bool skinned, float3 fallback, out bool unreliable) {
    int2 pL = int2(max(pixel.x - 1, 0), pixel.y);
    int2 pR = int2(min(pixel.x + 1, limit.x), pixel.y);
    int2 pU = int2(pixel.x, max(pixel.y - 1, 0));
    int2 pD = int2(pixel.x, min(pixel.y + 1, limit.y));

    float dL = depthMap[pL], dR = depthMap[pR], dU = depthMap[pU], dD = depthMap[pD];
    bool okL = pL.x != pixel.x && dL > 1e-7 && ((motionMap[pL].z < 0) == skinned);
    bool okR = pR.x != pixel.x && dR > 1e-7 && ((motionMap[pR].z < 0) == skinned);
    bool okU = pU.y != pixel.y && dU > 1e-7 && ((motionMap[pU].z < 0) == skinned);
    bool okD = pD.y != pixel.y && dD > 1e-7 && ((motionMap[pD].z < 0) == skinned);

    float zL = okL ? linearViewZ(dL) : 0.0;
    float zR = okR ? linearViewZ(dR) : 0.0;
    float zU = okU ? linearViewZ(dU) : 0.0;
    float zD = okD ? linearViewZ(dD) : 0.0;

    unreliable = false;
    if ((!okL && !okR) || (!okU && !okD)) {
        unreliable = true;
        return fallback;
    }

    bool useR = okR && (!okL || abs(zR - z) < abs(z - zL));
    bool useD = okD && (!okU || abs(zD - z) < abs(z - zU));
    float dzX = useR ? abs(zR - z) : abs(z - zL);
    float dzY = useD ? abs(zD - z) : abs(z - zU);
    if (max(dzX, dzY) > max(0.08 * z, 0.05)) {
        unreliable = true;
        return fallback;
    }

    float3 px = useR ? worldPoint((float2(pR) + 0.5) * frame.size.zw, dR) - p
                     : p - worldPoint((float2(pL) + 0.5) * frame.size.zw, dL);
    float3 py = useD ? worldPoint((float2(pD) + 0.5) * frame.size.zw, dD) - p
                     : p - worldPoint((float2(pU) + 0.5) * frame.size.zw, dU);
    float3 ng = cross(px, py);
    float len2 = dot(ng, ng);
    if (!isFinite3(ng) || len2 <= 1e-12) {
        unreliable = true;
        return fallback;
    }
    ng *= rsqrt(len2);
    if (dot(ng, frame.eyeHours.xyz - p) < 0.0) ng = -ng;
    return ng;
}

[numthreads(8, 8, 1)]
void shadowCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = int2(id.xy);
    int2 size = int2(frame.size.xy);
    if (any(pixel >= size)) return;
    float depth = depthMap[pixel];
    float z = linearViewZ(depth);
    if (z <= 0.0) {
        shadowRawOut[pixel] = packShadowRaw(1.0, 0.0);
        shadowGuideOut[pixel] = 0u;
        return;
    }
    float3 p = worldPoint((float2(pixel) + 0.5) * frame.size.zw, depth);
    float3 v = safeNormalize(frame.eyeHours.xyz - p, float3(0, 1, 0));
    float3 shadeN = safeNormalize(normalMap[pixel].xyz, v);
    float4 motion = motionMap[pixel];
    bool skinned = motion.z < 0.0;
    bool unreliable = false;
    float3 geomN = reconstructGeometricNormal(pixel, size - 1, p, z, skinned, shadeN, unreliable);
    shadowGuideOut[pixel] = packShadowGuide(z, geomN, skinned, unreliable);

    float3 l = frame.sun.xyz;
    float3 rayN = shadeN;
    bool transmissive = opticsMap[pixel].y > 0.0;
    if (transmissive && dot(rayN, l) < 0.0) rayN = -rayN;
    // On a sun-facing geometric surface, avoid letting a steep normal-map
    // crevice inject a false zero sample that would darken flat neighbours.
    // Lighting's BRDF still zeroes direct sun wherever dot(shadeN, l) <= 0.
    if (!transmissive && !unreliable && dot(rayN, l) <= 0.0 && dot(geomN, l) > 0.05) {
        rayN = geomN;
    }
    float3 dir = sunSampleDirection(uint2(pixel), frame.controls.x);
#ifdef TATARA_COOKED
    int profile = surfaceProfile(motion.w);
    float receiverW = 2.0 * z / max(1.0, frame.projInfo.x);
    float tanSun = frame.skyLight.w;
    float2 sample;
    if (isHairProfile(profile)) {
        sample = traceSun(p, shadeN, dir, v, .00025, receiverW, tanSun, true);
    } else if (isSkinProfile(profile)) {
        float3 g = decodeOctUnorm(float2(baseMap[pixel].a, opticsMap[pixel].x));
        sample = traceSun(p, g, dir, v, .00022, receiverW, tanSun, false);
    } else if (isEyeGlobeProfile(profile)) {
        sample = traceSun(p, rayN, dir, v, .00005, receiverW, tanSun, false);
    } else {
        sample = traceSun(p, rayN, dir, v, .00125, receiverW, tanSun, false);
    }
#else
    float2 sample = traceSun(p, rayN, dir, v);
#endif
    shadowRawOut[pixel] = packShadowRaw(sample.x, sample.y);
}
