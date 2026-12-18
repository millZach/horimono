#include "indirect.hlsli"
[[vk::binding(18)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> reflectionOut;
[[vk::binding(28)]] [[vk::image_format("rgba32ui")]] RWTexture2D<uint4> mirrorOut;

float3 traceReflection(float3 p, float3 n, float3 dir, float roughness, uint2 pixel,
                       out float distance, out float3 previousDelta, out uint3 bounce) {
    RayDesc ray;
    ray.Origin = rayOrigin(p, n, safeNormalize(frame.eyeHours.xyz - p, n));
    ray.Direction = dir;
    ray.TMin = 0;
    ray.TMax = rayLimit;
    Hit result = trace(ray, RAY_FLAG_NONE);
    distance = 1000;
    previousDelta = 0;
    bounce = 0;
    if (!result.found) return sky(dir);

    float t = result.distance;
    distance = t;
#ifdef TATARA_HAIR
    bool hitHairProxy = result.instance == HAIR_PROXY_INSTANCE_ID;
    bool skinned = isHitCharacter(result.instance);
    if (skinned) distance = -t;
    float3 hit = ray.Origin + t * dir;
    float lod = footprint(t, .002 + roughness*roughness*.18);
    Surface s = hitSurface(result.instance, result.primitive, result.bary, lod, dir, previousDelta, result.geometry);
    float3 toward = s.normal;
    bool hitHair = hitHairProxy;
#ifdef TATARA_COOKED
    hitHair = hitHair || isHairProfile(s.profile);
    if ((s.transmission > 0 || hitHair) && dot(toward,frame.sun.xyz) < 0) toward = -toward;
#else
    if ((s.transmission > 0 || hitHair) && dot(toward,frame.sun.xyz) < 0) toward = -toward;
#endif
    float2 domUv;
    float domZ;
    bool useDom = hairDomActive() && (hitHairProxy || inHairDomBox(hit, domUv, domZ));
    float sunBias = (hitHairProxy && !useDom) ? 0.012 : (hitHair ? .00025 : .00125);
    float sun = visibility(hit, toward, frame.sun.xyz, -dir, sunBias, useDom ? 0x01 : 0x03);
    if (useDom) sun *= sampleHairDomFull(hit + toward * (hitHairProxy ? 0.0 : 0.0003), hitHairProxy ? 0.0004 : 0.0002).x;
    float3 diffuse = 0;
    if ((frame.controls.y & Effect::indirect) && (s.metallic < 1 || s.roughness > .32)) {
        float4 measured = previousLight(hit + previousDelta, s.normal, skinned);
        if (measured.a != 0) diffuse = measured.rgb;
        else diffuse = traceIndirect(pixel, hit, s.normal, -dir, hitHairProxy ? .00025 : .00125, hitHairProxy ? 0x01 : 0x03);
    }
#else
    bool skinned = false;
#ifdef TATARA_COOKED
    skinned = isCharacterHistory(objects[result.instance]);
    if (skinned) distance = -t;
#endif
    float3 hit = ray.Origin + t * dir;
    float lod = footprint(t, .002 + roughness*roughness*.18);
    Surface s = hitSurface(result.instance, result.primitive, result.bary, lod, dir, previousDelta);
    float3 toward = s.normal;
    bool hitHair = false;
#ifdef TATARA_COOKED
    hitHair = isHairProfile(s.profile);
    if ((s.transmission > 0 || hitHair) && dot(toward,frame.sun.xyz) < 0) toward = -toward;
#else
    if (s.transmission > 0 && dot(toward,frame.sun.xyz) < 0) toward = -toward;
#endif
    float sun = visibility(hit, toward, frame.sun.xyz, -dir, hitHair ? .00025 : .00125);
    float3 diffuse = 0;
    if ((frame.controls.y & Effect::indirect) && (s.metallic < 1 || s.roughness > .32)) {
        float4 measured = previousLight(hit + previousDelta, s.normal, skinned);
        if (measured.a != 0) diffuse = measured.rgb;
        else diffuse = traceIndirect(pixel, hit, s.normal, -dir);
    }
#endif
    // For a mirror, separate incident radiance from the material response.
    // We can then denoise the reflected bounce without blurring a texture,
    // the direct light, a moving silhouette or the reflection of the sky.
    if (roughness < .105 && (frame.controls.y & Effect::filter)) {
        float3 response = indirectDiffuse(s, 1, -dir);
        response = aerial(response, dir, t) - aerial(0, dir, t);
        float3 safeDiffuse = all(isfinite(diffuse)) ? clamp(diffuse, 0, maxHalf) : 0;
        float3 safeResponse = all(isfinite(response)) ? clamp(response, 0, maxHalf) : 0;
        bounce = f32tof16(safeDiffuse) | (f32tof16(safeResponse) << 16);
        diffuse = 0;
    }
    float3 color = illuminate(s, hit, -dir, sun, diffuse, pixel);
    float mirror = s.metallic * (1 - smoothstep(.32, .65, s.roughness));
    if (mirror > 0) {
        // A conductor reflects another direction. Only a ray that escapes
        // the scene sees the environment, even inside another reflection.
        float3 r = reflect(dir, s.normal);
        float3 l = safeNormalize(r + s.roughness * s.roughness * disk(r, sample2D(pixel, 5)), r);
        float3 bounceSpec = incoming(hit, s.normal, l, -dir);
        if (all(isfinite(bounceSpec)))
            color += clamp(bounceSpec, 0, maxHalf) * fresnel(s.albedo, dot(s.normal, -dir)) * mirror;
    }
    return aerial(color, dir, t);
}

[numthreads(8,8,1)]
void reflectionCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float depth = depthMap[pixel];
    float4 n = normalMap[pixel];
    bool skin = false;
    bool eyeGlobe = false;
#ifdef TATARA_COOKED
    int profile = surfaceProfile(motionMap[pixel].w);
    if (isHairProfile(profile) || isClothProfile(profile)) {
        reflectionOut[pixel] = 0;
        return;
    }
    skin = isSkinProfile(profile);
    eyeGlobe = isEyeGlobeProfile(profile);
#endif
    float rTrace = skin ? max(.26, n.w) : n.w;
    if (depth == 0 || (frame.controls.y & Effect::reflections) == 0 || rTrace >= .65) {
        reflectionOut[pixel] = 0;
        return;
    }
    // Smooth mirrors need a ray at every pixel. Broad lobes already
    // gather nearby rays. Reuse the 2x2 representative only when the
    // filter has a strong matching tap, tracing creases at full rate.
    if (rTrace >= .26 && (frame.controls.y & Effect::filter)) {
        int2 q = indirectPixel(pixel / 2);
        float4 other = normalMap[q];
        bool otherSkin = false;
        bool otherGlobe = false;
        bool otherHair = false;
#ifdef TATARA_COOKED
        int otherProfile = surfaceProfile(motionMap[q].w);
        otherSkin = isSkinProfile(otherProfile);
        otherGlobe = isEyeGlobeProfile(otherProfile);
        otherHair = isHairProfile(otherProfile) || isClothProfile(otherProfile);
#endif
        float otherR = otherSkin ? max(.26, other.w) : other.w;
        if (any(q != pixel) && !otherHair && otherSkin == skin && otherGlobe == eyeGlobe && otherR < .65 && abs(rTrace - otherR) < .06 &&
            dot(n.xyz, other.xyz) > .985 && abs(depth - depthMap[q]) < .00016) {
            reflectionOut[pixel] = float4(-1,-1,-1,0);
            return;
        }
    }
    float3 p = worldPoint((pixel + .5) * frame.size.zw, depth);
    float3 normal = safeNormalize(n.xyz);
    float3 view = safeNormalize(p - frame.eyeHours.xyz, -normal);
    float3 dir = reflect(view, normal);
    float spread = max(0, rTrace * rTrace - .0025) * .54;
    float3 direction = safeNormalize(dir + spread * disk(dir, sample2D(pixel, 3)), dir);
    float distance;
    float3 previousDelta;
    uint3 bounce;
    float3 color = traceReflection(p, normal, direction, rTrace, pixel, distance, previousDelta, bounce);
    bool polished = !skin && rTrace < .105;
    if (all(isfinite(color)) && isfinite(distance)) {
        if (polished) {
            // Mirror the hit's displacement across the plane. This follows its
            // virtual image when either the camera or the reflected mesh moves.
            float3 virtualPoint = p + abs(distance) * view;
            float3 previousPoint = virtualPoint + reflect(previousDelta, normal);
            float4 prev = mul(frame.previousVP, float4(previousPoint,1));
            float2 uv = (pixel + .5) * frame.size.zw - frame.jitter.xy;
            float2 velocity = .5 * prev.xy / max(.001, prev.w) + .5 - uv;
            velocity = all(isfinite(velocity)) ? clamp(velocity, -64, 64) : 0;
            uint2 bits = f32tof16(velocity);
            mirrorOut[pixel] = uint4(bits.x | (bits.y << 16), bounce);
        }
        // Nonzero alpha identifies a mirror and carries the signed hit distance.
        reflectionOut[pixel] = float4(clamp(color, 0, 8), polished ? clamp(distance, -maxHalf, maxHalf) : 0);
    } else {
        if (polished) mirrorOut[pixel] = 0;
        reflectionOut[pixel] = !polished && rTrace >= .105 ? float4(-1, -1, -1, 0) : 0;
    }
}
