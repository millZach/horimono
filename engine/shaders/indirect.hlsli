#include "light.hlsli"

#ifdef TATARA_COOKED
float3 sampleHit(uint index, float2 uv, float footprint) {
    uint w, h;
    MAP(index).GetDimensions(w, h);
    float lod = log2(max(1, w * footprint));
    return MAP(index).SampleLevel(repeatSampler, uv, lod).rgb;
}
#endif

#ifdef TATARA_HAIR
bool isHitCharacter(uint instance) {
#ifdef TATARA_COOKED
    return instance == HAIR_PROXY_INSTANCE_ID || isCharacterHistory(objects[instance]);
#else
    return instance == HAIR_PROXY_INSTANCE_ID;
#endif
}

Surface hitSurface(uint instance, uint primitive, float2 bary, float lod, float3 dir, out float3 previousDelta, uint geometry = 0u) {
    if (instance == HAIR_PROXY_INSTANCE_ID) {
        uint start = ((geometry != 0u || hairParams.proxyCounts.x == 0u) ? hairParams.proxyCounts.x : 0u) + 3u * primitive;
        uint totalIdx = hairParams.proxyCounts.x + hairParams.proxyCounts.y;
        uint vMax = max(1u, hairParams.proxyCounts.z);
        uint i0 = start + 2u < totalIdx ? min(hairProxyIndices[start], vMax - 1u) : 0u;
        uint i1 = start + 2u < totalIdx ? min(hairProxyIndices[start + 1u], vMax - 1u) : 0u;
        uint i2 = start + 2u < totalIdx ? min(hairProxyIndices[start + 2u], vMax - 1u) : 0u;
        Vertex a = hairProxyVertices[i0];
        Vertex b = hairProxyVertices[i1];
        Vertex c = hairProxyVertices[i2];
        float3 w = float3(1.0 - bary.x - bary.y, bary.x, bary.y);
        float4 local = float4(a.position * w.x + b.position * w.y + c.position * w.z, 1.0);
        previousDelta = mul(hairParams.prevHeadTransform - hairParams.headTransform, local).xyz;
        float3 n = a.normal * w.x + b.normal * w.y + c.normal * w.z;
        if (!isfinite(dot(n, n)) || dot(n, n) <= 1e-12)
            n = cross(b.position - a.position, c.position - a.position);
        float4 t = a.tangent * w.x + b.tangent * w.y + c.tangent * w.z;
        transformBasis((float3x3)hairParams.headTransform, n, t);
        float3 wN = safeNormalize(n, float3(0, 1, 0));
        if (dot(wN, dir) > 0.0) wN = -wN;
        float3 wT = safeNormalize(t.xyz, float3(0, -1, 0));
        Surface s = (Surface)0;
        s.albedo = hairParams.baseAlbedoRough.rgb;
        s.normal = wN;
        s.roughness = clamp(hairParams.baseAlbedoRough.w, 0.15, 0.95);
        s.metallic = 0.0;
        s.emission = 0.0;
        s.reflectance = 0.04652057;
        s.transmission = 0.0;
#ifdef TATARA_COOKED
        s.glow = float4(0.0, 0.0, 0.0, 0.85);
        s.profile = Profile::hair;
        s.geoNormal = wN;
        s.smoothNormal = wN;
        s.hairTangent = wT;
        s.hairVariance = 0.008;
#endif
        return s;
    }
#else
Surface hitSurface(uint instance, uint primitive, float2 bary, float lod, float3 dir, out float3 previousDelta) {
#endif
    Object obj = objects[instance];
    uint start = obj.range.x + 3 * primitive;
    Vertex a = vertices[indices[start]];
    Vertex b = vertices[indices[start+1]];
    Vertex c = vertices[indices[start+2]];
    float3 w = float3(1 - bary.x - bary.y, bary.x, bary.y);
    float4 local = float4(a.position*w.x + b.position*w.y + c.position*w.z, 1);
    previousDelta = mul(obj.previous - obj.transform, local).xyz;
#ifdef TATARA_COOKED
    if (hasPreviousPositions(obj)) {
        float4 old = previousPositions[indices[start] - obj.range.w] * w.x
                   + previousPositions[indices[start+1] - obj.range.w] * w.y
                   + previousPositions[indices[start+2] - obj.range.w] * w.z;
        previousDelta = mul(obj.previous, old).xyz - mul(obj.transform, local).xyz;
    }
#endif
    float2 uv = a.uv*w.x + b.uv*w.y + c.uv*w.z;
    float3 tint = unpackTint(a.tint)*w.x + unpackTint(b.tint)*w.y + unpackTint(c.tint)*w.z;
    float3 n = a.normal*w.x + b.normal*w.y + c.normal*w.z;
    if (!isfinite(dot(n, n)) || dot(n, n) <= 1e-12)
        n = cross(b.position - a.position, c.position - a.position);
    float4 t = a.tangent*w.x + b.tangent*w.y + c.tangent*w.z;
    transformBasis((float3x3)obj.transform, n, t);
    Material mat = materials[a.material];
#ifdef TATARA_COOKED
    float3 glow = 1;
    if (mat.emissiveMap != 0xffffffffu) glow = sampleHit(mat.emissiveMap, uv, lod);
    Surface s = evaluate(mat, tint, n, t, sampleHit(mat.albedoMap, uv, lod),
        sampleHit(mat.normalMap, uv, lod), sampleHit(mat.surfaceMap, uv, lod), glow);
    float3 geo = safeNormalize(n, s.normal);
    if (isHairProfile(s.profile)) {
        float2 flow = unpackFlow(a.tint) * w.x + unpackFlow(b.tint) * w.y + unpackFlow(c.tint) * w.z;
        float3 T, Nf;
        computeHairBasis(n, t, s.normal, flow, T, Nf);
        if (mat.doubleSided && dot(geo, dir) > 0) Nf = -Nf;
        s.normal = Nf;
        s.hairTangent = T;
        s.hairVariance = 0.004;
        s.glow.rgb = 0;
        s.emission = 0;
        s.metallic = 0;
        s.reflectance = 0.04652057;
    } else if (mat.doubleSided && dot(geo, dir) > 0) {
        s.normal = -s.normal;
    }
    return s;
#else
    return evaluate(mat, tint, n, t,
        maps.SampleLevel(repeatSampler, float3(uv, mat.albedoMap), lod).rgb,
        maps.SampleLevel(repeatSampler, float3(uv, mat.normalMap), lod).rgb,
        maps.SampleLevel(repeatSampler, float3(uv, mat.surfaceMap), lod).rgb);
#endif
}

float footprint(float t, float spread) {
#ifdef TATARA_COOKED
    return t * spread;
#else
    uint w, h, layers;
    maps.GetDimensions(w, h, layers);
    return log2(max(1, w * t * spread));
#endif
}

[[vk::binding(35)]] Texture2D<float4> previousIndirect;

// Reuse only illumination measured by a previous frame at this hit. A
// disoccluded, back-facing or off-screen hit has no history. Never launch
// another diffuse ray or assume a light level for a hidden surface.
float4 previousLight(float3 at, float3 n, bool skinned, bool eyeGlobe = false) {
    if (!frame.controls.w || !(frame.controls.y & Effect::filter) || dot(frame.eyeHours.xyz - at, n) <= 0) return 0;
    float4 clip = mul(frame.previousVP, float4(at, 1));
    if (!all(isfinite(clip)) || clip.w <= 0 || any(abs(clip.xy) >= clip.w)) return 0;
    float2 prevHalf = floor((frame.prevSize.xy + 1.0) * 0.5);
    float2 prevAllocHalf = floor((frame.prevAllocSize.xy + 1.0) * 0.5);
    float2 uv = .5 * clip.xy / clip.w + .5;
    float4 sample = previousIndirect.SampleLevel(repeatSampler, activeTexUV(uv, prevHalf, prevAllocHalf, 1.0 / prevAllocHalf), 0);
    if (!all(isfinite(sample))) return 0;
    float expected = skinned ? -clip.w : clip.w;
#ifdef TATARA_COOKED
    if (skinned) {
        uint bits = f32tof16(sample.w);
        bool sampleGlobe = (bits & 8u) != 0;
        if (sampleGlobe != eyeGlobe) return 0;
        float decoded = f16tof32((bits & ~15u) | 8u);
        return isfinite(decoded) && abs(decoded - expected) < .016 * clip.w
             ? float4(clamp(sample.rgb, 0, maxHalf), 1) : 0;
    }
#endif
    return abs(sample.w - expected) < .008 * clip.w ? float4(clamp(sample.rgb, 0, maxHalf), 1) : 0;
}

// Small emitters are also sampled explicitly. Use the balance between
// their projected solid angle and the cosine sampler to avoid counting
// a rare high-energy hit as a second full copy of a direct light.
float emissionWeight(float3 at, float distance, uint instance) {
    [loop] for (uint i = 0; i < 12; ++i) {
        if (frame.lights[i].w <= 0) break;
        float3 delta = at - frame.lights[i].xyz;
        float radius2 = frame.intensity[i].w * frame.intensity[i].w;
        // A long row of bright panels can extend well past the shadow
        // sampling sphere. Identify the actual source even on its ends.
        if (frame.sources[i / 4][i % 4] == instance)
            return radius2 * radius2 / max(1e-12, radius2 * radius2 + pow(distance, 4));
        if (radius2 > 0 && dot(delta, delta) <= radius2)
            return radius2 / (radius2 + distance * distance);
    }
    return 1;
}

// End the diffuse path here. A miss samples the directional environment.
// A hit returns its emission, visible sun and any measured history.
#ifdef TATARA_HAIR
float3 incoming(float3 p, float3 n, float3 direction, float3 v, float baseBias = .00125, uint rayMask = 0x03) {
#else
float3 incoming(float3 p, float3 n, float3 direction, float3 v, float baseBias = .00125) {
#endif
    RayDesc ray;
    ray.Origin = rayOrigin(p, n, v, baseBias);
    ray.Direction = direction;
    ray.TMin = 0;
    ray.TMax = rayLimit;
#ifdef TATARA_HAIR
    Hit hit = trace(ray, RAY_FLAG_NONE, rayMask);
#else
    Hit hit = trace(ray, RAY_FLAG_NONE);
#endif
    if (!hit.found) return skyRadiance(direction);
    float3 previousDelta;
#ifdef TATARA_HAIR
    Surface s = hitSurface(hit.instance, hit.primitive, hit.bary,
                           footprint(hit.distance, .035), direction, previousDelta, hit.geometry);
#else
    Surface s = hitSurface(hit.instance, hit.primitive, hit.bary,
                           footprint(hit.distance, .035), direction, previousDelta);
#endif
    float3 color = s.albedo * s.emission;
#ifdef TATARA_COOKED
    color += s.glow.rgb;
#endif
    float3 at = ray.Origin + hit.distance * direction;
    if (any(color > 0)) color *= emissionWeight(at, hit.distance, hit.instance);
    float nl = dot(s.normal, frame.sun.xyz);
    float facing = nl < 0 ? -1 : 1;
    if (dot(s.normal, direction) >= 0) return color;
#ifdef TATARA_HAIR
    bool hitHairProxy = hit.instance == HAIR_PROXY_INSTANCE_ID;
    bool useHairDom = hitHairProxy && hairDomActive();
#ifdef TATARA_COOKED
    if (isHairProfile(s.profile)) {
        // Diffuse-bounce hair hits use broad albedo + gentle wrap rather than inlining full
        // 3-lobe Marschner & fractional traversal into indirectCS (saves ~0.45 ms on RTX 4060).
        if (frame.sun.w > 0) {
            float sunBias = (hitHairProxy && !useHairDom) ? 0.012 : .00025;
            float sun = visibility(at, s.normal * facing, frame.sun.xyz, -direction, sunBias, useHairDom ? 0x01 : 0x03);
            if (useHairDom) sun *= sampleHairDomFull(at, 0.0004).x;
            color += (s.albedo + 0.015) * (sun * frame.sun.w * (0.35 / PI)) * frame.sunTint.rgb;
        }
    } else
#endif
    if ((nl > 0 || s.transmission > 0) && frame.sun.w > 0) {
        float sunBias = (hitHairProxy && !useHairDom) ? 0.012 : .00125;
        float sun = visibility(at, s.normal * facing, frame.sun.xyz, -direction, sunBias, useHairDom ? 0x01 : 0x03);
        if (useHairDom) sun *= sampleHairDomFull(at, 0.0004).x;
        // Integrate the solar highlight over a broad lobe on a diffuse
        // path. A point sample of polished metal can otherwise dominate
        // thousands of diffuse samples. The mirror path remains sharp.
        s.roughness = max(.5, s.roughness);
        color += brdf(s, -direction, frame.sun.xyz) * frame.sunTint.rgb * (sun * frame.sun.w);
    }
    bool skinned = isHitCharacter(hit.instance);
    bool hitGlobe = false;
#ifdef TATARA_COOKED
    hitGlobe = isEyeGlobeProfile(s.profile);
#endif
#else
#ifdef TATARA_COOKED
    if (isHairProfile(s.profile)) {
        // Diffuse-bounce hair hits use broad albedo + gentle wrap rather than inlining full
        // 3-lobe Marschner & fractional traversal into indirectCS (saves ~0.45 ms on RTX 4060).
        if (frame.sun.w > 0) {
            float sun = visibility(at, s.normal * facing, frame.sun.xyz, -direction, .00025);
            color += (s.albedo + 0.015) * (sun * frame.sun.w * (0.35 / PI)) * frame.sunTint.rgb;
        }
    } else
#endif
    if ((nl > 0 || s.transmission > 0) && frame.sun.w > 0) {
        float sun = visibility(at, s.normal * facing, frame.sun.xyz, -direction);
        // Integrate the solar highlight over a broad lobe on a diffuse
        // path. A point sample of polished metal can otherwise dominate
        // thousands of diffuse samples. The mirror path remains sharp.
        s.roughness = max(.5, s.roughness);
        color += brdf(s, -direction, frame.sun.xyz) * frame.sunTint.rgb * (sun * frame.sun.w);
    }
    bool skinned = false;
    bool hitGlobe = false;
#ifdef TATARA_COOKED
    skinned = isCharacterHistory(objects[hit.instance]);
    hitGlobe = isEyeGlobeProfile(s.profile);
#endif
#endif
    color += indirectDiffuse(s, previousLight(at + previousDelta, s.normal, skinned, hitGlobe).rgb, -direction);
    return color;
}

// Cosine sampling cancels both the receiving Lambertian 1/pi and cosine.
// Store incident light so neighbouring samples can cross albedo changes.
#ifdef TATARA_HAIR
float3 traceIndirect(uint2 pixel, float3 p, float3 n, float3 v, float baseBias = .00125, uint rayMask = 0x03) {
#else
float3 traceIndirect(uint2 pixel, float3 p, float3 n, float3 v, float baseBias = .00125) {
#endif
    // The 5x5 reconstruction footprint visits each stratum once. The
    // permutation remains bijective with two-cell spacing. Jitter each
    // sample within its stratum and rotate the whole set over time.
    uint2 bin = uint2(2*pixel.x + pixel.y, 2*pixel.x + 2*pixel.y) % 5;
    float2 xi = rotateSample((bin + sampleOffset(pixel, 2)) / 5);
    float3 direction = n * sqrt(1 - xi.x) + disk(n, xi);
#ifdef TATARA_HAIR
    return incoming(p, n, direction, v, baseBias, rayMask);
#else
    return incoming(p, n, direction, v, baseBias);
#endif
}

// Reconstruct the half-size ray samples using full-size depth and normal.
float3 indirectAt(int2 p, float3 position) {
    if ((frame.controls.y & Effect::indirect) == 0) return 0;
    int2 cell = p / 2;
    float3 n = safeNormalize(normalMap[p].xyz);
#ifdef TATARA_COOKED
    bool nearEye = frame.clearBounds.x < frame.clearBounds.z &&
                   p.x + 12 >= int(frame.clearBounds.x) && p.y + 12 >= int(frame.clearBounds.y) &&
                   p.x - 12 < int(frame.clearBounds.z) && p.y - 12 < int(frame.clearBounds.w);
    [branch] if (nearEye) {
        bool centerGlobe = isEyeGlobeProfile(surfaceProfile(motionMap[p].w));
        float bias = centerGlobe ? .00010 : .00125;
        if ((frame.controls.y & Effect::filter) == 0) {
            int2 rep = indirectPixel(cell);
            if (isEyeGlobeProfile(surfaceProfile(motionMap[rep].w)) != centerGlobe) {
                float3 traced = traceIndirect(p, position, n, safeNormalize(frame.eyeHours.xyz - position, n), bias);
                return all(isfinite(traced)) ? clamp(traced, 0, maxHalf) : 0;
            }
            float3 raw = indirectMap[cell].rgb;
            return all(isfinite(raw)) ? clamp(raw, 0, maxHalf) : 0;
        }
        float depth = depthMap[p];
        float3 total = 0;
        float weight = 0;
        [unroll] for (int y = -1; y <= 1; ++y) {
            [unroll] for (int x = -1; x <= 1; ++x) {
                int2 tap = clamp(cell + int2(x,y), 0, (int2(frame.size.xy) - 1) / 2);
                int2 q = indirectPixel(tap);
                if (isEyeGlobeProfile(surfaceProfile(motionMap[q].w)) != centerGlobe) continue;
                float4 sample = indirectMap[tap];
                float3 qn = normalMap[q].xyz;
                bool ok = all(bool3(isfinite(dot(sample, sample)), sample.w != 0, isfinite(dot(qn, qn))));
                float2 distance = q - p;
                float delta = abs(depthMap[q] - depth);
                float w = saturate(dot(n, select(ok, qn, 0.0)));
                w = select(ok, w*w*w*w * exp2(-.135 * dot(distance, distance) - delta * 7300), 0.0);
                total += select(ok, sample.rgb, 0.0) * w;
                weight += w;
            }
        }
        if (weight < .025 || !all(isfinite(total))) {
            float3 traced = traceIndirect(p, position, n, safeNormalize(frame.eyeHours.xyz - position, n), bias);
            return all(isfinite(traced)) ? clamp(traced, 0, maxHalf) : 0;
        }
        return clamp(total / weight, 0, maxHalf);
    }
#endif
    if ((frame.controls.y & Effect::filter) == 0) {
        float3 raw = indirectMap[cell].rgb;
        return all(isfinite(raw)) ? clamp(raw, 0, maxHalf) : 0;
    }
    float depth = depthMap[p];
    float3 total = 0;
    float weight = 0;
    [unroll] for (int y = -1; y <= 1; ++y) {
        [unroll] for (int x = -1; x <= 1; ++x) {
            int2 tap = clamp(cell + int2(x,y), 0, (int2(frame.size.xy) - 1) / 2);
            int2 q = indirectPixel(tap);
            float4 sample = indirectMap[tap];
            float3 qn = normalMap[q].xyz;
            bool ok = all(bool3(isfinite(dot(sample, sample)), sample.w != 0, isfinite(dot(qn, qn))));
            float2 distance = q - p;
            float delta = abs(depthMap[q] - depth);
            float w = saturate(dot(n, select(ok, qn, 0.0)));
            w = select(ok, w*w*w*w * exp2(-.135 * dot(distance, distance) - delta * 7300), 0.0);
            total += select(ok, sample.rgb, 0.0) * w;
            weight += w;
        }
    }
    // Thin surfaces may have no matching neighbour. Trace their own
    // radiance instead of borrowing the background or leaving a black gap.
    if (weight < .025 || !all(isfinite(total))) {
        float3 traced = traceIndirect(p, position, n, safeNormalize(frame.eyeHours.xyz - position, n));
        return all(isfinite(traced)) ? clamp(traced, 0, maxHalf) : 0;
    }
    return clamp(total / weight, 0, maxHalf);
}
