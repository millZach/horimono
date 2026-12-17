#include "light.hlsli"
[[vk::binding(18)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> reflectionOut;
[[vk::binding(28)]] [[vk::image_format("r32ui")]] RWTexture2D<uint> reflectionMotionOut;

#ifdef TATARA_COOKED
float3 sampleHit(uint index, float2 uv, float footprint) {
    uint w, h;
    MAP(index).GetDimensions(w, h);
    float lod = log2(max(1, w * footprint));
    return MAP(index).SampleLevel(repeatSampler, uv, lod).rgb;
}
#endif

Surface hitSurface(uint instance, uint primitive, float2 bary, float lod, float3 dir, out float3 previousDelta) {
    Object obj = objects[instance];
    uint start = obj.range.x + 3 * primitive;
    Vertex a = vertices[indices[start]];
    Vertex b = vertices[indices[start+1]];
    Vertex c = vertices[indices[start+2]];
    float3 w = float3(1 - bary.x - bary.y, bary.x, bary.y);
    float4 local = float4(a.position*w.x + b.position*w.y + c.position*w.z, 1);
    previousDelta = mul(obj.previous - obj.transform, local).xyz;
#ifdef TATARA_COOKED
    if (obj.range.w != 0xffffffffu) {
        float4 old = previousPositions[indices[start] - obj.range.w] * w.x
                   + previousPositions[indices[start+1] - obj.range.w] * w.y
                   + previousPositions[indices[start+2] - obj.range.w] * w.z;
        previousDelta = mul(obj.previous, old).xyz - mul(obj.transform, local).xyz;
    }
#endif
    float2 uv = a.uv*w.x + b.uv*w.y + c.uv*w.z;
    float3 tint = unpackTint(a.tint)*w.x + unpackTint(b.tint)*w.y + unpackTint(c.tint)*w.z;
    float3 n = a.normal*w.x + b.normal*w.y + c.normal*w.z;
    float4 t = a.tangent*w.x + b.tangent*w.y + c.tangent*w.z;
    transformBasis((float3x3)obj.transform, n, t);
    Material mat = materials[a.material];
#ifdef TATARA_COOKED
    float3 glow = 1;
    if (mat.emissiveMap != 0xffffffffu) glow = sampleHit(mat.emissiveMap, uv, lod);
    Surface s = evaluate(mat, tint, n, t, sampleHit(mat.albedoMap, uv, lod),
        sampleHit(mat.normalMap, uv, lod), sampleHit(mat.surfaceMap, uv, lod), glow);
    if (mat.doubleSided && dot(s.normal, dir) > 0) s.normal = -s.normal;
    return s;
#else
    return evaluate(mat, tint, n, t,
        maps.SampleLevel(repeatSampler, float3(uv, mat.albedoMap), lod).rgb,
        maps.SampleLevel(repeatSampler, float3(uv, mat.normalMap), lod).rgb,
        maps.SampleLevel(repeatSampler, float3(uv, mat.surfaceMap), lod).rgb);
#endif
}

float3 traceReflection(float3 p, float3 n, float3 dir, float roughness, uint2 pixel,
                       out float distance, out float3 previousDelta) {
    RayDesc ray;
    ray.Origin = p + n * offsetFor(p);
    ray.Direction = dir;
    ray.TMin = .001;
    ray.TMax = 410;
    Hit result = trace(ray, RAY_FLAG_NONE);
    distance = 1000;
    previousDelta = 0;
    if (!result.found) return sky(dir);

    float t = result.distance;
    distance = t;
#ifdef TATARA_COOKED
    // Mirror hits use the same signed-depth convention as rasterized surfaces.
    if (objects[result.instance].range.w != 0xffffffffu) distance = -t;
#endif
    float3 hit = ray.Origin + t * dir;
#ifdef TATARA_COOKED
    float lod = t * (.002 + roughness*roughness*.18);
#else
    uint w, h, layers;
    maps.GetDimensions(w,h,layers);
    float lod = log2(max(1, w * t * (.002 + roughness*roughness*.18)));
#endif
    Surface s = hitSurface(result.instance, result.primitive, result.bary, lod, dir, previousDelta);
    float3 toward = s.normal;
    if (s.transmission > 0 && dot(toward,frame.sun.xyz) < 0) toward = -toward;
    float sun = visibility(hit, toward, frame.sun.xyz);
    float3 color = illuminate(s, hit, -dir, sun, .85, pixel);
    if (s.metallic > 0) {
        // A conductor has no diffuse lobe. At the end of the traced path,
        // sample the environment in its mirror direction, broadening towards
        // hemispherical light with roughness. Direct sun was evaluated above.
        float3 r = reflect(dir, s.normal);
        float detail = smoothstep(0, .16, r.y) * (1 - s.roughness * s.roughness);
        float3 environment = lerp(hemisphere(r), sky(r, false), detail);
        color += environment * fresnel(s.albedo, dot(s.normal, -dir)) * s.metallic;
    }
    return haze(color, dir, t);
}

[numthreads(8,8,1)]
void reflectionCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float depth = depthMap[pixel];
    float4 n = normalMap[pixel];
    if (depth >= 1 || (frame.controls.y & Effect::reflections) == 0 || n.w >= .65) {
        reflectionOut[pixel] = 0;
        return;
    }
    float3 p = worldPoint((pixel + .5) * frame.size.zw, depth);
    float3 normal = normalize(n.xyz);
    float3 dir = reflect(normalize(p - frame.eyeHours.xyz), normal);
    float spread = max(0,n.w*n.w - .0025) * .54;
    float3 direction = normalize(dir + spread * disk(dir, sample2D(pixel, 3)));
    float distance;
    float3 previousDelta;
    float3 color = traceReflection(p, normal, direction, n.w, pixel, distance, previousDelta);
    bool polished = n.w < .105;
    if (polished) {
        // Mirror the hit's displacement across the plane. This follows its
        // virtual image when either the camera or the reflected mesh moves.
        float3 virtualPoint = p + abs(distance) * normalize(p - frame.eyeHours.xyz);
        float3 previousPoint = virtualPoint + reflect(previousDelta, normal);
        float4 prev = mul(frame.previousVP, float4(previousPoint,1));
        float2 uv = (pixel + .5) * frame.size.zw - frame.jitter.xy;
        float2 velocity = .5 * prev.xy / max(.001, prev.w) + .5 - uv;
        // Two halves in core R32_UINT need no extended storage image formats.
        uint2 bits = f32tof16(velocity);
        reflectionMotionOut[pixel] = bits.x | (bits.y << 16);
    }
    // Nonzero alpha identifies a mirror and carries the signed hit distance.
    reflectionOut[pixel] = float4(min(color, 8), polished ? distance : 0);
}
