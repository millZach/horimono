#include "light.hlsli"
[[vk::binding(18)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> reflectionOut;

Surface hitSurface(uint instance, uint primitive, float2 bary, float lod) {
    Object obj = objects[instance];
    uint start = obj.range.x + 3 * primitive;
    Vertex a = vertices[indices[start]];
    Vertex b = vertices[indices[start+1]];
    Vertex c = vertices[indices[start+2]];
    float3 w = float3(1 - bary.x - bary.y, bary.x, bary.y);
    float2 uv = a.uv*w.x + b.uv*w.y + c.uv*w.z;
    float3 tint = unpackTint(a.tint)*w.x + unpackTint(b.tint)*w.y + unpackTint(c.tint)*w.z;
    float3 n = a.normal*w.x + b.normal*w.y + c.normal*w.z;
    float4 t = a.tangent*w.x + b.tangent*w.y + c.tangent*w.z;
    n = mul((float3x3)obj.transform, n);
    t.xyz = mul((float3x3)obj.transform, t.xyz);
    Material mat = materials[a.material];
    return evaluate(mat, tint, n, t,
        maps.SampleLevel(repeatSampler, float3(uv, mat.albedoMap), lod).rgb,
        maps.SampleLevel(repeatSampler, float3(uv, mat.normalMap), lod).rgb,
        maps.SampleLevel(repeatSampler, float3(uv, mat.surfaceMap), lod).rg);
}

float3 traceReflection(float3 p, float3 n, float3 dir, float roughness, uint2 pixel, out float distance) {
    RayDesc ray;
    ray.Origin = p + n * offsetFor(p);
    ray.Direction = dir;
    ray.TMin = .001;
    ray.TMax = 410;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed()) {}
    distance = 1000;
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return sky(dir);

    float t = q.CommittedRayT();
    distance = t;
    float3 hit = ray.Origin + t * dir;
    uint w, h, layers;
    maps.GetDimensions(w,h,layers);
    float lod = log2(max(1, w * t * (.002 + roughness*roughness*.18)));
    Surface s = hitSurface(q.CommittedInstanceID(), q.CommittedPrimitiveIndex(),
                           q.CommittedTriangleBarycentrics(), lod);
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
    if (depth >= 1 || (frame.controls.y & 4) == 0 || n.w >= .65) {
        reflectionOut[pixel] = 0;
        return;
    }
    float3 p = worldPoint((pixel + .5) * frame.size.zw, depth);
    float3 normal = normalize(n.xyz);
    float3 dir = reflect(normalize(p - frame.eyeHours.xyz), normal);
    float spread = max(0,n.w*n.w - .0025) * .54;
    float3 direction = normalize(dir + spread * disk(dir, sample2D(pixel, 3)));
    float distance;
    float3 color = traceReflection(p, normal, direction, n.w, pixel, distance);
    reflectionOut[pixel] = float4(min(color, 8), distance);
}
