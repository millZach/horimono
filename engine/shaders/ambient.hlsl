#include "ray.hlsli"
[[vk::binding(16)]] [[vk::image_format("r32f")]] RWTexture2D<float> ambientOut;

float skyAccess(float3 p, float3 n, float2 xi) {
    RayDesc ray;
    ray.Origin = p + n * offsetFor(p);
    ray.Direction = n * sqrt(1 - xi.x) + disk(n, xi);
    ray.TMin = .001;
    ray.TMax = 380;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed()) {}
    // A blocked direction cannot see the sky. Retain a low diffuse floor
    // and soften contact occlusion with distance to the closest blocker.
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        return .044 + .55 * (1 - exp(-.44 * q.CommittedRayT()));
    return .69 + .43 * saturate(ray.Direction.y);
}

[numthreads(8, 8, 1)]
void ambientCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float depth = depthMap[pixel];
    float visibility = 0;
    if (depth < 1 && (frame.controls.y & 2)) {
        float3 p = worldPoint((pixel + .5) * frame.size.zw, depth);
        float3 n = normalize(normalMap[pixel].xyz);
        float2 xi = sample2D(pixel, 2);
        visibility = .5 * (skyAccess(p,n,xi) + skyAccess(p,n,float2(1-xi.x,xi.y+.5)));
    }
    ambientOut[pixel] = visibility;
}
