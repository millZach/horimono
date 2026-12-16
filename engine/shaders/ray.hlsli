#include "light.hlsli"
[[vk::binding(13)]] RaytracingAccelerationStructure scene;

float offsetFor(float3 p) {
    float3 d = frame.eyeHours.xyz - p;
    return .00125 + .00000165 * dot(d, d);
}

bool occluded(float3 origin, float3 direction, float distance) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = .0005;
    ray.TMax = distance;
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
    while (q.Proceed()) {}
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

float visibility(float3 p, float3 n, float3 l) {
    if ((frame.controls.y & 1) == 0) return 1;
    if (dot(n, l) <= 0) return 0;
    float bias = offsetFor(p);
    return occluded(p + (n + l*.22)*bias, l, 450) ? 0 : 1;
}
