#include "scene.hlsli"
[[vk::binding(13)]] RaytracingAccelerationStructure scene;

// A per-pixel rotation of a low-discrepancy sequence distributes directions
// across both a neighbourhood and the temporal history of a surface.
float2 sample2D(uint2 p, uint salt) {
    uint seed = p.x * 1973 + p.y * 9277 + salt * 26699;
    seed = (seed ^ (seed >> 16)) * 0x7feb352d;
    seed = (seed ^ (seed >> 15)) * 0x846ca68b;
    seed ^= seed >> 16;
    float2 offset = float2(seed & 65535, seed >> 16) / 65536.0;
    return frac(offset + (frame.controls.x & 1023) * float2(.754877666, .56984029));
}

float3 disk(float3 n, float2 sampleUV) {
    float3 x = normalize(cross(abs(n.y) > .99 ? float3(0,0,1) : float3(0,1,0), n));
    float sine, cosine;
    sincos(2 * PI * sampleUV.y, sine, cosine);
    return sqrt(sampleUV.x) * (x * cosine + cross(n, x) * sine);
}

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
    if ((frame.controls.y & Effect::shadows) == 0) return 1;
    if (dot(n, l) <= 0) return 0;
    float bias = offsetFor(p);
    return occluded(p + (n + l*.22)*bias, l, 450) ? 0 : 1;
}

// Rotate the representative surface in each 2x2 cell. Reconstruction uses
// the exact same sample coordinates, including the last odd row and column.
int2 ambientPixel(int2 cell) {
    int2 phase = int2(frame.controls.x & 1, (frame.controls.x >> 1) & 1);
    return min(cell * 2 + phase, int2(frame.size.xy) - 1);
}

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

float traceAmbient(int2 pixel, float3 p, float3 n) {
    float2 xi = sample2D(pixel, 2);
    return .5 * (skyAccess(p,n,xi) + skyAccess(p,n,float2(1-xi.x,xi.y+.5)));
}
