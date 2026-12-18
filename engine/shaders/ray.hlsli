#include "scene.hlsli"
[[vk::binding(13)]] RaytracingAccelerationStructure scene;

// A per-pixel rotation of a low-discrepancy sequence distributes directions
// across both a neighbourhood and the temporal history of a surface.
float2 sampleOffset(uint2 p, uint salt) {
    uint seed = p.x * 1973 + p.y * 9277 + salt * 26699;
    seed = (seed ^ (seed >> 16)) * 0x7feb352d;
    seed = (seed ^ (seed >> 15)) * 0x846ca68b;
    seed ^= seed >> 16;
    return float2(seed & 65535, seed >> 16) / 65536.0;
}

float2 rotateSample(float2 offset) {
    return frac(offset + (frame.controls.x & 1023) * float2(.754877666, .56984029));
}

float2 sample2D(uint2 p, uint salt) {
    return rotateSample(sampleOffset(p, salt));
}

float3 disk(float3 n, float2 sampleUV) {
    float3 x = safeNormalize(cross(abs(n.y) > .99 ? float3(0,0,1) : float3(0,1,0), n), float3(1,0,0));
    float sine, cosine;
    sincos(2 * PI * sampleUV.y, sine, cosine);
    return sqrt(sampleUV.x) * (x * cosine + cross(n, x) * sine);
}

float offsetFor(float3 p) {
    // Reversed depth makes the position error proportional to coordinate
    // magnitude. A squared-distance bias would detach far shadows by metres.
    float3 scale = max(abs(p), abs(frame.eyeHours.xyz));
    return .00125 + .000002 * max(scale.x, max(scale.y, scale.z));
}

// At an inside corner even a small normal offset can cross the adjacent
// wall. Pull back along the known clear incident segment as well. Keep
// TMin at zero so a nearby second wall cannot fall in a blind interval.
float3 rayOrigin(float3 p, float3 n, float3 toSource) {
    return p + (n + .5 * toSource) * offsetFor(p);
}

struct Hit {
    bool found;
    float distance;
    uint instance, primitive;
    float2 bary;
};

#ifdef TATARA_COOKED
bool covered(uint instance, uint primitive, float2 bary) {
    uint first = objects[instance].range.x + primitive * 3;
    Vertex a = vertices[indices[first]];
    Vertex b = vertices[indices[first + 1]];
    Vertex c = vertices[indices[first + 2]];
    float2 uv = a.uv * (1 - bary.x - bary.y) + b.uv * bary.x + c.uv * bary.y;
    Material mat = materials[a.material];
    return MAP(mat.albedoMap).SampleLevel(repeatSampler, uv, 0).a * mat.opacity >= alphaCutoff;
}
#endif

Hit trace(RayDesc ray, uint flags) {
    float d2 = dot(ray.Direction, ray.Direction);
    bool valid = all(bool4(isfinite(dot(ray.Origin, ray.Origin)), d2 > 1e-12, isfinite(d2),
                           all(bool3(ray.TMin >= 0, ray.TMax >= ray.TMin, isfinite(ray.TMax)))));
    if (!valid) return (Hit)0;
#ifdef TATARA_COOKED
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, flags, 0xff, ray);
    // Opaque BLAS geometry commits in hardware. Only MASK triangles
    // become candidates, so transparent samples continue to the next hit.
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            covered(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics()))
            q.CommitNonOpaqueTriangleHit();
    }
#else
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(scene, flags, 0xff, ray);
    while (q.Proceed()) {}
#endif
    Hit hit = (Hit)0;
    hit.found = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    if (hit.found) {
        hit.distance = q.CommittedRayT();
        hit.instance = q.CommittedInstanceID();
        hit.primitive = q.CommittedPrimitiveIndex();
        hit.bary = q.CommittedTriangleBarycentrics();
    }
    return hit;
}

bool occluded(float3 origin, float3 direction, float distance) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0;
    ray.TMax = distance;
    return trace(ray, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH).found;
}

static const float rayLimit = 65504;

float visibility(float3 p, float3 n, float3 l, float3 toSource) {
    if ((frame.controls.y & Effect::shadows) == 0) return 1;
    if (dot(n, l) <= 0) return 0;
    return occluded(rayOrigin(p,n,toSource), l, rayLimit) ? 0 : 1;
}

// Rotate the representative surface in each 2x2 cell. Reconstruction uses
// the exact same sample coordinates, including the last odd row and column.
int2 indirectPixel(int2 cell) {
    int2 phase = int2(frame.controls.x & 1, (frame.controls.x >> 1) & 1);
    return min(cell * 2 + phase, int2(frame.size.xy) - 1);
}
