#include "scene.hlsli"
[[vk::binding(13)]] RaytracingAccelerationStructure scene;

#ifdef TATARA_HAIR
struct HairParamsData {
    float4x4 headTransform;
    float4x4 prevHeadTransform;
    float4x4 currUnjitteredVP;
    float4x4 lightVP;
    float4 baseAlbedoRough;
    float4 shadingTuning;
    float4 domInfo;
    float4 headCenterBound;
    uint4 counts;
    uint4 proxyCounts;
    uint4 cropRect;
    uint4 prevCropRect;
    uint4 allocExtents;
    uint4 prevRenderSize;
};
[[vk::binding(TATARA_BINDING_HAIR_PARAMS)]] ConstantBuffer<HairParamsData> hairParams;
[[vk::binding(TATARA_BINDING_HAIR_DOM_FRONT)]] StructuredBuffer<uint> hairDomFront;
[[vk::binding(TATARA_BINDING_HAIR_DOM_BINS)]] StructuredBuffer<uint> hairDomBins;
[[vk::binding(TATARA_BINDING_HAIR_PROXY_VERTICES)]] StructuredBuffer<Vertex> hairProxyVertices;
[[vk::binding(TATARA_BINDING_HAIR_PROXY_INDICES)]] StructuredBuffer<uint> hairProxyIndices;

static const uint HAIR_PROXY_INSTANCE_ID = 0x00ffffffu;
static const float HAIR_DOM_TAU_SCALE = 1024.0;

bool hairDomActive() {
    return (frame.controls.y & Effect::shadows) != 0u &&
           (hairParams.proxyCounts.w & 4u) != 0u && hairParams.counts.z > 0u;
}

bool inHairDomBox(float3 worldPos, out float2 uv, out float zP) {
    uv = 0;
    zP = 0;
    if (!hairDomActive()) return false;
    float4 lp = mul(hairParams.lightVP, float4(worldPos, 1.0));
    if (!isfinite(lp.w) || abs(lp.w) < 1e-6) return false;
    float invW = 1.0 / lp.w;
    uv = lp.xy * invW * 0.5 + 0.5;
    zP = lp.z * invW;
    return all(isfinite(uv)) && isfinite(zP) &&
           uv.x >= 0.0 && uv.x < 1.0 && uv.y >= 0.0 && uv.y < 1.0 &&
           zP >= 0.0 && zP <= 1.0;
}

float evalHairDomTexelTau(uint idx, float zP, float depthBias, out float frontDistM) {
    frontDistM = 0.0;
    uint frontU = hairDomFront[idx];
    if (frontU == 0xffffffffu) return 0.0;
    float zFront = float(frontU) * (1.0 / 65535.0);
    float rawDist = (zP - zFront) * hairParams.domInfo.x;
    float u = max(0.0, rawDist - depthBias);
    if (u <= 0.0) return 0.0;
    frontDistM = max(0.0005, rawDist);
    float t0 = float(hairDomBins[idx * 4u + 0u]) * (1.0 / HAIR_DOM_TAU_SCALE);
    float t1 = float(hairDomBins[idx * 4u + 1u]) * (1.0 / HAIR_DOM_TAU_SCALE);
    float t2 = float(hairDomBins[idx * 4u + 2u]) * (1.0 / HAIR_DOM_TAU_SCALE);
    float t3 = float(hairDomBins[idx * 4u + 3u]) * (1.0 / HAIR_DOM_TAU_SCALE);
    return t0 * saturate(u * (1.0 / 0.002))
         + t1 * saturate((u - 0.002) * (1.0 / 0.006))
         + t2 * saturate((u - 0.008) * (1.0 / 0.024))
         + t3 * saturate((u - 0.032) * (1.0 / 0.468));
}

// Returns (transmittance in [0, 1], optical depth tau >= 0, nearest hair blocker dist in m).
float3 sampleHairDomFull(float3 worldPos, float depthBias = 0.0004) {
    float2 uv;
    float zP;
    if (!inHairDomBox(worldPos, uv, zP)) return float3(1.0, 0.0, 0.0);
    uint domSize = hairParams.counts.z;
    float2 fc = uv * float(domSize) - 0.5;
    int2 c0 = int2(floor(fc));
    float2 f = frac(fc);
    int last = int(domSize) - 1;
    float transSum = 0.0;
    float tauSum = 0.0;
    float minDist = 1e30;
    [unroll] for (int dy = 0; dy <= 1; ++dy) {
        [unroll] for (int dx = 0; dx <= 1; ++dx) {
            int2 tc = clamp(c0 + int2(dx, dy), 0, last);
            float w = (dx != 0 ? f.x : 1.0 - f.x) * (dy != 0 ? f.y : 1.0 - f.y);
            float dM;
            float tau = evalHairDomTexelTau(uint(tc.y) * domSize + uint(tc.x), zP, depthBias, dM);
            transSum += w * exp(-tau);
            tauSum += w * tau;
            if (tau > 0.01 && dM > 0.0) minDist = min(minDist, dM);
        }
    }
    float distOut = minDist < 1e29 ? minDist : 0.0;
    return float3(saturate(transSum), max(0.0, tauSum), distOut);
}

float hairProxyAlpha(uint primitive, float2 bary) {
    uint base = hairParams.proxyCounts.x + primitive * 3u;
    uint totalIdx = hairParams.proxyCounts.x + hairParams.proxyCounts.y;
    if (base + 2u >= totalIdx) return 0.0;
    uint i0 = hairProxyIndices[base];
    uint i1 = hairProxyIndices[base + 1u];
    uint i2 = hairProxyIndices[base + 2u];
    uint vMax = hairParams.proxyCounts.z;
    if (i0 >= vMax || i1 >= vMax || i2 >= vMax) return 0.0;
    float2 uv = hairProxyVertices[i0].uv * (1.0 - bary.x - bary.y)
              + hairProxyVertices[i1].uv * bary.x
              + hairProxyVertices[i2].uv * bary.y;
    float edge = saturate(1.0 - abs(uv.x * 2.0 - 1.0));
    float tip = saturate((1.0 - uv.y) * 4.5);
    return saturate(edge * 1.35 * tip);
}
#endif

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

float offsetFor(float3 p, float baseBias = .00125) {
    // Reversed depth makes the position error proportional to coordinate
    // magnitude. A squared-distance bias would detach far shadows by metres.
    float3 scale = max(abs(p), abs(frame.eyeHours.xyz));
    return baseBias + .000002 * max(scale.x, max(scale.y, scale.z));
}

// At an inside corner even a small normal offset can cross the adjacent
// wall. Pull back along the known clear incident segment as well. Keep
// TMin at zero so a nearby second wall cannot fall in a blind interval.
float3 rayOrigin(float3 p, float3 n, float3 toSource, float baseBias = .00125) {
    return p + (n + .5 * toSource) * offsetFor(p, baseBias);
}

struct Hit {
    bool found;
    float distance;
    uint instance, primitive;
#ifdef TATARA_HAIR
    uint geometry;
#endif
    float2 bary;
};

#ifdef TATARA_COOKED
RayDesc makeRay(float3 origin, float3 direction, float tMax) {
    RayDesc r;
    r.Origin = origin;
    r.TMin = 0;
    r.Direction = direction;
    r.TMax = tMax;
    return r;
}

bool covered(uint instance, uint primitive, float2 bary) {
    uint first = objects[instance].range.x + primitive * 3;
    Vertex a = vertices[indices[first]];
    Vertex b = vertices[indices[first + 1]];
    Vertex c = vertices[indices[first + 2]];
    float2 uv = a.uv * (1 - bary.x - bary.y) + b.uv * bary.x + c.uv * bary.y;
    Material mat = materials[a.material];
    return MAP(mat.albedoMap).SampleLevel(repeatSampler, uv, 0).a * mat.opacity >= alphaCutoff;
}

// Fractional visibility query: accumulates footprint-filtered hair transmittance through
// non-duplicate hair candidates while committing ordinary MASK and opaque blockers,
// returning (transmittance in [0, 1], nearest attenuating blocker distance in metres).
#ifdef TATARA_HAIR
float2 shadowTransmittanceDist(RayDesc ray, float receiverWidth, float tanAngularRadius, uint rayMask = 0x03) {
#else
float2 shadowTransmittanceDist(RayDesc ray, float receiverWidth, float tanAngularRadius) {
#endif
    float d2 = dot(ray.Direction, ray.Direction);
    bool valid = all(bool4(isfinite(dot(ray.Origin, ray.Origin)), d2 > 1e-12, isfinite(d2),
                           all(bool3(ray.TMin >= 0, ray.TMax >= ray.TMin, isfinite(ray.TMax)))));
    if (!valid) return float2(1.0, 0.0);
    float vis = 1.0;
    float minDist = 1e30;
    RayQuery<RAY_FLAG_NONE> q;
#ifdef TATARA_HAIR
    q.TraceRayInline(scene, RAY_FLAG_NONE, rayMask, ray);
#else
    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
#endif
    while (q.Proceed()) {
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        uint inst = q.CandidateInstanceID();
        uint prim = q.CandidatePrimitiveIndex();
        float2 bary = q.CandidateTriangleBarycentrics();
#ifdef TATARA_HAIR
        if (inst == HAIR_PROXY_INSTANCE_ID) {
            float P = hairProxyAlpha(prim, bary);
            float atten = P * 0.92;
            if (atten > 0.01) minDist = min(minDist, q.CandidateTriangleRayT());
            vis *= 1.0 - atten;
            continue;
        }
#endif
        Object obj = objects[inst];
        uint first = obj.range.x + prim * 3u;
        Vertex a = vertices[indices[first]];
        Vertex b = vertices[indices[first + 1u]];
        Vertex c = vertices[indices[first + 2u]];
        float2 uv = a.uv * (1 - bary.x - bary.y) + b.uv * bary.x + c.uv * bary.y;
        Material mat = materials[a.material];
        if (!isHairKind(mat.flags)) {
            if (MAP(mat.albedoMap).SampleLevel(repeatSampler, uv, 0).a * mat.opacity >= alphaCutoff)
                q.CommitNonOpaqueTriangleHit();
            continue;
        }
        float tHit = q.CandidateTriangleRayT();
        if (vis < (1.0 / 255.0) && tHit >= minDist) continue;
        // Compute triangle texel density in local space scaled by object basis length
        // to avoid three 4x4 matrix multiplies inside the ray-query candidate loop.
        float3 e1 = b.position - a.position;
        float3 e2 = c.position - a.position;
        float3 cr = cross(e1, e2);
        float scale2 = dot(obj.transform[0].xyz, obj.transform[0].xyz);
        float area2 = length(cr) * max(1e-6, scale2);
        float2 duv1 = b.uv - a.uv;
        float2 duv2 = c.uv - a.uv;
        uint tw, th;
        MAP(mat.albedoMap).GetDimensions(tw, th);
        float density2 = float(tw) * float(th) * abs(duv1.x * duv2.y - duv1.y * duv2.x) / max(area2, 1e-14);
        float cone = tHit * tanAngularRadius;
        float w2 = receiverWidth * receiverWidth + cone * cone;
        float lod = clamp(0.5 * log2(max(1.0, w2 * density2)), 0.0, 8.0);
        float P = saturate(MAP(mat.albedoMap).SampleLevel(repeatSampler, uv, lod).a * mat.opacity);
        float leak = (mat.flags & MaterialFlag::kindMask) == SurfaceKind::hair ? 0.04 : 0.02;
        float atten = P * (1.0 - leak);
        if (atten > 0.01) minDist = min(minDist, tHit);
        vis *= 1.0 - atten;
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        float d = min(minDist, q.CommittedRayT());
        return float2(0.0, clamp(d, 1e-4, 60000.0));
    }
    if (vis < (1.0 / 255.0)) vis = 0.0;
    float d = (minDist < 1e29 && vis < 0.99) ? clamp(minDist, 1e-4, 60000.0) : 0.0;
    return float2(saturate(vis), d);
}
#endif

#ifdef TATARA_HAIR
Hit trace(RayDesc ray, uint flags, uint rayMask = 0x03) {
#else
Hit trace(RayDesc ray, uint flags) {
#endif
    float d2 = dot(ray.Direction, ray.Direction);
    bool valid = all(bool4(isfinite(dot(ray.Origin, ray.Origin)), d2 > 1e-12, isfinite(d2),
                           all(bool3(ray.TMin >= 0, ray.TMax >= ray.TMin, isfinite(ray.TMax)))));
    if (!valid) return (Hit)0;
#ifdef TATARA_COOKED
    RayQuery<RAY_FLAG_NONE> q;
#ifdef TATARA_HAIR
    q.TraceRayInline(scene, flags, rayMask, ray);
#else
    q.TraceRayInline(scene, flags, 0xff, ray);
#endif
    // Opaque BLAS geometry commits in hardware. Only MASK triangles
    // become candidates, so transparent samples continue to the next hit.
    while (q.Proceed()) {
#ifdef TATARA_HAIR
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint inst = q.CandidateInstanceID();
            uint prim = q.CandidatePrimitiveIndex();
            float2 bary = q.CandidateTriangleBarycentrics();
            bool hitMask = (inst == HAIR_PROXY_INSTANCE_ID)
                         ? (hairProxyAlpha(prim, bary) >= 0.5)
                         : covered(inst, prim, bary);
            if (hitMask) q.CommitNonOpaqueTriangleHit();
        }
#else
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            covered(q.CandidateInstanceID(), q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics()))
            q.CommitNonOpaqueTriangleHit();
#endif
    }
#else
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
#ifdef TATARA_HAIR
    q.TraceRayInline(scene, flags, rayMask, ray);
#else
    q.TraceRayInline(scene, flags, 0xff, ray);
#endif
    while (q.Proceed()) {}
#endif
    Hit hit = (Hit)0;
    hit.found = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    if (hit.found) {
        hit.distance = q.CommittedRayT();
        hit.instance = q.CommittedInstanceID();
        hit.primitive = q.CommittedPrimitiveIndex();
#ifdef TATARA_HAIR
        hit.geometry = q.CommittedGeometryIndex();
#endif
        hit.bary = q.CommittedTriangleBarycentrics();
    }
    return hit;
}

#ifdef TATARA_HAIR
bool occluded(float3 origin, float3 direction, float distance, uint rayMask = 0x03) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0;
    ray.TMax = distance;
    return trace(ray, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, rayMask).found;
}
#else
bool occluded(float3 origin, float3 direction, float distance) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0;
    ray.TMax = distance;
    return trace(ray, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH).found;
}
#endif

static const float rayLimit = 65504;

// Fast binary sun visibility for secondary bounces (keeps indirect/reflection VGPRs lean).
#ifdef TATARA_HAIR
float visibility(float3 p, float3 n, float3 l, float3 toSource, float baseBias = .00125, uint rayMask = 0x03) {
    if ((frame.controls.y & Effect::shadows) == 0) return 1;
    if (dot(n, l) <= 0) return 0;
    return occluded(rayOrigin(p, n, toSource, baseBias), l, rayLimit, rayMask) ? 0 : 1;
}
#else
float visibility(float3 p, float3 n, float3 l, float3 toSource, float baseBias = .00125) {
    if ((frame.controls.y & Effect::shadows) == 0) return 1;
    if (dot(n, l) <= 0) return 0;
    return occluded(rayOrigin(p, n, toSource, baseBias), l, rayLimit) ? 0 : 1;
}
#endif

// Rotate the representative surface in each 2x2 cell. Reconstruction uses
// the exact same sample coordinates, including the last odd row and column.
int2 indirectPixel(int2 cell) {
    int2 phase = int2(frame.controls.x & 1, (frame.controls.x >> 1) & 1);
    return min(cell * 2 + phase, int2(frame.size.xy) - 1);
}
