// Hair in Vulkan 1.3 ray queries (BLAS deform + shadow 2 rpp + reflection 1 rpp).
// Mirrors Tatara's shadowCS and reflectionCS ray-query structure including non-opaque MASK tests.
// Compiled with DXC: -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout -T cs_6_6 -O3 -Ges -WX

struct RtParams {
    float4x4 inverseVP;
    float4 eye;         // xyz = eye, w = seconds
    float4 sunDir;      // xyz = sun dir, w = angular radius
    uint width;
    uint height;
    uint hairVertCount;
    uint maskStartTri;  // First triangle index in hair BLAS using MASK coverage
    uint frameNum;
    uint rayMask;       // 0x01 scene only, 0x03 scene + hair
    uint pad0;
    uint pad1;
};

struct RtVertex {
    float3 pos;
    float u;
    float3 normal;
    float v;
};

[[vk::binding(0)]] ConstantBuffer<RtParams> rp;
[[vk::binding(1)]] RaytracingAccelerationStructure tlas;
[[vk::binding(2)]] StructuredBuffer<RtVertex> hairRestVerts;
[[vk::binding(3)]] RWStructuredBuffer<RtVertex> hairLiveVerts;
[[vk::binding(4)]] StructuredBuffer<uint> hairIndices;
[[vk::binding(5)]] [[vk::image_format("r32f")]] RWTexture2D<float> shadowOut;
[[vk::binding(6)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> reflectOut;

static const float PI = 3.14159265;

float2 hash2(uint2 p, uint salt) {
    uint s = p.x * 1973u + p.y * 9277u + salt * 26699u + rp.frameNum * 919u;
    s = (s ^ (s >> 16)) * 0x7feb352du;
    s = (s ^ (s >> 15)) * 0x846ca68bu;
    s ^= s >> 16;
    return float2(s & 65535u, s >> 16) / 65536.0;
}

float3 disk(float3 n, float2 xi) {
    float3 x = normalize(cross(abs(n.y) > 0.99 ? float3(0, 0, 1) : float3(0, 1, 0), n));
    float s, c;
    sincos(2.0 * PI * xi.y, s, c);
    return sqrt(xi.x) * (x * c + cross(n, x) * s);
}

// Procedural alpha test for MASK hair ribbons/cards inside RayQuery candidate loop.
bool hairMaskCovered(uint prim, float2 bary) {
    uint i0 = hairIndices[prim * 3 + 0];
    uint i1 = hairIndices[prim * 3 + 1];
    uint i2 = hairIndices[prim * 3 + 2];
    float2 uv0 = float2(hairLiveVerts[i0].u, hairLiveVerts[i0].v);
    float2 uv1 = float2(hairLiveVerts[i1].u, hairLiveVerts[i1].v);
    float2 uv2 = float2(hairLiveVerts[i2].u, hairLiveVerts[i2].v);
    float2 uv = uv0 * (1.0 - bary.x - bary.y) + uv1 * bary.x + uv2 * bary.y;
    // Realistic multi-strand card/ribbon alpha pattern (~65% opaque coverage with fine gaps).
    float strandWave = 0.5 + 0.5 * sin(uv.x * 37.699 + sin(uv.y * 9.0) * 1.4);
    float tipTaper = saturate((1.0 - uv.y) * 4.5);
    return (strandWave * tipTaper) >= 0.35;
}

bool traceOccluded(float3 origin, float3 dir, float tMax, uint mask) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.0015;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, mask, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (hairMaskCovered(q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }
    return q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
}

// Deform moving hair proxy / ribbon / card vertices each frame before BLAS refit or rebuild.
[numthreads(64, 1, 1)]
void proxyDeformCS(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= rp.hairVertCount) return;
    RtVertex v = hairRestVerts[i];
    float t = rp.eye.w;
    float sway = saturate((1.72 - v.pos.y) / 0.25);
    float wave = sin(t * 6.0 + v.pos.x * 18.0 + v.pos.z * 14.0) * 0.018 * sway;
    v.pos.x += wave;
    v.pos.z += cos(t * 5.2 + v.pos.y * 12.0) * 0.012 * sway;
    hairLiveVerts[i] = v;
}

// Primary ray + 2 rpp sun visibility query (matching Tatara's shadowCS cost model).
[numthreads(8, 8, 1)]
void rtShadowCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= rp.width || id.y >= rp.height) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(rp.width, rp.height);
    // Tatara uses infinite reversed-Z projection: z=0 gives the world ray direction directly.
    float3 dir = normalize(mul(rp.inverseVP, float4(uv * 2.0 - 1.0, 0.0, 1.0)).xyz);

    // Primary hit against scene (0x01) to locate shadow receivers (ground, face, body).
    RayDesc primRay;
    primRay.Origin = rp.eye.xyz;
    primRay.Direction = dir;
    primRay.TMin = 0.05;
    primRay.TMax = 100.0;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> pq;
    pq.TraceRayInline(tlas, RAY_FLAG_NONE, 0x01, primRay);
    while (pq.Proceed()) {}
    if (pq.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        shadowOut[id.xy] = 1.0;
        return;
    }

    float3 hitP = rp.eye.xyz + dir * pq.CommittedRayT();
    float3 L = normalize(rp.sunDir.xyz);
    float3 delta = rp.sunDir.w * disk(L, hash2(id.xy, 1));
    float vis = 0.5 * (
        (traceOccluded(hitP, normalize(L + delta), 50.0, rp.rayMask) ? 0.0 : 1.0) +
        (traceOccluded(hitP, normalize(L - delta), 50.0, rp.rayMask) ? 0.0 : 1.0));
    shadowOut[id.xy] = vis;
}

// Full-screen reflection ray query (mirror/water basin bounce seeing character + moving hair + sun shadow).
[numthreads(8, 8, 1)]
void rtReflectCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= rp.width || id.y >= rp.height) return;
    float2 uv = (float2(id.xy) + 0.5) / float2(rp.width, rp.height);
    // Tatara uses infinite reversed-Z projection: z=0 gives the world ray direction directly.
    float3 dir = normalize(mul(rp.inverseVP, float4(uv * 2.0 - 1.0, 0.0, 1.0)).xyz);

    // Trace reflected ray across scene + hair (simulating reflective water/floor or glossy armor).
    float3 rOrigin = rp.eye.xyz;
    float3 rDir = dir;
    if (dir.y < -0.02) {
        float tGround = -rp.eye.y / dir.y;
        if (tGround > 0.0 && tGround < 40.0) {
            rOrigin = rp.eye.xyz + dir * tGround + float3(0, 0.002, 0);
            rDir = reflect(dir, float3(0, 1, 0));
        }
    }

    RayDesc ray;
    ray.Origin = rOrigin;
    ray.Direction = rDir;
    ray.TMin = 0.002;
    ray.TMax = 100.0;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(tlas, RAY_FLAG_NONE, rp.rayMask, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (hairMaskCovered(q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics())) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }

    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
        reflectOut[id.xy] = float4(0.35, 0.55, 0.85, 100.0);
        return;
    }

    float3 hitP = rOrigin + rDir * q.CommittedRayT();
    bool hitHair = q.CommittedInstanceID() == 1u;
    float3 baseCol = hitHair ? float3(0.04, 0.038, 0.04) : float3(0.45, 0.42, 0.38);
    float sun = traceOccluded(hitP, normalize(rp.sunDir.xyz), 50.0, hitHair ? 0x01 : rp.rayMask) ? 0.0 : 1.0;
    reflectOut[id.xy] = float4(baseCol * (0.25 + 0.75 * sun), q.CommittedRayT());
}
