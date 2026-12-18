// Deep Opacity Map (4 front-relative intervals, unbiased whole-strand stride with post-log
// Beer-Lambert weighting, hero wisps at unit weight) and live proxy AABB / surface-area reduction.
#define TATARA_HAIR 1
#include "ray.hlsli"

static const uint GROOM_HERO_WISP = 4u;

struct GroomRenderStrandGpu {
    uint firstPoint;
    uint pointCount;
    uint g0, g1, g2;
    float w0, w1, w2;
    uint clumpId;
    uint flags;
    float rootRadius;
    float tipRadius;
    uint colorSeed;
    float roughnessShift;
    float cuticleTiltRad;
    uint padding;
};

[[vk::binding(0, 1)]] StructuredBuffer<GroomRenderStrandGpu> hairStrands;
[[vk::binding(1, 1)]] StructuredBuffer<float4> hairPosCurr;
[[vk::binding(3, 1)]] RWStructuredBuffer<uint> domFrontOut;
[[vk::binding(4, 1)]] RWStructuredBuffer<uint> domBinsOut;
[[vk::binding(5, 1)]] RWStructuredBuffer<uint> proxyBoundsOut;

[numthreads(8, 8, 1)]
void hairDomClearCS(uint3 id : SV_DispatchThreadID) {
    uint domSize = hairParams.counts.z;
    if (id.x >= domSize || id.y >= domSize) return;
    uint idx = id.y * domSize + id.x;
    domFrontOut[idx] = 0xffffffffu;
    domBinsOut[idx * 4u + 0u] = 0u;
    domBinsOut[idx * 4u + 1u] = 0u;
    domBinsOut[idx * 4u + 2u] = 0u;
    domBinsOut[idx * 4u + 3u] = 0u;
}

[numthreads(64, 1, 1)]
void hairDomFrontCS(uint3 id : SV_DispatchThreadID) {
    uint ptsPerStrand = hairParams.counts.y;
    if (ptsPerStrand < 2u) return;
    uint segsPerStrand = ptsPerStrand - 1u;
    uint totalSegs = hairParams.counts.x * segsPerStrand;
    uint segID = id.x;
    if (segID >= totalSegs) return;

    uint sIdx = segID / segsPerStrand;
    uint k = segID % segsPerStrand;
    GroomRenderStrandGpu rs = hairStrands[sIdx];
    bool isWisp = (rs.flags & GROOM_HERO_WISP) != 0u;
    uint stride = max(1u, hairParams.counts.w);
    if (!isWisp && (sIdx % stride) != 0u) return;

    uint vIdx = rs.firstPoint + k;
    float4 lp0 = hairPosCurr[vIdx];
    float4 lp1 = hairPosCurr[vIdx + 1u];
    if (!isFinite4(lp0) || !isFinite4(lp1)) return;

    float3 w0 = mul(hairParams.headTransform, float4(lp0.xyz, 1.0)).xyz;
    float3 w1 = mul(hairParams.headTransform, float4(lp1.xyz, 1.0)).xyz;
    float4 c0 = mul(hairParams.lightVP, float4(w0, 1.0));
    float4 c1 = mul(hairParams.lightVP, float4(w1, 1.0));
    if (!isFinite4(c0) || !isFinite4(c1) || abs(c0.w) < 1e-6 || abs(c1.w) < 1e-6) return;

    uint domSize = hairParams.counts.z;
    float2 s0 = (c0.xy / c0.w * 0.5 + 0.5) * float(domSize);
    float2 s1 = (c1.xy / c1.w * 0.5 + 0.5) * float(domSize);
    float z0 = c0.z / c0.w;
    float z1 = c1.z / c1.w;

    float segPxLen = length(s1 - s0);
    int steps = clamp(int(ceil(max(segPxLen, 1e-4))), 1, 32);
    float invSteps = 1.0 / float(steps);
    for (int i = 0; i < steps; ++i) {
        float t = (float(i) + 0.5) * invSteps;
        int2 tc = int2(floor(lerp(s0, s1, t)));
        if (tc.x < 0 || tc.y < 0 || tc.x >= int(domSize) || tc.y >= int(domSize)) continue;
        float z = saturate(lerp(z0, z1, t));
        uint zU = uint(z * 65535.0);
        InterlockedMin(domFrontOut[uint(tc.y) * domSize + uint(tc.x)], zU);
    }
}

[numthreads(64, 1, 1)]
void hairDomAccumCS(uint3 id : SV_DispatchThreadID) {
    uint ptsPerStrand = hairParams.counts.y;
    if (ptsPerStrand < 2u) return;
    uint segsPerStrand = ptsPerStrand - 1u;
    uint totalSegs = hairParams.counts.x * segsPerStrand;
    uint segID = id.x;
    if (segID >= totalSegs) return;

    uint sIdx = segID / segsPerStrand;
    uint k = segID % segsPerStrand;
    GroomRenderStrandGpu rs = hairStrands[sIdx];
    bool isWisp = (rs.flags & GROOM_HERO_WISP) != 0u;
    uint stride = max(1u, hairParams.counts.w);
    if (!isWisp && (sIdx % stride) != 0u) return;

    uint vIdx = rs.firstPoint + k;
    float4 lp0 = hairPosCurr[vIdx];
    float4 lp1 = hairPosCurr[vIdx + 1u];
    if (!isFinite4(lp0) || !isFinite4(lp1)) return;

    float3 w0 = mul(hairParams.headTransform, float4(lp0.xyz, 1.0)).xyz;
    float3 w1 = mul(hairParams.headTransform, float4(lp1.xyz, 1.0)).xyz;
    float4 c0 = mul(hairParams.lightVP, float4(w0, 1.0));
    float4 c1 = mul(hairParams.lightVP, float4(w1, 1.0));
    if (!isFinite4(c0) || !isFinite4(c1) || abs(c0.w) < 1e-6 || abs(c1.w) < 1e-6) return;

    uint domSize = hairParams.counts.z;
    float2 s0 = (c0.xy / c0.w * 0.5 + 0.5) * float(domSize);
    float2 s1 = (c1.xy / c1.w * 0.5 + 0.5) * float(domSize);
    float z0 = c0.z / c0.w;
    float z1 = c1.z / c1.w;

    float segPxLen = length(s1 - s0);
    int steps = clamp(int(ceil(max(segPxLen, 1e-4))), 1, 32);
    float invSteps = 1.0 / float(steps);

    float wScale = isWisp ? 1.0 : max(1.0, hairParams.shadingTuning.w);
    float avgDiam = (abs(lp0.w) + abs(lp1.w)) * wScale;
    float texelSizeM = max(1e-5, hairParams.domInfo.y);
    float diamTexels = avgDiam / texelSizeM;
    // Half-open midpoint stepping scaled by true texel-crossing arc length (L_px / steps) keeps
    // total deposited area equal to d * L_world at every DOM resolution with zero joint double-count.
    float effSegPx = max(segPxLen, diamTexels);
    float alphaStep = saturate(diamTexels * (effSegPx * invSteps));
    // Unbiased Beer-Lambert estimator: apply stride weight AFTER the logarithm.
    // Hero wisps keep unit weight 1.0 so thin bangs/flyaways cast exact density.
    float weight = isWisp ? 1.0 : float(stride);
    float tauStrand = weight * (-log(max(1.0 - min(alphaStep, 0.99), 1e-4)));
    uint q = isfinite(tauStrand) ? uint(round(HAIR_DOM_TAU_SCALE * clamp(tauStrand, 0.0, 8.0))) : 0u;
    if (q == 0u) return;

    float depthSpan = max(1e-3, hairParams.domInfo.x);
    for (int i = 0; i < steps; ++i) {
        float t = (float(i) + 0.5) * invSteps;
        int2 tc = int2(floor(lerp(s0, s1, t)));
        if (tc.x < 0 || tc.y < 0 || tc.x >= int(domSize) || tc.y >= int(domSize)) continue;
        uint idx = uint(tc.y) * domSize + uint(tc.x);
        uint fU = domFrontOut[idx];
        if (fU == 0xffffffffu) continue;
        float zFront = float(fU) * (1.0 / 65535.0);
        float z = saturate(lerp(z0, z1, t));
        float distM = max(0.0, (z - zFront) * depthSpan);
        uint bin = distM < 0.002 ? 0u : (distM < 0.008 ? 1u : (distM < 0.032 ? 2u : 3u));
        InterlockedAdd(domBinsOut[idx * 4u + bin], q);
    }
}

// Compute live head-local AABB and total triangle AABB surface area of the deformed hair proxy
// so the CPU triggers a full BLAS rebuild if refitted surface area inflates past 1.5x for 3 frames.
groupshared uint gMinX[64];
groupshared uint gMinY[64];
groupshared uint gMinZ[64];
groupshared uint gMaxX[64];
groupshared uint gMaxY[64];
groupshared uint gMaxZ[64];
groupshared uint gSa[64];
groupshared uint gCnt[64];

uint encodeCoordFixed(float v) {
    return uint(round(clamp(v, -10.0, 10.0) * 10000.0 + 1000000.0));
}

[numthreads(64, 1, 1)]
void hairProxyBoundsCS(uint3 tid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID) {
    uint lid = ltid.x;
    uint totalTris = (hairParams.proxyCounts.x + hairParams.proxyCounts.y) / 3u;
    uint vMax = hairParams.proxyCounts.z;

    uint mnX = 0xffffffffu, mnY = 0xffffffffu, mnZ = 0xffffffffu;
    uint mxX = 0u, mxY = 0u, mxZ = 0u;
    uint saQ = 0u;
    uint valid = 0u;

    if (tid.x < totalTris && vMax > 0u) {
        uint base = tid.x * 3u;
        uint i0 = hairProxyIndices[base];
        uint i1 = hairProxyIndices[base + 1u];
        uint i2 = hairProxyIndices[base + 2u];
        if (i0 < vMax && i1 < vMax && i2 < vMax) {
            float3 p0 = hairProxyVertices[i0].position;
            float3 p1 = hairProxyVertices[i1].position;
            float3 p2 = hairProxyVertices[i2].position;
            if (isFinite3(p0) && isFinite3(p1) && isFinite3(p2)) {
                float3 lo = min(p0, min(p1, p2));
                float3 hi = max(p0, max(p1, p2));
                mnX = encodeCoordFixed(lo.x);
                mnY = encodeCoordFixed(lo.y);
                mnZ = encodeCoordFixed(lo.z);
                mxX = encodeCoordFixed(hi.x);
                mxY = encodeCoordFixed(hi.y);
                mxZ = encodeCoordFixed(hi.z);
                float3 ext = max(hi - lo, 0.0);
                float sa = 2.0 * (ext.x * ext.y + ext.y * ext.z + ext.z * ext.x);
                saQ = isfinite(sa) ? uint(round(clamp(sa, 0.0, 16.0) * 1048576.0)) : 0u;
                valid = 1u;
            }
        }
    }

    gMinX[lid] = mnX; gMinY[lid] = mnY; gMinZ[lid] = mnZ;
    gMaxX[lid] = mxX; gMaxY[lid] = mxY; gMaxZ[lid] = mxZ;
    gSa[lid] = saQ;   gCnt[lid] = valid;
    GroupMemoryBarrierWithGroupSync();

    [unroll] for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) {
            gMinX[lid] = min(gMinX[lid], gMinX[lid + s]);
            gMinY[lid] = min(gMinY[lid], gMinY[lid + s]);
            gMinZ[lid] = min(gMinZ[lid], gMinZ[lid + s]);
            gMaxX[lid] = max(gMaxX[lid], gMaxX[lid + s]);
            gMaxY[lid] = max(gMaxY[lid], gMaxY[lid + s]);
            gMaxZ[lid] = max(gMaxZ[lid], gMaxZ[lid + s]);
            gSa[lid] += gSa[lid + s];
            gCnt[lid] += gCnt[lid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0u && gCnt[0] > 0u) {
        InterlockedMin(proxyBoundsOut[0], gMinX[0]);
        InterlockedMin(proxyBoundsOut[1], gMinY[0]);
        InterlockedMin(proxyBoundsOut[2], gMinZ[0]);
        InterlockedMax(proxyBoundsOut[3], gMaxX[0]);
        InterlockedMax(proxyBoundsOut[4], gMaxY[0]);
        InterlockedMax(proxyBoundsOut[5], gMaxZ[0]);
        InterlockedAdd(proxyBoundsOut[6], gSa[0]);
        InterlockedAdd(proxyBoundsOut[7], gCnt[0]);
    }
}

// Compute live head-local AABB of all active render strands (including outer flyaway wisps) into
// proxyBoundsOut[8..14] so screen crop & DOM bounds follow true strand reach outside the proxy.
[numthreads(64, 1, 1)]
void hairStrandBoundsCS(uint3 tid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID) {
    uint lid = ltid.x;
    uint activeStrands = hairParams.counts.x;
    uint ptsPerStrand = hairParams.counts.y;

    uint mnX = 0xffffffffu, mnY = 0xffffffffu, mnZ = 0xffffffffu;
    uint mxX = 0u, mxY = 0u, mxZ = 0u;
    uint valid = 0u;

    if (tid.x < activeStrands && ptsPerStrand > 0u) {
        GroomRenderStrandGpu rs = hairStrands[tid.x];
        uint nPts = min(rs.pointCount, ptsPerStrand);
        float3 lo = float3(1e30, 1e30, 1e30);
        float3 hi = float3(-1e30, -1e30, -1e30);
        bool anyOk = false;
        for (uint k = 0u; k < nPts; ++k) {
            float4 p = hairPosCurr[rs.firstPoint + k];
            if (isFinite3(p.xyz)) {
                lo = min(lo, p.xyz);
                hi = max(hi, p.xyz);
                anyOk = true;
            }
        }
        if (anyOk) {
            mnX = encodeCoordFixed(lo.x);
            mnY = encodeCoordFixed(lo.y);
            mnZ = encodeCoordFixed(lo.z);
            mxX = encodeCoordFixed(hi.x);
            mxY = encodeCoordFixed(hi.y);
            mxZ = encodeCoordFixed(hi.z);
            valid = 1u;
        }
    }

    gMinX[lid] = mnX; gMinY[lid] = mnY; gMinZ[lid] = mnZ;
    gMaxX[lid] = mxX; gMaxY[lid] = mxY; gMaxZ[lid] = mxZ;
    gCnt[lid] = valid;
    GroupMemoryBarrierWithGroupSync();

    [unroll] for (uint s = 32u; s > 0u; s >>= 1u) {
        if (lid < s) {
            gMinX[lid] = min(gMinX[lid], gMinX[lid + s]);
            gMinY[lid] = min(gMinY[lid], gMinY[lid + s]);
            gMinZ[lid] = min(gMinZ[lid], gMinZ[lid + s]);
            gMaxX[lid] = max(gMaxX[lid], gMaxX[lid + s]);
            gMaxY[lid] = max(gMaxY[lid], gMaxY[lid + s]);
            gMaxZ[lid] = max(gMaxZ[lid], gMaxZ[lid + s]);
            gCnt[lid] += gCnt[lid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (lid == 0u && gCnt[0] > 0u) {
        InterlockedMin(proxyBoundsOut[8], gMinX[0]);
        InterlockedMin(proxyBoundsOut[9], gMinY[0]);
        InterlockedMin(proxyBoundsOut[10], gMinZ[0]);
        InterlockedMax(proxyBoundsOut[11], gMaxX[0]);
        InterlockedMax(proxyBoundsOut[12], gMaxY[0]);
        InterlockedMax(proxyBoundsOut[13], gMaxZ[0]);
        InterlockedAdd(proxyBoundsOut[14], gCnt[0]);
    }
}
