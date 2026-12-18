// Hardware 1x additive R16F optical-depth pass, 4x MSAA depth seed from opaque scene depth,
// and 4x MSAA cropped visibility-buffer pass for simulated strand hair (ADR 0014).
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

struct OptDepthVarying {
    float4 pos : SV_Position;
    float crossU : TEXCOORD0;
    float areaScale : TEXCOORD1;
};

struct VisVarying {
    float4 pos : SV_Position;
    nointerpolation uint segID : SEGID;
};

bool loadRibbonSegment(uint vid, out uint segID, out float4 c0, out float4 c1,
                       out float r0, out float r1, out bool endPt, out float side) {
    segID = vid / 6u;
    uint corner = vid % 6u;
    uint ptsPerStrand = hairParams.counts.y;
    c0 = 0; c1 = 0; r0 = 0; r1 = 0; endPt = false; side = 0;
    if (ptsPerStrand < 2u) return false;
    uint segsPerStrand = ptsPerStrand - 1u;
    uint sIdx = segID / segsPerStrand;
    if (sIdx >= hairParams.counts.x) return false;
    uint k = segID % segsPerStrand;

    GroomRenderStrandGpu rs = hairStrands[sIdx];
    uint vIdx = rs.firstPoint + k;
    float4 lp0 = hairPosCurr[vIdx];
    float4 lp1 = hairPosCurr[vIdx + 1u];
    if (!isFinite4(lp0) || !isFinite4(lp1)) return false;

    float3 w0 = mul(hairParams.headTransform, float4(lp0.xyz, 1.0)).xyz;
    float3 w1 = mul(hairParams.headTransform, float4(lp1.xyz, 1.0)).xyz;
    c0 = mul(frame.vp, float4(w0, 1.0));
    c1 = mul(frame.vp, float4(w1, 1.0));
    if (!isFinite4(c0) || !isFinite4(c1) || c0.w <= 0.05 || c1.w <= 0.05) return false;

    static const uint idxMap[6] = { 0u, 1u, 2u, 2u, 1u, 3u };
    uint cIdx = idxMap[corner];
    endPt = (cIdx >= 2u);
    side = (cIdx & 1u) != 0u ? 1.0 : -1.0;

    bool isWisp = (rs.flags & GROOM_HERO_WISP) != 0u;
    float wScale = isWisp ? 1.0 : max(1.0, hairParams.shadingTuning.w);
    r0 = max(1e-6, abs(lp0.w)) * wScale;
    r1 = max(1e-6, abs(lp1.w)) * wScale;
    return true;
}

OptDepthVarying hairOptDepthVS(uint vid : SV_VertexID) {
    OptDepthVarying o;
    o.pos = float4(0.0, 0.0, -2.0, 1.0);
    o.crossU = 0.0;
    o.areaScale = 0.0;

    uint segID;
    float4 c0, c1;
    float r0, r1, side;
    bool endPt;
    if (!loadRibbonSegment(vid, segID, c0, c1, r0, r1, endPt, side)) return o;

    float2 ndc0 = c0.xy / c0.w;
    float2 ndc1 = c1.xy / c1.w;
    float2 scrDelta = (ndc1 - ndc0) * frame.size.xy * 0.5;
    float sLen = length(scrDelta);
    float2 perp = sLen > 1e-4 ? float2(-scrDelta.y, scrDelta.x) / sLen : float2(1.0, 0.0);

    float4 c = endPt ? c1 : c0;
    float rad = endPt ? r1 : r0;
    float diamPx = (2.0 * rad * frame.projInfo.x) / max(c.w, 0.05);
    // Widen subpixel strands to half-width >= 1.0 px so tent (1 - |crossU|) is continuous with zero dot breakup.
    float halfW = max(1.0, 0.5 * diamPx);
    float2 ndcOff = perp * (side * halfW * 2.0) * frame.size.zw;
    c.xy += ndcOff * c.w;

    o.pos = c;
    o.crossU = side;
    o.areaScale = min(1.0, diamPx / halfW);
    return o;
}

float hairOptDepthPS(OptDepthVarying i) : SV_Target0 {
    float cov = saturate(i.areaScale * max(0.0, 1.0 - abs(i.crossU)));
    float tau = -log(max(1.0 - min(cov, 0.99), 1e-4));
    return select(isfinite(tau), clamp(tau, 0.0, 16.0), 0.0);
}

// Seed the cropped 4x MSAA depth buffer from the 1x opaque scene depth before hair visibility draw.
float4 hairSeedDepthVS(uint vid : SV_VertexID) : SV_Position {
    return float4(float2((vid << 1) & 2, vid & 2) * 2.0 - 1.0, 0.0, 1.0);
}

float hairSeedDepthPS(float4 pos : SV_Position) : SV_Depth {
    int2 fullPix = clamp(int2(pos.xy) + int2(hairParams.cropRect.xy), 0, int2(frame.size.xy) - 1);
    float d = depthMap.Load(int3(fullPix, 0));
    return select(isfinite(d), saturate(d), 0.0);
}

VisVarying hairVisVS(uint vid : SV_VertexID) {
    VisVarying o;
    o.pos = float4(0.0, 0.0, -2.0, 1.0);
    o.segID = 0u;

    uint segID;
    float4 c0, c1;
    float r0, r1, side;
    bool endPt;
    if (!loadRibbonSegment(vid, segID, c0, c1, r0, r1, endPt, side)) return o;

    float2 ndc0 = c0.xy / c0.w;
    float2 ndc1 = c1.xy / c1.w;
    float2 scrDelta = (ndc1 - ndc0) * frame.size.xy * 0.5;
    float sLen = length(scrDelta);
    float2 perp = sLen > 1e-4 ? float2(-scrDelta.y, scrDelta.x) / sLen : float2(1.0, 0.0);

    float4 c = endPt ? c1 : c0;
    float rad = endPt ? r1 : r0;
    float diamPx = (2.0 * rad * frame.projInfo.x) / max(c.w, 0.05);
    // At least 1 pixel full width (halfW >= 0.5 px) in the 4x MSAA visibility pass.
    float halfW = max(0.5, 0.5 * diamPx);
    float2 ndcOff = perp * (side * halfW * 2.0) * frame.size.zw;
    c.xy += ndcOff * c.w;

    // Affine clip-space transform from full screen into the exact cropped MSAA viewport.
    float2 cropSize = max(float2(1.0, 1.0), float2(hairParams.cropRect.zw));
    float2 cropMin = float2(hairParams.cropRect.xy);
    float2 scale = frame.size.xy / cropSize;
    float2 bias = (frame.size.xy - 2.0 * cropMin - cropSize) / cropSize;
    c.xy = c.xy * scale + c.w * bias;

    o.pos = c;
    o.segID = segID + 1u; // 0 = empty
    return o;
}

uint hairVisPS(VisVarying i) : SV_Target0 {
    return i.segID;
}
