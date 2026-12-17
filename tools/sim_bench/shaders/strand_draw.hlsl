// Strand drawing, AA (Analytic Compute Visibility K=2 vs 4x MSAA Visibility), and 4-interval DOM benchmark shaders.
// Compiled with DXC: -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout -T <stage>_6_6 -O3 -Ges -WX

struct DrawParams {
    float4x4 vp;
    float4x4 lightVP;
    float4 eye;            // xyz = eye pos, w = tanHalfFov
    float4 sunDir;         // xyz = dir to sun, w = shadeMode (0 = flat coverage, 1 = Marschner/Chiang black hair + DOM)
    uint width;
    uint height;
    uint strandCount;
    uint pointsPerStrand;
    uint cropMinX;
    uint cropMinY;
    uint cropW;
    uint cropH;
    uint domSize;
    uint domStride;        // 1 = all strands, 8 = 1/8 stratified subset
    float zNearLocal;      // Near linear Z bound of groom in metres
    float zRangeLocal;     // Linear Z span of groom in metres (e.g. 0.5 m)
    uint msaaTrueWidth;    // 0 = clamp >= 1 px with width attenuation, 1 = true physical width (shows MSAA dot breakup)
    float denseWidthScale; // Radius multiplier for LOD dense strands (1.0 at 50k/100k, >1 at 20k/35k; wisps stay 1.0)
    uint pad1, pad2;
};

struct OpaqueVert {
    float3 pos;
    float pad0;
    float3 normal;
    float pad1;
};

[[vk::binding(0)]] ConstantBuffer<DrawParams> dp;
[[vk::binding(1)]] StructuredBuffer<float4> strandPos;     // xyz = world/head pos, w = physical radius (m)
[[vk::binding(2)]] StructuredBuffer<OpaqueVert> opaqueVerts;
[[vk::binding(3)]] Texture2D<float> opaqueDepth;           // Reversed-Z 1x depth of opaque head/neck/shoulders
[[vk::binding(4)]] Texture2D<float4> opaqueColor;          // Lit opaque head/background
[[vk::binding(5)]] RWStructuredBuffer<uint> visSlot0;      // Nearest (zBin << 22) | segID
[[vk::binding(6)]] RWStructuredBuffer<uint> visSlot1;      // Second nearest (zBin << 22) | segID
[[vk::binding(7)]] RWStructuredBuffer<uint> visTau;        // Accumulated optical depth Q = 1024
[[vk::binding(8)]] [[vk::image_format("rgba8")]] RWTexture2D<float4> outImage;
[[vk::binding(9)]] RWStructuredBuffer<uint> domFront;      // Light-space front depth uint
[[vk::binding(10)]] RWStructuredBuffer<uint> domBins;      // 4 x uint optical depth per DOM texel
[[vk::binding(11)]] Texture2DMS<uint> msaaIdTex;           // 4x MSAA segment ID
[[vk::binding(12)]] Texture2DMS<float> msaaDepthTex;       // 4x MSAA depth
[[vk::binding(13)]] Texture2D<float> msaaOptDepthTex;      // 1x hardware additive R16F optical depth

static const float TAU_SCALE = 1024.0;
static const float PI = 3.14159265;

// --- Opaque head/neck/shoulders depth + color prepass ---
struct OpaqueVarying {
    float4 pos : SV_Position;
    float3 nrm : NORMAL;
};

OpaqueVarying opaqueVS(uint vid : SV_VertexID) {
    OpaqueVert v = opaqueVerts[vid];
    OpaqueVarying o;
    o.pos = mul(dp.vp, float4(v.pos, 1.0));
    o.nrm = v.normal;
    return o;
}

float4 opaquePS(OpaqueVarying i) : SV_Target0 {
    float3 n = normalize(i.nrm);
    float ndl = saturate(dot(n, normalize(dp.sunDir.xyz)));
    // Skin-like neutral mannequin shade so dark strands stand out clearly in visual inspection.
    float3 skin = float3(0.62, 0.48, 0.40) * (0.28 + 0.72 * ndl);
    return float4(skin, 1.0);
}

// --- Integrated tent antiderivative F(t) = 0.5 * ((t+1)_+^2 - 2 t_+^2 + (t-1)_+^2) ---
float tentAntideriv(float t) {
    float a = max(0.0, t + 1.0);
    float b = max(0.0, t);
    float c = max(0.0, t - 1.0);
    return 0.5 * (a * a - 2.0 * b * b + c * c);
}

// Evaluate exact integrated tent coverage across a pixel column [x0, x1] on minor row j.
float columnTentArea(float yStart, float yEnd, float rowCenter, float dx, float bWidth) {
    float dy = yEnd - yStart;
    if (abs(dy) < 1e-4) {
        float yMid = 0.5 * (yStart + yEnd);
        return bWidth * dx * max(0.0, 1.0 - abs(yMid - rowCenter));
    }
    float s = dy / max(dx, 1e-6);
    float integral = (tentAntideriv(yEnd - rowCenter) - tentAntideriv(yStart - rowCenter)) / s;
    return bWidth * max(0.0, integral);
}

// Simple dual-lobe black hair shading (R primary + shifted warm TT/TRT + DOM transmittance).
float3 shadeBlackHair(float3 pos, float3 T, float3 V, float3 L, float strandSeed, float domT) {
    float sinTi = clamp(dot(T, L), -0.999, 0.999);
    float sinTo = clamp(dot(T, V), -0.999, 0.999);
    float ti = asin(sinTi);
    float to = asin(sinTo);
    float3 Lp = L - T * sinTi;
    float3 Vp = V - T * sinTo;
    float cosPhi = (dot(Lp, Lp) > 1e-6 && dot(Vp, Vp) > 1e-6)
                 ? clamp(dot(normalize(Lp), normalize(Vp)), -1.0, 1.0)
                 : 0.0;
    float phi = acos(cosPhi);
    float alpha = 0.035 + 0.010 * (strandSeed - 0.5); // ~2 deg cuticle tilt
    float betaR = 0.23;
    float betaTRT = 0.42;
    float mR = exp(-pow(ti + to - 2.0 * alpha, 2.0) / max(1e-4, 2.0 * betaR * betaR));
    float mTT = exp(-pow(ti + to + alpha, 2.0) / max(1e-4, 0.5 * betaR * betaR));
    float mTRT = exp(-pow(ti + to + 4.0 * alpha, 2.0) / max(1e-4, 2.0 * betaTRT * betaTRT));
    // Black hair: crisp neutral R glint, narrow warm backlit TT rim, subtle warm TRT.
    float3 R = float3(0.11, 0.11, 0.115) * mR * (0.35 + 0.65 * saturate(0.5 + 0.5 * cosPhi));
    float3 TT = float3(0.065, 0.022, 0.008) * mTT * exp(-pow(PI - phi, 2.0) / 0.45);
    float3 TRT = float3(0.022, 0.015, 0.012) * mTRT * (0.4 + 0.6 * saturate(cosPhi));
    // Reduced forward inter-fiber scatter for dense black hair (C3: T_f - T_0).
    float3 baseTint = float3(0.022, 0.020, 0.021) * (0.85 + 0.30 * strandSeed);
    float3 sunLit = (R + TT + TRT) * (1.8 * domT) + baseTint * (0.28 + 0.72 * domT);
    // Sky fill (no flat gray pedestal: dark in shadow, crisp sunlit turn).
    float skyW = 0.5 + 0.5 * saturate(pos.y * 0.5);
    float3 indirect = baseTint * (0.55 * skyW) + float3(0.015, 0.018, 0.024) * (0.25 * domT);
    return sunLit + indirect;
}

float sampleDOM(float3 worldPos) {
    float4 lp = mul(dp.lightVP, float4(worldPos, 1.0));
    float2 uv = lp.xy / lp.w * 0.5 + 0.5;
    if (any(uv < 0.0) || any(uv >= 1.0)) return 1.0;
    uint2 tc = min(uint2(uv * float(dp.domSize)), uint2(dp.domSize - 1, dp.domSize - 1));
    uint idx = tc.y * dp.domSize + tc.x;
    uint frontU = domFront[idx];
    if (frontU == 0xffffffffu) return 1.0;
    float zFront = float(frontU) * (1.0 / 65535.0);
    float zP = lp.z / lp.w;
    float u = max(0.0, (zP - zFront) * 0.90 - 0.0004); // light-space metres behind front (ortho depth span = 0.90 m)
    float b0 = 0.0, b1 = 0.002, b2 = 0.008, b3 = 0.032, b4 = 0.50;
    float t0 = float(domBins[idx * 4 + 0]) / TAU_SCALE;
    float t1 = float(domBins[idx * 4 + 1]) / TAU_SCALE;
    float t2 = float(domBins[idx * 4 + 2]) / TAU_SCALE;
    float t3 = float(domBins[idx * 4 + 3]) / TAU_SCALE;
    float tau = t0 * saturate((u - b0) / (b1 - b0))
              + t1 * saturate((u - b1) / (b2 - b1))
              + t2 * saturate((u - b2) / (b3 - b2))
              + t3 * saturate((u - b3) / (b4 - b3));
    return exp(-tau);
}

// --- Path 1: Analytic Compute Visibility (K=2 nearest IDs + independent optical depth = 12 B/px) ---

[numthreads(8, 8, 1)]
void visClearCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dp.cropW || id.y >= dp.cropH) return;
    uint idx = id.y * dp.cropW + id.x;
    visSlot0[idx] = 0xffffffffu;
    visSlot1[idx] = 0xffffffffu;
    visTau[idx] = 0u;
}

void insertVisibility(uint cropIdx, uint key, float alpha) {
    if (alpha <= 1e-5) return;
    // Read-before-atomic early skip: if pixel is already optically opaque (tau >= 6.0 -> T < 0.0025)
    // and this segment is behind both nearest front slots, skip all three global atomics.
    uint curTau = visTau[cropIdx];
    uint curSlot1 = visSlot1[cropIdx];
    if (curTau >= 6144u && key >= curSlot1) return;

    if (curTau < 6144u) {
        uint q = uint(round(TAU_SCALE * min(1.0, -log(max(1.0 - alpha, 1e-4)))));
        if (q > 0u) InterlockedAdd(visTau[cropIdx], q);
    }
    if (key < curSlot1) {
        uint prev0;
        InterlockedMin(visSlot0[cropIdx], key, prev0);
        if (prev0 != 0xffffffffu && prev0 != key) {
            uint second = max(prev0, key);
            if (second < curSlot1) InterlockedMin(visSlot1[cropIdx], second);
        }
    }
}

[numthreads(64, 1, 1)]
void visRasterCS(uint3 id : SV_DispatchThreadID) {
    uint segsPerStrand = dp.pointsPerStrand - 1;
    uint totalSegs = dp.strandCount * segsPerStrand;
    uint segID = id.x;
    if (segID >= totalSegs) return;

    uint sIdx = segID / segsPerStrand;
    uint k = segID % segsPerStrand;
    uint vIdx = sIdx * dp.pointsPerStrand + k;
    float4 p0 = strandPos[vIdx];
    float4 p1 = strandPos[vIdx + 1];

    float4 c0 = mul(dp.vp, float4(p0.xyz, 1.0));
    float4 c1 = mul(dp.vp, float4(p1.xyz, 1.0));
    if (c0.w <= 0.05 || c1.w <= 0.05) return;

    float2 s0 = (c0.xy / c0.w * 0.5 + 0.5) * float2(dp.width, dp.height);
    float2 s1 = (c1.xy / c1.w * 0.5 + 0.5) * float2(dp.width, dp.height);
    float z0 = c0.z / c0.w; // Reversed-Z (near=1, far=0)
    float z1 = c1.z / c1.w;

    float2 delta = s1 - s0;
    bool steep = abs(delta.y) > abs(delta.x);
    float2 a = steep ? s0.yx : s0.xy;
    float2 b = steep ? s1.yx : s1.xy;
    float za = z0, zb = z1, wa = c0.w, wb = c1.w;
    float wScale = (p0.w < 0.0) ? 1.0 : max(1.0, dp.denseWidthScale);
    float ra = abs(p0.w) * wScale, rb = abs(p1.w) * wScale;
    if (a.x > b.x) {
        float2 tmp = a; a = b; b = tmp;
        float tz = za; za = zb; zb = tz;
        float tw = wa; wa = wb; wb = tw;
        float tr = ra; ra = rb; rb = tr;
    }

    float majorLen = b.x - a.x;
    if (majorLen < 1e-4) return;
    float slope = (b.y - a.y) / majorLen;
    float secant = sqrt(1.0 + slope * slope);
    float pxScale = float(dp.height) / (2.0 * dp.eye.w);

    int xMin = max(int(steep ? dp.cropMinY : dp.cropMinX), int(floor(a.x)));
    int xMax = min(int(steep ? (dp.cropMinY + dp.cropH - 1) : (dp.cropMinX + dp.cropW - 1)), int(floor(b.x)));
    if (xMin > xMax) return;

    for (int ix = xMin; ix <= xMax; ++ix) {
        float xStart = max(a.x, float(ix));
        float xEnd = min(b.x, float(ix + 1));
        float dx = xEnd - xStart;
        if (dx <= 1e-4) continue;

        float t0 = (xStart - a.x) / majorLen;
        float t1 = (xEnd - a.x) / majorLen;
        float tm = 0.5 * (t0 + t1);
        float zRev = lerp(za, zb, tm);
        float linZ = lerp(wa, wb, tm);
        float diamPx = (2.0 * lerp(ra, rb, tm) * pxScale) / max(linZ, 0.05);
        float bWidth = min(1.0, diamPx * secant);

        float yStart = a.y + slope * (xStart - a.x) - 0.5; // pixel centers at integers
        float yEnd = a.y + slope * (xEnd - a.x) - 0.5;
        int jMin = int(floor(min(yStart, yEnd)));
        int jMax = int(ceil(max(yStart, yEnd)));

        uint zBin = uint(clamp((linZ - dp.zNearLocal) / max(dp.zRangeLocal, 1e-3), 0.0, 1.0) * 1022.0);
        uint key = (zBin << 22) | (segID & 0x3fffffu);

        for (int jy = jMin; jy <= jMax; ++jy) {
            int2 pix = steep ? int2(jy, ix) : int2(ix, jy);
            if (pix.x < int(dp.cropMinX) || pix.x >= int(dp.cropMinX + dp.cropW) ||
                pix.y < int(dp.cropMinY) || pix.y >= int(dp.cropMinY + dp.cropH)) continue;

            // Opaque depth occlusion (reversed Z: closer has larger value).
            float opD = opaqueDepth.Load(int3(pix, 0));
            if (zRev <= opD) continue;

            float cov = columnTentArea(yStart, yEnd, float(jy), dx, bWidth);
            uint cropIdx = uint(pix.y - int(dp.cropMinY)) * dp.cropW + uint(pix.x - int(dp.cropMinX));
            insertVisibility(cropIdx, key, cov);
        }
    }
}

void evalSegmentAtPixel(uint segID, int2 pix, out float3 worldPos, out float3 tangent,
                        out float cov, out float strandSeed) {
    uint segsPerStrand = dp.pointsPerStrand - 1;
    uint sIdx = segID / segsPerStrand;
    uint k = segID % segsPerStrand;
    uint vIdx = sIdx * dp.pointsPerStrand + k;
    float4 p0 = strandPos[vIdx];
    float4 p1 = strandPos[vIdx + 1];

    float4 c0 = mul(dp.vp, float4(p0.xyz, 1.0));
    float4 c1 = mul(dp.vp, float4(p1.xyz, 1.0));
    float2 s0 = (c0.xy / c0.w * 0.5 + 0.5) * float2(dp.width, dp.height);
    float2 s1 = (c1.xy / c1.w * 0.5 + 0.5) * float2(dp.width, dp.height);
    float2 d = s1 - s0;
    float l2 = max(dot(d, d), 1e-6);
    float2 pCenter = float2(pix) + 0.5;
    float t = clamp(dot(pCenter - s0, d) / l2, 0.0, 1.0);
    worldPos = lerp(p0.xyz, p1.xyz, t);
    tangent = normalize(p1.xyz - p0.xyz + float3(0, -1e-6, 0));
    float linZ = lerp(c0.w, c1.w, t);
    float pxScale = float(dp.height) / (2.0 * dp.eye.w);
    float wScale = (p0.w < 0.0) ? 1.0 : max(1.0, dp.denseWidthScale);
    float diamPx = (2.0 * lerp(abs(p0.w), abs(p1.w), t) * wScale * pxScale) / max(linZ, 0.05);
    float distPx = length(pCenter - lerp(s0, s1, t));
    cov = saturate(diamPx * max(0.0, 1.0 - distPx));
    strandSeed = frac(float(sIdx * 1664525u + 1013904223u) * 2.3283064e-10);
}

[numthreads(8, 8, 1)]
void visResolveCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dp.width || id.y >= dp.height) return;
    int2 pix = int2(id.xy);
    float3 bg = opaqueColor.Load(int3(pix, 0)).rgb;

    if (pix.x < int(dp.cropMinX) || pix.x >= int(dp.cropMinX + dp.cropW) ||
        pix.y < int(dp.cropMinY) || pix.y >= int(dp.cropMinY + dp.cropH)) {
        outImage[pix] = float4(pow(saturate(bg), 1.0 / 2.2), 1.0);
        return;
    }

    uint cropIdx = uint(pix.y - int(dp.cropMinY)) * dp.cropW + uint(pix.x - int(dp.cropMinX));
    uint k0 = visSlot0[cropIdx];
    uint tauQ = visTau[cropIdx];
    if (k0 == 0xffffffffu || tauQ == 0u) {
        outImage[pix] = float4(pow(saturate(bg), 1.0 / 2.2), 1.0);
        return;
    }

    uint k1 = visSlot1[cropIdx];
    float3 wPos0, T0; float a0, seed0;
    evalSegmentAtPixel(k0 & 0x3fffffu, pix, wPos0, T0, a0, seed0);

    float3 V = normalize(dp.eye.xyz - wPos0);
    float3 L = normalize(dp.sunDir.xyz);
    float3 col0 = dp.sunDir.w > 0.5
        ? shadeBlackHair(wPos0, T0, V, L, seed0, sampleDOM(wPos0))
        : float3(0.06, 0.055, 0.055) + 0.08 * saturate(dot(T0, L) * 0.5 + 0.5);

    float a1 = 0.0;
    float3 col1 = col0;
    if (k1 != 0xffffffffu) {
        float3 wPos1, T1; float seed1;
        evalSegmentAtPixel(k1 & 0x3fffffu, pix, wPos1, T1, a1, seed1);
        col1 = dp.sunDir.w > 0.5
            ? shadeBlackHair(wPos1, T1, normalize(dp.eye.xyz - wPos1), L, seed1, sampleDOM(wPos1))
            : float3(0.06, 0.055, 0.055) + 0.08 * saturate(dot(T1, L) * 0.5 + 0.5);
    }

    float q0 = min(1.0, -log(max(1.0 - a0, 1e-4)));
    float q1 = min(1.0, -log(max(1.0 - a1, 1e-4)));
    float tauTail = max(0.0, float(tauQ) / TAU_SCALE - q0 - q1);
    float A = saturate(1.0 - (1.0 - a0) * (1.0 - a1) * exp(-tauTail));

    // Weight retained front representatives and allocate remaining optical depth to deeper representative.
    float w0 = a0;
    float w1 = (1.0 - a0) * a1;
    float wTail = max(0.0, A - w0 - w1);
    float3 hairCol = (w0 * col0 + (w1 + wTail) * col1) / max(A, 1e-5);
    float3 finalLin = hairCol * A + bg * (1.0 - A);
    outImage[pix] = float4(pow(saturate(finalLin), 1.0 / 2.2), 1.0);
}

// --- Path 2: Hardware 4x MSAA Visibility Buffer + Dedup Resolve ---

struct MsaaVarying {
    float4 pos : SV_Position;
    nointerpolation uint segID : SEGID;
};

MsaaVarying msaaStrandVS(uint vid : SV_VertexID) {
    // 6 vertices (2 tris) per strand segment.
    uint segID = vid / 6;
    uint corner = vid % 6;
    uint segsPerStrand = dp.pointsPerStrand - 1;
    uint sIdx = segID / segsPerStrand;
    uint k = segID % segsPerStrand;
    uint vIdx = sIdx * dp.pointsPerStrand + k;
    float4 p0 = strandPos[vIdx];
    float4 p1 = strandPos[vIdx + 1];

    uint idxMap[6] = { 0, 1, 2, 2, 1, 3 };
    uint cIdx = idxMap[corner];
    bool endPt = (cIdx >= 2);
    float side = (cIdx & 1) ? 1.0 : -1.0;

    float4 c0 = mul(dp.vp, float4(p0.xyz, 1.0));
    float4 c1 = mul(dp.vp, float4(p1.xyz, 1.0));
    float2 ndc0 = c0.xy / max(c0.w, 0.05);
    float2 ndc1 = c1.xy / max(c1.w, 0.05);
    float2 scrDelta = (ndc1 - ndc0) * float2(dp.width, dp.height) * 0.5;
    float2 perp = length(scrDelta) > 1e-4 ? normalize(float2(-scrDelta.y, scrDelta.x)) : float2(1, 0);

    float4 c = endPt ? c1 : c0;
    float wScale = (p0.w < 0.0) ? 1.0 : max(1.0, dp.denseWidthScale);
    float rad = abs(endPt ? p1.w : p0.w) * wScale;
    float pxScale = float(dp.height) / (2.0 * dp.eye.w);
    float diamPx = (2.0 * rad * pxScale) / max(c.w, 0.05);
    float halfW = 0.5 * (dp.msaaTrueWidth != 0u ? diamPx : max(1.0, diamPx));
    float2 ndcOff = perp * (side * halfW * 2.0) / float2(dp.width, dp.height);
    c.xy += ndcOff * c.w;

    MsaaVarying o;
    o.pos = c;
    o.segID = segID + 1; // 0 = empty
    return o;
}

uint msaaStrandPS(MsaaVarying i) : SV_Target0 {
    return i.segID;
}

// 1x Hardware Additive Optical-Depth Pass (partition-of-unity tent width, depth-tested against opaque head, no depth write).
struct OptDepthVarying {
    float4 pos : SV_Position;
    float crossU : TEXCOORD0;
    float areaScale : TEXCOORD1;
};

OptDepthVarying msaaOptDepthVS(uint vid : SV_VertexID) {
    uint segID = vid / 6;
    uint corner = vid % 6;
    uint segsPerStrand = dp.pointsPerStrand - 1;
    uint sIdx = segID / segsPerStrand;
    uint k = segID % segsPerStrand;
    uint vIdx = sIdx * dp.pointsPerStrand + k;
    float4 p0 = strandPos[vIdx];
    float4 p1 = strandPos[vIdx + 1];

    uint idxMap[6] = { 0, 1, 2, 2, 1, 3 };
    uint cIdx = idxMap[corner];
    bool endPt = (cIdx >= 2);
    float side = (cIdx & 1) ? 1.0 : -1.0;

    float4 c0 = mul(dp.vp, float4(p0.xyz, 1.0));
    float4 c1 = mul(dp.vp, float4(p1.xyz, 1.0));
    float2 ndc0 = c0.xy / max(c0.w, 0.05);
    float2 ndc1 = c1.xy / max(c1.w, 0.05);
    float2 scrDelta = (ndc1 - ndc0) * float2(dp.width, dp.height) * 0.5;
    float2 perp = length(scrDelta) > 1e-4 ? normalize(float2(-scrDelta.y, scrDelta.x)) : float2(1, 0);

    float4 c = endPt ? c1 : c0;
    float wScale = (p0.w < 0.0) ? 1.0 : max(1.0, dp.denseWidthScale);
    float rad = abs(endPt ? p1.w : p0.w) * wScale;
    float pxScale = float(dp.height) / (2.0 * dp.eye.w);
    float diamPx = (2.0 * rad * pxScale) / max(c.w, 0.05);
    // halfW >= 1.0 px so tent (1 - |crossU|) covers sub-pixel strands without dropout (diagonal phase error +12%/-9%, smoothed by TAA).
    float halfW = max(1.0, 0.5 * diamPx);
    float2 ndcOff = perp * (side * halfW * 2.0) / float2(dp.width, dp.height);
    c.xy += ndcOff * c.w;

    OptDepthVarying o;
    o.pos = c;
    o.crossU = side;
    o.areaScale = min(1.0, diamPx / halfW);
    return o;
}

float msaaOptDepthPS(OptDepthVarying i) : SV_Target0 {
    float cov = saturate(i.areaScale * max(0.0, 1.0 - abs(i.crossU)));
    return -log(max(1.0 - min(cov, 0.99), 1e-4));
}

[numthreads(8, 8, 1)]
void msaaResolveCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dp.width || id.y >= dp.height) return;
    int2 pix = int2(id.xy);
    float3 bg = opaqueColor.Load(int3(pix, 0)).rgb;

    uint ids[4];
    ids[0] = msaaIdTex.Load(pix, 0);
    ids[1] = msaaIdTex.Load(pix, 1);
    ids[2] = msaaIdTex.Load(pix, 2);
    ids[3] = msaaIdTex.Load(pix, 3);

    float3 L = normalize(dp.sunDir.xyz);
    float3 sumCol = float3(0, 0, 0);
    float sumA = 0.0;
    uint uniqueIds[4];
    float uniqueW[4];
    uint uniqueCnt = 0;

    [unroll] for (uint s = 0; s < 4; ++s) {
        uint sid = ids[s];
        if (sid == 0u) continue;
        bool found = false;
        for (uint u = 0; u < uniqueCnt; ++u) {
            if (uniqueIds[u] == sid) {
                uniqueW[u] += 0.25;
                found = true;
                break;
            }
        }
        if (!found) {
            uniqueIds[uniqueCnt] = sid;
            uniqueW[uniqueCnt] = 0.25;
            ++uniqueCnt;
        }
    }

    float3 sumPos = float3(0, 0, 0);
    float3 sumT = float3(0, 0, 0);
    float domMin = 1.0;
    for (uint u = 0; u < uniqueCnt; ++u) {
        uint segID = uniqueIds[u] - 1u;
        float3 wPos, T; float cov, seed;
        evalSegmentAtPixel(segID, pix, wPos, T, cov, seed);
        float sampleAlpha = dp.msaaTrueWidth != 0u ? uniqueW[u] : (uniqueW[u] * saturate(cov));
        float domT = dp.sunDir.w > 0.5 ? sampleDOM(wPos) : 1.0;
        domMin = min(domMin, domT);
        float3 col = dp.sunDir.w > 0.5
            ? shadeBlackHair(wPos, T, normalize(dp.eye.xyz - wPos), L, seed, domT)
            : float3(0.06, 0.055, 0.055) + 0.08 * saturate(dot(T, L) * 0.5 + 0.5);
        sumCol += col * sampleAlpha;
        sumA += sampleAlpha;
        sumPos += wPos * uniqueW[u];
        sumT += T * uniqueW[u];
    }
    if (dp.msaaTrueWidth == 0u) {
        // Standalone hardware 4x MSAA front shading + hardware 1x additive R16F optical depth.
        // Reserve coverage-weighted front energy (preventing a thin bright foreground wisp from receiving
        // 100% of deep lock opacity) and shade residual opacity with an attenuated deeper bulk representative.
        float tau = msaaOptDepthTex.Load(int3(pix, 0));
        if (tau <= 1e-5 && uniqueCnt == 0u) {
            outImage[pix] = float4(pow(saturate(bg), 1.0 / 2.2), 1.0);
            return;
        }
        float A = saturate(1.0 - exp(-tau));
        float frontW = min(sumA, A);
        float3 frontRadiosity = sumA > 1e-5 ? (sumCol * (frontW / sumA)) : float3(0, 0, 0);
        float resW = max(0.0, A - frontW);
        float3 bulkCol = float3(0.022, 0.020, 0.021);
        if (dp.sunDir.w > 0.5 && uniqueCnt > 0u) {
            float3 avgPos = sumPos;
            float3 avgT = normalize(sumT + float3(0, -1e-5, 0));
            // Deeper bulk mass receives attenuated transmittance (behind front layer).
            float bulkDom = domMin * exp(-0.5 * tau);
            bulkCol = shadeBlackHair(avgPos, avgT, normalize(dp.eye.xyz - avgPos), L, 0.25, bulkDom);
        }
        float3 finalLin = frontRadiosity + bulkCol * resW + bg * (1.0 - A);
        outImage[pix] = float4(pow(saturate(finalLin), 1.0 / 2.2), 1.0);
        return;
    }
    sumA = saturate(sumA);
    float3 finalLin = sumCol + bg * (1.0 - sumA);
    outImage[pix] = float4(pow(saturate(finalLin), 1.0 / 2.2), 1.0);
}

// --- Path 3: 4-Interval Deep Opacity Map (DOM) in sun space ---

[numthreads(8, 8, 1)]
void domClearCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dp.domSize || id.y >= dp.domSize) return;
    uint idx = id.y * dp.domSize + id.x;
    domFront[idx] = 0xffffffffu;
    domBins[idx * 4 + 0] = 0u;
    domBins[idx * 4 + 1] = 0u;
    domBins[idx * 4 + 2] = 0u;
    domBins[idx * 4 + 3] = 0u;
}

[numthreads(64, 1, 1)]
void domFrontCS(uint3 id : SV_DispatchThreadID) {
    uint segsPerStrand = dp.pointsPerStrand - 1;
    uint totalSegs = dp.strandCount * segsPerStrand;
    uint segID = id.x;
    if (segID >= totalSegs) return;

    uint sIdx = segID / segsPerStrand;
    uint k = segID % segsPerStrand;
    uint vIdx = sIdx * dp.pointsPerStrand + k;
    float4 p0 = strandPos[vIdx];
    bool isWisp = (p0.w < 0.0);
    // Select complete dense strands at stride while keeping all wisps unbroken.
    if (!isWisp && (sIdx % max(1u, dp.domStride)) != 0u) return;

    float4 p1 = strandPos[vIdx + 1];
    float4 c0 = mul(dp.lightVP, float4(p0.xyz, 1.0));
    float4 c1 = mul(dp.lightVP, float4(p1.xyz, 1.0));
    float2 s0 = (c0.xy / c0.w * 0.5 + 0.5) * float(dp.domSize);
    float2 s1 = (c1.xy / c1.w * 0.5 + 0.5) * float(dp.domSize);
    int steps = clamp(int(ceil(length(s1 - s0))), 1, 16);
    for (int i = 0; i <= steps; ++i) {
        float t = float(i) / float(steps);
        int2 tc = int2(lerp(s0, s1, t));
        if (tc.x < 0 || tc.y < 0 || tc.x >= int(dp.domSize) || tc.y >= int(dp.domSize)) continue;
        float z = saturate(lerp(c0.z / c0.w, c1.z / c1.w, t));
        uint zU = uint(z * 65535.0);
        InterlockedMin(domFront[uint(tc.y) * dp.domSize + uint(tc.x)], zU);
    }
}

[numthreads(64, 1, 1)]
void domAccumCS(uint3 id : SV_DispatchThreadID) {
    uint segsPerStrand = dp.pointsPerStrand - 1;
    uint totalSegs = dp.strandCount * segsPerStrand;
    uint segID = id.x;
    if (segID >= totalSegs) return;

    uint sIdx = segID / segsPerStrand;
    uint k = segID % segsPerStrand;
    uint vIdx = sIdx * dp.pointsPerStrand + k;
    float4 p0 = strandPos[vIdx];
    bool isWisp = (p0.w < 0.0);
    if (!isWisp && (sIdx % max(1u, dp.domStride)) != 0u) return;

    float4 p1 = strandPos[vIdx + 1];
    float4 c0 = mul(dp.lightVP, float4(p0.xyz, 1.0));
    float4 c1 = mul(dp.lightVP, float4(p1.xyz, 1.0));
    float2 s0 = (c0.xy / c0.w * 0.5 + 0.5) * float(dp.domSize);
    float2 s1 = (c1.xy / c1.w * 0.5 + 0.5) * float(dp.domSize);
    float texelSizeM = 0.5 / float(dp.domSize);
    float wScale = isWisp ? 1.0 : max(1.0, dp.denseWidthScale);
    float alphaOne = saturate((2.0 * 0.5 * (abs(p0.w) + abs(p1.w)) * wScale) / texelSizeM);
    // Unbiased Beer-Lambert estimator: scale optical depth AFTER logarithmic conversion; wisps keep unit weight.
    float weight = isWisp ? 1.0 : float(max(1u, dp.domStride));
    float tauStrand = weight * (-log(max(1.0 - min(alphaOne, 0.99), 1e-4)));
    uint q = uint(round(TAU_SCALE * min(4.0, tauStrand)));
    if (q == 0u) return;

    int steps = clamp(int(ceil(length(s1 - s0))), 1, 16);
    for (int i = 0; i <= steps; ++i) {
        float t = float(i) / float(steps);
        int2 tc = int2(lerp(s0, s1, t));
        if (tc.x < 0 || tc.y < 0 || tc.x >= int(dp.domSize) || tc.y >= int(dp.domSize)) continue;
        uint idx = uint(tc.y) * dp.domSize + uint(tc.x);
        uint fU = domFront[idx];
        if (fU == 0xffffffffu) continue;
        float zFront = float(fU) * (1.0 / 65535.0);
        float z = saturate(lerp(c0.z / c0.w, c1.z / c1.w, t));
        float distM = max(0.0, (z - zFront) * 0.90);
        uint bin = distM < 0.002 ? 0u : (distM < 0.008 ? 1u : (distM < 0.032 ? 2u : 3u));
        InterlockedAdd(domBins[idx * 4 + bin], q);
    }
}
