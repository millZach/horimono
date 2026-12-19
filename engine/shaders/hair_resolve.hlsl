// 8x8 coherent indirect tile cache (tracing Tatara's incoming() with ray mask 0x01 and zero
// constant ambient) and coverage-weighted 4-front + bulk-residual resolve calling ADR 0020's
// hairDirect() and hairIndirect() from engine/shaders/hair.hlsli.
#define TATARA_HAIR 1
#include "indirect.hlsli"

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
[[vk::binding(2, 1)]] StructuredBuffer<float4> hairPosPrev;
[[vk::binding(6, 1)]] Texture2D<float> optDepthTex;
[[vk::binding(7, 1)]] Texture2DMS<uint> msaaIdTex;
[[vk::binding(8, 1)]] Texture2DMS<float> msaaDepthTex;
[[vk::binding(9, 1)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> indirectTileOut;
[[vk::binding(10, 1)]] Texture2D<float4> indirectTileTex;
[[vk::binding(11, 1)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hairRawOut;
[[vk::binding(13, 1)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hairMotionOut;
[[vk::binding(22, 1)]] Texture2D<float4> indirectTilePrevTex;

struct EvalSeg {
    bool valid;
    float3 wPos;
    float3 wPrevPos;
    float3 T;
    float diamPx;
    float segCov;
    float curvVar;
    float linZ;
    float prevLinZ;
    bool isWisp;
    uint colorSeed;
    float roughnessShift;
    float cuticleTiltRad;
};

uint hashSeed(uint s) {
    uint h = s * 0x9e3779b1u ^ 0x85ebca77u;
    h = (h ^ (h >> 16)) * 0x7feb352du;
    h = (h ^ (h >> 15)) * 0x846ca68bu;
    return h ^ (h >> 16);
}

float3 strandPigment(uint seed) {
    uint h = hashSeed(seed);
    float u0 = float(h & 65535u) * (1.0 / 65535.0);
    float u1 = float(h >> 16u) * (1.0 / 65535.0);
    float spread = hairParams.shadingTuning.x;
    float gain = 1.0 + spread * (u0 * 2.0 - 1.0);
    float tint = 0.08 * (u1 * 2.0 - 1.0);
    float3 modRgb = float3(1.0 + tint, 1.0, 1.0 - tint) * gain;
    return clamp(hairParams.baseAlbedoRough.rgb * modRgb, 1e-4, 0.98);
}

EvalSeg evaluateSegment(uint segID, int2 fullPix) {
    EvalSeg o = (EvalSeg)0;
    uint ptsPerStrand = hairParams.counts.y;
    if (ptsPerStrand < 2u) return o;
    uint segsPerStrand = ptsPerStrand - 1u;
    uint sIdx = segID / segsPerStrand;
    if (sIdx >= hairParams.counts.x) return o;
    uint k = segID % segsPerStrand;

    GroomRenderStrandGpu rs = hairStrands[sIdx];
    uint vIdx = rs.firstPoint + k;
    float4 lp0 = hairPosCurr[vIdx];
    float4 lp1 = hairPosCurr[vIdx + 1u];
    if (!isFinite4(lp0) || !isFinite4(lp1)) return o;

    float3 w0 = mul(hairParams.headTransform, float4(lp0.xyz, 1.0)).xyz;
    float3 w1 = mul(hairParams.headTransform, float4(lp1.xyz, 1.0)).xyz;
    float4 c0 = mul(frame.vp, float4(w0, 1.0));
    float4 c1 = mul(frame.vp, float4(w1, 1.0));
    if (!isFinite4(c0) || !isFinite4(c1) || c0.w <= 0.05 || c1.w <= 0.05) return o;

    float2 s0 = (c0.xy / c0.w * 0.5 + 0.5) * frame.size.xy;
    float2 s1 = (c1.xy / c1.w * 0.5 + 0.5) * frame.size.xy;
    float2 d = s1 - s0;
    float l2 = max(dot(d, d), 1e-6);
    float2 pCenter = float2(fullPix) + 0.5;
    float tScr = saturate(dot(pCenter - s0, d) / l2);

    // Perspective-correct interpolation parameter along the segment.
    float invW0 = 1.0 / c0.w;
    float invW1 = 1.0 / c1.w;
    float tWorld = saturate((tScr * invW1) / max(1e-8, (1.0 - tScr) * invW0 + tScr * invW1));

    o.wPos = lerp(w0, w1, tWorld);
    float3 segVec = w1 - w0;
    float segLen = max(length(segVec), 1e-5);
    o.T = safeNormalize(segVec, float3(0, -1, 0));

    // Estimate local tangent curvature variance from adjacent control points if available.
    float3 prevSegT = o.T;
    float3 nextSegT = o.T;
    if (k > 0u) {
        float4 lm = hairPosCurr[vIdx - 1u];
        if (isFinite4(lm)) {
            float3 wm = mul(hairParams.headTransform, float4(lm.xyz, 1.0)).xyz;
            prevSegT = safeNormalize(w0 - wm, o.T);
        }
    }
    if (k + 2u < ptsPerStrand) {
        float4 ln = hairPosCurr[vIdx + 2u];
        if (isFinite4(ln)) {
            float3 wn = mul(hairParams.headTransform, float4(ln.xyz, 1.0)).xyz;
            nextSegT = safeNormalize(wn - w1, o.T);
        }
    }
    float3 dT = 0.5 * (nextSegT - prevSegT);
    float linZ = max(0.05, lerp(c0.w, c1.w, tWorld));
    float pxWorldW = linZ / max(1.0, frame.projInfo.x);
    float dTpx = length(dT) * min(2.0, pxWorldW / segLen);
    o.curvVar = clamp((dTpx * dTpx) * (1.0 / 12.0), 0.0, 0.01);

    // Previous world position from previousRenderPositions() and previousHeadTransform().
    float4 pp0 = hairPosPrev[vIdx];
    float4 pp1 = hairPosPrev[vIdx + 1u];
    float3 prevLocal = (isFinite4(pp0) && isFinite4(pp1))
                     ? lerp(pp0.xyz, pp1.xyz, tWorld)
                     : lerp(lp0.xyz, lp1.xyz, tWorld);
    o.wPrevPos = mul(hairParams.prevHeadTransform, float4(prevLocal, 1.0)).xyz;
    float4 prevClip = mul(frame.previousVP, float4(o.wPrevPos, 1.0));
    o.prevLinZ = (isFinite4(prevClip) && prevClip.w > 0.05) ? prevClip.w : linZ;

    o.isWisp = (rs.flags & GROOM_HERO_WISP) != 0u;
    float wScale = o.isWisp ? 1.0 : max(1.0, hairParams.shadingTuning.w);
    float rad = max(1e-6, lerp(abs(lp0.w), abs(lp1.w), tWorld)) * wScale;
    o.diamPx = (2.0 * rad * frame.projInfo.x) / linZ;
    float distPx = length(pCenter - lerp(s0, s1, tScr));
    float halfW = max(1.0, 0.5 * o.diamPx);
    o.segCov = saturate(min(1.0, o.diamPx / halfW) * max(0.0, 1.0 - distPx / halfW));
    o.linZ = linZ;
    o.colorSeed = rs.colorSeed != 0u ? rs.colorSeed : (sIdx + 1u);
    o.roughnessShift = isfinite(rs.roughnessShift) ? clamp(rs.roughnessShift, -0.5, 0.5) : 0.0;
    o.cuticleTiltRad = isfinite(rs.cuticleTiltRad) ? clamp(rs.cuticleTiltRad, -0.26, 0.26) : 0.035;
    o.valid = isFinite3(o.wPos) && isFinite3(o.T);
    return o;
}

float3 shadeHairLocalLights(float3 wPos, float3 T, float3 V, HairParams hp, uint2 fullPix) {
    float3 sum = 0;
    [loop] for (uint i = 0u; i < 12u; ++i) {
        if (frame.lights[i].w <= 0.0) break;
        float3 delta = frame.lights[i].xyz - wPos;
        float r2 = dot(delta, delta);
        float cutoff = saturate(1.0 - r2 * frame.lights[i].w);
        if (cutoff <= 0.0) continue;
        float dist = sqrt(max(r2, 1e-6));
        float3 l = delta / dist;
        float3 unshadowed = frame.intensity[i].rgb * (cutoff * cutoff / (0.16 + r2)) * hairDirect(T, V, l, hp);
        if (all(unshadowed < 0.0004)) continue;
        float reach = localLightShadowReach(dist, frame.intensity[i].w);
        float visible = 1.0;
        if ((frame.controls.y & Effect::shadows) != 0u && reach > 0.002) {
            float3 n = safeNormalize(V - T * dot(V, T), V);
            float3 span = 0.4 * frame.intensity[i].w * disk(l, sample2D(fullPix, 4u + i));
            float3 origin = wPos + n * offsetFor(wPos, 0.0005);
            if (occluded(origin, safeNormalize(delta + span, l), reach, 0x01)) visible -= 0.5;
            if (occluded(origin, safeNormalize(delta - span, l), reach, 0x01)) visible -= 0.5;
        }
        sum += visible * unshadowed;
    }
    return sum;
}

float3 shadeHairFiber(float3 wPos, float3 T, float3 V, float3 albedo, float roughness,
                      float cuticleTilt, float variance, bool isWisp, float sceneSunVis,
                      float domT0, float domTau, float3 indirectIrr, uint2 fullPix) {
    // Thin wisps and outer sunlit edges keep high AO so backlit TT rim light passes cleanly;
    // deeper layers receive soft self-occlusion matching dark multi-strand hair.
    float aoBase = isWisp ? lerp(0.90, 1.0, exp(-0.15 * domTau)) : lerp(0.55, 1.0, exp(-0.22 * domTau));
    float ao = saturate(aoBase);
    HairParams hp = hairParamsFor(albedo, roughness, ao, variance, false);
    hp.alpha = cuticleTilt;

    float3 ind = hairIndirect(T, V, indirectIrr, ao, hp);
    if (frame.controls.z == View::indirect) return ind;

    float3 direct = 0;
    if (frame.sun.w > 0.0 && sceneSunVis > 0.0) {
        float3 L = frame.sun.xyz;
        float3 singleScatter = domT0 * hairDirect(T, V, L, hp);
        // Reduced forward inter-fiber multiple scattering (T_f - T_0, ADR 0014 / C3),
        // calibrated with strand pigment so dark hair stays rich in shadow and glows at backlit edges.
        float fFwd = saturate(hairParams.shadingTuning.z);
        float Tf = exp(-domTau * (1.0 - fFwd));
        float msTerm = max(0.0, Tf - domT0);
        float fwdPhase = 0.35 + 0.65 * saturate(0.5 - 0.5 * dot(V, L));
        float3 multiScatter = (hairParams.shadingTuning.y * msTerm * fwdPhase / PI) * albedo;
        direct = frame.sunTint.rgb * (frame.sun.w * sceneSunVis) * (singleScatter + multiScatter);
    }
    float3 locals = shadeHairLocalLights(wPos, T, V, hp, fullPix);
    return direct + ind + locals;
}

// --- Pass A: 8x8-pixel coherent hair indirect tile cache ---
[numthreads(8, 8, 1)]
void hairIndirectTileCS(uint3 id : SV_DispatchThreadID) {
    uint2 cropSize = hairParams.cropRect.zw;
    uint2 tileDims = (cropSize + 7u) / 8u;
    if (id.x >= tileDims.x || id.y >= tileDims.y) return;

    int2 tileBase = int2(id.xy * 8u);
    int2 cropMax = int2(cropSize) - 1;
    uint fIdx = frame.controls.x;
    int2 rotOff = int2((fIdx * 3u) & 7u, (fIdx * 5u) & 7u);

    uint foundSeg = 0u;
    int2 foundLocal = tileBase;

    // First probe the frame-rotated sample inside the 8x8 tile.
    int2 probe = min(tileBase + rotOff, cropMax);
    [unroll] for (uint s = 0u; s < 4u; ++s) {
        uint sid = msaaIdTex.Load(probe, s);
        if (sid != 0u) {
            foundSeg = sid;
            foundLocal = probe;
            break;
        }
    }

    // Empty-tile early-out using optDepthTex (already written by Hair OptDepth):
    // Check a 10x10 window (tileBase - 1 .. tileBase + 8, clamped strictly inside cropRect)
    // via 5x5 GatherRed ops on 1x R16F (<= 25 ops vs 256 4x MSAA R32_UINT loads).
    // Any subpixel strand is strictly wider in optDepth (halfW >= 1.0 px vs 0.5 px in vis),
    // and the 1-px border halo catches thick (diam >= 2 px) strands grazing a tile edge.
    if (foundSeg == 0u && cropSize.x >= 2u && cropSize.y >= 2u) {
        float2 cropMinPx = float2(hairParams.cropRect.xy);
        float2 minUvPx = cropMinPx + 1.01;
        float2 maxUvPx = max(minUvPx, cropMinPx + float2(cropSize) - 1.01);
        float2 tileFullBase = cropMinPx + float2(tileBase);
        bool hasHair = false;
        [unroll] for (int gy = -1; gy <= 7; gy += 2) {
            float4 rowMax = 0.0;
            [unroll] for (int gx = -1; gx <= 7; gx += 2) {
                float2 gatherPx = clamp(tileFullBase + float2(gx + 1, gy + 1), minUvPx, maxUvPx);
                rowMax = max(rowMax, optDepthTex.GatherRed(repeatSampler, gatherPx * frame.allocSize.zw));
            }
            if (any(rowMax > 0.0)) {
                hasHair = true;
                break;
            }
        }
        if (!hasHair) {
            indirectTileOut[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
            return;
        }
    }

    // Fallback scan every column, row and MSAA sample inside the 8x8 tile so 1-px isolated wisps
    // on odd columns/rows or samples 1/3 are never missed.
    if (foundSeg == 0u) {
        [loop] for (int dy = 0; dy < 8 && foundSeg == 0u; ++dy) {
            [loop] for (int dx = 0; dx < 8 && foundSeg == 0u; ++dx) {
                int2 q = min(tileBase + int2(dx, dy), cropMax);
                [unroll] for (uint s = 0u; s < 4u; ++s) {
                    uint sid = msaaIdTex.Load(q, s);
                    if (sid != 0u) {
                        foundSeg = sid;
                        foundLocal = q;
                        break;
                    }
                }
            }
        }
    }

    if (foundSeg == 0u) {
        indirectTileOut[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    int2 fullPix = int2(hairParams.cropRect.xy) + foundLocal;
    EvalSeg seg = evaluateSegment(foundSeg - 1u, fullPix);
    if (!seg.valid) {
        indirectTileOut[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    if ((frame.controls.y & Effect::indirect) == 0u) {
        indirectTileOut[id.xy] = float4(0.0, 0.0, 0.0, clamp(seg.linZ, 0.05, maxHalf));
        return;
    }

    float3 V = safeNormalize(frame.eyeHours.xyz - seg.wPos, float3(0, 0, 1));
    float3 outHead = safeNormalize(seg.wPos - hairParams.headCenterBound.xyz, V);
    float3 hemiN = dot(outHead, V) < 0.05 ? safeNormalize(lerp(outHead, V, 0.35), V) : outHead;

    // Four stratified cosine-weighted one-bounce rays per active 8x8 tile, mask 0x01 (zero constant ambient).
    uint2 tPix = id.xy;
    uint2 bin0 = uint2(2u * tPix.x + tPix.y, 2u * tPix.x + 2u * tPix.y) % 5u;
    static const uint2 kStrataOff[4] = { uint2(0u, 0u), uint2(2u, 1u), uint2(1u, 3u), uint2(3u, 4u) };
    static const uint kSeeds[4] = { 2u, 9u, 17u, 23u };
    float3 avg = 0;
    [unroll] for (uint ri = 0u; ri < 4u; ++ri) {
        uint2 bin = (bin0 + kStrataOff[ri]) % 5u;
        float2 xi = rotateSample((float2(bin) + sampleOffset(tPix, kSeeds[ri])) * 0.2);
        float3 dir = safeNormalize(hemiN * sqrt(saturate(1.0 - xi.x)) + disk(hemiN, xi), hemiN);
        float3 c = incoming(seg.wPos, hemiN, dir, V, 0.004, 0x01);
        avg += select(isFinite3(c), clamp(c, 0.0, maxHalf), 0.0);
    }
    avg *= 0.25;

    // Temporal accumulation following Tatara's reconstruct.hlsl: reproject by tile motion with
    // depth-checked 2x2 bilinear taps and 3-bit age packed into w (zero constant ambient).
    uint age = 0u;
    bool canAccum = (frame.controls.w != 0u) &&
                    ((frame.controls.y & Effect::filter) != 0u) &&
                    ((hairParams.proxyCounts.w & 2u) == 0u) &&
                    (hairParams.prevCropRect.z > 0u) &&
                    (hairParams.prevCropRect.w > 0u);
    if (canAccum) {
        float4 currUnj = mul(hairParams.currUnjitteredVP, float4(seg.wPos, 1.0));
        float4 prevUnj = mul(frame.previousVP, float4(seg.wPrevPos, 1.0));
        if (isFinite4(currUnj) && isFinite4(prevUnj) && currUnj.w > 0.05 && prevUnj.w > 0.05) {
            float2 dUv = (0.5 * prevUnj.xy / prevUnj.w) - (0.5 * currUnj.xy / currUnj.w);
            if (all(isfinite(dUv))) {
                float2 tileCenterUv = (float2(hairParams.cropRect.xy) + (float2(id.xy) + 0.5) * 8.0) * frame.size.zw;
                float2 prevRenderDim = float2(max(1u, hairParams.prevRenderSize.x), max(1u, hairParams.prevRenderSize.y));
                float2 prevLocalPx = (tileCenterUv + dUv) * prevRenderDim - float2(hairParams.prevCropRect.xy);
                float2 prevCropSize = float2(hairParams.prevCropRect.zw);
                float2 dPx = dUv * frame.size.xy;
                if (all(prevLocalPx >= 0.0) && all(prevLocalPx < prevCropSize)) {
                    uint2 prevTileDims = (hairParams.prevCropRect.zw + 7u) / 8u;
                    int2 prevTileMax = max(int2(0, 0), int2(prevTileDims) - 1);
                    float2 prevTile = prevLocalPx * 0.125 - 0.5;
                    int2 corner = int2(floor(prevTile));
                    float2 f = frac(prevTile);
                    float3 total = 0;
                    float weight = 0;
                    float ages = 0;
                    float tol = max(0.05, 0.08 * seg.prevLinZ);
                    [unroll] for (int ty = 0; ty <= 1; ++ty) {
                        [unroll] for (int tx = 0; tx <= 1; ++tx) {
                            int2 q = corner + int2(tx, ty);
                            bool inB = !any(q < 0) && !any(q > prevTileMax);
                            float4 old = indirectTilePrevTex.Load(int3(clamp(q, int2(0, 0), prevTileMax), 0));
                            uint bits = f32tof16(old.w);
                            float oz = f16tof32((bits & ~7u) | 4u);
                            bool ok = inB && isFinite4(old) && old.w > 0.0 && isfinite(oz) &&
                                      abs(oz - seg.prevLinZ) <= tol;
                            float w = (tx != 0 ? f.x : 1.0 - f.x) * (ty != 0 ? f.y : 1.0 - f.y);
                            float wOk = select(ok, w, 0.0);
                            total += select(ok, clamp(old.rgb, 0.0, maxHalf), 0.0) * wOk;
                            ages += select(ok, float(bits & 7u) * w, 0.0);
                            weight += wOk;
                        }
                    }
                    if (weight > 0.1 && isFinite3(total)) {
                        float travel = length(dPx);
                        age = min(7u, 1u + uint(round(ages / weight)));
                        float blend = max(frame.jitter.z, 0.04 + 0.14 * saturate(travel * 0.25));
                        if (age < 7u) blend = max(blend, 1.0 / float(age + 1u));
                        float3 blended = lerp(total / weight, avg, blend);
                        avg = isFinite3(blended) ? blended : avg;
                    }
                }
            }
        }
    }

    uint packedZ = (f32tof16(clamp(seg.linZ, 0.05, maxHalf)) & ~7u) | (age & 7u);
    float outZ = f16tof32(packedZ);
    indirectTileOut[id.xy] = float4(clampHalfPos3(avg), isfinite(outZ) ? outZ : clamp(seg.linZ, 0.05, maxHalf));
}

float3 gatherHairIndirect(int2 localPix, float linZ) {
    if ((frame.controls.y & Effect::indirect) == 0u) return 0;
    int2 tileDims = int2((hairParams.cropRect.zw + 7u) / 8u);
    int2 tileMax = max(int2(0, 0), tileDims - 1);
    float2 tf = (float2(localPix) + 0.5) * 0.125 - 0.5;
    int2 centerTile = clamp(int2(round(tf)), int2(0, 0), tileMax);

    float3 sum = 0;
    float wSum = 0;
    [unroll] for (int dy = -1; dy <= 1; ++dy) {
        [unroll] for (int dx = -1; dx <= 1; ++dx) {
            int2 tc = clamp(centerTile + int2(dx, dy), int2(0, 0), tileMax);
            float4 s = indirectTileTex.Load(int3(tc, 0));
            uint bits = f32tof16(s.w);
            float tz = f16tof32((bits & ~7u) | 4u);
            bool ok = isFinite4(s) && s.w > 0.0 && isfinite(tz) && tz > 0.0;
            float2 dTile = float2(tc) - tf;
            float spatialW = exp(-0.45 * dot(dTile, dTile));
            float dz = abs(tz - linZ) / max(0.15, linZ * 0.25);
            float w = select(ok, spatialW * exp(-dz * dz), 0.0);
            sum += select(ok, clamp(s.rgb, 0.0, maxHalf), 0.0) * w;
            wSum += w;
        }
    }
    return wSum > 1e-4 ? clampHalfPos3(sum / wSum) : 0;
}

// --- Pass B: Coverage-weighted 4-front + bulk-residual compute resolve ---
[numthreads(8, 8, 1)]
void hairResolveCS(uint3 id : SV_DispatchThreadID) {
    uint2 cropSize = hairParams.cropRect.zw;
    if (id.x >= cropSize.x || id.y >= cropSize.y) return;
    int2 localPix = int2(id.xy);
    int2 fullPix = int2(hairParams.cropRect.xy) + localPix;

    float rawTau = optDepthTex.Load(int3(fullPix, 0));
    float tau = (isfinite(rawTau) && rawTau > 0.0) ? clamp(rawTau, 0.0, 32.0) : 0.0;

    uint ids[4];
    float depths[4];
    [unroll] for (uint s = 0u; s < 4u; ++s) {
        ids[s] = msaaIdTex.Load(localPix, s);
        float d = msaaDepthTex.Load(localPix, s);
        depths[s] = isfinite(d) ? d : 0.0;
    }

    uint uniqueIds[4] = { 0u, 0u, 0u, 0u };
    float uniqueMsaaW[4] = { 0.0, 0.0, 0.0, 0.0 };
    float uniqueDepth[4] = { 0.0, 0.0, 0.0, 0.0 };
    uint uniqueCnt = 0u;

    [unroll] for (uint s = 0u; s < 4u; ++s) {
        uint sid = ids[s];
        if (sid == 0u) continue;
        bool found = false;
        for (uint u = 0u; u < uniqueCnt; ++u) {
            if (uniqueIds[u] == sid) {
                uniqueMsaaW[u] += 0.25;
                uniqueDepth[u] = max(uniqueDepth[u], depths[s]);
                found = true;
                break;
            }
        }
        if (!found) {
            uniqueIds[uniqueCnt] = sid;
            uniqueMsaaW[uniqueCnt] = 0.25;
            uniqueDepth[uniqueCnt] = depths[s];
            ++uniqueCnt;
        }
    }

    bool borrowedSkirt = false;
    if (uniqueCnt == 0u && tau > 1e-5) {
        // Outer [0.5, 1.0] px tent skirt of an isolated wisp: borrow the adjacent pixel's segment ID
        // so wisps against sky or skin are cleanly shaded with zero unlit dark halo.
        static const int2 nOff[8] = {
            int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1),
            int2(-1, -1), int2(1, -1), int2(-1, 1), int2(1, 1)
        };
        int2 cropMax = int2(cropSize) - 1;
        for (uint ni = 0u; ni < 8u && uniqueCnt == 0u; ++ni) {
            int2 q = clamp(localPix + nOff[ni], int2(0, 0), cropMax);
            [unroll] for (uint s = 0u; s < 4u; ++s) {
                uint sid = msaaIdTex.Load(q, s);
                if (sid != 0u) {
                    uniqueIds[0] = sid;
                    uniqueMsaaW[0] = 1.0;
                    uniqueDepth[0] = msaaDepthTex.Load(q, s);
                    uniqueCnt = 1u;
                    borrowedSkirt = true;
                    break;
                }
            }
        }
    }

    if (tau <= 1e-5 && uniqueCnt == 0u) {
        hairRawOut[localPix] = float4(0.0, 0.0, 0.0, 0.0);
        hairMotionOut[localPix] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    // Sort deduplicated front segments front-to-back (descending reversed-Z depth).
    for (uint i = 0u; i < uniqueCnt; ++i) {
        for (uint j = i + 1u; j < uniqueCnt; ++j) {
            if (uniqueDepth[j] > uniqueDepth[i]) {
                uint tid = uniqueIds[i]; uniqueIds[i] = uniqueIds[j]; uniqueIds[j] = tid;
                float tw = uniqueMsaaW[i]; uniqueMsaaW[i] = uniqueMsaaW[j]; uniqueMsaaW[j] = tw;
                float td = uniqueDepth[i]; uniqueDepth[i] = uniqueDepth[j]; uniqueDepth[j] = td;
            }
        }
    }

    EvalSeg segs[4];
    float domT0s[4];
    float domTaus[4];
    uint validCount = 0u;
    uint firstValid = 4u;
    uint bulkRep = 4u;
    float maxDomT0 = 0.0;

    for (uint u = 0u; u < uniqueCnt; ++u) {
        segs[u] = evaluateSegment(uniqueIds[u] - 1u, fullPix);
        domT0s[u] = 1.0;
        domTaus[u] = 0.0;
        if (!segs[u].valid) continue;
        float3 dSample = sampleHairDomFull(segs[u].wPos, 0.0004);
        domT0s[u] = dSample.x;
        domTaus[u] = dSample.y;
        maxDomT0 = max(maxDomT0, dSample.x);
        if (firstValid == 4u) firstValid = u;
        // Prefer the deepest non-wisp strand for the bulk representative; fall back to deepest valid strand.
        if (bulkRep == 4u || !segs[u].isWisp || segs[bulkRep].isWisp) bulkRep = u;
        ++validCount;
    }

    if (validCount == 0u) {
        hairRawOut[localPix] = float4(0.0, 0.0, 0.0, 0.0);
        hairMotionOut[localPix] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    // When DOM is active, trace a scene-only sun occlusion ray (mask 0x01, skipping hair proxy 0x02)
    // while DOM handles hair self-shadowing. When DOM is off (ADR 0014), trace mask 0x03 (scene +
    // hair proxy) with a safe sunward start offset so outer sunlit strands don't self-hit the proxy
    // shell while deeper and shaded-side strands still receive hair self-shadowing.
    float sceneSunVis = 1.0;
    if (frame.controls.z == View::lit && frame.sun.w > 0.0 && (frame.controls.y & Effect::shadows) != 0u) {
        float3 wFront = segs[firstValid].wPos;
        float3 vFront = safeNormalize(frame.eyeHours.xyz - wFront, float3(0, 0, 1));
        float3 L = frame.sun.xyz;
        float3 sunDir = (frame.controls.y & Effect::filter) != 0u
                      ? safeNormalize(L + frame.skyLight.w * disk(L, sample2D(uint2(fullPix), 1u)), L)
                      : L;
        float3 nBias = safeNormalize(vFront - segs[firstValid].T * dot(vFront, segs[firstValid].T), vFront);
        if (hairDomActive()) {
            float3 origin = wFront + (nBias + 0.5 * sunDir) * offsetFor(wFront, 0.0012);
            if (occluded(origin, sunDir, rayLimit, 0x01u)) sceneSunVis = 0.0;
        } else {
            float3 origin = wFront + sunDir * offsetFor(wFront, 0.012) + nBias * offsetFor(wFront, 0.004);
#ifdef TATARA_COOKED
            RayDesc sRay;
            sRay.Origin = origin;
            sRay.Direction = sunDir;
            sRay.TMin = 0.0;
            sRay.TMax = rayLimit;
            float rw = segs[firstValid].linZ / max(1.0, frame.projInfo.x);
            sceneSunVis = shadowTransmittanceDist(sRay, rw, frame.skyLight.w, 0x03u).x;
#else
            if (occluded(origin, sunDir, rayLimit, 0x03u)) sceneSunVis = 0.0;
#endif
        }
    }

    float3 indirectIrr = gatherHairIndirect(localPix, segs[firstValid].linZ);

    float A = saturate(1.0 - exp(-tau));
    if (borrowedSkirt) A = min(A, 0.99);

    // Distance-based longitudinal roughness widening prevents subpixel specular shimmer at follow distance.
    float Tfront = 1.0;
    float3 frontPremul = 0;

    for (uint u = 0u; u < uniqueCnt; ++u) {
        if (!segs[u].valid) continue;
        float3 V = safeNormalize(frame.eyeHours.xyz - segs[u].wPos, float3(0, 0, 1));
        float distVar = smoothstep(0.55, 4.5, segs[u].linZ) * 0.008;
        float variance = clamp(segs[u].curvVar + distVar, 0.0, 0.015);
        float3 albedo = strandPigment(segs[u].colorSeed);
        float rough = clamp(hairParams.baseAlbedoRough.w + segs[u].roughnessShift, 0.15, 0.95);
        float3 col = shadeHairFiber(segs[u].wPos, segs[u].T, V, albedo, rough, segs[u].cuticleTiltRad,
                                    variance, segs[u].isWisp, sceneSunVis, domT0s[u], domTaus[u],
                                    indirectIrr, uint2(fullPix));
        if (frame.controls.z == View::lit) col = aerial(col, -V, segs[u].linZ);

        // Strictly weight front strand by its physical fractional coverage so a thin bright foreground
        // wisp never hijacks the full pixel opacity of a dense dark lock behind it (ADR 0014 / C6).
        float aU = borrowedSkirt ? A : min(segs[u].segCov, uniqueMsaaW[u]);
        float frontUsed = 1.0 - Tfront;
        float contrib = min(Tfront * aU, max(0.0, A - frontUsed));
        frontPremul += contrib * clampHalfPos3(col);
        Tfront *= (1.0 - aU);
    }

    float frontW = min(1.0 - Tfront, A);
    float resW = max(0.0, A - frontW);
    float3 totalPremul = frontPremul;

    if (resW > 1e-5) {
        float tauFront = -log(max(1.0 - frontW, 1e-4));
        float tauRest = max(0.0, tau - tauFront);
        float bulkBlend = smoothstep(0.05, 0.25, tauRest);

        EvalSeg bSeg = segs[bulkRep];
        float3 Vb = safeNormalize(frame.eyeHours.xyz - bSeg.wPos, float3(0, 0, 1));
        float distVarB = smoothstep(0.55, 4.5, bSeg.linZ) * 0.008;
        float bulkVar = clamp(bSeg.curvVar + distVarB + 0.004 * bulkBlend, 0.0, 0.018);
        // Bulk residual uses the groom's base dark pigment, attenuated by front transmittance (ADR 0014).
        // When only a thin foreground wisp hit MSAA in front of a dense lock behind it, sample DOM deeper
        // along the view ray so the deeper lock stays shadowed instead of inheriting the wisp's sunlit DOM.
        float3 bulkAlbedo = lerp(strandPigment(bSeg.colorSeed), hairParams.baseAlbedoRough.rgb, bulkBlend);
        float bulkRough = clamp(hairParams.baseAlbedoRough.w + 0.03 * bulkBlend, 0.15, 0.95);
        float bulkTauDom = domTaus[bulkRep] + tauFront;
        if (bSeg.isWisp && tauRest > 0.25) {
            float3 deepDom = sampleHairDomFull(bSeg.wPos - Vb * 0.015, 0.0004);
            bulkTauDom = max(bulkTauDom, deepDom.y + 0.45 * min(tauRest, 3.0));
        }
        float bulkT0 = exp(-bulkTauDom);
        float3 bulkCol = shadeHairFiber(bSeg.wPos, bSeg.T, Vb, bulkAlbedo, bulkRough,
                                        bSeg.cuticleTiltRad, bulkVar, false, sceneSunVis,
                                        bulkT0, bulkTauDom, indirectIrr, uint2(fullPix));
        if (frame.controls.z == View::lit) bulkCol = aerial(bulkCol, -Vb, bSeg.linZ);
        totalPremul += resW * clampHalfPos3(bulkCol);
    }

    // Exact unjittered screen-space motion vector from current and previous strand positions + head transforms.
    EvalSeg mSeg = segs[firstValid];
    float4 currUnj = mul(hairParams.currUnjitteredVP, float4(mSeg.wPos, 1.0));
    float4 prevUnj = mul(frame.previousVP, float4(mSeg.wPrevPos, 1.0));
    float2 motionXY = float2(0.0, 0.0);
    if (isFinite4(currUnj) && isFinite4(prevUnj) && currUnj.w > 0.05 && prevUnj.w > 0.05) {
        float2 currUv = 0.5 * currUnj.xy / currUnj.w + 0.5;
        float2 prevUv = 0.5 * prevUnj.xy / prevUnj.w + 0.5;
        float2 dUv = prevUv - currUv;
        motionXY = all(isfinite(dUv)) ? clamp(dUv, -64.0, 64.0) : float2(0.0, 0.0);
    }

    hairRawOut[localPix] = float4(clampHalfPos3(totalPremul), select(isfinite(A), saturate(A), 0.0));
    hairMotionOut[localPix] = float4(motionXY, clamp(mSeg.linZ, 0.05, maxHalf), clamp(mSeg.prevLinZ, 0.05, maxHalf));
}
