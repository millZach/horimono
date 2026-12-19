#include "scene.hlsli"

struct Draw { uint index; };
[[vk::push_constant]] ConstantBuffer<Draw> draw;

struct Varyings {
    float4 position : SV_Position;
    float4 previous : PREVIOUS;
    float3 normal : NORMAL;
    float4 tangent : TANGENT;
    float2 uv : TEXCOORD;
    float3 tint : COLOR;
#ifdef TATARA_COOKED
    float3 worldPos : WORLDPOS;
    float2 flow : FLOW;
#endif
    nointerpolation uint material : MATERIAL;
};

Varyings surfaceVS(uint id : SV_VertexID) {
    Vertex v = vertices[id];
    Object obj = objects[draw.index];
    float4 p = float4(v.position, 1);
    float4 world = mul(obj.transform, p);
    Varyings o;
    o.position = mul(frame.vp, world);
#ifdef TATARA_COOKED
    o.worldPos = world.xyz;
    o.flow = unpackFlow(v.tint);
    if (hasPreviousPositions(obj)) p = previousPositions[id - obj.range.w];
#endif
    o.previous = mul(frame.previousVP, mul(obj.previous, p));
#ifdef TATARA_COOKED
    // XY/W reprojects the surface. Use the spare Z component to tag
    // skinned character history with a negative view depth while keeping
    // wind-deformed scenery on positive view depth.
    o.previous.z = isCharacterHistory(obj) ? -o.previous.w : o.previous.w;
#endif
    o.normal = v.normal;
    o.tangent = v.tangent;
    transformBasis((float3x3)obj.transform, o.normal, o.tangent);
    o.uv = v.uv;
    o.tint = unpackTint(v.tint);
    o.material = v.material;
    return o;
}

struct GBuffer {
    float4 base : SV_Target0;
    float4 normal : SV_Target1;
    float4 motion : SV_Target2;
    float2 optics : SV_Target3;
#ifdef TATARA_COOKED
    float4 glow : SV_Target4;
#endif
};

#ifdef TATARA_COOKED
uint hashHairSeed(uint a, uint b, uint c) {
    uint h = a * 0x9e3779b1u ^ b * 0x85ebca77u ^ c * 0xc2b2ae3du;
    h = (h ^ (h >> 16)) * 0x7feb352du;
    h = (h ^ (h >> 15)) * 0x846ca68bu;
    return h ^ (h >> 16);
}
#endif

GBuffer shade(Varyings v, bool front, bool masked) {
    Material mat = materials[v.material];
#ifdef TATARA_COOKED
    // Compute all screen derivatives before any divergent discard.
    float3 faceN = cross(ddx(v.worldPos), ddy(v.worldPos));
    float2 duvdx = ddx(v.uv);
    float2 duvdy = ddy(v.uv);
    float3 vNorm = safeNormalize(v.normal);
    float3 geoN = safeNormalize(faceN, vNorm);
    if (dot(geoN, vNorm) < 0) geoN = -geoN;

    float hairVar = 0.0;
    // mat.flags is uniform across every triangle (and 2x2 quad); skip tangent derivatives on non-hair.
    [branch] if (isHairKind(mat.flags)) {
        float3 tProjPre = v.tangent.xyz - vNorm * dot(vNorm, v.tangent.xyz);
        float3 uPre = safeNormalize(tProjPre, safeNormalize(cross(abs(vNorm.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0), vNorm), float3(1, 0, 0)));
        float3 bPre = cross(vNorm, uPre) * (v.tangent.w < 0 ? -1.0 : 1.0);
        float2 fPre = (all(isfinite(v.flow)) && dot(v.flow, v.flow) > 1e-6) ? normalize(v.flow) : float2(0, -1);
        float3 tFlowPre = safeNormalize(fPre.x * uPre + fPre.y * bPre, uPre);
        float3 dTdx = ddx(tFlowPre);
        float3 dTdy = ddy(tFlowPre);
        float rawVar = (dot(dTdx, dTdx) + dot(dTdy, dTdy)) / 12.0;
        hairVar = isfinite(rawVar) ? clamp(rawVar, 0.0, 0.01) : 0.0;
    }

    float4 base = MAP(mat.albedoMap).Sample(repeatSampler, v.uv);
    if (masked) {
        if ((mat.flags & MaterialFlag::stochasticAlpha) && (frame.controls.y & Effect::filter)) {
            uint tw, th;
            MAP(mat.albedoMap).GetDimensions(tw, th);
            float2 sdx = duvdx * float2(tw, th);
            float2 sdy = duvdy * float2(tw, th);
            // Match anisotropic filtering: use the minor-axis derivative so grazing cards
            // stay crisp at close range and enter stochastic coverage only when truly minified.
            float minDeriv2 = min(dot(sdx, sdx), dot(sdy, sdy));
            float lod = max(0.0, 0.5 * log2(max(1.0, minDeriv2)));
            float a0 = MAP(mat.albedoMap).SampleLevel(repeatSampler, v.uv, 0).a * mat.opacity;
            float fw = max(fwidth(a0), 0.12);
            float H = saturate((a0 - alphaCutoff) / fw + 0.5);
            float P = saturate(base.a * mat.opacity);
            float cov = lerp(H, P, smoothstep(0.25, 1.25, lod));
            uint2 px = uint2(v.position.xy);
            uint layerSalt = uint(floor(v.uv.x * 16.0)) + uint(floor(v.uv.y * 16.0)) * 31u + (front ? 0x517cc1b7u : 0x27d4eb2du);
            uint seed = hashHairSeed(px.x ^ (draw.index * 2654435761u), px.y ^ layerSalt, layerSalt);
            uint rank = reversebits((frame.controls.x ^ seed) & 15u) >> 28u;
            float xi = (float((seed >> 8) & 1023u) + 0.5) / 1024.0;
            float u = (float(rank) + xi) / 16.0;
            clip(cov - u);
        } else if ((mat.flags & MaterialFlag::kindMask) == SurfaceKind::hairShort && (frame.controls.y & Effect::filter)) {
            // Sub-pixel lashes (~3 texels wide, ~0.38 px at close-eye) vanish at mip 2-3 under a
            // 0.5 cutoff; test against mip 0 so 16-frame projection jitter + hair TAA resolve them.
            float a0 = MAP(mat.albedoMap).SampleLevel(repeatSampler, v.uv, 0).a * mat.opacity;
            clip(a0 - alphaCutoff);
        } else {
            clip(base.a * mat.opacity - alphaCutoff);
        }
    }
    float3 glow = 1;
    if (mat.emissiveMap != 0xffffffffu) glow = MAP(mat.emissiveMap).Sample(repeatSampler, v.uv).rgb;
    Surface s = evaluate(mat, v.tint, v.normal, v.tangent, base.rgb,
        MAP(mat.normalMap).Sample(repeatSampler, v.uv).rgb,
        MAP(mat.surfaceMap).Sample(repeatSampler, v.uv).rgb, glow);
    if (isHairProfile(s.profile)) {
        // Compute directed fiber tangent T before any back-face flip so both sides agree.
        float3 T, Nf;
        computeHairBasis(v.normal, v.tangent, s.normal, v.flow, T, Nf);
        if (mat.doubleSided && !front) Nf = -Nf;
        s.normal = Nf;
        s.hairTangent = T;
        s.hairVariance = hairVar;
    } else if (mat.doubleSided && !front) {
        s.normal = -s.normal;
    }
#else
    Surface s = evaluate(mat, v.tint, v.normal, v.tangent,
        maps.Sample(repeatSampler, float3(v.uv, mat.albedoMap)).rgb,
        maps.Sample(repeatSampler, float3(v.uv, mat.normalMap)).rgb,
        maps.Sample(repeatSampler, float3(v.uv, mat.surfaceMap)).rgb);
#endif
    GBuffer o;
#ifdef TATARA_COOKED
    o.glow = float4(all(isfinite(s.glow.rgb)) ? clamp(s.glow.rgb, 0, maxHalf) : 0, saturate(s.glow.a));
#endif
    o.base = float4(s.albedo, s.metallic);
    o.normal = float4(s.normal, s.roughness);
    o.optics = float2(s.reflectance, s.transmission);
    float2 prevUV = .5 * v.previous.xy / max(.001, v.previous.w) + .5;
    float2 motionXY = prevUV - (v.position.xy * frame.size.zw - frame.jitter.xy);
    motionXY = all(isfinite(motionXY)) ? clamp(motionXY, -64, 64) : 0;
    float motionZ = v.previous.w;
#ifdef TATARA_COOKED
    motionZ = v.previous.z;
#endif
    motionZ = isfinite(motionZ) ? clamp(motionZ, -maxHalf, maxHalf) : 0;
    o.motion = float4(motionXY, motionZ, isfinite(s.emission) ? clamp(s.emission, 0, maxHalf) : 0);
#ifdef TATARA_COOKED
    if (isSkinProfile(s.profile)) {
        float2 octG = encodeOctUnorm(geoN);
        o.base.a = octG.x;
        o.optics = float2(octG.y, 0);
        o.motion.w = float(s.profile);
        if (!any(s.glow.rgb > 0))
            o.glow = float4(encodeOct(vNorm), 1.0, saturate(s.glow.a));
    } else if (isEyeGlobeProfile(s.profile)) {
        float scleraMask, irisFocusMask;
        eyeGlobeMasks(v.uv, vNorm, s.albedo, scleraMask, irisFocusMask);
        o.base.a = scleraMask;
        o.optics = float2(irisFocusMask, 0);
        o.motion.w = float(s.profile);
    } else if (isHairProfile(s.profile)) {
        o.base.a = 0;
        o.optics = float2(0.04652057, 0);
        o.motion.w = float(s.profile);
        o.glow = float4(encodeOct(s.hairTangent), s.hairVariance, saturate(s.glow.a));
    } else if (isClothProfile(s.profile)) {
        float2 octG = encodeOctUnorm(geoN);
        o.base.a = octG.x;
        o.optics = float2(octG.y, saturate(s.transmission));
        o.motion.w = float(s.profile);
    }
#endif
    return o;
}

GBuffer surfacePS(Varyings v, bool front : SV_IsFrontFace) {
    return shade(v, front, false);
}
#ifdef TATARA_COOKED
GBuffer maskedPS(Varyings v, bool front : SV_IsFrontFace) {
    return shade(v, front, true);
}
#endif
