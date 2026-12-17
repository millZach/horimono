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
    if (obj.range.w != 0xffffffffu) p = previousPositions[id - obj.range.w];
#endif
    o.previous = mul(frame.previousVP, mul(obj.previous, p));
#ifdef TATARA_COOKED
    // XY/W reprojects the surface. Use the spare Z component to tag
    // skinned history with a negative view depth.
    o.previous.z = obj.range.w == 0xffffffffu ? o.previous.w : -o.previous.w;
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

GBuffer shade(Varyings v, bool front, bool masked) {
    Material mat = materials[v.material];
#ifdef TATARA_COOKED
    // Compute triangle geometric normal from screen derivatives before any divergent discard.
    float3 faceN = cross(ddx(v.worldPos), ddy(v.worldPos));
    float3 vNorm = normalize(v.normal);
    float3 geoN = dot(faceN, faceN) > 1e-16 ? normalize(faceN) : vNorm;
    if (dot(geoN, vNorm) < 0) geoN = -geoN;
    float4 base = MAP(mat.albedoMap).Sample(repeatSampler, v.uv);
    if (masked) clip(base.a * mat.opacity - alphaCutoff);
    float3 glow = 1;
    if (mat.emissiveMap != 0xffffffffu) glow = MAP(mat.emissiveMap).Sample(repeatSampler, v.uv).rgb;
    Surface s = evaluate(mat, v.tint, v.normal, v.tangent, base.rgb,
        MAP(mat.normalMap).Sample(repeatSampler, v.uv).rgb,
        MAP(mat.surfaceMap).Sample(repeatSampler, v.uv).rgb, glow);
    if (mat.doubleSided && !front) s.normal = -s.normal;
#else
    Surface s = evaluate(mat, v.tint, v.normal, v.tangent,
        maps.Sample(repeatSampler, float3(v.uv, mat.albedoMap)).rgb,
        maps.Sample(repeatSampler, float3(v.uv, mat.normalMap)).rgb,
        maps.Sample(repeatSampler, float3(v.uv, mat.surfaceMap)).rgb);
#endif
    GBuffer o;
#ifdef TATARA_COOKED
    o.glow = s.glow;
#endif
    o.base = float4(s.albedo, s.metallic);
    o.normal = float4(s.normal, s.roughness);
    o.optics = float2(s.reflectance, s.transmission);
    float2 prevUV = .5 * v.previous.xy / max(.001, v.previous.w) + .5;
    o.motion = float4(prevUV - (v.position.xy * frame.size.zw - frame.jitter.xy), v.previous.w, s.emission);
#ifdef TATARA_COOKED
    o.motion.z = v.previous.z;
    if (isSkinProfile(s.profile)) {
        float2 octG = encodeOctUnorm(geoN);
        o.base.a = octG.x;
        o.optics = float2(octG.y, 0);
        o.motion.w = float(s.profile);
        if (!any(s.glow.rgb > 0))
            o.glow = float4(encodeOct(vNorm), 1.0, s.glow.a);
    } else if (isEyeGlobeProfile(s.profile)) {
        float scleraMask, irisFocusMask;
        eyeGlobeMasks(v.uv, vNorm, scleraMask, irisFocusMask);
        o.base.a = scleraMask;
        o.optics = float2(irisFocusMask, 0);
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
