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
    nointerpolation uint material : MATERIAL;
};

Varyings surfaceVS(uint id : SV_VertexID) {
    Vertex v = vertices[id];
    Object obj = objects[draw.index];
    float4 p = float4(v.position, 1);
    Varyings o;
    o.position = mul(frame.vp, mul(obj.transform, p));
#ifdef TATARA_COOKED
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
