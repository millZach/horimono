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
    o.previous = mul(frame.previousVP, mul(obj.previous, p));
    o.normal = mul((float3x3)obj.transform, v.normal);
    o.tangent = float4(mul((float3x3)obj.transform, v.tangent.xyz), v.tangent.w);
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
};
GBuffer surfacePS(Varyings v) {
    Material mat = materials[v.material];
    Surface s = evaluate(mat, v.tint, v.normal, v.tangent,
        maps.Sample(repeatSampler, float3(v.uv, mat.albedoMap)).rgb,
        maps.Sample(repeatSampler, float3(v.uv, mat.normalMap)).rgb,
        maps.Sample(repeatSampler, float3(v.uv, mat.surfaceMap)).rg);
    GBuffer o;
    o.base = float4(s.albedo, s.metallic);
    o.normal = float4(s.normal, s.roughness);
    o.optics = float2(s.reflectance, s.transmission);
    float2 prevUV = .5 * v.previous.xy / max(.001, v.previous.w) + .5;
    o.motion = float4(prevUV - (v.position.xy * frame.size.zw - frame.jitter.xy), v.previous.w, s.emission);
    return o;
}
