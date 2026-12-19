#define TATARA_SKIN_WRITE
#include "scene.hlsli"

struct WindRest {
    float3 position;
    uint packed; // bits 0..14: weight, bits 15..29: phi, bit 30: isCloth, bit 31: hasFlutter
};
struct WindPlacement {
    float4x4 toWorld;
    float4x4 invLinear;
    float4 anchorFade; // xyz: world anchor for flutter LOD distance, w: placement fade L
    uint4 layout;      // x: count, y: restBase, z: outputBase, w: prevBase
};
struct Dispatch { uint placement; };
[[vk::push_constant]] ConstantBuffer<Dispatch> work;
[[vk::binding(48)]] StructuredBuffer<WindRest> windRest;
[[vk::binding(49)]] StructuredBuffer<WindPlacement> windPlacements;

[numthreads(64,1,1)]
void windCS(uint3 id : SV_DispatchThreadID) {
    WindPlacement p = windPlacements[work.placement];
    if (id.x >= p.layout.x) return;
    WindRest r = windRest[p.layout.y + id.x];
    const float weight = float(r.packed & 0x7fffu) * (1.0 / 32767.0);
    const float phi = float((r.packed >> 15u) & 0x7fffu) * (1.0 / 32767.0);
    const bool isCloth = (r.packed & 0x40000000u) != 0u;
    const bool hasFlutter = (r.packed & 0x80000000u) != 0u;
    float3 pos = r.position;
    if (weight > 0.0 && p.anchorFade.w > 0.0 && frame.wind.directionStrength.w > 0.0) {
        const float3 worldRest = mul(p.toWorld, float4(pos, 1.0)).xyz;
        float3 deltaWorld = 0;
        if (isCloth) {
            deltaWorld = windClothDisplacement(frame.wind, worldRest, weight, phi, p.anchorFade.w);
        } else {
            float flutterVis = 0.0;
            if (hasFlutter) {
                const float dist = max(0.5, length(p.anchorFade.xyz - frame.eyeHours.xyz));
                const float featurePx = 0.015 * frame.projInfo.x / dist;
                flutterVis = smoothstep(0.5, 1.5, featurePx);
            }
            deltaWorld = windTreeDisplacement(frame.wind, worldRest, weight, phi, p.anchorFade.w, flutterVis);
        }
        const float3 deltaLocal = mul((float3x3)p.invLinear, deltaWorld);
        if (isFinite3(deltaLocal)) pos += deltaLocal;
    }
    // Save the last submitted position before overwriting it so temporal history
    // matches the actual deformed triangle across both raster and ray queries.
    // Bit 31 of layout.w marks a newly bound slot so it never inherits another placement's pose.
    const uint outIdx = p.layout.z + id.x;
    const uint prevBase = p.layout.w & 0x7fffffffu;
    const bool resetPrev = (p.layout.w & 0x80000000u) != 0u;
    const float3 old = (!resetPrev && frame.controls.x != 0u) ? vertices[outIdx].position : pos;
    previousPositions[prevBase + id.x] = float4(isFinite3(old) ? old : pos, 1.0);
    vertices[outIdx].position = pos;
}
