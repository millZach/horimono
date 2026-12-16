#include "scene.hlsli"
#include "filter.hlsli"
[[vk::binding(22)]] Texture2D<float4> resolved;
[[vk::binding(26)]] Texture2D<float4> bloom;

float3 tonemap(float3 x) {
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

float4 displayVS(uint id : SV_VertexID) : SV_Position {
    return float4(float2((id << 1) & 2, id & 2) * 2 - 1, 0, 1);
}

float4 displayPS(float4 position : SV_Position) : SV_Target {
    int2 p = int2(position.xy);
    uint view = frame.controls.z;
    float2 size = ceil(frame.size.xy*.25);
    float2 uv = clamp(position.xy*.25,.5,size-.5)/size;
    float3 c = tonemap(resolved[p].rgb + .13*bloom.SampleLevel(repeatSampler,uv,0).rgb);
    if (view == 1) c = baseMap[p].rgb;
    if (view == 2) c = .5 + .5 * normalMap[p].xyz;
    if (view == 3) c = normalMap[p].www;
    if (view == 4) c = shadowMap[p];
    if (view == 5) c = ambientAt(p);
    if (view == 6) c = tonemap(filteredReflection(p, normalMap[p]));
    if (view == 7) {
        float2 delta = motionMap[p].xy * frame.size.xy;
        c = float3(.18 + .8 * delta / (1 + length(delta)), .18);
    }
    return float4(pow(saturate(c), 1.0 / 2.2), 1);
}
