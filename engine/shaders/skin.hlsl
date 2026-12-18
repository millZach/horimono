#define TATARA_SKIN_WRITE
#include "scene.hlsli"

struct SkinVertex {
    Vertex rest;
    float4 weights;
    uint joints, firstJoint, outputVertex, padding;
};
struct Dispatch { uint count; };
[[vk::push_constant]] ConstantBuffer<Dispatch> work;
[[vk::binding(32)]] StructuredBuffer<SkinVertex> bindPose;
[[vk::binding(33)]] StructuredBuffer<float4x4> palette;

[numthreads(64,1,1)]
void skinCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= work.count) return;
    SkinVertex input = bindPose[id.x];
    uint4 indices = input.firstJoint + ((input.joints >> uint4(0,8,16,24)) & 255);
    float4x4 pose = palette[indices.x] * input.weights.x + palette[indices.y] * input.weights.y
                  + palette[indices.z] * input.weights.z + palette[indices.w] * input.weights.w;
    Vertex v = input.rest;
    v.position = mul(pose, float4(v.position, 1)).xyz;
    transformBasis((float3x3)pose, v.normal, v.tangent);
    v.normal = safeNormalize(v.normal);
    v.tangent.xyz = safeNormalize(v.tangent.xyz - v.normal * dot(v.normal, v.tangent.xyz), orthogonal(v.normal));
    // Each thread owns one output. Save the last submitted pose before
    // overwriting it, even when several simulation steps ran this frame.
    float3 old = frame.controls.x ? vertices[input.outputVertex].position : v.position;
    previousPositions[id.x] = float4(old, 1);
    vertices[input.outputVertex] = v;
}
