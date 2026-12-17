#include <tatara/controls.h>

static const float PI = 3.14159265;

struct Frame {
    float4x4 vp;
    float4x4 inverseVP;
    float4x4 previousVP;
    float4 eyeHours;
    float4 sun;       // Direction, irradiance
    float4 sunTint;   // RGB, daylight
    float4 size;      // Dimensions and reciprocals
    float4 outputSize; // Window or PNG dimensions and reciprocals
    float4 jitter;    // XY subpixel offset in UV space, Z minimum current weight, W exposure multiplier
    float4 skyLight;  // Upper default sky radiance, angular light radius
    float4 groundLight; // Lower default sky radiance, reference-hour blend
    uint4 controls;   // Frame number, enabled effects, debug view, valid history
    float4 lights[12];    // position, inverse squared range
    float4 intensity[12]; // radiant intensity, emitter radius
    uint4 sources[3]; // owning instances, four per vector
    float4 air; // linear colour, number of distance stops
};
struct Vertex {
    float3 position;
    uint material;
    float3 normal;
    uint tint;
    float4 tangent;
    float2 uv;
    float2 wind;
};
struct Object {
    float4x4 transform;
    float4x4 previous;
    uint4 range;
};
struct Material {
    float3 color;
    float reflectance;
    float roughness, metallic, normalScale, transmission;
    uint albedoMap, normalMap, surfaceMap, emissiveMap;
    float2 emission; // Night, day
    float opacity, occlusionStrength;
    float3 emissiveColor;
    uint doubleSided;
};
struct Surface {
    float3 albedo;
    float3 normal;
    float roughness, metallic, emission, reflectance, transmission;
#ifdef TATARA_COOKED
    float4 glow; // RGB emissive radiance, material occlusion
#endif
};
[[vk::binding(0)]] ConstantBuffer<Frame> frame;
#ifdef TATARA_SKIN_WRITE
[[vk::binding(1)]] RWStructuredBuffer<Vertex> vertices;
[[vk::binding(34)]] RWStructuredBuffer<float4> previousPositions;
#else
[[vk::binding(1)]] StructuredBuffer<Vertex> vertices;
[[vk::binding(34)]] StructuredBuffer<float4> previousPositions;
#endif
[[vk::binding(2)]] StructuredBuffer<uint> indices;
[[vk::binding(3)]] StructuredBuffer<Object> objects;
[[vk::binding(4)]] StructuredBuffer<Material> materials;
#ifdef TATARA_COOKED
[[vk::binding(5)]] Texture2D<float4> maps[];
[[vk::binding(31)]] Texture2D<float4> emissionMap;
#define MAP(index) maps[NonUniformResourceIndex(index)]
static const float alphaCutoff = .5;
#else
[[vk::binding(5)]] Texture2DArray<float4> maps;
#endif
[[vk::binding(6)]] SamplerState repeatSampler;
[[vk::binding(7)]] Texture2D<float> depthMap;
[[vk::binding(8)]] Texture2D<float4> baseMap;
[[vk::binding(9)]] Texture2D<float4> normalMap;
[[vk::binding(10)]] Texture2D<float4> motionMap;
[[vk::binding(15)]] Texture2D<float> shadowMap;
[[vk::binding(17)]] Texture2D<float4> indirectMap;
[[vk::binding(19)]] Texture2D<float4> reflectionMap;
[[vk::binding(24)]] Texture2D<float2> opticsMap;
[[vk::binding(29)]] Texture2D<uint4> mirrorMap; // velocity XY, incident RGB and response RGB as half pairs

float3 unpackTint(uint v) {
    return float3(v & 255, (v >> 8) & 255, (v >> 16) & 255) / 255.0;
}

float3 worldPoint(float2 uv, float depth) {
    float4 p = mul(frame.inverseVP, float4(uv * 2 - 1, depth, 1));
    return p.xyz / p.w;
}

// At infinite depth the inverse projection returns a direction (w = 0).
float3 worldRay(float2 uv) {
    return mul(frame.inverseVP, float4(uv * 2 - 1, 0, 1)).xyz;
}

static const float maxHalf = 65000.0;

float3 safeNormalize(float3 v, float3 fallback = float3(0, 1, 0)) {
    float l2 = dot(v, v);
    return isfinite(l2) && l2 > 1e-12 ? normalize(v) : fallback;
}

float3 orthogonal(float3 n) {
    return normalize(cross(abs(n.y) > .99 ? float3(0, 0, 1) : float3(0, 1, 0), n));
}

Surface loadSurface(int2 pixel) {
    float4 base = baseMap[pixel], normal = normalMap[pixel];
    Surface s;
    s.albedo = base.rgb;
    s.metallic = base.a;
    s.normal = safeNormalize(normal.xyz);
    s.roughness = normal.w;
    s.emission = motionMap[pixel].w;
#ifdef TATARA_COOKED
    s.glow = emissionMap[pixel];
#endif
    s.reflectance = opticsMap[pixel].x;
    s.transmission = opticsMap[pixel].y;
    return s;
}

void transformBasis(float3x3 basis, inout float3 n, inout float4 t) {
#ifdef TATARA_COOKED
    // Cofactors give the inverse transpose up to scale. Keep mirrored UV
    // frames right-handed even when the placement has negative scale.
    float3x3 cofactor = float3x3(cross(basis[1],basis[2]), cross(basis[2],basis[0]), cross(basis[0],basis[1]));
    float sign = dot(cofactor[0], basis[0]) < 0 ? -1 : 1;
    n = mul(cofactor, n) * sign;
    t.w *= sign;
#else
    n = mul(basis, n);
#endif
    t.xyz = mul(basis, t.xyz);
}

Surface evaluate(Material mat, float3 tint, float3 n, float4 t, float3 base, float3 bump, float3 orm,
                 float3 emissive = 1) {
    float3 normal = safeNormalize(n);
    float3 tangent = safeNormalize(t.xyz - normal * dot(normal, t.xyz), orthogonal(normal));
    float3 bitangent = cross(normal, tangent) * (isfinite(t.w) && t.w < 0 ? -1 : 1);
    float3 v = bump * 2 - 1;
    Surface s;
#ifdef TATARA_COOKED
    // BC5 stores tangent-space X and Y. Reconstruct the upper hemisphere.
    v.z = sqrt(saturate(1 - dot(v.xy, v.xy)));
    s.albedo = saturate(mat.color * tint * base);
    s.roughness = clamp(mat.roughness * orm.g, .036, 1.0);
    s.metallic = saturate(mat.metallic * orm.b);
    s.glow = float4(mat.emissiveColor * emissive, lerp(1, orm.r, mat.occlusionStrength));
#else
    s.albedo = saturate(mat.color.rgb * tint * (2 * base));
    s.roughness = clamp(mat.roughness * (2 * orm.x), 0.036, 1.0);
    s.metallic = saturate(mat.metallic * orm.y);
#endif
    s.normal = safeNormalize(normal * v.z + (tangent * v.x + bitangent * v.y) * mat.normalScale, normal);
    s.emission = lerp(mat.emission.x, mat.emission.y, frame.sunTint.w);
    s.reflectance = mat.reflectance;
    s.transmission = mat.transmission;
    return s;
}
