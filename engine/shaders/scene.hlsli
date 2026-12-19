#include "bindings.h"
#include <tatara/controls.h>
#include <tatara/eye_adapt.h>
#include <tatara/wind.h>

static const float PI = 3.14159265;

struct Frame {
    float4x4 vp;
    float4x4 inverseVP;
    float4x4 previousVP;
    float4 eyeHours;
    float4 sun;       // Direction, irradiance
    float4 sunTint;   // RGB, daylight
    float4 size;      // Active render dimensions and reciprocals
    float4 outputSize; // Window or PNG dimensions and reciprocals
    float4 prevSize;   // Previous frame active render dimensions and reciprocals
    float4 allocSize;  // Current backing render-target allocation dimensions and reciprocals
    float4 prevAllocSize; // Previous history backing allocation dimensions and reciprocals
    float4 jitter;    // XY subpixel offset in UV space, Z minimum current weight, W exposure multiplier
    float4 skyLight;  // Upper default sky radiance, angular light radius
    float4 groundLight; // Lower default sky radiance, reference-hour blend
    uint4 controls;   // Frame number, enabled effects, debug view, valid history
    float4 lights[12];    // position, inverse squared range
    float4 intensity[12]; // radiant intensity, emitter radius
    uint4 sources[3]; // owning instances, four per vector
    float4 air; // linear colour, number of distance stops
    float4 projInfo; // fy_px, fx_px, nearPlane, windTime
    uint4 clearBounds; // minX, minY, maxX, maxY (empty when minX >= maxX)
    float4 eyeParams0; // baseStops, anchorLog2, minOffsetStops, maxOffsetStops
    float4 eyeParams1; // enabled (0/1), dtFixed, snapExposure (0/1), holdExposure (0/1)
    WindField wind;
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
    uint4 range; // x: firstIndex, y: indexCount, z: mesh | (isCharacterHistory << 31), w: staticBefore (or UINT_MAX)
};
bool hasPreviousPositions(Object obj) {
    return obj.range.w != 0xffffffffu;
}
bool isCharacterHistory(Object obj) {
    return (obj.range.z & 0x80000000u) != 0u;
}
struct Material {
    float3 color;
    float reflectance;
    float roughness, metallic, normalScale, transmission;
    uint albedoMap, normalMap, surfaceMap, emissiveMap;
    float2 emission; // Night, day
    float opacity, occlusionStrength;
    float3 emissiveColor;
    uint doubleSided;
    uint flags;
    float scatterWeight, scatterScale, aux;
};
struct Surface {
    float3 albedo;
    float3 normal;
    float roughness, metallic, emission, reflectance, transmission;
#ifdef TATARA_COOKED
    float4 glow; // RGB emissive radiance, material occlusion
    int profile;
    float3 geoNormal, smoothNormal;
    float scleraMask, irisFocusMask;
    float3 hairTangent;
    float hairVariance;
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

float2 unpackFlow(uint v) {
    float angle = float((v >> 24) & 255u) * (2.0 * PI / 256.0);
    float s, c;
    sincos(angle, s, c);
    return float2(c, s);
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
static const float HALF_MAX = maxHalf;

// Map logical [0, 1] UV or pixel coordinates inside an active top-left corner into
// backing-image UV, clamped strictly inside [0, activeSize - 1] (beating 8-bit TMU
// sub-texel rounding so bilinear and 2x2 Gather never touch unrendered margin texels).
float2 activePxUV(float2 px, float2 activeSize, float2 allocSize, float2 allocInv) {
    float2 inset = select(activeSize < allocSize, 0.51, 0.5);
    float2 hi = max(inset, activeSize - inset);
    return clamp(px, inset, hi) * allocInv;
}

float2 activeTexUV(float2 uv, float2 activeSize, float2 allocSize, float2 allocInv) {
    return activePxUV(uv * activeSize, activeSize, allocSize, allocInv);
}

bool isFinite3(float3 v) {
    return isfinite(v.x + v.y + v.z);
}

bool isFinite4(float4 v) {
    return isfinite(v.x + v.y + v.z + v.w);
}

float3 clampHalfPos3(float3 v) {
    return isFinite3(v) ? clamp(v, 0.0, maxHalf) : 0;
}

float3 safeNormalize(float3 v, float3 fallback = float3(0, 1, 0)) {
    float l2 = dot(v, v);
    return (isfinite(l2) && l2 > 1e-12) ? v * rsqrt(l2) : fallback;
}

float3 orthogonal(float3 n) {
    return normalize(cross(abs(n.y) > .99 ? float3(0, 0, 1) : float3(0, 1, 0), n));
}

float2 signNotZero(float2 v) {
    return float2(v.x >= 0 ? 1 : -1, v.y >= 0 ? 1 : -1);
}

float2 encodeOct(float3 n) {
    float invL1 = 1.0 / max(1e-7, abs(n.x) + abs(n.y) + abs(n.z));
    float2 p = n.xy * invL1;
    if (n.z < 0) p = (1 - abs(p.yx)) * signNotZero(p);
    return p;
}

float3 decodeOct(float2 e) {
    float3 n = float3(e.x, e.y, 1 - abs(e.x) - abs(e.y));
    if (n.z < 0) n.xy = (1 - abs(n.yx)) * signNotZero(n.xy);
    return safeNormalize(n);
}

float2 encodeOctUnorm(float3 n) {
    return saturate(encodeOct(n) * .5 + .5);
}

float3 decodeOctUnorm(float2 e) {
    return decodeOct(e * 2 - 1);
}

int surfaceProfile(float motionW) {
    return motionW < -.5 ? int(round(motionW)) : Profile::ordinary;
}

bool isSkinProfile(int profile) {
    return profile == Profile::skinFine || profile == Profile::skin;
}

bool isEyeGlobeProfile(int profile) {
    return profile == Profile::eyeGlobe;
}

bool isHairProfile(int profile) {
    return profile == Profile::hair || profile == Profile::hairShort;
}

bool isHairKind(uint flags) {
    uint kind = flags & MaterialFlag::kindMask;
    return kind == SurfaceKind::hair || kind == SurfaceKind::hairShort;
}

bool isClothProfile(int profile) {
    return profile == Profile::cloth || profile == Profile::clothThin;
}

bool isClothKind(uint flags) {
    uint kind = flags & MaterialFlag::kindMask;
    return kind == SurfaceKind::cloth || kind == SurfaceKind::clothThin;
}

bool isScatterProfile(int profile) {
    return isSkinProfile(profile) || isEyeGlobeProfile(profile);
}

void computeHairBasis(float3 nVert, float4 tVert, float3 bumpN, float2 flow, out float3 T, out float3 Nf) {
    float3 Ng = safeNormalize(nVert);
    float3 tProj = tVert.xyz - Ng * dot(Ng, tVert.xyz);
    float3 fallbackU = safeNormalize(cross(abs(Ng.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0), Ng), float3(1, 0, 0));
    float3 U = safeNormalize(tProj, fallbackU);
    float3 B = cross(Ng, U) * (tVert.w < 0 ? -1.0 : 1.0);
    float2 f = (all(isfinite(flow)) && dot(flow, flow) > 1e-6) ? normalize(flow) : float2(0, -1);
    float3 T0 = safeNormalize(f.x * U + f.y * B, U);
    float3 bN = safeNormalize(bumpN, Ng);
    float3 Tp = T0 - bN * dot(bN, T0);
    T = safeNormalize(Tp, T0);
    Nf = safeNormalize(lerp(Ng, bN, 0.25), Ng);
}

bool inClearBounds(int2 p) {
    return p.x >= int(frame.clearBounds.x) && p.y >= int(frame.clearBounds.y) &&
           p.x < int(frame.clearBounds.z) && p.y < int(frame.clearBounds.w);
}

float smootherstep01(float edge0, float edge1, float x) {
    float t = saturate((x - edge0) / (edge1 - edge0));
    return t * t * t * (t * (t * 6 - 15) + 10);
}

void eyeGlobeMasks(float2 uv, float3 geoN, float3 albedo, out float scleraMask, out float irisFocusMask) {
    float r = length(uv - 0.5);
    float luma = dot(albedo, float3(0.2126, 0.7152, 0.0722));
    // Luminance-gated sclera and pupil bounds adapt to larger iris / smaller pupil maps
    // without letting sclera SSS wash out a soft feathered iris rim.
    scleraMask = smoothstep(0.22, 0.30, r) * smoothstep(0.11, 0.22, luma);
    float irisAnnulus = smoothstep(0.008, 0.022, luma) * (1.0 - smoothstep(0.11, 0.22, luma))
                      * (1.0 - smoothstep(0.275, 0.305, r));
    float slope = smootherstep01(-0.285, -0.052, geoN.y);
    irisFocusMask = irisAnnulus * slope;
}

int materialProfile(uint flags) {
    uint kind = flags & MaterialFlag::kindMask;
    if (kind == SurfaceKind::skinFine) return Profile::skinFine;
    if (kind == SurfaceKind::skin) return Profile::skin;
    if (kind == SurfaceKind::eyeGlobe) return Profile::eyeGlobe;
    if (kind == SurfaceKind::hair) return Profile::hair;
    if (kind == SurfaceKind::hairShort) return Profile::hairShort;
    if (kind == SurfaceKind::cloth) return Profile::cloth;
    if (kind == SurfaceKind::clothThin) return Profile::clothThin;
    return Profile::ordinary;
}

Surface loadSurface(int2 pixel) {
    float4 base = baseMap[pixel], normal = normalMap[pixel];
    Surface s;
    s.albedo = base.rgb;
    s.metallic = base.a;
    s.normal = safeNormalize(normal.xyz);
    s.roughness = normal.w;
    s.emission = motionMap[pixel].w;
    s.reflectance = opticsMap[pixel].x;
    s.transmission = opticsMap[pixel].y;
#ifdef TATARA_COOKED
    s.glow = emissionMap[pixel];
    s.profile = surfaceProfile(s.emission);
    s.geoNormal = s.normal;
    s.smoothNormal = s.normal;
    s.scleraMask = 0;
    s.irisFocusMask = 0;
    s.hairTangent = float3(0, -1, 0);
    s.hairVariance = 0;
    if (s.profile < 0) s.emission = 0;
    if (isSkinProfile(s.profile)) {
        s.geoNormal = decodeOctUnorm(float2(base.a, s.reflectance));
        if (s.glow.b > 0.5) {
            s.smoothNormal = decodeOct(s.glow.rg);
            s.glow.rgb = 0;
        } else {
            s.smoothNormal = s.geoNormal;
        }
        s.metallic = 0;
        s.reflectance = s.profile == Profile::skinFine ? 0.03612116 : 0.03096099;
        s.transmission = 0;
    } else if (isEyeGlobeProfile(s.profile)) {
        s.scleraMask = base.a;
        s.irisFocusMask = s.reflectance;
        s.metallic = 0;
        s.reflectance = 0.0192;
        s.transmission = 0;
    } else if (isHairProfile(s.profile)) {
        s.hairTangent = decodeOct(s.glow.rg);
        s.hairVariance = max(0.0, s.glow.b);
        s.glow.rgb = 0;
        s.metallic = 0;
        s.reflectance = 0.04652057;
        s.transmission = 0;
    } else if (isClothProfile(s.profile)) {
        s.geoNormal = decodeOctUnorm(float2(base.a, s.reflectance));
        s.metallic = 0;
        s.reflectance = 0.0192;
    }
#endif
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
    s.profile = materialProfile(mat.flags);
    s.geoNormal = normal;
    s.smoothNormal = normal;
    s.scleraMask = 0;
    s.irisFocusMask = 0;
    s.hairTangent = float3(0, -1, 0);
    s.hairVariance = 0;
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
