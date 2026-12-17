#include "indirect.hlsli"
#include "filter.hlsli"
#include "skin.hlsli"
[[vk::binding(11)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hdrOut;

[numthreads(8, 8, 1)]
void lightingCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float depth = depthMap[pixel];
    float2 uv = (pixel + .5) * frame.size.zw;
    if (depth == 0) {
        float3 skyColor = sky(safeNormalize(worldRay(uv), float3(0, 1, 0)));
        hdrOut[pixel] = frame.controls.z == View::indirect ? 0
                      : float4(all(isfinite(skyColor)) ? clamp(skyColor, 0, maxHalf) : 0, 0);
        return;
    }
    float3 p = worldPoint(uv, depth);
    float3 v = safeNormalize(frame.eyeHours.xyz - p, float3(0, 0, 1));
    Surface s = loadSurface(pixel);
#ifdef TATARA_COOKED
    if (isScatterProfile(s.profile)) {
        if (frame.controls.z == View::indirect) {
            hdrOut[pixel] = float4(clampHalfPos3(s.albedo * s.glow.a * indirectAt(pixel, p)), 0);
            return;
        }
        float viewZ = mul(frame.vp, float4(p, 1)).w;
        float3 D = skinDMap[pixel].rgb;
        float3 color;
        if (isEyeGlobeProfile(s.profile)) {
            float3 Dss = s.scleraMask > 0.25
                       ? skinBurleyAxis(skinXMap, pixel, int2(0, 1), s.profile, p, s.normal, viewZ)
                       : D;
            float w = 0.072 * s.scleraMask;
            float nv = max(.001, dot(s.normal, v));
            float smith = 1 - nv * log(1 + 1 / nv);
            float spec = lerp(1, smith, s.roughness * s.roughness);
            color = skinSharpMap[pixel].rgb + s.albedo * (1.0 - spec * s.reflectance) * lerp(D, Dss, w);
        } else {
            float3 Dss = skinBurleyAxis(skinXMap, pixel, int2(0, 1), s.profile, p, s.smoothNormal, viewZ);
            float e1v, e2v, ev, ebar;
            skinDirAlbedo(saturate(dot(s.normal, v)), s.roughness, s.reflectance, e1v, e2v, ev, ebar);
            float w = skinScatterWeight(s.profile);
            color = skinSharpMap[pixel].rgb + s.albedo * (1.0 - ev) * lerp(D, Dss, w);
        }
        float distance = length(frame.eyeHours.xyz - p);
        float3 outColor = aerial(color, -v, distance);
        hdrOut[pixel] = float4(clampHalfPos3(outColor), isfinite(viewZ) ? clamp(viewZ, -maxHalf, maxHalf) : 0);
        return;
    }
#endif
    float3 indirect = indirectAt(pixel,p);
    if (frame.controls.z == View::indirect) {
        float3 ind = indirectDiffuse(s, indirect, v);
        hdrOut[pixel] = float4(all(isfinite(ind)) ? clamp(ind, 0, maxHalf) : 0, 0);
        return;
    }
    float3 color = illuminate(s, p, v, filteredSun(pixel), indirect, pixel);
#ifdef TATARA_COOKED
    if (!isHairProfile(s.profile))
#endif
    {
        float3 reflected = filteredReflection(pixel, normalMap[pixel]);
        float3 F = fresnel(lerp(s.reflectance, s.albedo, s.metallic), dot(s.normal, v));
        if (isFinite3(reflected)) color += F * reflected * (1 - smoothstep(.32, .65, s.roughness));
    }
    float distance = length(frame.eyeHours.xyz - p);
    float3 outColor = aerial(color, -v, distance);
    float outW = mul(frame.vp, float4(p, 1)).w;
    hdrOut[pixel] = float4(all(isfinite(outColor)) ? clamp(outColor, 0, maxHalf) : 0,
                           isfinite(outW) ? clamp(outW, -maxHalf, maxHalf) : 0);
}
