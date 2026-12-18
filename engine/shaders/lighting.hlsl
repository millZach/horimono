#include "indirect.hlsli"
#include "filter.hlsli"
#include "skin.hlsli"
[[vk::binding(11)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hdrOut;

#ifdef TATARA_COOKED
// Short-range thin-edge backlit translucency for closed two-sided garments (e.g. free
// collar lapels and lower hem flaps) without lighting opaque cloth backed by skin/torso.
float3 clothEdgeBacklight(float3 P, float3 Gp, float3 albedo) {
    float3 L = frame.sun.xyz;
    float muP = -dot(Gp, L);
    if (muP <= 0.04) return 0;
    RayDesc chord;
    chord.Origin = P;
    chord.Direction = L;
    chord.TMin = 0.00018;
    chord.TMax = 0.0075;
#ifdef TATARA_HAIR
    Hit hit = trace(chord, RAY_FLAG_NONE, 0x01);
#else
    Hit hit = trace(chord, RAY_FLAG_NONE);
#endif
    if (!hit.found || hit.distance < 0.0002) return 0;
    Object obj = objects[hit.instance];
    if (!isCharacterHistory(obj)) return 0;
    uint first = obj.range.x + hit.primitive * 3u;
    Vertex a = vertices[indices[first]];
    if ((materials[a.material].flags & MaterialFlag::kindMask) != SurfaceKind::cloth) return 0;
    Vertex b = vertices[indices[first + 1u]];
    Vertex c = vertices[indices[first + 2u]];
    float3 bw = float3(1 - hit.bary.x - hit.bary.y, hit.bary.x, hit.bary.y);
    float3 nVert = a.normal * bw.x + b.normal * bw.y + c.normal * bw.z;
    float4 dummyT = float4(1, 0, 0, 1);
    transformBasis((float3x3)obj.transform, nVert, dummyT);
    float3 Gq = safeNormalize(nVert, -Gp);
    float muQ = dot(Gq, L);
    if (muQ <= 0.05 || dot(Gp, Gq) > -0.35) return 0;
    RayDesc ext;
    ext.Origin = P;
    ext.Direction = L;
    ext.TMin = hit.distance + 0.00035 / max(0.1, muQ);
    ext.TMax = rayLimit;
    if (trace(ext, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH).found) return 0;
    float thickFade = exp(-hit.distance / 0.0045) * (1.0 - smoothstep(0.0055, 0.0075, hit.distance));
    float gate = smoothstep(0.04, 0.22, muP) * smoothstep(0.35, 0.75, -dot(Gp, Gq));
    float3 transColor = albedo * float3(1.0, 0.96, 0.90);
    return frame.sunTint.rgb * frame.sun.w * transColor * (0.26 * thickFade * gate * muQ / PI);
}
#endif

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
    [branch] if (s.profile == Profile::cloth && frame.sun.w > 0 &&
                 (frame.controls.y & Effect::shadows) != 0 && dot(s.geoNormal, frame.sun.xyz) < -0.04) {
        color += clothEdgeBacklight(p, s.geoNormal, s.albedo);
    }
    if (!isHairProfile(s.profile) && !isClothProfile(s.profile))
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
