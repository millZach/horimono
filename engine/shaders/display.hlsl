#include "scene.hlsli"
#include "filter.hlsli"
#include "neutral.h"
[[vk::binding(22)]] Texture2D<float4> resolved;
[[vk::binding(26)]] Texture2D<float4> bloom;
[[vk::binding(TATARA_BINDING_EYE_EXPOSURE)]] StructuredBuffer<EyeExposure> eyeExposure;
#ifdef TATARA_COOKED
[[vk::binding(47)]] Texture2D<float4> opticsGlint;
#endif

float3 tonemap(float3 x) {
    return pbrNeutral(select(isfinite(dot(x, x)), clamp(x, 0, maxHalf) * frame.jitter.w, 0.0));
}

float3 tonemapLit(float3 sceneColor, float3 glow) {
    if (frame.eyeParams1.x == 0.0)
        return tonemap(sceneColor + glow);
    float3 r = select(isfinite(dot(sceneColor, sceneColor)),
                      clamp(sceneColor, 0, maxHalf) * eyeExposure[0].exposure, 0.0);
    float3 g = select(isfinite(dot(glow, glow)),
                      clamp(glow, 0, maxHalf) * frame.jitter.w, 0.0);
    return pbrNeutral(r + g);
}

float3 encodeSRGB(float3 x) {
    return select(x <= .0031308, 12.92 * x, 1.055 * pow(x, 1.0 / 2.4) - .055);
}

// During travel, a thin silhouette may be visible for only one sample.
// Reconstruct along the edge in display light, keeping stable pixels intact.
float3 displayColor(float2 position, int2 p, float3 glow, float3 glint) {
    float3 center = tonemapLit(resolved[p].rgb + glint, glow);
    float speed = saturate(length(motionMap[p].xy * frame.size.xy));
    if (any(glint > 1e-4) || speed < .05 || (frame.controls.y & Effect::filter) == 0 || frame.controls.z != View::lit)
        return center;

    int2 limit = int2(frame.size.xy)-1;
    float3 a = tonemapLit(resolved[max(p-int2(1,0),0)].rgb, glow);
    float3 b = tonemapLit(resolved[min(p+int2(1,0),limit)].rgb, glow);
    float3 c = tonemapLit(resolved[max(p-int2(0,1),0)].rgb, glow);
    float3 d = tonemapLit(resolved[min(p+int2(0,1),limit)].rgb, glow);
    const float3 luma = float3(.213,.715,.072);
    float2 along = float2(dot(d-c,luma),dot(a-b,luma));
    float3 mean = .25 * (a+b+c+d);
    float difference = abs(dot(mean-center,luma));
    if (difference < .018) return center;
    along *= .93 / max(.035, max(abs(along.x),abs(along.y)));
    float2 uv1 = activePxUV(position + along, frame.size.xy, frame.allocSize.xy, frame.allocSize.zw);
    float2 uv2 = activePxUV(position - along, frame.size.xy, frame.allocSize.xy, frame.allocSize.zw);
    float3 adjacent = .5 * (tonemapLit(resolved.SampleLevel(repeatSampler,uv1,0).rgb, glow)
                          + tonemapLit(resolved.SampleLevel(repeatSampler,uv2,0).rgb, glow));
    float isolated = smoothstep(.13,.59,difference);
    float3 smoothColor = lerp(adjacent,mean,.48*isolated);
    return lerp(center,smoothColor,.62 * speed * smoothstep(.018,.12,difference));
}

float4 displayVS(uint id : SV_VertexID) : SV_Position {
    return float4(float2((id << 1) & 2, id & 2) * 2 - 1, 0, 1);
}

float4 displayPS(float4 position : SV_Position) : SV_Target {
    int2 p = int2(position.xy);
    uint view = frame.controls.z;
    float2 size = ceil(frame.size.xy*.25);
    float2 allocBloom = floor((frame.allocSize.xy + 3.0) * .25);
    float2 uv = activePxUV(position.xy * .25, size, allocBloom, 1.0 / allocBloom);
    float3 glint = 0;
#ifdef TATARA_COOKED
    if (view == View::lit && inClearBounds(p)) {
        float3 g = opticsGlint[p].rgb;
        if (isFinite3(g)) glint = max(0, g);
    }
#endif
    float3 c = displayColor(position.xy,p,.13*bloom.SampleLevel(repeatSampler,uv,0).rgb,glint);
    if (view == View::albedo) c = baseMap[p].rgb;
    if (view == View::normals) c = .5 + .5 * normalMap[p].xyz;
    if (view == View::roughness) c = normalMap[p].www;
    if (view == View::shadow) {
        float s = shadowMap[p];
        float decoded = -s - 2.0 * floor(-s * 0.5);
        c = select(isfinite(s), saturate(s < 0 ? decoded : s), 1.0);
    }
    if (view == View::indirect) c = tonemap(resolved[p].rgb);
    if (view == View::reflection) c = tonemap(filteredReflection(p, normalMap[p]));
    if (view == View::motion) {
        float2 delta = motionMap[p].xy * frame.size.xy;
        c = float3(.18 + .8 * delta / (1 + length(delta)), .18);
    }
    return float4(encodeSRGB(saturate(c)), 1);
}
