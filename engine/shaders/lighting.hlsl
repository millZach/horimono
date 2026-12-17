#include "light.hlsli"
#include "filter.hlsli"
[[vk::binding(11)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hdrOut;

// Reconstruct the half-size ray samples using full-size depth and normal.
float ambientAt(int2 p, float3 position) {
    if ((frame.controls.y & Effect::ambient) == 0) return 0;
    int2 cell = p / 2;
    if ((frame.controls.y & Effect::filter) == 0) return ambientMap[cell];
    float3 n = normalMap[p].xyz;
    float depth = depthMap[p];
    float total = 0, weight = 0;
    [unroll] for (int y = -1; y <= 1; ++y) {
        [unroll] for (int x = -1; x <= 1; ++x) {
            int2 tap = clamp(cell + int2(x,y), 0, (int2(frame.size.xy) - 1) / 2);
            int2 q = ambientPixel(tap);
            float2 distance = q - p;
            float delta = abs(depthMap[q] - depth);
            float w = saturate(dot(n, normalMap[q].xyz));
            w = w*w*w*w * exp2(-.24 * dot(distance, distance) - delta * 7300);
            total += ambientMap[tap] * w;
            weight += w;
        }
    }
    // Thin surfaces may have no matching neighbour. Trace their own
    // visibility instead of borrowing the background or leaving a black gap.
    if (weight < .025) return traceAmbient(p,position,normalize(n));
    return total / weight;
}

[numthreads(8, 8, 1)]
void lightingCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float depth = depthMap[pixel];
    float3 p = worldPoint((pixel + .5) * frame.size.zw, depth);
    float3 v = normalize(frame.eyeHours.xyz - p);
    if (depth == 1) {
        hdrOut[pixel] = frame.controls.z == View::ambient ? 0 : float4(sky(-v), 0);
        return;
    }
    Surface s = loadSurface(pixel);
    float ambient = ambientAt(pixel,p);
    if (frame.controls.z == View::ambient) {
        hdrOut[pixel] = float4(ambient.xxx,0);
        return;
    }
    float3 color = illuminate(s, p, v, shadowMap[pixel], ambient, pixel);
    float3 reflected = filteredReflection(pixel, normalMap[pixel]);
    float3 F = fresnel(lerp(s.reflectance, s.albedo, s.metallic), dot(s.normal, v));
    color += F * reflected * (1 - smoothstep(.32, .65, s.roughness));
    float distance = length(frame.eyeHours.xyz - p);
    hdrOut[pixel] = float4(haze(color, -v, distance), mul(frame.vp, float4(p, 1)).w);
}
