#include "indirect.hlsli"
#include "filter.hlsli"
[[vk::binding(11)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hdrOut;

// Two rays that disagree mark partial sun coverage. Reconstruct it before
// shading, especially on moving edges where temporal history is rejected.
// A fully lit or blocked neighbourhood keeps even a hard contact edge.
float filteredSun(int2 p) {
    float center = shadowMap[p];
    if ((frame.controls.y & Effect::filter) == 0) return center;
    // On a static receiver the temporal pass already integrates the sun
    // disc. Keep that sharper result. The moving and skinned paths have
    // much shorter histories, or none at a newly exposed silhouette.
    float3 motion = motionMap[p].xyz;
    float z = motion.z;
    float travel = length(motion.xy * frame.size.xy);
    float blend = z < 0 || !frame.controls.w ? 1 : smoothstep(.035, .5, travel);
    if (blend == 0) return center;
    float tolerance = max(.01, .02 * abs(z));
    float sum = 0, total = 0, splits = 0;
    [unroll] for (int y = -2; y <= 2; ++y) {
        [unroll] for (int x = -2; x <= 2; ++x) {
            int2 q = clamp(p + int2(x,y),0,int2(frame.size.xy)-1);
            float s = shadowMap[q];
            // Signed depth separates a skinned mesh from its background.
            float w = saturate(1 - abs(motionMap[q].z - z) / tolerance);
            w *= 1 - .07 * (x*x+y*y);
            sum += w*s;
            total += w;
            if (s == .5) splits += w;
        }
    }
    return lerp(center, sum / total, blend * saturate(8 * splits / total));
}

// Reconstruct the half-size ray samples using full-size depth and normal.
float3 indirectAt(int2 p, float3 position) {
    if ((frame.controls.y & Effect::indirect) == 0) return 0;
    int2 cell = p / 2;
    if ((frame.controls.y & Effect::filter) == 0) return indirectMap[cell].rgb;
    float3 n = normalize(normalMap[p].xyz);
    float depth = depthMap[p];
    float3 total = 0;
    float weight = 0;
    [unroll] for (int y = -1; y <= 1; ++y) {
        [unroll] for (int x = -1; x <= 1; ++x) {
            int2 tap = clamp(cell + int2(x,y), 0, (int2(frame.size.xy) - 1) / 2);
            int2 q = indirectPixel(tap);
            float2 distance = q - p;
            float delta = abs(depthMap[q] - depth);
            float w = saturate(dot(n, normalMap[q].xyz));
            w = w*w*w*w * exp2(-.135 * dot(distance, distance) - delta * 7300);
            total += indirectMap[tap].rgb * w;
            weight += w;
        }
    }
    // Thin surfaces may have no matching neighbour. Trace their own
    // radiance instead of borrowing the background or leaving a black gap.
    if (weight < .025) return traceIndirect(p,position,n,normalize(frame.eyeHours.xyz - position));
    return total / weight;
}

[numthreads(8, 8, 1)]
void lightingCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float depth = depthMap[pixel];
    float2 uv = (pixel + .5) * frame.size.zw;
    if (depth == 0) {
        hdrOut[pixel] = frame.controls.z == View::indirect ? 0 : float4(sky(normalize(worldRay(uv))), 0);
        return;
    }
    float3 p = worldPoint(uv, depth);
    float3 v = normalize(frame.eyeHours.xyz - p);
    Surface s = loadSurface(pixel);
    float3 indirect = indirectAt(pixel,p);
    if (frame.controls.z == View::indirect) {
        hdrOut[pixel] = float4(indirectDiffuse(s,indirect,v),0);
        return;
    }
    float3 color = illuminate(s, p, v, filteredSun(pixel), indirect, pixel);
    float3 reflected = filteredReflection(pixel, normalMap[pixel]);
    float3 F = fresnel(lerp(s.reflectance, s.albedo, s.metallic), dot(s.normal, v));
    color += F * reflected * (1 - smoothstep(.32, .65, s.roughness));
    float distance = length(frame.eyeHours.xyz - p);
    hdrOut[pixel] = float4(aerial(color, -v, distance), mul(frame.vp, float4(p, 1)).w);
}
