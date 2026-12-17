#include "indirect.hlsli"
#include "filter.hlsli"
[[vk::binding(11)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> hdrOut;

// Two rays that disagree mark partial sun coverage. Reconstruct it before
// shading, especially on moving edges where temporal history is rejected.
// A fully lit or blocked neighbourhood keeps even a hard contact edge.
float filteredSun(int2 p) {
    float center = shadowMap[p];
    if (!isfinite(center)) center = 1;
    if ((frame.controls.y & Effect::filter) == 0) return center;
    // On a static receiver the temporal pass already integrates the sun
    // disc. Keep that sharper result. The moving and skinned paths have
    // much shorter histories, or none at a newly exposed silhouette.
    float3 motion = motionMap[p].xyz;
    if (!all(isfinite(motion))) return center;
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
            float qz = motionMap[q].z;
            if (isfinite(s) && isfinite(qz)) {
                // Signed depth separates a skinned mesh from its background.
                float w = saturate(1 - abs(qz - z) / tolerance);
                w *= 1 - .07 * (x*x+y*y);
                if (w > 0) {
                    sum += w*s;
                    total += w;
                    if (s == .5) splits += w;
                }
            }
        }
    }
    if (total <= 0 || !isfinite(sum)) return center;
    return lerp(center, sum / total, blend * saturate(8 * splits / total));
}

// Reconstruct the half-size ray samples using full-size depth and normal.
float3 indirectAt(int2 p, float3 position) {
    if ((frame.controls.y & Effect::indirect) == 0) return 0;
    int2 cell = p / 2;
    if ((frame.controls.y & Effect::filter) == 0) {
        float3 raw = indirectMap[cell].rgb;
        return all(isfinite(raw)) ? clamp(raw, 0, maxHalf) : 0;
    }
    float3 n = safeNormalize(normalMap[p].xyz);
    float depth = depthMap[p];
    float3 total = 0;
    float weight = 0;
    [unroll] for (int y = -1; y <= 1; ++y) {
        [unroll] for (int x = -1; x <= 1; ++x) {
            int2 tap = clamp(cell + int2(x,y), 0, (int2(frame.size.xy) - 1) / 2);
            int2 q = indirectPixel(tap);
            float4 sample = indirectMap[tap];
            float3 qn = normalMap[q].xyz;
            if (all(isfinite(sample)) && sample.w != 0 && all(isfinite(qn))) {
                float2 distance = q - p;
                float delta = abs(depthMap[q] - depth);
                float w = saturate(dot(n, qn));
                w = w*w*w*w * exp2(-.135 * dot(distance, distance) - delta * 7300);
                if (isfinite(w) && w > 0) {
                    total += sample.rgb * w;
                    weight += w;
                }
            }
        }
    }
    // Thin surfaces may have no matching neighbour. Trace their own
    // radiance instead of borrowing the background or leaving a black gap.
    if (weight < .025 || !all(isfinite(total))) {
        float3 traced = traceIndirect(p, position, n, safeNormalize(frame.eyeHours.xyz - position, n));
        return all(isfinite(traced)) ? clamp(traced, 0, maxHalf) : 0;
    }
    return clamp(total / weight, 0, maxHalf);
}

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
    float3 indirect = indirectAt(pixel,p);
    if (frame.controls.z == View::indirect) {
        float3 ind = indirectDiffuse(s, indirect, v);
        hdrOut[pixel] = float4(all(isfinite(ind)) ? clamp(ind, 0, maxHalf) : 0, 0);
        return;
    }
    float3 color = illuminate(s, p, v, filteredSun(pixel), indirect, pixel);
    float3 reflected = filteredReflection(pixel, normalMap[pixel]);
    float3 F = fresnel(lerp(s.reflectance, s.albedo, s.metallic), dot(s.normal, v));
    color += F * reflected * (1 - smoothstep(.32, .65, s.roughness));
    float distance = length(frame.eyeHours.xyz - p);
    float3 outColor = aerial(color, -v, distance);
    float outW = mul(frame.vp, float4(p, 1)).w;
    hdrOut[pixel] = float4(all(isfinite(outColor)) ? clamp(outColor, 0, maxHalf) : 0,
                           isfinite(outW) ? clamp(outW, -maxHalf, maxHalf) : 0);
}
