// Reflected surfaces outside the view have no screen-space light history.
// Filter only their diffuse irradiance, using signed hit distance to avoid
// mixing the character and its background across a moving silhouette.
float3 mirrorBounce(int2 p, float distance) {
    float3 response = f16tof32(mirrorMap[p].yzw >> 16);
    if (!any(response)) return 0;
    float3 sum = 0;
    float weight = 0;
    float width = .02 + .025 * abs(distance);
    [unroll] for (int y = -2; y <= 2; ++y) {
        [unroll] for (int x = -2; x <= 2; ++x) {
            int2 q = clamp(p + int2(x,y) * 2, 0, int2(frame.size.xy) - 1);
            float hit = reflectionMap[q].a;
            if (hit * distance <= 0) continue;
            float delta = (hit - distance) / width;
            float w = exp2(-.08 * (x*x + y*y) - delta * delta);
            sum += f16tof32(mirrorMap[q].yzw) * w;
            weight += w;
        }
    }
    return response * sum / max(.001, weight);
}

// A small bilateral filter preserves edges and the thin rims of metallic
// surfaces. Broad reflection lobes benefit most from neighbouring rays.
float3 filteredReflection(int2 p, float4 n) {
    float4 sample = reflectionMap[p];
    float3 center = sample.rgb;
    if ((frame.controls.y & Effect::filter) == 0 || n.w >= .65) return center;
    if (sample.a != 0) return min(center + mirrorBounce(p, sample.a), 8);
    if (n.w < .105) return center;
    float spread = smoothstep(.083,.26,n.w);
    float depth = depthMap[p];
    float3 total = 0;
    float weight = 0;
    [unroll] for (int y = -2; y <= 2; ++y) {
        [unroll] for (int x = -2; x <= 2; ++x) {
            if (x*x + y*y > 5) continue;
            int2 q = clamp(p + int2(x,y), 0, int2(frame.size.xy) - 1);
            float4 next = normalMap[q];
            float w = saturate(dot(n.xyz, next.xyz));
            w *= w;
            w *= w;
            w *= w;
            float cost = .29 * (x*x+y*y) + 25*abs(n.w-next.w) + 9200*abs(depthMap[q]-depth);
            w = w*w*w*w * exp2(-cost);
            float3 radiance = reflectionMap[q].rgb;
            if (radiance.x < 0) w = 0;
            total += radiance * w;
            weight += w;
        }
    }
    if (center.x < 0) return total / max(.01, weight);
    return lerp(center, total / max(.01, weight), .56 + .44*spread);
}
