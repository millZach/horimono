// Reflected surfaces outside the view have no screen-space light history.
// Filter only their diffuse irradiance, using signed hit distance to avoid
// mixing the character and its background across a moving silhouette.
float3 mirrorBounce(int2 p, float distance) {
    float3 response = f16tof32(mirrorMap[p].yzw >> 16);
    if (!isfinite(dot(response, response)) || !any(response)) return 0;
    float3 sum = 0;
    float weight = 0;
    float width = .02 + .025 * abs(distance);
    [loop] for (int y = -2; y <= 2; ++y) {
        [loop] for (int x = -2; x <= 2; ++x) {
            int2 q = clamp(p + int2(x,y) * 2, 0, int2(frame.size.xy) - 1);
            float hit = reflectionMap[q].a;
            if (!all(bool2(isfinite(hit), hit * distance > 0))) continue;
            float3 tap = f16tof32(mirrorMap[q].yzw);
            if (!isfinite(dot(tap, tap))) continue;
            float delta = (hit - distance) / width;
            float w = exp2(-.08 * (x*x + y*y) - delta * delta);
            sum += tap * w;
            weight += w;
        }
    }
    return weight > 0 && isfinite(dot(sum, sum)) ? response * sum / max(.001, weight) : 0;
}

// A small bilateral filter preserves edges and the thin rims of metallic
// surfaces. Broad reflection lobes benefit most from neighbouring rays.
float3 filteredReflection(int2 p, float4 n) {
    float4 sample = reflectionMap[p];
    float3 center = sample.rgb;
    bool centerValid = isfinite(dot(center, center));
    if ((frame.controls.y & Effect::filter) == 0 || n.w >= .65) return select(centerValid, max(0, center), 0.0);
    if (all(bool2(isfinite(sample.a), sample.a != 0)))
        return min(select(centerValid, max(0, center), 0.0) + mirrorBounce(p, sample.a), 8);
    if (n.w < .105) return select(centerValid, max(0, center), 0.0);
    float spread = smoothstep(.083,.26,n.w);
    float depth = depthMap[p];
    float3 total = 0;
    float weight = 0;
    [unroll] for (int y = -2; y <= 2; ++y) {
        [unroll] for (int x = -2; x <= 2; ++x) {
            if (x*x + y*y > 5) continue;
            int2 q = clamp(p + int2(x,y), 0, int2(frame.size.xy) - 1);
            float4 next = normalMap[q];
            float3 radiance = reflectionMap[q].rgb;
            if (!all(bool3(isfinite(dot(radiance, radiance)), radiance.x >= 0, isfinite(dot(next, next))))) continue;
            float w = saturate(dot(n.xyz, next.xyz));
            w *= w;
            w *= w;
            w *= w;
            float cost = .29 * (x*x+y*y) + 25*abs(n.w-next.w) + 9200*abs(depthMap[q]-depth);
            w = w*w*w*w * exp2(-cost);
            total += radiance * w;
            weight += w;
        }
    }
    float3 filtered = weight > 0 && isfinite(dot(total, total)) ? total / max(.01, weight) : 0;
    if (!centerValid || center.x < 0) return filtered;
    return lerp(center, filtered, .56 + .44*spread);
}

// Sun visibility is temporally accumulated and filtered in its own passes
// before lighting (ADR 0021). Negative values pack a shadow transition as -(2*k + vis).
float filteredSun(int2 p) {
    float s = shadowMap[p];
    float decoded = -s - 2.0 * floor(-s * 0.5);
    return select(isfinite(s), saturate(s < 0 ? decoded : s), 1.0);
}
