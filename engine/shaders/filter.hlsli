// A small bilateral filter preserves edges and the thin rims of metallic
// surfaces. Broad reflection lobes benefit most from neighbouring rays.
float3 filteredReflection(int2 p, float4 n) {
    float3 center = reflectionMap[p].rgb;
    if ((frame.controls.y & 8) == 0 || n.w >= .65 || n.w < .083) return center;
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
            total += reflectionMap[q].rgb * w;
            weight += w;
        }
    }
    return lerp(center,total/max(.01,weight),.56 + .44*spread);
}

// Stop the spatial kernel at silhouettes and changes of surface normal.
float ambientAt(int2 p) {
    if ((frame.controls.y & 8) == 0) return ambientMap[p];
    float3 n = normalMap[p].xyz;
    float depth = depthMap[p];
    float total = 0, weight = 0;
    [unroll] for (int y = -2; y <= 2; ++y) {
        [unroll] for (int x = -2; x <= 2; ++x) {
            if (x*x + y*y > 5) continue;
            int2 q = clamp(p + int2(x,y), 0, int2(frame.size.xy) - 1);
            float delta = abs(depthMap[q] - depth);
            float w = saturate(dot(n, normalMap[q].xyz));
            w = w*w*w*w * exp2(-.24 * (x*x + y*y) - delta * 7300);
            total += ambientMap[q] * w;
            weight += w;
        }
    }
    return total / max(.01, weight);
}
