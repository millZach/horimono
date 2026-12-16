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
