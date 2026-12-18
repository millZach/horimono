#include "ray.hlsli"
[[vk::binding(14)]] [[vk::image_format("r32f")]] RWTexture2D<float> shadowOut;

struct Reference {
    uint samples;
    uint seed;
    uint first;
    uint count;
};
[[vk::push_constant]] ConstantBuffer<Reference> ref;

uint4 pcg4d(uint4 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    v ^= v >> 16u;
    v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z;
    return v;
}

// Many-ray stratified sun visibility for offline converged reference captures.
// Never dispatched during normal rendering.
[numthreads(8, 8, 1)]
void shadowRefCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float depth = depthMap[pixel];
    float shadow = 1;
    if (depth > 0) {
        float3 p = worldPoint((pixel + .5) * frame.size.zw, depth);
        float3 l = frame.sun.xyz;
        float3 rawN = normalMap[pixel].xyz;
        float len2 = dot(rawN, rawN);
        float3 n = len2 > 1e-12 ? rawN * rsqrt(len2) : float3(0, 1, 0);
        if (opticsMap[pixel].y > 0 && dot(n, l) < 0) n = -n;
        float3 v = normalize(frame.eyeHours.xyz - p);
        uint total = max(1u, ref.samples);
        uint grid = max(1u, uint(floor(sqrt(float(total)) + .5)));
        bool square = grid * grid == total;
        uint4 baseHash = pcg4d(uint4(uint(pixel.x), uint(pixel.y), frame.controls.x, ref.seed + 1u));
        float2 shift = float2(baseHash.x >> 8u, baseHash.y >> 8u) * (1.0 / 16777216.0);
        float sum = 0;
        [loop] for (uint i = 0; i < ref.count; ++i) {
            uint idx = ref.first + i;
            float2 uv;
            if (square) {
                uint4 h = pcg4d(uint4(uint(pixel.x), uint(pixel.y), idx + frame.controls.x * 4099u, ref.seed + 1u));
                float2 jitter = float2(h.x >> 8u, h.y >> 8u) * (1.0 / 16777216.0);
                uv = (float2(idx % grid, idx / grid) + jitter) / float(grid);
            } else {
                uv = frac(shift + (float(idx) + .5) * float2(.7548776662, .5698402910));
            }
            float3 delta = frame.skyLight.w * disk(l, uv);
            sum += visibility(p, n, normalize(l + delta), v);
        }
        shadow = sum / float(total);
        if (ref.first > 0) shadow += shadowOut[pixel];
    }
    shadowOut[pixel] = shadow;
}
