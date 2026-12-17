#include "scene.hlsli"
[[vk::binding(27)]] Texture2D<float4> picture;

// Four cubic taps per axis. Interpolate the finished display colours, not
// bright HDR samples that could bleed through a dark silhouette.
float4 cubic(float f) {
    float f2 = f*f, f3 = f2*f;
    return float4(-.5*f + f2 - .5*f3, 1 - 2.5*f2 + 1.5*f3,
                  .5*f + 2*f2 - 1.5*f3, -.5*f2 + .5*f3);
}

float4 scalePS(float4 position : SV_Position) : SV_Target {
    float2 source = position.xy * frame.outputSize.zw * frame.size.xy - .5;
    int2 base = int2(floor(source));
    float4 wx = cubic(frac(source.x)), wy = cubic(frac(source.y));
    float3 color = 0, low = 1, high = 0;
    [unroll] for (int y = 0; y < 4; ++y) {
        float3 row = 0;
        [unroll] for (int x = 0; x < 4; ++x) {
            int2 p = clamp(base + int2(x,y) - 1, 0, int2(frame.size.xy)-1);
            float3 c = picture[p].rgb;
            row += c * wx[x];
            if (x > 0 && x < 3 && y > 0 && y < 3) {
                low = min(low, c);
                high = max(high, c);
            }
        }
        color += row * wy[y];
    }
    // Suppress ringing without blurring narrow edges.
    return float4(clamp(color, low, high), 1);
}
