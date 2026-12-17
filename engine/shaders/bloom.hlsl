#include "scene.hlsli"
[[vk::binding(22)]] Texture2D<float4> resolved;
[[vk::binding(25)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> bloomOut;

float3 highlights(int2 p) {
    float3 c = resolved[p].rgb;
    c = all(isfinite(c)) ? min(8, c) : 0;
    // Use the brightest channel so an amber light keeps its colour.
    float peak = max(max(c.r,c.g),c.b);
    return c * smoothstep(.98,2.8,peak);
}

// Each group downsamples a tile, including a four-texel halo. The blur
// then needs no additional full-resolution texture reads.
groupshared float3 tile[16][16];

[numthreads(8, 8, 1)]
void bloomCS(uint3 id : SV_DispatchThreadID, uint3 local : SV_GroupThreadID) {
    [unroll] for (int j = 0; j <= 8; j += 8) {
        [unroll] for (int i = 0; i <= 8; i += 8) {
            int2 start = (int2(id.xy) + int2(i-4,j-4))*4;
            float3 value = 0;
            [unroll] for (int y = 0; y < 4; ++y)
                [unroll] for (int x = 0; x < 4; ++x)
                    value += highlights(clamp(start+int2(x,y), 0, int2(frame.size.xy)-1));
            tile[local.y+j][local.x+i] = value / 16;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (any(id.xy*4 >= frame.size.xy)) return;
    float3 sum = 0;
    float total = 0;
    [unroll] for (int y = -4; y <= 4; ++y) {
        [unroll] for (int x = -4; x <= 4; ++x) {
            float weight = exp2(-.22 * (x*x+y*y));
            sum += tile[local.y+4+y][local.x+4+x] * weight;
            total += weight;
        }
    }
    bloomOut[id.xy] = float4(sum / total,1);
}
