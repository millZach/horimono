#include "scene.hlsli"
[[vk::binding(22)]] Texture2D<float4> resolved;
[[vk::binding(25)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> bloomOut;
[[vk::binding(TATARA_BINDING_EYE_EXPOSURE)]] StructuredBuffer<EyeExposure> eyeExposure;
#ifdef TATARA_COOKED
[[vk::binding(47)]] Texture2D<float4> opticsGlint;
#endif

float3 highlightColor(float3 c) {
    c = all(isfinite(c)) ? c : 0;
    if (frame.eyeParams1.x != 0.0)
        c = clamp(c, 0, maxHalf) * (eyeExposure[0].exposure / max(frame.jitter.w, 1e-6));
    c = clamp(c, 0, 8);
    // Use the brightest channel so an amber light keeps its colour.
    float peak = max(max(c.r,c.g),c.b);
    return c * smoothstep(.98,2.8,peak);
}

float3 highlights(int2 p) {
    return highlightColor(resolved[p].rgb);
}

#ifdef TATARA_COOKED
float3 highlightsWithGlint(int2 p) {
    float3 c = clampHalfPos3(resolved[p].rgb);
    if (inClearBounds(p)) {
        float3 g = opticsGlint[p].rgb;
        if (isFinite3(g)) c += max(0, g);
    }
    return highlightColor(c);
}
#endif

// Each group downsamples a tile, including a four-texel halo. The blur
// then needs no additional full-resolution texture reads.
groupshared float3 tile[16][16];

[numthreads(8, 8, 1)]
void bloomCS(uint3 id : SV_DispatchThreadID, uint3 local : SV_GroupThreadID) {
    int2 sizeMax = int2(frame.size.xy) - 1;
#ifdef TATARA_COOKED
    int2 groupStart = (int2(id.xy - local.xy) - 4) * 4;
    int2 groupEnd = groupStart + 64;
    bool groupHasGlint = frame.clearBounds.x < frame.clearBounds.z &&
                         groupEnd.x > int(frame.clearBounds.x) &&
                         groupEnd.y > int(frame.clearBounds.y) &&
                         groupStart.x < int(frame.clearBounds.z) &&
                         groupStart.y < int(frame.clearBounds.w);
    [branch] if (groupHasGlint) {
        [unroll] for (int j = 0; j <= 8; j += 8) {
            [unroll] for (int i = 0; i <= 8; i += 8) {
                int2 start = (int2(id.xy) + int2(i-4,j-4))*4;
                float3 value = 0;
                [unroll] for (int y = 0; y < 4; ++y)
                    [unroll] for (int x = 0; x < 4; ++x)
                        value += highlightsWithGlint(clamp(start+int2(x,y), 0, sizeMax));
                tile[local.y+j][local.x+i] = value / 16;
            }
        }
    } else
#endif
    {
        [unroll] for (int j = 0; j <= 8; j += 8) {
            [unroll] for (int i = 0; i <= 8; i += 8) {
                int2 start = (int2(id.xy) + int2(i-4,j-4))*4;
                float3 value = 0;
                [unroll] for (int y = 0; y < 4; ++y)
                    [unroll] for (int x = 0; x < 4; ++x)
                        value += highlights(clamp(start+int2(x,y), 0, sizeMax));
                tile[local.y+j][local.x+i] = value / 16;
            }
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
