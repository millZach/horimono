#include "ray.hlsli"
[[vk::binding(35)]] Texture2D<float4> previousIndirect;
[[vk::binding(36)]] Texture2D<float4> bounceMap;
[[vk::binding(37)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> indirectOut;

// History is incident radiance at half resolution. A separate depth test
// on each bilinear tap keeps the far side of a moving edge out of the sum.
float3 accumulate(int2 cell, int2 pixel, float3 value, bool eyeGlobe, out uint age) {
    age = 0;
    if (frame.controls.w == 0 || (frame.controls.y & Effect::filter) == 0) return value;
    float3 motion = motionMap[pixel].xyz;
    if (!all(isfinite(motion))) return value;
    uint2 dimensions;
    previousIndirect.GetDimensions(dimensions.x, dimensions.y);
    float2 uv = (cell + .5) / ceil(frame.size.xy * .5) + motion.xy;
    // A small rotating sub-texel offset widens the temporal footprint.
    // Its zero-mean cycle shares samples on flat surfaces, never across depth steps.
    float2 phase = float2(frame.controls.x & 1, (frame.controls.x >> 1) & 1) - .5;
    float2 previous = uv * float2(dimensions) - .5 + phase * .42;
    if (!all(isfinite(previous))) return value;
    int2 corner = int2(floor(previous));
    float2 f = frac(previous);
    float3 total = 0;
    float weight = 0;
    float ages = 0;
    float tolerance = eyeGlobe ? max(.008, .016 * abs(motion.z)) : max(.025, .025 * abs(motion.z));
    [unroll] for (int y = 0; y <= 1; ++y) {
        [unroll] for (int x = 0; x <= 1; ++x) {
            int2 q = corner + int2(x,y);
            bool inBounds = !any(q < 0) && !any(q >= int2(dimensions));
            float4 old = previousIndirect[clamp(q, 0, int2(dimensions)-1)];
            float w = (x ? f.x : 1-f.x) * (y ? f.y : 1-f.y);
            uint bits = f32tof16(old.w);
#ifdef TATARA_COOKED
            // Negative (skinned) half-depths store eye-globe membership in bit 3 so
            // recessed iris history never mixes with eyelid/cheek history.
            bool oldSkinned = (bits & 0x8000u) != 0;
            bool oldGlobe = oldSkinned && ((bits & 8u) != 0);
            float z = oldSkinned ? f16tof32((bits & ~15u) | 8u) : f16tof32((bits & ~7u) | 4u);
            bool ok = all(bool4(inBounds, isfinite(dot(old, old)), old.w != 0,
                                all(bool3(isfinite(z), oldGlobe == eyeGlobe, abs(z - motion.z) <= tolerance))));
#else
            float z = f16tof32((bits & ~7u) | 4u);
            bool ok = all(bool4(inBounds, isfinite(dot(old, old)), old.w != 0,
                                all(bool2(isfinite(z), abs(z - motion.z) <= tolerance))));
#endif
            float wOk = select(ok, w, 0.0);
            total += select(ok, old.rgb, 0.0) * wOk;
            ages += select(ok, (bits & 7u) * w, 0.0);
            weight += wOk;
        }
    }
    if (weight < .1 || !all(isfinite(total))) return value;
    float travel = length(motion.xy * frame.size.xy);
    // A newly exposed wall has one sample no matter how long the game
    // has run. Average its first frames before trusting its history.
    age = min(7u, 1u + uint(round(ages / weight)));
    float blend = max(frame.jitter.z, .035 + .065 * saturate(travel*.25));
    if (age < 7) blend = max(blend, 1.0 / (age+1));
    float3 blended = lerp(total / weight, value, blend);
    return all(isfinite(blended)) ? blended : value;
}

// Denoise before updating history, so a newly revealed surface already
// has a neighbourhood of samples in its first frame. The four-cell border
// extends the kernel over an eight-pixel radius at half resolution.
struct Tap {
    float4 light;
    float3 normal, position;
#ifdef TATARA_COOKED
    bool eyeGlobe;
#endif
};
groupshared Tap tile[16][16];

float3 reconstruct(uint2 coord, Tap center, out bool valid) {
    float3 sum = 0;
    float weight = 0;
    float tolerance = .008 + abs(center.light.w) * .004;
#ifdef TATARA_COOKED
    if (center.eyeGlobe) tolerance = .0006 + abs(center.light.w) * .002;
#endif
    [unroll] for (int y = -4; y <= 4; y += 2) {
        [unroll] for (int x = -4; x <= 4; x += 2) {
            Tap sample = tile[coord.y + y][coord.x + x];
            float align = saturate(dot(center.normal, sample.normal));
            float plane = dot(sample.position - center.position, center.normal) / tolerance;
            float w = align * align;
            w = w * w * w * w * exp2(-.04 * (x*x + y*y) - plane * plane);
#ifdef TATARA_COOKED
            bool ok = all(bool2(center.light.w * sample.light.w > 0, center.eyeGlobe == sample.eyeGlobe));
#else
            bool ok = center.light.w * sample.light.w > 0;
#endif
            w = select(ok, w, 0.0);
            sum += sample.light.rgb * w;
            weight += w;
        }
    }
    valid = weight > 0 && all(isfinite(sum));
    return valid ? sum / max(.001, weight) : 0;
}

[numthreads(8,8,1)]
void reconstructCS(uint3 id : SV_DispatchThreadID, uint3 thread : SV_GroupThreadID) {
    int2 limit = (int2(frame.size.xy) - 1) / 2;
#ifdef TATARA_COOKED
    int2 grpMin = (int2(id.xy - thread.xy) - 4) * 2 - 12;
    int2 grpMax = grpMin + 58;
    bool grpNearEye = frame.clearBounds.x < frame.clearBounds.z &&
                      grpMax.x >= int(frame.clearBounds.x) && grpMax.y >= int(frame.clearBounds.y) &&
                      grpMin.x < int(frame.clearBounds.z) && grpMin.y < int(frame.clearBounds.w);
#endif
    [unroll] for (int i = 0; i < 4; ++i) {
        int2 offset = int2(i & 1, i >> 1) * 8;
        int2 cell = clamp(int2(id.xy) + offset - 4, 0, limit);
        int2 pixel = indirectPixel(cell);
        Tap tap;
        tap.light = bounceMap[cell];
        tap.normal = normalMap[pixel].xyz;
        tap.position = tap.light.w == 0 ? 0 : worldPoint((pixel + .5) * frame.size.zw, depthMap[pixel]);
#ifdef TATARA_COOKED
        tap.eyeGlobe = grpNearEye && isEyeGlobeProfile(surfaceProfile(motionMap[pixel].w));
#endif
        if (!all(bool3(isfinite(dot(tap.light, tap.light)), isfinite(dot(tap.normal, tap.normal)),
                       isfinite(dot(tap.position, tap.position))))) {
            tap.light = 0;
            tap.normal = 0;
            tap.position = 0;
        }
        tile[thread.y + offset.y][thread.x + offset.x] = tap;
    }
    GroupMemoryBarrierWithGroupSync();
    if (any(id.xy > uint2(limit))) return;
    uint2 coord = thread.xy + 4;
    Tap center = tile[coord.y][coord.x];
    float4 result = center.light;
    if (result.w != 0 && (frame.controls.y & Effect::filter)) {
        bool valid;
        float3 light = reconstruct(coord, center, valid);
        if (valid) {
            uint age;
#ifdef TATARA_COOKED
            bool globe = center.eyeGlobe;
#else
            bool globe = false;
#endif
            float3 accumulated = accumulate(id.xy, indirectPixel(id.xy), light, globe, age);
            // Three low bits in the half-depth hold age. On negative (skinned) depths,
            // bit 3 stores eye-globe membership while static world keeps all 7 fraction bits.
            float clampedZ = clamp(result.w, -maxHalf, maxHalf);
            uint packed = f32tof16(clampedZ);
            float outZ;
#ifdef TATARA_COOKED
            if (packed & 0x8000u)
                outZ = f16tof32((packed & ~15u) | (globe ? 8u : 0u) | age);
            else
                outZ = f16tof32((packed & ~7u) | age);
#else
            outZ = f16tof32((packed & ~7u) | age);
#endif
            result = float4(clamp(accumulated, 0, maxHalf), outZ);
        } else {
            result = 0;
        }
    } else if (result.w != 0) {
        result = float4(clamp(result.rgb, 0, maxHalf), clamp(result.w, -maxHalf, maxHalf));
    }
    indirectOut[id.xy] = all(isfinite(result)) ? result : 0;
}
