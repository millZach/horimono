#include "scene.hlsli"
[[vk::binding(12)]] Texture2D<float4> hdr;
[[vk::binding(20)]] Texture2D<float4> lastFrame;
[[vk::binding(21)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> resolvedOut;

// Reproject the history in unjittered pixel space. The history alpha holds
// view depth, allowing disocclusions to start fresh even on a moving mesh.
[numthreads(8, 8, 1)]
void temporalCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float4 current = hdr[pixel];
    float3 motion = motionMap[pixel].xyz;
    float2 uv = (pixel + .5) * frame.size.zw;
    if (current.a == 0) {
        float3 direction = worldPoint(uv, 1) - frame.eyeHours.xyz;
        float4 prev = mul(frame.previousVP, float4(direction, 0));
        motion.xy = .5 * prev.xy / max(.001, prev.w) + .5 - (uv - frame.jitter.xy);
    }
    // On a polished plane, the reflected point lies the hit distance
    // farther along the eye ray. Follow that virtual image through a pan.
    float roughness = normalMap[pixel].w;
    float hit = reflectionMap[pixel].a;
    bool polished = hit > 0 && roughness < .105;
    if (polished) {
        float3 p = worldPoint(uv,depthMap[pixel]);
        float3 virtualPoint = p + hit * normalize(p - frame.eyeHours.xyz);
        float4 prev = mul(frame.previousVP, float4(virtualPoint,1));
        motion.xy = .5 * prev.xy / max(.001, prev.w) + .5 - (uv - frame.jitter.xy);
    }
    float2 prevUV = uv + motion.xy;
    if ((frame.controls.y & 8) == 0 || frame.controls.w == 0 || any(prevUV <= 0) || any(prevUV >= 1)) {
        resolvedOut[pixel] = current;
        return;
    }

    float travel = length(motion.xy * frame.size.xy);
    float4 history = lastFrame.SampleLevel(repeatSampler, clamp(prevUV, .5*frame.size.zw, 1-.5*frame.size.zw), 0);
    float3 low = current.rgb, high = current.rgb;
    float3 mean = 0, squares = 0;
    [unroll] for (int y = -1; y <= 1; ++y) {
        [unroll] for (int x = -1; x <= 1; ++x) {
            int2 q = clamp(pixel + int2(x,y), 0, int2(frame.size.xy) - 1);
            float3 sampleColor = hdr[q].rgb;
            low = min(low, sampleColor);
            high = max(high, sampleColor);
            mean += sampleColor;
            squares += sampleColor * sampleColor;
        }
    }
    mean /= 9;
    float3 sigma = sqrt(max(0, squares / 9 - mean * mean));
    float moving = saturate(travel * 2);
    float3 radius = lerp(3.0, 1.4, moving) * sigma;
    float3 margin = (mean + .04) * lerp(.21, .02, moving);
    low = max(low, mean - radius) - margin;
    high = min(high, mean + radius) + margin;
    float3 prior = clamp(history.rgb, low, high);
    float weight = max(1.0 / (frame.controls.x + 1), lerp(.042, .19, moving));
    if (travel > .035 && abs(history.w - motion.z) > .025 * max(1, motion.z)) weight = 1;
    // Reflected objects can move independently of the reflecting surface.
    // Trust shiny surfaces less during travel to avoid dragging their image.
    if (polished) weight = max(weight, moving * .29);
    resolvedOut[pixel] = float4(lerp(prior, current.rgb, weight), current.a);
}
