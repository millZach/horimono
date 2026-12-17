#include "scene.hlsli"
[[vk::binding(12)]] Texture2D<float4> hdr;
[[vk::binding(20)]] Texture2D<float4> lastFrame;
[[vk::binding(21)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> resolvedOut;

float2 withinImage(float2 uv) {
    return clamp(uv, .5*frame.size.zw, 1-.5*frame.size.zw);
}

// A five-tap Catmull-Rom reconstruction avoids repeatedly blurring the
// moving history. Combine the two central weights on each axis in hardware
// and renormalize the cross after omitting the four small corner terms.
float3 historyColor(float2 uv) {
    float2 pixel = uv*frame.size.xy - .5;
    float2 f = frac(pixel);
    float2 left = -.5 * f * (1-f) * (1-f);
    float2 right = -.5 * f*f * (1-f);
    float2 middle = 1 - left - right;
    float2 shift = f*(.5 + f*(2 - 1.5*f)) / middle;
    float2 center = floor(pixel) + .5 + shift;
    float3 sum = lastFrame.SampleLevel(repeatSampler,withinImage(center*frame.size.zw),0).rgb
                 * middle.x * middle.y;
    [unroll] for (int i = 0; i < 2; ++i) {
        float2 side = i == 0 ? left : right;
        float2 d = (i == 0 ? -1 : 2) - shift;
        float2 x = (center + float2(d.x,0))*frame.size.zw;
        float2 y = (center + float2(0,d.y))*frame.size.zw;
        sum += lastFrame.SampleLevel(repeatSampler,withinImage(x),0).rgb * side.x * middle.y;
        sum += lastFrame.SampleLevel(repeatSampler,withinImage(y),0).rgb * side.y * middle.x;
    }
    return sum / (1 - (1-middle.x)*(1-middle.y));
}

// Reproject the history in unjittered pixel space. The history alpha holds
// view depth, allowing disocclusions to start fresh even on a moving mesh.
[numthreads(8, 8, 1)]
void temporalCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    float4 current = hdr[pixel];
    if (frame.controls.z != 0) {
        resolvedOut[pixel] = current;
        return;
    }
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
    float4 history = lastFrame.SampleLevel(repeatSampler, withinImage(prevUV), 0);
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
    float3 prior = clamp(travel > .035 ? historyColor(prevUV) : history.rgb, low, high);
    float weight = max(1.0 / (frame.controls.x + 1), lerp(.042, .19, moving));
    float tolerance = .025 * max(1, motion.z);
    if (travel > .035 && abs(history.w - motion.z) > tolerance) {
        // Bilinear depth straddles silhouettes. Only treat the surface as
        // newly revealed if none of the four underlying samples match.
        float4 depths = lastFrame.GatherAlpha(repeatSampler,withinImage(prevUV));
        weight = any(abs(depths - motion.z) <= tolerance) ? .42 : 1;
        // Newly exposed pixels have no temporal coverage. Reconstruct
        // their unjittered location from this frame instead.
        float2 centered = withinImage(uv + frame.jitter.xy);
        current.rgb = lerp(current.rgb,hdr.SampleLevel(repeatSampler,centered,0).rgb,.8);
    }
    weight = max(weight, frame.jitter.z);
    // Reflected objects can move independently of the reflecting surface.
    // Trust shiny surfaces less during travel to avoid dragging their image.
    if (polished) weight = max(weight, moving * .29);
    resolvedOut[pixel] = float4(lerp(prior, current.rgb, weight), current.a);
}
