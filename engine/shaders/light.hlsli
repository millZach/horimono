#include "scene.hlsli"

float3 fresnel(float3 f0, float cosine) {
    float k = 1 - saturate(cosine);
    return f0 + (1 - f0) * k * k * k * k * k;
}

// Cook-Torrance with GGX distribution and height-correlated Smith visibility.
float3 brdf(Surface s, float3 v, float3 l) {
    float3 n = s.normal, h = normalize(v + l);
    float nv = max(.001, dot(n, v)), nl = saturate(dot(n, l));
    float nh = saturate(dot(n, h));
    float alpha = max(.003, s.roughness * s.roughness);
    float a2 = alpha * alpha;
    float q = nh * nh * (a2 - 1) + 1;
    float distribution = a2 / (PI * q * q);
    float visibility = .5 / max(1e-5, nl * sqrt(nv * nv * (1 - a2) + a2)
                                    + nv * sqrt(nl * nl * (1 - a2) + a2));
    float3 F = fresnel(lerp(.04, s.albedo, s.metallic), dot(v, h));
    return ((1 - F) * s.albedo * (1 - s.metallic) / PI + F * distribution * visibility) * nl;
}

float twilight() {
    return 1 - smoothstep(.0, 1.1, abs(abs(frame.eyeHours.w - 12) - 6));
}

float3 sky(float3 ray) {
    float day = frame.sunTint.w;
    float alignment = saturate(dot(ray, frame.sun.xyz));
    float3 zenith = lerp(float3(.007, .021, .063), float3(.065, .26, .66), day);
    float3 horizon = lerp(float3(.13, .22, .4), float3(1.02, 1.46, 2.04), day);
    horizon = lerp(horizon, float3(1.55, .41, .155) * (.4 + alignment), twilight());
    float3 color = lerp(horizon, zenith, pow(saturate(ray.y + .01), .43));
    color += frame.sunTint.rgb * frame.sun.w *
             (.16 * pow(alignment, 14) + .8 * pow(alignment, 512) + 16 * smoothstep(.99994, .99999, alignment));
    return color;
}

float3 localLights(float3 p, Surface s, float3 v) {
    float3 sum = 0;
    [loop] for (uint i = 0; i < 8; ++i) {
        if (frame.lights[i].w <= 0) break;
        float3 delta = frame.lights[i].xyz - p;
        float r2 = dot(delta, delta);
        float cutoff = saturate(1 - r2 * frame.lights[i].w);
        if (cutoff > 0) {
            float3 l = delta * rsqrt(max(r2, 1e-6));
            sum += frame.intensity[i].rgb * (cutoff * cutoff / (.16 + r2)) * brdf(s, v, l);
        }
    }
    return sum;
}

float3 illuminate(Surface s, float3 p, float3 v, float shadow, float ambient) {
    float day = frame.sunTint.w;
    float3 direct = frame.sunTint.rgb * frame.sun.w * shadow * brdf(s, v, frame.sun.xyz);
    float up = saturate(.5 + .5 * s.normal.y);
    float3 irradiance = lerp(float3(.089, .149, .282), float3(.38, .55, .83), day);
    float3 bounce = lerp(float3(.071, .078, .106), float3(.31, .24, .15), day);
    float3 indirect = lerp(bounce, irradiance, up) * s.albedo * (1 - s.metallic) * ambient;
    if ((frame.controls.y & 2) == 0) indirect = 0;
    float3 emission = s.albedo * s.emission * (1 - day);
    float3 local = day < .99 ? localLights(p, s, v) : 0;
    return direct + indirect + emission + local;
}

float3 haze(float3 color, float3 d, float distance) {
    float density = lerp(.006, .0038, frame.sunTint.w);
    float amount = 1 - exp(-density * max(0, distance - 14));
    return lerp(color, sky(normalize(float3(d.x, .19, d.z))) * .7, amount);
}
