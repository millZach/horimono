#include "scene.hlsli"

float3 fresnel(float3 f0, float cosine) {
    float k = 1 - saturate(cosine);
    return f0 + (1 - f0) * k * k * k * k * k;
}

// Cook-Torrance with GGX distribution and height-correlated Smith visibility.
float3 brdf(Surface s, float3 v, float3 l) {
    float3 n = s.normal, h = normalize(v + l);
    // Thin, double-sided surfaces transmit a diffuse fraction into the
    // opposite hemisphere. Opaque surfaces have zero transmission.
    if (s.transmission > 0 && dot(n,v) < 0) n = -n;
    if (dot(n,l) < 0)
        return s.albedo * s.transmission * saturate(-dot(n,l)) / PI;
    float nv = max(.001, dot(n, v)), nl = saturate(dot(n, l));
    float nh = saturate(dot(n, h));
    float alpha = max(.003, s.roughness * s.roughness);
    float a2 = alpha * alpha;
    float q = nh * nh * (a2 - 1) + 1;
    float distribution = a2 / (PI * q * q);
    float visibility = .5 / max(1e-5, nl * sqrt(nv * nv * (1 - a2) + a2)
                                    + nv * sqrt(nl * nl * (1 - a2) + a2));
    float3 F = fresnel(lerp(s.reflectance, s.albedo, s.metallic), dot(v, h));
    float3 diffuse = (1-F) * s.albedo * (1-s.metallic) * (1-s.transmission) / PI;
    return (diffuse + F * distribution * visibility) * nl;
}

#include "sky.hlsli"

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
    return lerp(color, atmosphere(normalize(float3(d.x, .16, d.z))) * .69, amount);
}
