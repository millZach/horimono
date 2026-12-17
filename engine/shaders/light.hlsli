#include "ray.hlsli"
#include "hair.hlsli"

float3 fresnel(float3 f0, float cosine) {
    float k = 1 - saturate(cosine);
    return f0 + (1 - f0) * k * k * k * k * k;
}

// Cook-Torrance with GGX distribution and height-correlated Smith visibility.
float3 brdf(Surface s, float3 v, float3 l) {
    float3 n = s.normal, h = safeNormalize(v + l, n);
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

// The application's sky model supplies SkyData, sky(), skyRadiance() and haze().
#include <sky_data.h>
[[vk::binding(30)]] ConstantBuffer<SkyData> skyData;
#include <sky.hlsli>

[[vk::binding(38)]] StructuredBuffer<float2> airStops;

// The ordered stops are authored as metres and a linear colour fraction.
// Hold the end values outside the table, including single-stop scenes.
float3 aerial(float3 color, float3 direction, float distance) {
    if (frame.air.w == 0) return haze(color, direction, distance);
    float2 previous = airStops[0];
    [loop] for (uint i = 1; i < uint(frame.air.w); ++i) {
        float2 next = airStops[i];
        if (distance <= next.x) {
            float t = saturate((distance - previous.x) / (next.x - previous.x));
            return lerp(color, frame.air.rgb, lerp(previous.y, next.y, t));
        }
        previous = next;
    }
    return lerp(color, frame.air.rgb, previous.y);
}

float3 directResponse(Surface s, float3 v, float3 l) {
#ifdef TATARA_COOKED
    if (isHairProfile(s.profile)) {
        HairParams hp = hairParamsFor(s.albedo, s.roughness, s.glow.a, s.hairVariance, s.profile == Profile::hairShort);
        return hairDirect(s.hairTangent, v, l, hp);
    }
#endif
    return brdf(s, v, l);
}

float3 localLights(float3 p, Surface s, float3 v, uint2 pixel) {
    float3 sum = 0;
#ifdef TATARA_COOKED
    bool isHair = isHairProfile(s.profile);
#endif
    [loop] for (uint i = 0; i < 12; ++i) {
        if (frame.lights[i].w <= 0) break;
        float3 delta = frame.lights[i].xyz - p;
        float r2 = dot(delta, delta);
        float cutoff = saturate(1 - r2 * frame.lights[i].w);
        if (cutoff > 0) {
            float distance = sqrt(max(r2, 1e-6));
            float3 l = delta / distance;
#ifdef TATARA_COOKED
            if (!isHair && dot(s.normal, l) < 0 && s.transmission == 0) continue;
#else
            if (dot(s.normal,l) < 0 && s.transmission == 0) continue;
#endif
            // Bound the visible contribution before either shadow query.
            // Testing after the BRDF protects small, bright specular glints.
            float3 unshadowed = frame.intensity[i].rgb * (cutoff * cutoff / (.16 + r2)) * directResponse(s, v, l);
            if (all(unshadowed < .0004)) continue;
            // Stop at the emitter's surface. Its housing and any geometry
            // between the emitter and this point remain shadow casters.
            float reach = distance - frame.intensity[i].w;
            float visible = 1;
            if ((frame.controls.y & Effect::shadows) && reach > .002) {
                float3 n = dot(s.normal,l) < 0 ? -s.normal : s.normal;
                float3 span = .4 * frame.intensity[i].w * disk(l, sample2D(pixel, 4+i));
#ifdef TATARA_COOKED
                float3 origin = isHair ? p + n * offsetFor(p, .00025) : rayOrigin(p, n, v);
#else
                float3 origin = rayOrigin(p, n, v);
#endif
                if (occluded(origin, safeNormalize(delta + span, l), reach)) visible -= .5;
                if (occluded(origin, safeNormalize(delta - span, l), reach)) visible -= .5;
            }
            sum += visible * unshadowed;
        }
    }
    return sum;
}

float3 indirectDiffuse(Surface s, float3 incident, float3 v) {
#ifdef TATARA_COOKED
    if (isHairProfile(s.profile)) {
        HairParams hp = hairParamsFor(s.albedo, s.roughness, s.glow.a, s.hairVariance, s.profile == Profile::hairShort);
        return hairIndirect(s.hairTangent, v, incident, s.glow.a, hp);
    }
#endif
    // The broad specular lobe shares the diffuse sample when the narrow
    // reflection pass fades out. For GGX at unit roughness the hemisphere
    // integral of the Smith term is 1 - N.V * log(1 + 1 / N.V).
    float nv = max(.001, dot(s.normal, v));
    float broad = smoothstep(.32, .65, s.roughness);
    float smith = 1 - nv * log(1 + 1 / nv);
    float spec = lerp(1, smith, s.roughness * s.roughness);
    float3 f0 = lerp(s.reflectance, s.albedo, s.metallic);
    float3 base = s.albedo * (1 - s.metallic) * (1 - s.transmission);
    float3 color = incident * (base * (1 - spec * s.reflectance) + f0 * spec * broad);
#ifdef TATARA_COOKED
    color *= s.glow.a;
#endif
    return color;
}

float3 illuminate(Surface s, float3 p, float3 v, float shadow, float3 incident, uint2 pixel) {
    float3 direct = frame.sunTint.rgb * frame.sun.w * shadow * directResponse(s, v, frame.sun.xyz);
#ifdef TATARA_COOKED
    direct += s.glow.rgb;
#endif
    return direct + indirectDiffuse(s, incident, v) + s.albedo * s.emission + localLights(p, s, v, pixel);
}
