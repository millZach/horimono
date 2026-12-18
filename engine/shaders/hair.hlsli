#pragma once
// Geometry-independent far-field hair BSDF (Marschner / Chiang absorption,
// d'Eon normalized longitudinal M, and analytic circular azimuthal N lobes).
// Takes only unit world tangent T (root to tip), outward view V, outward light L,
// and material parameters so both card shaders and future strand shaders share one model.

static const float HAIR_PI = 3.14159265;

struct HairParams {
    float3 albedo;       // linear RGB pigment color
    float roughness;     // linear ORM.g * material factor
    float alpha;         // cuticle tilt in radians (positive shifts R toward root, TT/TRT toward tip)
    float variance;      // extra longitudinal angular variance in rad^2 (0 if unavailable)
    float bm;            // longitudinal roughness
    float bn;            // azimuthal roughness
    float specGain;      // bundle visibility scale for R and TRT
    float forwardGain;   // bundle visibility scale for TT
};

struct HairLobes {
    float3 R;
    float3 TT;
    float3 TRT;
};

// Positive rational fit to scaled modified Bessel function I0e(x) = exp(-x) * I0(x), x >= 0.
// Relative error < 0.033% across [0, 1e5].
float hairI0e(float x) {
    float n = 1.0 + x * (0.388927 + x * (0.258326 + x * 0.171765));
    float d = 1.0 + x * (2.388927 + x * (2.601564 + x * (1.315278 + x * 1.079231)));
    return sqrt(n / d);
}

HairParams hairParamsFor(float3 albedo, float roughness, float ao, float variance, bool shortFiber) {
    HairParams p;
    p.albedo = albedo;
    p.roughness = roughness;
    p.variance = max(0.0, variance);
    float u = saturate((roughness - 0.36) / 0.44);
    if (shortFiber) {
        // Brows and lashes: broader lobes, restrained sheen so lids never pick up a bright stripe.
        p.bm = 0.16 + 0.06 * u;
        p.bn = 0.37 + 0.14 * u;
        p.alpha = 0.04363323; // 2.5 deg
        p.specGain = 0.16;
        p.forwardGain = 0.002;
    } else {
        // Scalp hair: tight longitudinal spread for crisp hair-width sunlit streaks on dark locks,
        // with warm forward-scattered rim confined to thin high-AO wisps.
        p.bm = 0.065 + 0.048 * u;
        p.bn = 0.22 + 0.20 * u;
        p.alpha = 0.06108652; // 3.5 deg
        p.specGain = 0.52;
        p.forwardGain = lerp(0.004, 0.025, smoothstep(0.90, 0.995, saturate(ao)));
    }
    return p;
}

float hairFresnel(float cosTheta) {
    // Dielectric keratin IOR = 1.55 -> F0 = ((0.55)/(2.55))^2 = 0.04652057.
    static const float f0 = 0.04652057;
    float k = 1.0 - saturate(cosTheta);
    float k2 = k * k;
    return f0 + (1.0 - f0) * (k2 * k2 * k);
}

float hairLongitudinal(float si, float ci, float so, float co, float sinD, float cosD, float v) {
    float sp = so * cosD - co * sinD;
    float cp = abs(co * cosD + so * sinD);
    float a = ci * cp / v;
    float dci = ci - cp;
    float dsi = si + sp;
    float expo = -0.5 * (dci * dci + dsi * dsi) / v;
    float norm = v * max(1e-6, 1.0 - exp(-2.0 / v));
    return hairI0e(a) * exp(expo) / norm;
}

float hairVonMises(float k, float cosDelta) {
    return exp(k * (cosDelta - 1.0)) / (2.0 * HAIR_PI * hairI0e(k));
}

HairLobes hairLobes(float3 T, float3 V, float3 L, HairParams p) {
    HairLobes outL = (HairLobes)0;
    float si = clamp(dot(T, L), -1.0, 1.0);
    float so = clamp(dot(T, V), -1.0, 1.0);
    float ci = sqrt(max(0.0, 1.0 - si * si));
    float co = sqrt(max(0.0, 1.0 - so * so));
    float cico = ci * co;
    if (cico < 1e-6) return outL;

    float lv = dot(L, V);
    float c = clamp((lv - si * so) / cico, -1.0, 1.0);
    float ch = sqrt(saturate(0.5 * (1.0 + c)));

    // Chiang longitudinal variance v0 and azimuthal logistic scale s.
    float bm = p.bm;
    float bn = p.bn;
    float bm2 = bm * bm;
    float v0 = 0.726 * bm + 0.812 * bm2;
    v0 *= v0;
    float vR = max(1e-4, v0 + p.variance);
    float vTT = max(1e-4, 0.25 * v0 + p.variance);
    float vTRT = max(1e-4, 4.0 * v0 + p.variance);

    float s = 0.62665707 * (0.265 * bn + 1.194 * bn * bn); // sqrt(pi / 8)
    float P = 5.969 + bn * (-0.215 + bn * (2.532 + bn * (-10.73 + bn * (5.574 + 0.245 * bn))));
    float3 x = log(clamp(p.albedo, 1e-4, 1.0)) / P;
    float3 sigmaA = x * x;

    // Longitudinal M lobes using double-angle rotations for (-2, +1, +4) * alpha.
    float s1, c1;
    sincos(p.alpha, s1, c1);
    float s2 = 2.0 * s1 * c1;
    float c2 = c1 * c1 - s1 * s1;
    float s4 = 2.0 * s2 * c2;
    float c4 = c2 * c2 - s2 * s2;

    float mR = hairLongitudinal(si, ci, so, co, -s2, c2, vR);
    float mTT = hairLongitudinal(si, ci, so, co, s1, c1, vTT);
    float mTRT = hairLongitudinal(si, ci, so, co, s4, c4, vTRT);

    // Azimuthal N and single-fiber attenuation A (eta = 1.55).
    static const float eta = 1.55;
    float ct = sqrt(max(1e-4, 1.0 - (so / eta) * (so / eta)));
    float invEtaPrime = co / (eta * ct);

    float fR = hairFresnel(sqrt(saturate(0.5 * (1.0 + lv))));
    float fr0 = hairFresnel(co);
    float3 tr0 = exp(-2.0 * sigmaA / ct);
    float3 aTT = (1.0 - fr0) * (1.0 - fr0) * tr0;

    static const float h2 = 0.86602540; // sqrt(3) / 2
    float fr2 = hairFresnel(co * 0.5);
    float3 tr2 = exp(-2.0 * sigmaA * sqrt(max(0.0, 1.0 - (h2 * invEtaPrime) * (h2 * invEtaPrime))) / ct);
    float3 aTRT = (1.0 - fr2) * (1.0 - fr2) * fr2 * (tr2 * tr2);

    float w = (HAIR_PI * HAIR_PI / 3.0) * (s * s);
    float b = 1.0 - co;
    float k1 = 1.0 / (1.0 / 3.65 + w + 0.85 * b);
    float k2 = 1.0 / (1.0 / 17.0 + w + 1.60 * b * b * b);

    outL.R = mR * (fR * 0.25 * ch);
    outL.TT = mTT * aTT * hairVonMises(k1, -c);
    outL.TRT = mTRT * (0.70 * aTRT) * hairVonMises(k2, c);
    return outL;
}

float3 hairDirect(float3 T, float3 V, float3 L, HairParams p) {
    if (!all(isfinite(T)) || !all(isfinite(V)) || !all(isfinite(L))) return 0;
    float si = clamp(dot(T, L), -1.0, 1.0);
    float so = clamp(dot(T, V), -1.0, 1.0);
    float cico = sqrt(max(0.0, 1.0 - si * si)) * sqrt(max(0.0, 1.0 - so * so));
    if (cico < 1e-6) return 0;
    HairLobes lobes = hairLobes(T, V, L, p);
    float3 res = cico * (p.specGain * (lobes.R + lobes.TRT) + p.forwardGain * lobes.TT);
    return all(isfinite(res)) ? clamp(res, 0.0, 65504.0) : 0;
}

// Broad multiple-scattering indirect response from cosine-weighted incidentOverPi (E/pi).
// No constant ambient term: an unlit closed box returns exact zero.
float3 hairIndirect(float3 T, float3 V, float3 incidentOverPi, float ao, HairParams p) {
    if (!all(isfinite(T)) || !all(isfinite(V)) || !all(isfinite(incidentOverPi))) return 0;
    float so = clamp(dot(T, V), -1.0, 1.0);
    float co = sqrt(max(0.0, 1.0 - so * so));
    float u = saturate((p.roughness - 0.36) / 0.44);
    float sheenEnv = lerp(0.28, 0.14, u);
    static const float maxF = 2.5 * 0.04652057;
    float fEnv = sheenEnv * min(hairFresnel(co), maxF) * (0.4 + 0.6 * co);
    float3 res = max(0.0, incidentOverPi) * saturate(ao) * (p.albedo + (1.0 - p.albedo) * fEnv);
    return all(isfinite(res)) ? clamp(res, 0.0, 65504.0) : 0;
}
