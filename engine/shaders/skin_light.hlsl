#include "indirect.hlsli"
#include "filter.hlsli"
#include "skin.hlsli"
[[vk::binding(40)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> skinDOut;
[[vk::binding(44)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> skinSharpOut;
struct SkinRect { uint4 bounds; };
[[vk::push_constant]] ConstantBuffer<SkinRect> skinRect;

// Ray-queried straight geometric chord through an opposing thin slab + exterior
// sun visibility. Smooth-normal opposition plus a short inward thickness probe
// restrict transmission strictly to genuine opposing sheets (ears, fingers) and
// eliminate tangent-chord stripes on curved ridges (nose bridge, nostril, lips).
float3 skinBacklight(float3 P, float3 Gp, float3 Up, float roughness, float f0,
                     float e_v, float ebar, bool isHead, uint2 pixel) {
    if (frame.sun.w <= 0 || (frame.controls.y & Effect::shadows) == 0) return 0;
    float3 sunDir = frame.sun.xyz;
    float3 delta = frame.skyLight.w * disk(sunDir, sample2D(pixel, 7));
    float3 L = normalize(sunDir + delta);
    float mu_p = -dot(Gp, L);
    if (mu_p <= 0.025) return 0;

    float3 scale = max(abs(P), abs(frame.eyeHours.xyz));
    float maxCoord = max(1.0, max(max(scale.x, scale.y), max(scale.z, length(P - frame.eyeHours.xyz))));
    float eps = 8.0 * 1.1920929e-7 * maxCoord;
    float tSkip = eps / mu_p;
    if (tSkip >= 0.00025) return 0;

    RayDesc chord;
    chord.Origin = P;
    chord.Direction = L;
    chord.TMin = tSkip;
    chord.TMax = 0.022;
#ifdef TATARA_HAIR
    Hit hit = trace(chord, RAY_FLAG_NONE, 0x01);
#else
    Hit hit = trace(chord, RAY_FLAG_NONE);
#endif
    if (!hit.found || hit.distance < 0.0002) return 0;

    Object obj = objects[hit.instance];
    uint first = obj.range.x + hit.primitive * 3u;
    Vertex a = vertices[indices[first]];
    Vertex b = vertices[indices[first + 1u]];
    Vertex c = vertices[indices[first + 2u]];
    uint expectedKind = isHead ? SurfaceKind::skinFine : SurfaceKind::skin;
    uint hitKind = materials[a.material].flags & MaterialFlag::kindMask;
    if (hitKind != expectedKind) return 0;

    float3 wa = mul(obj.transform, float4(a.position, 1)).xyz;
    float3 wb = mul(obj.transform, float4(b.position, 1)).xyz;
    float3 wc = mul(obj.transform, float4(c.position, 1)).xyz;
    float3 triN = cross(wb - wa, wc - wa);
    float3 bw = float3(1 - hit.bary.x - hit.bary.y, hit.bary.x, hit.bary.y);
    float3 nVert = a.normal * bw.x + b.normal * bw.y + c.normal * bw.z;
    float4 dummyT = float4(1, 0, 0, 1);
    transformBasis((float3x3)obj.transform, nVert, dummyT);
    float3 Uq = safeNormalize(nVert, -Up);
    float3 Gq = safeNormalize(triN, Uq);
    if (dot(Gq, Uq) < 0) Gq = -Gq;

    float mu_q = dot(Gq, L);
    if (mu_q <= 0.025) return 0;
    float opposed = smoothstep(isHead ? 0.55 : 0.25, isHead ? 0.90 : 0.75, -dot(Up, Uq));
    if (opposed <= 0.001) return 0;

    // Verify a genuinely thin opposing wall via a short inward normal probe.
    if (dot(Gp, Up) <= 0.0) return 0;
    RayDesc probe;
    probe.Origin = P;
    probe.Direction = -Up;
    probe.TMin = 0.00005;
    probe.TMax = isHead ? 0.004 : 0.020;
#ifdef TATARA_HAIR
    Hit hProbe = trace(probe, RAY_FLAG_NONE, 0x01);
#else
    Hit hProbe = trace(probe, RAY_FLAG_NONE);
#endif
    if (!hProbe.found || hProbe.instance != hit.instance) return 0;
    uint pFirst = obj.range.x + hProbe.primitive * 3u;
    Vertex pa = vertices[indices[pFirst]];
    Vertex pb = vertices[indices[pFirst + 1u]];
    Vertex pc = vertices[indices[pFirst + 2u]];
    if ((materials[pa.material].flags & MaterialFlag::kindMask) != expectedKind) return 0;
    float3 pbw = float3(1 - hProbe.bary.x - hProbe.bary.y, hProbe.bary.x, hProbe.bary.y);
    float3 pnVert = pa.normal * pbw.x + pb.normal * pbw.y + pc.normal * pbw.z;
    float4 pDummyT = float4(1, 0, 0, 1);
    transformBasis((float3x3)obj.transform, pnVert, pDummyT);
    float3 Uh = safeNormalize(pnVert, -Up);
    float shell = smoothstep(0.45, 0.85, -dot(Up, Uh)) *
                  (1.0 - smoothstep(isHead ? 0.003 : 0.017, isHead ? 0.004 : 0.020, hProbe.distance));
    if (shell <= 0.001) return 0;
    float g = smoothstep(0.025, 0.12, mu_p) * opposed * shell;

    // Exterior visibility along the exact same line starting cleanly past the exit surface.
    RayDesc ext;
    ext.Origin = P;
    ext.Direction = L;
    ext.TMin = hit.distance + eps / mu_q;
    ext.TMax = rayLimit;
    if (trace(ext, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH).found) return 0;

    // Planar-transport fit matched to Cycles Random Walk (g = 0.18).
    float3 R0 = float3(1.0, 0.472, 0.26) * (isHead ? 0.00104 : 0.00150);
    float3 x = hit.distance / R0;
    float fade = 1.0 - smoothstep(0.015, 0.022, hit.distance);
    float3 fa = isHead ? float3(0.39215, 0.72083, 0.88048) : float3(0.31953, 0.62870, 0.82467);
    float3 fb = isHead ? float3(-0.04809, 0.34692, 0.47546) : float3(-0.18533, 0.25915, 0.43100);
    float3 fc = isHead ? float3(0.72452, 0.47587, 0.40030) : float3(0.50382, 0.48114, 0.44177);
    float3 Tfit = fade * exp(-fa * x + fb * (1.0 - exp(-fc * x)));

    float e1q, e2q, eq, ebarq;
    skinDirAlbedo(mu_q, roughness, f0, e1q, e2q, eq, ebarq);
    float k_q = (1.0 - eq) / max(0.05, 1.0 - ebar);
    float w_sss = isHead ? 0.127 : 0.245;
    float3 sunC = frame.sunTint.rgb * frame.sun.w;
    return sunC * (g * mu_q * w_sss * (1.0 - e_v) * k_q / PI) * Tfit;
}

[numthreads(8, 8, 1)]
void skinLightCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = int2(skinRect.bounds.xy + id.xy);
    if (any(pixel >= int2(skinRect.bounds.zw))) return;
    int profile = surfaceProfile(motionMap[pixel].w);
    if (!isScatterProfile(profile)) return;
    float depth = depthMap[pixel];
    if (depth == 0) return;

    float2 uv = (pixel + .5) * frame.size.zw;
    float3 P = worldPoint(uv, depth);
    float3 V = normalize(frame.eyeHours.xyz - P);
    Surface s = loadSurface(pixel);
    float3 N = s.normal;
    float3 G = s.geoNormal;
    float r = s.roughness;
    float f0 = s.reflectance;

    if (isEyeGlobeProfile(profile)) {
        // Opaque globe (sclera + recessed iris): real lid/lash shadows, subtle sclera SSS
        // (gated strictly in Burley gather), and authored lower-iris corneal focus gain
        // on illuminated tissue only.
        float3 I = s.glow.a * indirectAt(pixel, P);
        float3 D = I;
        float3 S = 0;
        float nv = max(.001, dot(N, V));
        float3 Fv = fresnel(f0, nv);
        float irisGain = 1.0 + 0.39 * s.irisFocusMask;
        float alpha = max(.003, r * r);
        float a2 = alpha * alpha;

        float3 Lsun = frame.sun.xyz;
        float nlSun = saturate(dot(N, Lsun));
        if (frame.sun.w > 0 && nlSun > 0) {
            float vis = filteredSun(pixel);
            if (vis > 0) {
                float3 h = normalize(V + Lsun);
                float nh = saturate(dot(N, h));
                float q = nh * nh * (a2 - 1) + 1;
                float dist = a2 / (PI * q * q);
                float gVis = .5 / max(1e-5, nlSun * sqrt(nv * nv * (1 - a2) + a2) + nv * sqrt(nlSun * nlSun * (1 - a2) + a2));
                float3 Fh = fresnel(f0, dot(V, h));
                float3 Csun = frame.sunTint.rgb * (frame.sun.w * vis * nlSun);
                D += Csun * (irisGain * (1.0 - Fh) / PI);
                S += Csun * (Fh * dist * gVis);
            }
        }

        [loop] for (uint i = 0; i < 12; ++i) {
            if (frame.lights[i].w <= 0) break;
            float3 delta = frame.lights[i].xyz - P;
            float r2 = dot(delta, delta);
            float cutoff = saturate(1 - r2 * frame.lights[i].w);
            if (cutoff <= 0) continue;
            float dist = sqrt(max(r2, 1e-6));
            float3 L = delta / dist;
            float nl = saturate(dot(N, L));
            if (nl <= 0) continue;
            float3 h = normalize(V + L);
            float nh = saturate(dot(N, h));
            float q = nh * nh * (a2 - 1) + 1;
            float dTermGGX = a2 / (PI * q * q);
            float gVis = .5 / max(1e-5, nl * sqrt(nv * nv * (1 - a2) + a2) + nv * sqrt(nl * nl * (1 - a2) + a2));
            float3 Fh = fresnel(f0, dot(V, h));
            float3 Ci = frame.intensity[i].rgb * (cutoff * cutoff / (.16 + r2) * nl);
            float3 diff = Ci * ((1.0 - Fh) / PI);
            float3 spec = Ci * (Fh * dTermGGX * gVis);
            if (all(s.albedo * irisGain * diff + spec < .0004)) continue;
            float reach = localLightShadowReach(dist, frame.intensity[i].w);
            float visible = 1;
            if ((frame.controls.y & Effect::shadows) && reach > .002) {
                float3 origin = rayOrigin(P, N, V, .00005);
                float3 span = .4 * frame.intensity[i].w * disk(L, sample2D(pixel, 4 + i));
                if (occluded(origin, normalize(delta + span), reach)) visible -= .5;
                if (occluded(origin, normalize(delta - span), reach)) visible -= .5;
            }
            D += visible * irisGain * diff;
            S += visible * spec;
        }

        float broad = smoothstep(.32, .65, r);
        float smith = 1 - nv * log(1 + 1 / nv);
        float specInt = lerp(1, smith, r * r);
        float3 refl = filteredReflection(pixel, float4(N, r));
        if (!isFinite3(refl)) refl = 0;
        float3 Senv = Fv * refl * (1 - broad) + f0 * specInt * broad * I;
        skinDOut[pixel] = float4(clampHalfPos3(D), 1);
        skinSharpOut[pixel] = float4(clampHalfPos3(S + Senv + s.glow.rgb), 0);
        return;
    }

    bool isHead = profile == Profile::skinFine;

    float e1_v, e2_v, e_v, ebar;
    skinDirAlbedo(saturate(dot(N, V)), r, f0, e1_v, e2_v, e_v, ebar);

    // Demodulated diffuse irradiance (already divided by pi in indirectAt).
    float3 I = s.glow.a * indirectAt(pixel, P);
    float3 D = I;
    float3 S = 0;

    // Direct sun (filtered sun visibility shared with ordinary surfaces).
    float3 Lsun = frame.sun.xyz;
    float nlSun = saturate(dot(N, Lsun));
    if (frame.sun.w > 0 && nlSun > 0 && dot(G, Lsun) > 0) {
        float vis = filteredSun(pixel);
        if (vis > 0) {
            float3 Csun = frame.sunTint.rgb * (frame.sun.w * vis * nlSun);
            float e1l, e2l, el, ebarl;
            skinDirAlbedo(nlSun, r, f0, e1l, e2l, el, ebarl);
            D += Csun * ((1.0 - el) / max(0.05, 1.0 - ebar) / PI);
            S += Csun * skinDualGGX(N, V, Lsun, r, f0);
        }
    }

    // Shadowed local lights (split diffuse vs dual-lobe specular with one visibility query).
    [loop] for (uint i = 0; i < 12; ++i) {
        if (frame.lights[i].w <= 0) break;
        float3 delta = frame.lights[i].xyz - P;
        float r2 = dot(delta, delta);
        float cutoff = saturate(1 - r2 * frame.lights[i].w);
        if (cutoff <= 0) continue;
        float dist = sqrt(max(r2, 1e-6));
        float3 L = delta / dist;
        float nl = saturate(dot(N, L));
        if (nl <= 0 || dot(G, L) <= 0) continue;
        float atten = cutoff * cutoff / (.16 + r2);
        float3 Ci = frame.intensity[i].rgb * (atten * nl);
        float e1l, e2l, el, ebarl;
        skinDirAlbedo(nl, r, f0, e1l, e2l, el, ebarl);
        float3 dTerm = Ci * ((1.0 - el) / max(0.05, 1.0 - ebar) / PI);
        float3 sTerm = Ci * skinDualGGX(N, V, L, r, f0);
        if (all(s.albedo * dTerm + sTerm < .0004)) continue;
        float reach = localLightShadowReach(dist, frame.intensity[i].w);
        float visible = 1;
        if ((frame.controls.y & Effect::shadows) && reach > .002) {
            float3 origin = rayOrigin(P, G, V, .00022);
            float3 span = .4 * frame.intensity[i].w * disk(L, sample2D(pixel, 4 + i));
            if (occluded(origin, normalize(delta + span), reach)) visible -= .5;
            if (occluded(origin, normalize(delta - span), reach)) visible -= .5;
        }
        D += visible * dTerm;
        S += visible * sTerm;
    }

    // Environment specular: reuse filtered narrow reflection + broad indirect lobe.
    float rTrace = max(.26, r);
    float m = 1.0 - smoothstep(.32, .65, rTrace);
    float3 Lrefl = filteredReflection(pixel, float4(N, rTrace));
    if (!isFinite3(Lrefl)) Lrefl = 0;
    float3 Senv = 0.65 * e1_v * (m * Lrefl + (1.0 - m) * I) + 0.35 * e2_v * I;

    // Backlit thin-tissue transmission (ears, fingers).
    float3 B = skinBacklight(P, G, s.smoothNormal, r, f0, e_v, ebar, isHead, pixel);

    skinDOut[pixel] = float4(clampHalfPos3(D), 1);
    skinSharpOut[pixel] = float4(clampHalfPos3(S + Senv + B + s.glow.rgb), 0);
}
