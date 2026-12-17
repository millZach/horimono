#include "indirect.hlsli"
#include "filter.hlsli"
#include "skin.hlsli"
[[vk::binding(40)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> skinDOut;
[[vk::binding(44)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> skinSharpOut;

// Ray-queried straight geometric chord through the posed actor + exterior sun visibility.
// Returns backlit transmission radiance (linear HDR before aerial) for thin ears/fingers,
// and exact zero for thick or exterior-occluded regions such as cheeks.
float3 skinBacklight(float3 P, float3 Gp, float3 albedo, float roughness, float f0,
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
    Hit hit = trace(chord, RAY_FLAG_NONE);
    if (!hit.found || hit.distance < 0.0002) return 0;

    Object obj = objects[hit.instance];
    if (obj.range.w == 0xffffffffu) return 0; // Must belong to a skinned character mesh.
    uint first = obj.range.x + hit.primitive * 3u;
    Vertex a = vertices[indices[first]];
    Vertex b = vertices[indices[first + 1u]];
    Vertex c = vertices[indices[first + 2u]];
    uint hitKind = materials[a.material].flags & MaterialFlag::kindMask;
    if (hitKind != SurfaceKind::skinFine && hitKind != SurfaceKind::skin) return 0;

    float3 wa = mul(obj.transform, float4(a.position, 1)).xyz;
    float3 wb = mul(obj.transform, float4(b.position, 1)).xyz;
    float3 wc = mul(obj.transform, float4(c.position, 1)).xyz;
    float3 triN = cross(wb - wa, wc - wa);
    float3 bw = float3(1 - hit.bary.x - hit.bary.y, hit.bary.x, hit.bary.y);
    float3 nVert = a.normal * bw.x + b.normal * bw.y + c.normal * bw.z;
    float4 dummyT = float4(1, 0, 0, 1);
    transformBasis((float3x3)obj.transform, nVert, dummyT);
    float3 Gq = dot(triN, triN) > 1e-16 ? normalize(triN) : normalize(nVert);
    if (dot(Gq, nVert) < 0) Gq = -Gq;

    float mu_q = dot(Gq, L);
    if (mu_q <= 0.025) return 0;
    float g = smoothstep(0.025, 0.12, mu_p) * (1.0 - smoothstep(0.5, 0.9, dot(Gp, Gq)));
    if (g <= 0.001) return 0;

    // Exterior visibility along the exact same line starting cleanly past the exit surface.
    RayDesc ext;
    ext.Origin = P;
    ext.Direction = L;
    ext.TMin = hit.distance + eps / mu_q;
    ext.TMax = rayLimit;
    if (trace(ext, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH).found) return 0;

    // Planar-transport fit matched to Cycles Random Walk (g = 0.18).
    float3 R0 = float3(1.0, 0.472, 0.26) * (isHead ? 0.00135 : 0.00150);
    float3 x = hit.distance / R0;
    float fade = 1.0 - smoothstep(0.015, 0.022, hit.distance);
    float3 fa = isHead ? float3(0.39215, 0.72083, 0.88048) : float3(0.31953, 0.62870, 0.82467);
    float3 fb = isHead ? float3(-0.04809, 0.34692, 0.47546) : float3(-0.18533, 0.25915, 0.43100);
    float3 fc = isHead ? float3(0.72452, 0.47587, 0.40030) : float3(0.50382, 0.48114, 0.44177);
    float3 Tfit = fade * exp(-fa * x + fb * (1.0 - exp(-fc * x)));

    // Gently preserve local pigment variation (freckles/creases) without tinting the transport fit.
    float3 Aref = isHead ? float3(0.5210, 0.2623, 0.1529) : float3(0.5906, 0.3278, 0.1912);
    float3 modA = clamp(albedo / Aref, 0.65, 1.35);

    float e1q, e2q, eq, ebarq;
    skinDirAlbedo(mu_q, roughness, f0, e1q, e2q, eq, ebarq);
    float k_q = (1.0 - eq) / max(0.05, 1.0 - ebar);
    float w_sss = isHead ? 0.35 : 0.38;
    float3 sunC = frame.sunTint.rgb * frame.sun.w;
    return sunC * (g * mu_q * w_sss * (1.0 - e_v) * k_q / PI) * (Tfit * modA);
}

[numthreads(8, 8, 1)]
void skinLightCS(uint3 id : SV_DispatchThreadID) {
    int2 pixel = id.xy;
    if (any(pixel >= frame.size.xy)) return;
    int profile = surfaceProfile(motionMap[pixel].w);
    if (!isSkinProfile(profile)) return;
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
        float reach = dist - frame.intensity[i].w;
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
    float3 Senv = 0.65 * e1_v * (m * Lrefl + (1.0 - m) * I) + 0.35 * e2_v * I;

    // Backlit thin-tissue transmission (ears, fingers).
    float3 B = skinBacklight(P, G, s.albedo, r, f0, e_v, ebar, isHead, pixel);

    skinDOut[pixel] = float4(D, 1);
    skinSharpOut[pixel] = float4(S + Senv + B + s.glow.rgb, 0);
}
