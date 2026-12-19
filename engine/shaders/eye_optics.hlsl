#include "indirect.hlsli"
[[vk::binding(12)]] Texture2D<float4> hdrMap;

struct Draw { uint index; };
[[vk::push_constant]] ConstantBuffer<Draw> draw;

struct EyeVaryings {
    float4 position : SV_Position;
    float3 worldPos : WORLDPOS;
    float3 normal : NORMAL;
    nointerpolation uint material : MATERIAL;
};

EyeVaryings eyeVS(uint id : SV_VertexID) {
    Vertex v = vertices[id];
    Object obj = objects[draw.index];
    float4 world = mul(obj.transform, float4(v.position, 1));
    EyeVaryings o;
    o.position = mul(frame.vp, world);
    o.worldPos = world.xyz;
    float3 n = v.normal;
    float4 t = v.tangent;
    transformBasis((float3x3)obj.transform, n, t);
    o.normal = safeNormalize(n);
    o.material = v.material;
    return o;
}

float fresnelDielectric(float cosThetaI, float ior) {
    float ci = saturate(cosThetaI);
    float sin2T = (1.0 - ci * ci) / (ior * ior);
    if (sin2T >= 1.0) return 1.0;
    float ct = sqrt(max(0.0, 1.0 - sin2T));
    float rs = (ci - ior * ct) / max(1e-6, ci + ior * ct);
    float rp = (ior * ci - ct) / max(1e-6, ior * ci + ct);
    return 0.5 * (rs * rs + rp * rp);
}

// Tokuyoshi-style 2x2 covariance-filtered anisotropic GGX specular for sharp curved
// clear interfaces (cornea / tear meniscus) with finite light angular radius.
float eyeFilteredGGX(float3 N, float3 T, float3 B, float3 V, float3 L,
                     float3 dndx, float3 dndy, float3 dVdx, float3 dVdy,
                     float3 dLdx, float3 dLdy, float roughness, float angularRadius,
                     float ior, float fresnelGain) {
    float nv = max(1e-4, dot(N, V));
    float nl = dot(N, L);
    if (nl <= 0.0) return 0.0;
    float3 hVec = V + L;
    float hLen2 = dot(hVec, hVec);
    if (hLen2 < 1e-8) return 0.0;
    float invHLen = rsqrt(hLen2);
    float3 H = hVec * invHLen;
    float nh = dot(N, H);
    if (nh <= 1e-4) return 0.0;

    // Project pixel-step half-vector slope derivatives onto tangent plane (T, B) of N.
    float3 dVLdx = dVdx + dLdx;
    float3 dVLdy = dVdy + dLdy;
    float3 dHdx = (dVLdx - H * dot(H, dVLdx)) * invHLen;
    float3 dHdy = (dVLdy - H * dot(H, dVLdy)) * invHLen;
    float2 jx = float2(dot(dHdx - dndx * nh, T), dot(dHdx - dndx * nh, B)) / max(0.15, nh);
    float2 jy = float2(dot(dHdy - dndy * nh, T), dot(dHdy - dndy * nh, B)) / max(0.15, nh);

    float alpha = max(0.0008, roughness * roughness);
    float a2 = alpha * alpha;
    // Pixel filter variance sigmaPx^2 = 0.25 plus finite-disc light angular variance.
    float lightVar = (angularRadius * angularRadius) * (1.0 / 16.0);
    float s00 = a2 + 2.0 * (0.25 * (jx.x * jx.x + jy.x * jy.x) + lightVar);
    float s11 = a2 + 2.0 * (0.25 * (jx.y * jx.y + jy.y * jy.y) + lightVar);
    float s01 = 2.0 * (0.25 * (jx.x * jx.y + jy.x * jy.y));
    float det = max(1e-12, s00 * s11 - s01 * s01);

    float2 m = float2(dot(H, T), dot(H, B)) / max(0.15, nh);
    float quad = (s11 * m.x * m.x - 2.0 * s01 * m.x * m.y + s00 * m.y * m.y) / det;
    float D = 1.0 / (PI * sqrt(det) * (1.0 + quad) * (1.0 + quad));

    float aEff = sqrt(sqrt(det));
    float aEff2 = aEff * aEff;
    float gVis = 0.5 / max(1e-5, nl * sqrt(nv * nv * (1.0 - aEff2) + aEff2) +
                                 nv * sqrt(nl * nl * (1.0 - aEff2) + aEff2));
    float Fh = saturate(fresnelGain * fresnelDielectric(dot(V, H), ior));
    return Fh * D * gVis * nl;
}

float3 shadeEyeReflectedHit(Hit hit, float3 origin, float3 dir, uint2 pixel) {
    float t = hit.distance;
    float3 pHit = origin + t * dir;
    float3 prevDelta;
#ifdef TATARA_HAIR
    Surface s = hitSurface(hit.instance, hit.primitive, hit.bary, footprint(t, 0.004), dir, prevDelta, hit.geometry);
    float3 toward = s.normal;
    if (s.transmission > 0 && dot(toward, frame.sun.xyz) < 0) toward = -toward;
    bool hitHairProxy = hit.instance == HAIR_PROXY_INSTANCE_ID;
    bool useHairDom = hitHairProxy && hairDomActive();
    float sunBias = (hitHairProxy && !useHairDom) ? 0.012 : (hitHairProxy ? .00025 : .00125);
    float sun = visibility(pHit, toward, frame.sun.xyz, -dir, sunBias, useHairDom ? 0x01 : 0x03);
    if (useHairDom) sun *= sampleHairDomFull(pHit, 0.0004).x;
    bool skinned = isHitCharacter(hit.instance);
    float3 diffuse = 0;
    if (frame.controls.y & Effect::indirect) {
        float4 measured = previousLight(pHit + prevDelta, s.normal, skinned, isEyeGlobeProfile(s.profile));
        if (measured.a != 0) diffuse = measured.rgb;
        else diffuse = traceIndirect(pixel, pHit, s.normal, -dir, hitHairProxy ? .00025 : .00125, hitHairProxy ? 0x01 : 0x03);
    }
#else
    Surface s = hitSurface(hit.instance, hit.primitive, hit.bary, footprint(t, 0.004), dir, prevDelta);
    float3 toward = s.normal;
    if (s.transmission > 0 && dot(toward, frame.sun.xyz) < 0) toward = -toward;
    float sun = visibility(pHit, toward, frame.sun.xyz, -dir);
    bool skinned = isCharacterHistory(objects[hit.instance]);
    float3 diffuse = 0;
    if (frame.controls.y & Effect::indirect) {
        float4 measured = previousLight(pHit + prevDelta, s.normal, skinned, isEyeGlobeProfile(s.profile));
        if (measured.a != 0) diffuse = measured.rgb;
        else diffuse = traceIndirect(pixel, pHit, s.normal, -dir);
    }
#endif
    float3 color = frame.sunTint.rgb * frame.sun.w * sun * directResponse(s, -dir, frame.sun.xyz)
                 + s.glow.rgb + s.albedo * s.emission + indirectDiffuse(s, diffuse, -dir);
    return aerial(min(color, 12.0), dir, t);
}

struct EyeOut {
    float4 trans : SV_Target0; // O: premultiplied transmitted refracted iris + coverage
    float4 glint : SV_Target1; // G: premultiplied sharp reflection + Tokuyoshi direct catchlight
};

[earlydepthstencil]
EyeOut eyePS(EyeVaryings v) {
    // Compute all screen derivatives before any divergent control flow.
    float3 dpdx = ddx(v.worldPos);
    float3 dpdy = ddy(v.worldPos);
    float3 dndxRaw = ddx(v.normal);
    float3 dndyRaw = ddy(v.normal);

    int2 pixel = int2(v.position.xy);
    Material mat = materials[v.material];
    uint kind = mat.flags & MaterialFlag::kindMask;
    bool isCornea = kind == SurfaceKind::eyeCornea;

    float3 P = v.worldPos;
    float3 toEye = frame.eyeHours.xyz - P;
    float distEye = max(1e-4, length(toEye));
    float3 V = toEye / distEye;
    float3 N = safeNormalize(v.normal);
    if (dot(N, V) < 0) {
        N = -N;
        dndxRaw = -dndxRaw;
        dndyRaw = -dndyRaw;
    }

    // Evaluate sharp reflection and catchlight at the unjittered pixel center so TAA
    // jitter never moves the pinpoint solar highlight.
    float2 shift = frame.jitter.xy * frame.size.xy;
    float3 Pc = P + dpdx * shift.x + dpdy * shift.y;
    float3 Nc = safeNormalize(N + dndxRaw * shift.x + dndyRaw * shift.y, N);
    if (dot(Nc, V) < 0.02) Nc = N;
    float3 toEyeC = frame.eyeHours.xyz - Pc;
    float distEyeC = max(1e-4, length(toEyeC));
    float3 Vc = toEyeC / distEyeC;

    float3 up = abs(Nc.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0);
    float3 Tc = normalize(cross(up, Nc));
    float3 Bc = cross(Nc, Tc);
    float3 dndx = dndxRaw - Nc * dot(Nc, dndxRaw);
    float3 dndy = dndyRaw - Nc * dot(Nc, dndyRaw);
    float3 dVdx = -(dpdx - Vc * dot(dpdx, Vc)) / distEyeC;
    float3 dVdy = -(dpdy - Vc * dot(dpdy, Vc)) / distEyeC;

    float ior = mat.scatterScale;     // 1.376 cornea, 1.334 meniscus
    float fGain = mat.reflectance;    // 1.43 cornea, 1.24 meniscus
    float Fv = saturate(fGain * fresnelDielectric(dot(N, V), ior));
    float Fvc = saturate(fGain * fresnelDielectric(dot(Nc, Vc), ior));

    // 1. Corneal short-range Snell refraction into opaque recessed iris/sclera.
    float3 refrColor = 0;
    float kRefr = 0;
    if (isCornea && mat.aux > 0) {
        float distFade = smoothstep(2.2, 1.4, distEye);
        if (distFade > 0.01) {
            float3 Tdir = refract(-V, N, 1.0 / ior);
            if (dot(Tdir, Tdir) > 1e-6) {
                Tdir = normalize(Tdir);
                RayDesc rRay;
                rRay.Origin = P;
                rRay.Direction = Tdir;
                rRay.TMin = 0.0;
                rRay.TMax = mat.aux; // 10 mm
#ifdef TATARA_HAIR
                Hit rHit = trace(rRay, RAY_FLAG_NONE, 0x01);
#else
                Hit rHit = trace(rRay, RAY_FLAG_NONE);
#endif
                if (rHit.found) {
                    Object obj = objects[rHit.instance];
                    uint first = obj.range.x + rHit.primitive * 3u;
                    Vertex a = vertices[indices[first]];
                    uint hKind = materials[a.material].flags & MaterialFlag::kindMask;
                    if (hKind == SurfaceKind::eyeGlobe) {
                        float3 Q = P + rHit.distance * Tdir;
                        float4 qClip = mul(frame.vp, float4(Q, 1));
                        bool reused = false;
                        if (qClip.w > 0.01) {
                            float2 qUv = 0.5 * qClip.xy / qClip.w + 0.5;
                            float2 qPx = qUv * frame.size.xy - 0.5;
                            int2 basePx = int2(floor(qPx));
                            float2 f = qPx - float2(basePx);
                            float3 sumC = 0;
                            float sumW = 0;
                            [unroll] for (int dy = 0; dy <= 1; ++dy) {
                                [unroll] for (int dx = 0; dx <= 1; ++dx) {
                                    int2 pq = basePx + int2(dx, dy);
                                    if (all(pq >= 0) && all(pq < int2(frame.size.xy))) {
                                        float qd = depthMap[pq];
                                        if (qd > 0 && isEyeGlobeProfile(surfaceProfile(motionMap[pq].w))) {
                                            float3 pScreen = worldPoint((pq + 0.5) * frame.size.zw, qd);
                                            if (length(pScreen - Q) < 0.0022) {
                                                float w = (dx == 0 ? 1.0 - f.x : f.x) * (dy == 0 ? 1.0 - f.y : f.y);
                                                float3 hc = hdrMap[pq].rgb;
                                                if (w > 0.0 && isFinite3(hc)) {
                                                    sumC += hc * w;
                                                    sumW += w;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if (sumW > 0.15) {
                                refrColor = sumC / sumW;
                                reused = true;
                            }
                        }
                        if (!reused) {
                            // Hidden iris point (45-70 deg grazing view): reconstruct exact triangle hit.
                            Vertex b = vertices[indices[first + 1u]];
                            Vertex c = vertices[indices[first + 2u]];
                            float3 bw = float3(1 - rHit.bary.x - rHit.bary.y, rHit.bary.x, rHit.bary.y);
                            float2 hitUv = a.uv * bw.x + b.uv * bw.y + c.uv * bw.z;
                            float3 prevDelta;
                            Surface hs = hitSurface(rHit.instance, rHit.primitive, rHit.bary,
                                                    footprint(rHit.distance, 0.003), Tdir, prevDelta);
                            float scM, focusM;
                            eyeGlobeMasks(hitUv, hs.geoNormal, hs.albedo, scM, focusM);
                            float sunVis = visibility(Q, hs.normal, frame.sun.xyz, -Tdir, 0.00005);
                            float3 inc = (frame.controls.y & Effect::indirect)
                                       ? traceIndirect(uint2(pixel), Q, hs.normal, -Tdir, 0.00010)
                                       : 0;
                            float directGain = 1.0 + 0.39 * focusM;
                            float3 savedAlbedo = hs.albedo;
                            hs.albedo *= directGain;
                            float3 directC = frame.sunTint.rgb * frame.sun.w * sunVis * brdf(hs, -Tdir, frame.sun.xyz)
                                           + localLights(Q, hs, -Tdir, uint2(pixel));
                            hs.albedo = savedAlbedo;
                            refrColor = directC + hs.glow.rgb + indirectDiffuse(hs, inc, -Tdir);
                        }
                        kRefr = distFade;
                    }
                }
            }
        }
    }

    // 2. One deterministic reflected ray (ungraded physical skyRadiance without sun disc on miss;
    // hit shading without recursion). Evaluated at the jittered pixel sample and routed through
    // TAA (O) so horizon lines and wet margins supersample cleanly over the 16-frame lattice.
    float3 reflColor = 0;
    if (frame.controls.y & Effect::reflections) {
        float3 R = reflect(-V, N);
        RayDesc envRay;
        envRay.Origin = P + N * 0.00005;
        envRay.Direction = R;
        envRay.TMin = 0.0;
        envRay.TMax = rayLimit;
        Hit eHit = trace(envRay, RAY_FLAG_NONE);
        if (!eHit.found) reflColor = skyRadiance(R);
        else reflColor = shadeEyeReflectedHit(eHit, envRay.Origin, R, uint2(pixel));
    }

    // 3. Tokuyoshi half-vector-filtered direct catchlights (sun + local lanterns),
    //    shadowed from the outer clear shell so eyelids/brows/eaves occlude naturally.
    float3 S = 0;
    float3 outerOrigin = Pc + (Nc + 0.35 * Vc) * 0.00008;
    if (frame.sun.w > 0 && dot(Nc, frame.sun.xyz) > 0) {
        float spec = eyeFilteredGGX(Nc, Tc, Bc, Vc, frame.sun.xyz, dndx, dndy, dVdx, dVdy,
                                    0, 0, mat.roughness, frame.skyLight.w, ior, fGain);
        if (spec > 1e-5) {
            float vis = (frame.controls.y & Effect::shadows) == 0 ? 1.0
                      : (occluded(outerOrigin, frame.sun.xyz, rayLimit) ? 0.0 : 1.0);
            S += frame.sunTint.rgb * (frame.sun.w * vis * spec);
        }
    }
    [loop] for (uint i = 0; i < 12; ++i) {
        if (frame.lights[i].w <= 0) break;
        float3 delta = frame.lights[i].xyz - Pc;
        float r2 = dot(delta, delta);
        float cutoff = saturate(1.0 - r2 * frame.lights[i].w);
        if (cutoff <= 0) continue;
        float dist = sqrt(max(r2, 1e-6));
        float3 L = delta / dist;
        if (dot(Nc, L) <= 0) continue;
        float3 dLdx = -(dpdx - L * dot(dpdx, L)) / dist;
        float3 dLdy = -(dpdy - L * dot(dpdy, L)) / dist;
        float angR = atan(max(0.01, frame.intensity[i].w) / dist);
        float spec = eyeFilteredGGX(Nc, Tc, Bc, Vc, L, dndx, dndy, dVdx, dVdy,
                                    dLdx, dLdy, mat.roughness, angR, ior, fGain);
        float3 unshadowed = frame.intensity[i].rgb * (cutoff * cutoff / (0.16 + r2) * spec);
        if (all(unshadowed < 0.0004)) continue;
        float reach = localLightShadowReach(dist, frame.intensity[i].w);
        float vis = 1.0;
        if ((frame.controls.y & Effect::shadows) && reach > 0.002)
            if (occluded(outerOrigin, L, reach)) vis = 0.0;
        S += vis * unshadowed;
    }

    EyeOut outVal;
    // Transmitted refracted iris + environment reflection go into TAA (O) for smooth subpixel
    // anti-aliasing of the horizon line and wet margin; Tokuyoshi-filtered direct catchlights (S)
    // stay unjittered outside TAA history in G and are added before bloom & display.
    float3 safeRefr = clampHalfPos3(refrColor);
    float3 safeRefl = clampHalfPos3(reflColor);
    outVal.trans = float4(clampHalfPos3((1.0 - Fv) * kRefr * safeRefr + Fv * safeRefl), saturate(Fv + (1.0 - Fv) * kRefr));
    outVal.glint = float4(clampHalfPos3(S), saturate(Fvc));
    return outVal;
}

struct ShortHairVaryings {
    float4 position : SV_Position;
    float3 worldPos : WORLDPOS;
    float3 normal : NORMAL;
    float4 tangent : TANGENT;
    float2 uv : TEXCOORD;
    float3 tint : COLOR;
    float2 flow : FLOW;
    nointerpolation uint material : MATERIAL;
};

ShortHairVaryings shortHairVS(uint id : SV_VertexID) {
    Vertex v = vertices[id];
    Object obj = objects[draw.index];
    float4 world = mul(obj.transform, float4(v.position, 1));
    ShortHairVaryings o;
    o.position = mul(frame.vp, world);
    o.worldPos = world.xyz;
    o.normal = v.normal;
    o.tangent = v.tangent;
    transformBasis((float3x3)obj.transform, o.normal, o.tangent);
    o.uv = v.uv;
    o.tint = unpackTint(v.tint);
    o.flow = unpackFlow(v.tint);
    o.material = v.material;
    return o;
}

EyeOut shortHairPS(ShortHairVaryings v, bool front : SV_IsFrontFace) {
    // Compute all screen derivatives before any divergent discard.
    float2 duvdx = ddx(v.uv);
    float2 duvdy = ddy(v.uv);
    Material mat = materials[v.material];
    float3 vNorm = safeNormalize(v.normal);
    float3 tProjPre = v.tangent.xyz - vNorm * dot(vNorm, v.tangent.xyz);
    float3 uPre = safeNormalize(tProjPre, safeNormalize(cross(abs(vNorm.y) < 0.99 ? float3(0, 1, 0) : float3(1, 0, 0), vNorm), float3(1, 0, 0)));
    float3 bPre = cross(vNorm, uPre) * (v.tangent.w < 0 ? -1.0 : 1.0);
    float2 fPre = (all(isfinite(v.flow)) && dot(v.flow, v.flow) > 1e-6) ? normalize(v.flow) : float2(0, -1);
    float3 tFlowPre = safeNormalize(fPre.x * uPre + fPre.y * bPre, uPre);
    float3 dTdx = ddx(tFlowPre);
    float3 dTdy = ddy(tFlowPre);
    float rawVar = (dot(dTdx, dTdx) + dot(dTdy, dTdy)) / 12.0;
    float hairVar = isfinite(rawVar) ? clamp(rawVar, 0.0, 0.01) : 0.0;

    float4 base = MAP(mat.albedoMap).SampleGrad(repeatSampler, v.uv, duvdx, duvdy);
    float a0 = MAP(mat.albedoMap).SampleLevel(repeatSampler, v.uv, 0).a * mat.opacity;
    float fw = max(fwidth(a0), 0.12);
    float aa0 = saturate((a0 - alphaCutoff) / fw + 0.5);
    uint tw, th;
    MAP(mat.albedoMap).GetDimensions(tw, th);
    float2 sdx = duvdx * float2(tw, th);
    float2 sdy = duvdy * float2(tw, th);
    float minDeriv2 = min(dot(sdx, sdx), dot(sdy, sdy));
    float lod = max(0.0, 0.5 * log2(max(1.0, minDeriv2)));
    float cov = lerp(aa0, saturate(base.a * mat.opacity), smoothstep(0.25, 1.25, lod));
    clip(cov - 0.004);

    float3 glow = 1;
    if (mat.emissiveMap != 0xffffffffu)
        glow = MAP(mat.emissiveMap).SampleGrad(repeatSampler, v.uv, duvdx, duvdy).rgb;
    Surface s = evaluate(mat, v.tint, v.normal, v.tangent, base.rgb,
        MAP(mat.normalMap).SampleGrad(repeatSampler, v.uv, duvdx, duvdy).rgb,
        MAP(mat.surfaceMap).SampleGrad(repeatSampler, v.uv, duvdx, duvdy).rgb, glow);
    float3 T, Nf;
    computeHairBasis(v.normal, v.tangent, s.normal, v.flow, T, Nf);
    if (mat.doubleSided && !front) Nf = -Nf;
    s.normal = Nf;
    s.hairTangent = T;
    s.hairVariance = hairVar;

    int2 pixel = int2(v.position.xy);
    float3 P = v.worldPos;
    float3 toEye = frame.eyeHours.xyz - P;
    float distEye = max(1e-4, length(toEye));
    float3 V = toEye / distEye;

    float sunVis = 1.0;
    if ((frame.controls.y & Effect::shadows) != 0 && frame.sun.w > 0) {
        float3 L = safeNormalize(frame.sun.xyz + frame.skyLight.w * disk(frame.sun.xyz, sample2D(uint2(pixel), 1)),
                                 frame.sun.xyz);
        float3 origin = P + (dot(Nf, L) >= 0.0 ? Nf : -Nf) * offsetFor(P, 0.00025);
        float rw = distEye / max(1.0, frame.projInfo.x);
#ifdef TATARA_HAIR
        float2 domUv;
        float domZ;
        bool useHairDom = inHairDomBox(P, domUv, domZ);
        sunVis = shadowTransmittanceDist(makeRay(origin, L, rayLimit), rw, frame.skyLight.w,
                                         useHairDom ? 0x01u : 0x03u).x;
        if (useHairDom) sunVis *= sampleHairDomFull(P + Nf * 0.0003, 0.0002).x;
#else
        sunVis = shadowTransmittanceDist(makeRay(origin, L, rayLimit), rw, frame.skyLight.w).x;
#endif
    }
    float3 indirect = 0;
    if ((frame.controls.y & Effect::indirect) != 0) {
        if (depthMap[pixel] > 0) indirect = indirectAt(pixel, P);
        else indirect = traceIndirect(uint2(pixel), P, Nf, V, 0.00025);
    }
    float3 color = illuminate(s, P, V, sunVis, indirect, uint2(pixel));
    color = aerial(clampHalfPos3(color), -V, distEye);
    EyeOut outVal;
    outVal.trans = float4(clampHalfPos3(color) * cov, cov);
    outVal.glint = float4(0, 0, 0, cov);
    return outVal;
}
