// Strand hair solver & follower expansion benchmark shaders (C1 hybrid XPBD + DFTL).
// Cooperative 1-thread-per-vertex groupshared layout (zero local array spills).
// Compiled with DXC: -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout -T cs_6_6 -O3 -Ges -WX

struct GuideStrand {
    uint firstPoint;
    uint pointCount;
    uint clumpId;
    uint flags;
    uint4 neighbors;
};

struct GuidePoint {
    float3 restPosition;
    float invMass;
    float3 restBend;
    float restLength;
    float4 restFrame;
    float globalOmega;
    float bendCompliance;
    float inertiaScale;
    float radius;
};

struct RenderStrand {
    uint firstPoint;
    uint pointCount;
    uint g0, g1, g2;
    float w0, w1, w2;
    uint clumpId;
    uint flags;
    float rootRadius;
    float tipRadius;
    uint colorSeed;
    float roughnessShift;
    float cuticleTiltRad;
    uint padding;
};

struct RenderPoint {
    float3 restPosition;
    float arcS;
};

struct WorldCapsule {
    float3 a; float radiusA;
    float3 b; float radiusB;
    float3 prevA; float prevRadiusA;
    float3 prevB; float prevRadiusB;
    uint layers;
    float friction;
    uint2 padding;
};

struct SimParams {
    float4x4 rotCurrToPrev;    // Q = R_{n+1}^T * R_{n-1}
    float4x4 headCurrInv;      // Inverse of current head transform (for gravity / inertia)
    float4 headAccel;          // Local-space head linear/angular shock accel (xyz), dt (w)
    float4 headAngVel;         // Head angular velocity (xyz rad/s), substeps (w)
    float4 windAndGravity;     // Wind velocity in head-local space (xyz), gravity mag (w)
    float4 bindGravity;        // Bind-pose gravity in head-local space (xyz), damping zeta (w)
    uint guideCount;
    uint pointsPerGuide;       // 16 or 32 (divides 64 evenly)
    uint capsuleCount;
    uint strandCount;
    uint pointsPerStrand;
    uint enableVolume;
    float accelCap;
    float velCap;
};

[[vk::binding(0)]] ConstantBuffer<SimParams> params;
[[vk::binding(1)]] StructuredBuffer<GuideStrand> guides;
[[vk::binding(2)]] StructuredBuffer<GuidePoint> restPoints;
[[vk::binding(3)]] RWStructuredBuffer<float4> simPos;      // xyz = head-local pos, w = invMass
[[vk::binding(4)]] RWStructuredBuffer<float4> simVel;      // xyz = head-local vel, w = pad
[[vk::binding(5)]] StructuredBuffer<WorldCapsule> capsules; // Head-local collision capsules
[[vk::binding(6)]] StructuredBuffer<RenderStrand> renderStrands;
[[vk::binding(7)]] StructuredBuffer<RenderPoint> renderRestPoints;
[[vk::binding(8)]] RWStructuredBuffer<float4> renderPos;   // Output xyz = pos, w = radius
[[vk::binding(9)]] RWStructuredBuffer<float4> guideFrames; // Output per-point Bishop quat (xyzw)
[[vk::binding(10)]] StructuredBuffer<float4> prevSimPos;   // Immutable tick-start positions for race-free clump reads

// 7 KiB shared memory per 64-thread workgroup (4 strands of 16 pts, or 2 strands of 32 pts).
groupshared float4 sPos[64];   // xyz = predicted/current p, w = invMass
groupshared float4 sOld[64];   // xyz = substep start x, w = restLength
groupshared float4 sDLen[64];  // xyz = pure DFTL length correction, w = pad
groupshared float3 sBu[64];    // Bishop frame U
groupshared float3 sBv[64];    // Bishop frame V
groupshared float3 sBt[64];    // Bishop frame T

float3 clipVec(float3 v, float maxLen) {
    float l2 = dot(v, v);
    if (l2 > maxLen * maxLen) return v * (maxLen * rsqrt(l2));
    return v;
}

float3 quatRotate(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float3 quatInvRotate(float4 q, float3 v) {
    return quatRotate(float4(-q.xyz, q.w), v);
}

float4 quatFromBasis(float3 x, float3 y, float3 z) {
    float tr = x.x + y.y + z.z;
    float4 q;
    if (tr > 0.0) {
        float s = sqrt(tr + 1.0) * 2.0;
        q = float4((y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, 0.25 * s);
    } else if (x.x > y.y && x.x > z.z) {
        float s = sqrt(1.0 + x.x - y.y - z.z) * 2.0;
        q = float4(0.25 * s, (x.y + y.x) / s, (z.x + x.z) / s, (y.z - z.y) / s);
    } else if (y.y > z.z) {
        float s = sqrt(1.0 + y.y - x.x - z.z) * 2.0;
        q = float4((x.y + y.x) / s, 0.25 * s, (y.z + z.y) / s, (z.x - x.z) / s);
    } else {
        float s = sqrt(1.0 + z.z - x.x - y.y) * 2.0;
        q = float4((z.x + x.z) / s, (y.z + z.y) / s, 0.25 * s, (x.y - y.x) / s);
    }
    return normalize(q);
}

// Length-preserving separating-plane capsule projection for one edge (parent -> candidate).
float3 projectDirectionCapsule(float3 parentPos, float3 u, float segLen, WorldCapsule c, float margin) {
    float3 cand = parentPos + u * segLen;
    float3 ab = c.b - c.a;
    float len = length(ab);
    float3 center = c.a;
    float rad = c.radiusA;
    if (len > 1e-5) {
        float3 axis = ab / len;
        float k = clamp((c.radiusB - c.radiusA) / len, -0.95, 0.95);
        float3 ap = cand - c.a;
        float z = dot(ap, axis);
        float rho = length(ap - z * axis);
        float s = clamp(z + k * rho * rsqrt(max(1e-5, 1.0 - k * k)), 0.0, len);
        center = c.a + s * axis;
        rad = c.radiusA + k * s;
    }
    float3 y = cand - center;
    float dist = length(y);
    float target = rad + margin;
    if (dist >= target) return u;
    float3 n = dist > 1e-6 ? (y / dist) : float3(0, 1, 0);
    float bPlane = dot(n, center) + target;
    float req = clamp((bPlane - dot(n, parentPos)) / max(segLen, 1e-5), -0.999, 0.999);
    float nu = dot(n, u);
    if (nu >= req) return u;
    float3 tang = u - nu * n;
    float tLen = length(tang);
    if (tLen < 1e-6) {
        float3 ref = abs(n.y) < 0.9 ? float3(0, 1, 0) : float3(1, 0, 0);
        tang = normalize(cross(n, ref));
    } else {
        tang /= tLen;
    }
    return normalize(req * n + sqrt(max(0.0, 1.0 - req * req)) * tang);
}

[numthreads(64, 1, 1)]
void strandSolveCS(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    const uint n = params.pointsPerGuide; // 16 or 32
    const uint lid = gtid.x;
    const uint k = lid % n;
    const uint strandBaseL = lid - k;
    const uint gIdx = tid.x / n;
    const bool active = gIdx < params.guideCount;

    GuideStrand g = (GuideStrand)0;
    GuidePoint gp = (GuidePoint)0;
    uint globalPt = 0;
    float3 x = float3(0, 0, 0);
    float3 v = float3(0, 0, 0);
    float3 volA = float3(0, 0, 0);

    if (active) {
        g = guides[gIdx];
        globalPt = g.firstPoint + k;
        gp = restPoints[globalPt];
        x = prevSimPos[globalPt].xyz;
        v = simVel[globalPt].xyz;

        // Sparse 4-neighbor clump volume repulsion evaluated once per 60 Hz tick from immutable prevSimPos (zero data race).
        if (params.enableVolume != 0 && k > 0 && gp.invMass > 0.0) {
            uint nbrs[4] = { g.neighbors.x, g.neighbors.y, g.neighbors.z, g.neighbors.w };
            const float eta = 0.90;
            const float wv2 = (6.0 * 6.2831853) * (6.0 * 6.2831853);
            float3 sumA = float3(0, 0, 0);
            float cnt = 0.0;
            [unroll] for (uint ni = 0; ni < 4; ++ni) {
                uint nb = nbrs[ni];
                if (nb < params.guideCount) {
                    uint nbIdx = guides[nb].firstPoint + min(k, guides[nb].pointCount - 1);
                    float3 xj = prevSimPos[nbIdx].xyz;
                    float3 rj = restPoints[nbIdx].restPosition;
                    float dRest = length(gp.restPosition - rj);
                    float3 diff = x - xj;
                    float dNow = length(diff);
                    float pen = eta * dRest - dNow;
                    if (pen > 0.0 && dNow > 1e-5) sumA += (pen / dNow) * diff;
                    cnt += 1.0;
                }
            }
            if (cnt > 0.0) volA = (wv2 / cnt) * sumA;
        }
    }

    sOld[lid] = float4(x, gp.restLength);
    sPos[lid] = float4(x, gp.invMass);
    sDLen[lid] = float4(0, 0, 0, 0);

    uint substeps = max(1u, uint(params.headAngVel.w));
    float h = params.headAccel.w / float(substeps);
    float h2 = h * h;
    float3 gCurr = mul((float3x3)params.headCurrInv, float3(0, -params.windAndGravity.w, 0));
    float3 gDelta = gCurr - params.bindGravity.xyz;
    float zeta = params.bindGravity.w;
    float3x3 Q = (float3x3)params.rotCurrToPrev;
    float3 angVel = params.headAngVel.xyz;
    float3 windV = params.windAndGravity.xyz;

    for (uint sub = 0; sub < substeps; ++sub) {
        // 1. Parallel predict in attachment frame + gravity precompensation + XPBD global shape pull.
        if (active) {
            float3 p;
            if (k == 0 || gp.invMass <= 0.0) {
                p = gp.restPosition;
            } else {
                float3 centrip = cross(angVel, cross(angVel, x));
                float3 inertial = params.headAccel.xyz + centrip;
                float3 drag = 2.8 * (windV - v);
                float3 acc = clipVec(gDelta + drag + volA - gp.inertiaScale * inertial, params.accelCap);
                float damp = exp(-2.0 * zeta * gp.globalOmega * h);
                p = x + h * damp * mul(Q, v) + h2 * acc;
                float invPull = rcp(1.0 + h2 * gp.globalOmega * gp.globalOmega);
                p = gp.restPosition + (p - gp.restPosition) * invPull;
            }
            sOld[lid].xyz = x;
            sPos[lid] = float4(p, gp.invMass);
        }
        GroupMemoryBarrierWithGroupSync();

        // 2. Parallel-transported Bishop frames along predicted strand (1 thread per strand, in SMEM).
        if (active && k == 0) {
            float3 tPrev = normalize(sPos[strandBaseL + 1].xyz - sPos[strandBaseL].xyz + float3(0, -1e-6, 0));
            float3 ref0 = abs(tPrev.x) < 0.85 ? float3(1, 0, 0) : float3(0, 1, 0);
            float3 uPrev = normalize(cross(ref0, tPrev));
            sBu[strandBaseL] = uPrev;
            sBv[strandBaseL] = cross(tPrev, uPrev);
            sBt[strandBaseL] = tPrev;
            for (uint i = 1; i + 1 < n; ++i) {
                float3 ti = normalize(sPos[strandBaseL + i + 1].xyz - sPos[strandBaseL + i].xyz + float3(0, -1e-6, 0));
                float3 axis = cross(tPrev, ti);
                float sinA = length(axis);
                float cosA = clamp(dot(tPrev, ti), -1.0, 1.0);
                float3 ui = uPrev;
                if (sinA > 1e-5) {
                    float3 ax = axis / sinA;
                    ui = ui * cosA + cross(ax, ui) * sinA + ax * (dot(ax, ui) * (1.0 - cosA));
                }
                ui = normalize(ui - ti * dot(ui, ti) + float3(1e-7, 0, 0));
                sBu[strandBaseL + i] = ui;
                sBv[strandBaseL + i] = cross(ti, ui);
                sBt[strandBaseL + i] = ti;
                tPrev = ti;
                uPrev = ui;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 3. Parallel 3-color XPBD signed rest-curvature constraints in SMEM.
        [unroll] for (uint color = 0; color < 3; ++color) {
            if (active && k >= 1 && k + 1 < n && ((k - 1) % 3) == color) {
                float l0 = max(sOld[lid - 1].w, 1e-4);
                float l1 = max(sOld[lid].w, 1e-4);
                float4 pm = sPos[lid - 1];
                float4 pc = sPos[lid];
                float4 pp = sPos[lid + 1];
                float3 targetDt = sBu[lid - 1] * gp.restBend.x + sBv[lid - 1] * gp.restBend.y + sBt[lid - 1] * gp.restBend.z;
                float3 C = (pp.xyz - pc.xyz) / l1 - (pc.xyz - pm.xyz) / l0 - targetDt;
                float j0 = 1.0 / l0;
                float j1 = -(1.0 / l0 + 1.0 / l1);
                float j2 = 1.0 / l1;
                float S = pm.w * j0 * j0 + pc.w * j1 * j1 + pp.w * j2 * j2;
                float denom = S + gp.bendCompliance / h2;
                if (denom > 1e-8) {
                    float3 dl = -C / denom;
                    sPos[lid - 1].xyz = pm.xyz + (pm.w * j0) * dl;
                    sPos[lid].xyz     = pc.xyz + (pc.w * j1) * dl;
                    sPos[lid + 1].xyz = pp.xyz + (pp.w * j2) * dl;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // 4. Root-to-tip DFTL inextensibility + length-preserving capsule contact + exact two-ended reach annulus.
        if (active && k == 0) {
            float3 parent = sPos[strandBaseL].xyz;
            sDLen[strandBaseL] = float4(0, 0, 0, 0);
            bool tipPinned = (sPos[strandBaseL + n - 1].w <= 0.0);
            float3 tipTarget = sPos[strandBaseL + n - 1].xyz;
            for (uint i = 1; i < n; ++i) {
                uint idx = strandBaseL + i;
                float segLen = max(sOld[idx - 1].w, 1e-4);
                if (tipPinned && i + 1 == n) {
                    sDLen[idx].xyz = float3(0, 0, 0);
                    sPos[idx].xyz = tipTarget;
                    parent = tipTarget;
                    continue;
                }
                float3 cand = sPos[idx].xyz;
                float3 diff = cand - parent;
                float d = length(diff);
                float3 u = d > 1e-6 ? (diff / d) : sBt[idx - 1];
                float3 ftlPos = parent + u * segLen;
                sDLen[idx].xyz = ftlPos - cand;
                for (uint ci = 0; ci < params.capsuleCount; ++ci) {
                    u = projectDirectionCapsule(parent, u, segLen, capsules[ci], 0.0025);
                }
                // Exact polygon-inequality reach annulus [remMin, remMax] for remaining edges i..n-1.
                if (tipPinned) {
                    float remMax = 0.0;
                    float remLongest = 0.0;
                    for (uint j = i; j + 1 < n; ++j) {
                        float ej = max(sOld[strandBaseL + j].w, 1e-4);
                        remMax += ej;
                        remLongest = max(remLongest, ej);
                    }
                    float remMin = max(0.0, 2.0 * remLongest - remMax);
                    float3 toTip = tipTarget - parent;
                    float distTip = length(toTip);
                    if (distTip > 1e-5) {
                        float3 dirTip = toTip / distTip;
                        float invDen = rcp(max(2.0 * distTip * segLen, 1e-6));
                        float cosLo = clamp((distTip * distTip + segLen * segLen - remMax * remMax) * invDen, -1.0, 1.0);
                        float cosHi = clamp((distTip * distTip + segLen * segLen - remMin * remMin) * invDen, -1.0, 1.0);
                        if (cosLo > cosHi) { float mid = 0.5 * (cosLo + cosHi); cosLo = cosHi = mid; }
                        float curDot = dot(u, dirTip);
                        float clampedDot = clamp(curDot, cosLo, cosHi);
                        if (abs(clampedDot - curDot) > 1e-6) {
                            float3 perp = u - curDot * dirTip;
                            float pLen = length(perp);
                            perp = pLen > 1e-6 ? (perp / pLen) : normalize(cross(dirTip, abs(dirTip.y) < 0.9 ? float3(0, 1, 0) : float3(1, 0, 0)));
                            u = normalize(clampedDot * dirTip + sqrt(max(0.0, 1.0 - clampedDot * clampedDot)) * perp);
                        }
                    }
                }
                parent = parent + u * segLen;
                sPos[idx].xyz = parent;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 5. Parallel DFTL velocity history correction (s_d = 0.8).
        if (active) {
            float3 xNew = sPos[lid].xyz;
            if (k == 0 || gp.invMass <= 0.0) {
                v = float3(0, 0, 0);
                x = (k == 0) ? gp.restPosition : xNew;
            } else {
                float3 dNext = (k + 1 < n) ? sDLen[lid + 1].xyz : float3(0, 0, 0);
                v = clipVec((xNew - x - 0.8 * dNext) / h, params.velCap);
                x = xNew;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Reconstruct final Bishop frames in SMEM and write back once per 60 Hz tick.
    if (active) sPos[lid].xyz = x;
    GroupMemoryBarrierWithGroupSync();
    if (active && k == 0) {
        float3 tPrev = normalize(sPos[strandBaseL + 1].xyz - sPos[strandBaseL].xyz + float3(0, -1e-6, 0));
        float3 ref0 = abs(tPrev.x) < 0.85 ? float3(1, 0, 0) : float3(0, 1, 0);
        float3 uPrev = normalize(cross(ref0, tPrev));
        for (uint i = 0; i < n; ++i) {
            float3 ti = (i + 1 < n)
                ? normalize(sPos[strandBaseL + i + 1].xyz - sPos[strandBaseL + i].xyz + float3(0, -1e-6, 0))
                : tPrev;
            float3 axis = cross(tPrev, ti);
            float sinA = length(axis);
            float cosA = clamp(dot(tPrev, ti), -1.0, 1.0);
            float3 ui = uPrev;
            if (sinA > 1e-5) {
                float3 ax = axis / sinA;
                ui = ui * cosA + cross(ax, ui) * sinA + ax * (dot(ax, ui) * (1.0 - cosA));
            }
            ui = normalize(ui - ti * dot(ui, ti) + float3(1e-7, 0, 0));
            sBu[strandBaseL + i] = ui;
            sBv[strandBaseL + i] = cross(ti, ui);
            sBt[strandBaseL + i] = ti;
            tPrev = ti;
            uPrev = ui;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (active) {
        simPos[globalPt] = float4(x, gp.invMass);
        simVel[globalPt] = float4(v, 0.0);
        guideFrames[globalPt] = quatFromBasis(sBu[lid], sBv[lid], sBt[lid]);
    }
}

// Reconstruct rendered follower strand vertices from up to 3 guide strands using Bishop frames.
[numthreads(64, 1, 1)]
void strandExpandCS(uint3 id : SV_DispatchThreadID) {
    uint ptIdx = id.x;
    uint totalPts = params.strandCount * params.pointsPerStrand;
    if (ptIdx >= totalPts) return;

    uint sIdx = ptIdx / params.pointsPerStrand;
    uint k = ptIdx % params.pointsPerStrand;
    RenderStrand rs = renderStrands[sIdx];
    RenderPoint rp = renderRestPoints[rs.firstPoint + k];

    uint gIds[3] = { rs.g0, rs.g1, rs.g2 };
    float ws[3] = { rs.w0, rs.w1, rs.w2 };
    float3 outPos = float3(0, 0, 0);
    float wSum = 0.0;

    [unroll] for (uint j = 0; j < 3; ++j) {
        uint gid = gIds[j];
        float w = ws[j];
        if (w <= 0.0 || gid >= params.guideCount) continue;
        GuideStrand gs = guides[gid];
        float gf = rp.arcS * float(gs.pointCount - 1);
        uint gi = min(gs.pointCount - 2, uint(gf));
        float ft = gf - float(gi);
        uint idx0 = gs.firstPoint + gi;
        uint idx1 = idx0 + 1;
        float3 gx = lerp(simPos[idx0].xyz, simPos[idx1].xyz, ft);
        float3 gr = lerp(restPoints[idx0].restPosition, restPoints[idx1].restPosition, ft);
        float4 qRest = normalize(lerp(restPoints[idx0].restFrame, restPoints[idx1].restFrame, ft));
        float4 qCurr = normalize(lerp(guideFrames[idx0], guideFrames[idx1], ft));
        float3 localOff = quatInvRotate(qRest, rp.restPosition - gr);
        outPos += w * (gx + quatRotate(qCurr, localOff));
        wSum += w;
    }
    if (wSum > 0.0) outPos /= wSum;
    float radius = lerp(rs.rootRadius, rs.tipRadius, rp.arcS);
    renderPos[ptIdx] = float4(outPos, radius);
}
