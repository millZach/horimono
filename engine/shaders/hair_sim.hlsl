// Tatara production strand hair compute shaders (ADR 0013 + ADR 0014).
// Entry points:
//   - strandSolveCS  : 60 Hz 4-substep cooperative XPBD + DFTL guide solver (groupshared, race-free clump volume, tie reach annulus)
//   - strandExpandCS : display-alpha follower reconstruction writing current & reset-safe previous positions
//   - proxyDeformCS  : display-alpha ray-query proxy mesh deformation for BLAS refit
// All three writers enforce the ADR 0013 bad-position rule via strict selection (never NaN * 0).

static const uint GROOM_PINNED_AT_TIE = 1u << 0;
static const uint GROOM_BRUSH_TAIL    = 1u << 1;
static const uint GROOM_HERO_WISP     = 1u << 2;

static const uint SOLVE_FLAG_RESET         = 1u << 0;
static const uint SOLVE_FLAG_ENABLE_VOLUME = 1u << 1;

static const uint MAX_SUBSTEPS = 8u;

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

struct ProxyBinding {
    uint g0, g1, g2;
    float w0, w1, w2;
    float arcS;
    uint padding;
    float3 restOffset;
    uint padding2;
};

struct ProxyVertex {
    float3 position;
    uint material;
    float3 normal;
    uint tint;
    float4 tangent;
    float2 uv;
    float2 wind;
};

struct HeadCapsule {
    float3 a;
    float radiusA;
    float3 b;
    float radiusB;
    float friction;
    float3 padding;
};

struct SubstepData {
    float4 qCol0;         // xyz = col0 of Q = R_{s+1}^T * R_{s-1}, w = h
    float4 qCol1;         // xyz = col1 of Q, w = h * h
    float4 qCol2;         // xyz = col2 of Q, w = dragCoeff
    float4 mdCol0;        // xyz = col0 of R_{s+1}^T * (R_{s+1} - 2 R_s + R_{s-1}) / h^2
    float4 mdCol1;        // xyz = col1
    float4 mdCol2;        // xyz = col2
    float4 linInertial;   // xyz = R_{s+1}^T * (c_{s+1} - 2 c_s + c_{s-1}) / h^2
    float4 gDelta;        // xyz = R_{s+1}^T * gWorld - bindGravity
    float4 windMinusHead; // xyz = R_{s+1}^T * (windWorld - headLinVelWorld)
    float4 headAngVel;    // xyz = local head angular velocity (rad/s)
};

struct SolveParams {
    uint guideCount;
    uint slotStride;      // 16 (4 guides/WG) or 32 (2 guides/WG)
    uint capsuleCount;    // Hair capsules per substep
    uint substeps;        // 1..MAX_SUBSTEPS
    uint flags;           // SOLVE_FLAG_*
    float dampingZeta;
    float dftlDamping;
    float accelCap;
    float velCap;
    float contactMargin;
    float volumeEta;
    float volumeOmega2;
    SubstepData sub[MAX_SUBSTEPS];
};

struct DisplayParams {
    uint guideCount;
    uint strandCount;
    uint pointsPerStrand;
    uint proxyVertexCount;
    float displayAlpha;
    uint resetHistory;
    uint totalRenderPoints;
    uint pad0;
};

[[vk::binding(0)]] ConstantBuffer<SolveParams> solveParams;
[[vk::binding(1)]] ConstantBuffer<DisplayParams> displayParams;
[[vk::binding(2)]] StructuredBuffer<GuideStrand> guides;
[[vk::binding(3)]] StructuredBuffer<GuidePoint> restPoints;
[[vk::binding(4)]] StructuredBuffer<float> guideTravelBounds;
[[vk::binding(5)]] StructuredBuffer<HeadCapsule> capsules;
[[vk::binding(6)]] StructuredBuffer<float4> prevGuidePos;
[[vk::binding(7)]] RWStructuredBuffer<float4> currGuidePos;
[[vk::binding(8)]] RWStructuredBuffer<float4> guideVel;
[[vk::binding(9)]] StructuredBuffer<float4> prevGuideFrames;
[[vk::binding(10)]] RWStructuredBuffer<float4> currGuideFrames;
[[vk::binding(11)]] RWStructuredBuffer<uint> guideFaults;
[[vk::binding(12)]] StructuredBuffer<RenderStrand> renderStrands;
[[vk::binding(13)]] StructuredBuffer<RenderPoint> renderRestPoints;
[[vk::binding(14)]] RWStructuredBuffer<float4> renderPosCurr;
[[vk::binding(15)]] RWStructuredBuffer<float4> renderPosPrev;
[[vk::binding(16)]] StructuredBuffer<ProxyBinding> proxyBindings;
[[vk::binding(17)]] StructuredBuffer<ProxyVertex> proxyRestVerts;
[[vk::binding(18)]] RWStructuredBuffer<ProxyVertex> proxyLiveVerts;

// Cooperative shared memory per 64-thread workgroup (~6.5 KiB, zero local spills).
groupshared float4 sPos[64];      // xyz = current/predicted p, w = invMass
groupshared float4 sOld[64];      // xyz = substep start x, w = restLength
groupshared float4 sDLen[64];     // xyz = pure DFTL length correction
groupshared float3 sBu[64];       // Bishop frame U
groupshared float3 sBv[64];       // Bishop frame V
groupshared float3 sBt[64];       // Bishop frame T
groupshared float4 sContactN[64]; // xyz = contact normal, w = friction (0 = no contact)
groupshared float4 sRestFrame0[4];
groupshared float3 sRestTan0[4];
groupshared uint sStrandBad[4];

bool isValidVec3(float3 v, float3 rest, float maxDist) {
    bool fin = all(isfinite(v));
    float3 d = v - rest;
    float d2 = dot(d, d);
    return fin && isfinite(d2) && (d2 <= maxDist * maxDist);
}

bool isValidQuat(float4 q) {
    float l2 = dot(q, q);
    return all(isfinite(q)) && isfinite(l2) && (l2 > 0.25) && (l2 < 4.0);
}

float3 mulCols(float3 c0, float3 c1, float3 c2, float3 v) {
    return c0 * v.x + c1 * v.y + c2 * v.z;
}

float3 clipVec(float3 v, float maxLen) {
    float l2 = dot(v, v);
    if (l2 > maxLen * maxLen) return v * (maxLen / sqrt(l2));
    return v;
}

float3 safeNormalize(float3 v, float3 fallback) {
    float l2 = dot(v, v);
    if (l2 > 1e-12) return v / sqrt(l2);
    return fallback;
}

float3 quatRotate(float4 q, float3 v) {
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float3 quatInvRotate(float4 q, float3 v) {
    return quatRotate(float4(-q.xyz, q.w), v);
}

float4 nlerpHemisphere(float4 a, float4 b, float t) {
    if (dot(a, b) < 0.0) b = -b;
    float4 r = lerp(a, b, t);
    float l2 = dot(r, r);
    return (l2 > 1e-12) ? (r / sqrt(l2)) : float4(0, 0, 0, 1);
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
    float l2 = dot(q, q);
    return (l2 > 1e-12) ? (q / sqrt(l2)) : float4(0, 0, 0, 1);
}

float3 transportNormal(float3 uPrev, float3 tPrev, float3 tCurr) {
    float3 axis = cross(tPrev, tCurr);
    float sinA = length(axis);
    float cosA = clamp(dot(tPrev, tCurr), -1.0, 1.0);
    float3 ui = uPrev;
    if (sinA > 1e-5) {
        float3 ax = axis / sinA;
        ui = ui * cosA + cross(ax, ui) * sinA + ax * (dot(ax, ui) * (1.0 - cosA));
    } else if (cosA < 0.0) {
        ui = -uPrev;
    }
    ui = ui - tCurr * dot(ui, tCurr);
    float ul2 = dot(ui, ui);
    if (ul2 > 1e-12) return ui / sqrt(ul2);
    float3 ref = abs(tCurr.x) < 0.85 ? float3(1, 0, 0) : float3(0, 1, 0);
    return safeNormalize(cross(ref, tCurr), float3(0, 0, 1));
}

bool evalCapsuleContact(float3 cand, HeadCapsule c, float margin, out float3 outNormal, out float outTarget, out float3 outCenter) {
    float3 ab = c.b - c.a;
    float len = length(ab);
    float3 center = c.a;
    float rad = c.radiusA;
    float3 axis = float3(0, 1, 0);
    float k = 0.0;
    if (len > 1e-6) {
        axis = ab / len;
        k = clamp((c.radiusB - c.radiusA) / len, -0.98, 0.98);
        float3 ap = cand - c.a;
        float z = dot(ap, axis);
        float rho = length(ap - z * axis);
        float s = clamp(z + k * rho / sqrt(max(1e-6, 1.0 - k * k)), 0.0, len);
        center = c.a + s * axis;
        rad = c.radiusA + k * s;
    }
    float3 y = cand - center;
    float dist = length(y);
    float target = rad + margin;
    outCenter = center;
    outTarget = target;
    if (dist >= target - 1e-6) {
        outNormal = dist > 1e-6 ? (y / dist) : float3(0, 1, 0);
        return false;
    }
    if (dist > 1e-6) {
        outNormal = y / dist;
    } else {
        float3 ref = abs(axis.x) < 0.9 ? float3(1, 0, 0) : float3(0, 0, 1);
        float3 radial = safeNormalize(cross(axis, ref), float3(0, 1, 0));
        outNormal = safeNormalize(sqrt(max(0.0, 1.0 - k * k)) * radial - k * axis, float3(0, 1, 0));
    }
    return true;
}

bool projectDirectionCapsule(float3 parentPos, inout float3 u, float segLen, HeadCapsule c, float margin,
                             out float3 hitNormal) {
    float3 cand = parentPos + u * segLen;
    float3 n, center;
    float target;
    if (!evalCapsuleContact(cand, c, margin, n, target, center)) {
        hitNormal = float3(0, 1, 0);
        return false;
    }
    hitNormal = n;
    float bPlane = dot(n, center) + target;
    float req = clamp((bPlane - dot(n, parentPos)) / max(segLen, 1e-5), -1.0, 1.0);
    float nu = dot(n, u);
    if (nu >= req) return true;
    if (req >= 0.9999) {
        u = n;
        return true;
    }
    float3 tang = u - nu * n;
    float tLen = length(tang);
    if (tLen < 1e-6) {
        float3 ref = abs(n.y) < 0.9 ? float3(0, 1, 0) : float3(1, 0, 0);
        tang = safeNormalize(cross(n, ref), float3(1, 0, 0));
    } else {
        tang /= tLen;
    }
    u = safeNormalize(req * n + sqrt(max(0.0, 1.0 - req * req)) * tang, n);
    return true;
}

void buildBishopFrames(uint strandBaseL, uint n, float4 restFrame0, bool includeTip) {
    float3 tPrev = safeNormalize(sPos[strandBaseL + 1].xyz - sPos[strandBaseL].xyz, float3(0, -1, 0));
    float3 uPrev;
    if (isValidQuat(restFrame0)) {
        float3 tRest0 = quatRotate(restFrame0, float3(0, 0, 1));
        float3 uRest0 = quatRotate(restFrame0, float3(1, 0, 0));
        uPrev = transportNormal(uRest0, tRest0, tPrev);
    } else {
        float3 ref0 = abs(tPrev.x) < 0.85 ? float3(1, 0, 0) : float3(0, 1, 0);
        uPrev = safeNormalize(cross(ref0, tPrev), float3(0, 0, 1));
    }
    sBu[strandBaseL] = uPrev;
    sBv[strandBaseL] = cross(tPrev, uPrev);
    sBt[strandBaseL] = tPrev;

    uint limit = includeTip ? n : (n - 1u);
    for (uint i = 1u; i < limit; ++i) {
        float3 ti = (i + 1u < n)
            ? safeNormalize(sPos[strandBaseL + i + 1u].xyz - sPos[strandBaseL + i].xyz, tPrev)
            : tPrev;
        float3 ui = transportNormal(uPrev, tPrev, ti);
        sBu[strandBaseL + i] = ui;
        sBv[strandBaseL + i] = cross(ti, ui);
        sBt[strandBaseL + i] = ti;
        tPrev = ti;
        uPrev = ui;
    }
}

[numthreads(64, 1, 1)]
void strandSolveCS(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    const uint stride = solveParams.slotStride;
    const uint lid = gtid.x;
    const uint k = lid % stride;
    const uint strandLocal = lid / stride;
    const uint strandBaseL = lid - k;
    const uint gIdx = tid.x / stride;

    const bool guideValid = gIdx < solveParams.guideCount;
    GuideStrand g = (GuideStrand)0;
    GuidePoint gp = (GuidePoint)0;
    uint n = 0u;
    uint globalPt = 0u;
    float travelBound = 0.5;
    bool active = false;

    if (guideValid) {
        g = guides[gIdx];
        n = min(g.pointCount, stride);
        if (k < n) {
            active = true;
            globalPt = g.firstPoint + k;
            gp = restPoints[globalPt];
            travelBound = guideTravelBounds[gIdx];
        }
    }

    // Uniform reset path: snap every guide vertex to rest pose, zero velocity, clear faults.
    if ((solveParams.flags & SOLVE_FLAG_RESET) != 0u) {
        if (active) {
            currGuidePos[globalPt] = float4(gp.restPosition, gp.invMass);
            guideVel[globalPt] = float4(0, 0, 0, 0);
            currGuideFrames[globalPt] = isValidQuat(gp.restFrame) ? gp.restFrame : float4(0, 0, 0, 1);
            if (k == 0u) guideFaults[gIdx] = 0u;
        }
        return;
    }

    if (k == 0u) {
        sStrandBad[strandLocal] = (guideValid && guideFaults[gIdx] != 0u) ? 1u : 0u;
        sRestFrame0[strandLocal] = active ? gp.restFrame : float4(0, 0, 0, 1);
        float3 tan0 = float3(0, -1, 0);
        if (guideValid && n >= 2u) {
            tan0 = safeNormalize(restPoints[g.firstPoint + 1u].restPosition - restPoints[g.firstPoint].restPosition,
                                 float3(0, -1, 0));
        }
        sRestTan0[strandLocal] = tan0;
    }
    GroupMemoryBarrierWithGroupSync();

    float3 x = float3(0, 0, 0);
    float3 v = float3(0, 0, 0);
    float3 volA = float3(0, 0, 0);

    if (active) {
        x = prevGuidePos[globalPt].xyz;
        v = guideVel[globalPt].xyz;
        bool badIn = !isValidVec3(x, gp.restPosition, travelBound) || !all(isfinite(v));
        if (badIn) InterlockedOr(sStrandBad[strandLocal], 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    const bool faultedIn = (sStrandBad[strandLocal] != 0u);
    if (active) {
        if (faultedIn) {
            x = gp.restPosition;
            v = float3(0, 0, 0);
        } else if ((solveParams.flags & SOLVE_FLAG_ENABLE_VOLUME) != 0u && k > 0u && gp.invMass > 0.0) {
            // Race-free sparse 4-neighbor clump repulsion reading immutable prevGuidePos.
            uint nbrs[4] = { g.neighbors.x, g.neighbors.y, g.neighbors.z, g.neighbors.w };
            float3 sumA = float3(0, 0, 0);
            float cnt = 0.0;
            [unroll] for (uint ni = 0u; ni < 4u; ++ni) {
                uint nb = nbrs[ni];
                if (nb < solveParams.guideCount) {
                    GuideStrand ng = guides[nb];
                    uint nbIdx = ng.firstPoint + min(k, ng.pointCount - 1u);
                    float3 xj = prevGuidePos[nbIdx].xyz;
                    float3 rj = restPoints[nbIdx].restPosition;
                    float nbBound = guideTravelBounds[nb];
                    // Ignore poisoned neighbors so a fault cannot spread across a clump.
                    if (isValidVec3(xj, rj, nbBound)) {
                        float dRest = length(gp.restPosition - rj);
                        float3 diff = x - xj;
                        float dNow = length(diff);
                        float pen = solveParams.volumeEta * dRest - dNow;
                        if (pen > 0.0 && dNow > 1e-5) sumA += (pen / dNow) * diff;
                        cnt += 1.0;
                    }
                }
            }
            if (cnt > 0.0) volA = (solveParams.volumeOmega2 / cnt) * sumA;
        }
    }

    sOld[lid] = float4(x, gp.restLength);
    sPos[lid] = float4(x, gp.invMass);
    sDLen[lid] = float4(0, 0, 0, 0);
    sContactN[lid] = float4(0, 0, 0, 0);

    const uint substeps = min(max(1u, solveParams.substeps), MAX_SUBSTEPS);
    const float zeta = solveParams.dampingZeta;
    const float sd = solveParams.dftlDamping;

    for (uint sub = 0u; sub < substeps; ++sub) {
        const SubstepData st = solveParams.sub[sub];
        const float h = st.qCol0.w;
        const float h2 = st.qCol1.w;
        const float dragCoeff = st.qCol2.w;

        // 1. Attachment-frame prediction, gravity precompensation, wind drag & XPBD global shape pull.
        if (active && !faultedIn) {
            float3 p;
            if (k == 0u || gp.invMass <= 0.0) {
                p = gp.restPosition;
            } else {
                float3 rotInertial = mulCols(st.mdCol0.xyz, st.mdCol1.xyz, st.mdCol2.xyz, x);
                float3 inertial = st.linInertial.xyz + rotInertial;
                float3 vRel = st.windMinusHead.xyz - cross(st.headAngVel.xyz, x) - v;
                float3 drag = dragCoeff * vRel;
                float3 acc = clipVec(st.gDelta.xyz + drag + volA - gp.inertiaScale * inertial, solveParams.accelCap);
                float damp = exp(-2.0 * zeta * gp.globalOmega * h);
                float3 vRot = mulCols(st.qCol0.xyz, st.qCol1.xyz, st.qCol2.xyz, v);
                p = x + (h * damp) * vRot + h2 * acc;
                float invPull = 1.0 / (1.0 + h2 * gp.globalOmega * gp.globalOmega);
                p = gp.restPosition + (p - gp.restPosition) * invPull;
            }
            sOld[lid].xyz = x;
            sPos[lid] = float4(p, gp.invMass);
        }
        GroupMemoryBarrierWithGroupSync();

        // 2. Parallel-transported Bishop frames along predicted strand.
        if (active && !faultedIn && k == 0u && n >= 2u) {
            buildBishopFrames(strandBaseL, n, sRestFrame0[strandLocal], false);
        }
        GroupMemoryBarrierWithGroupSync();

        // 2b. Exit-tangent constraint for brush/tail strands emerging from the hair tie.
        if (active && !faultedIn && k == 1u && (g.flags & GROOM_BRUSH_TAIL) != 0u && gp.invMass > 0.0) {
            float l0 = max(sOld[lid - 1u].w, 1e-4);
            float3 p0 = sPos[lid - 1u].xyz;
            float3 p1 = sPos[lid].xyz;
            float3 C = (p1 - p0) / l0 - sRestTan0[strandLocal];
            float j1 = 1.0 / l0;
            float S = gp.invMass * j1 * j1;
            float denom = S + gp.bendCompliance / h2;
            if (denom > 1e-8) {
                sPos[lid].xyz = p1 - ((gp.invMass * j1) / denom) * C;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 3. Parallel 3-color Gauss-Seidel XPBD signed rest-curvature constraints.
        [unroll] for (uint color = 0u; color < 3u; ++color) {
            if (active && !faultedIn && k >= 1u && k + 1u < n && ((k - 1u) % 3u) == color) {
                float l0 = max(sOld[lid - 1u].w, 1e-4);
                float l1 = max(sOld[lid].w, 1e-4);
                float4 pm = sPos[lid - 1u];
                float4 pc = sPos[lid];
                float4 pp = sPos[lid + 1u];
                float3 targetDt = sBu[lid - 1u] * gp.restBend.x + sBv[lid - 1u] * gp.restBend.y + sBt[lid - 1u] * gp.restBend.z;
                float3 C = (pp.xyz - pc.xyz) / l1 - (pc.xyz - pm.xyz) / l0 - targetDt;
                float j0 = 1.0 / l0;
                float j1 = -(1.0 / l0 + 1.0 / l1);
                float j2 = 1.0 / l1;
                float S = pm.w * j0 * j0 + pc.w * j1 * j1 + pp.w * j2 * j2;
                float denom = S + gp.bendCompliance / h2;
                if (denom > 1e-8) {
                    float3 dl = -C / denom;
                    sPos[lid - 1u].xyz = pm.xyz + (pm.w * j0) * dl;
                    sPos[lid].xyz      = pc.xyz + (pc.w * j1) * dl;
                    sPos[lid + 1u].xyz = pp.xyz + (pp.w * j2) * dl;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // 4. Root-to-tip DFTL inextensibility + capsule contact + exact two-ended reach annulus.
        if (active && !faultedIn && k == 0u && n >= 2u) {
            float3 parent = sPos[strandBaseL].xyz;
            sDLen[strandBaseL] = float4(0, 0, 0, 0);
            sContactN[strandBaseL] = float4(0, 0, 0, 0);
            const bool tipPinned = (sPos[strandBaseL + n - 1u].w <= 0.0);
            const float3 tipTarget = sPos[strandBaseL + n - 1u].xyz;
            const uint capBase = sub * solveParams.capsuleCount;

            for (uint i = 1u; i < n; ++i) {
                uint idx = strandBaseL + i;
                float segLen = max(sOld[idx - 1u].w, 1e-4);
                if (tipPinned && i + 1u == n) {
                    sDLen[idx] = float4(0, 0, 0, 0);
                    sContactN[idx] = float4(0, 0, 0, 0);
                    sPos[idx].xyz = tipTarget;
                    parent = tipTarget;
                    continue;
                }

                float3 cand = sPos[idx].xyz;
                float3 u = safeNormalize(cand - parent, sBt[idx - 1u]);
                float3 ftlPos = parent + u * segLen;
                sDLen[idx].xyz = ftlPos - cand;

                bool anyHit = false;
                float3 lastN = float3(0, 1, 0);
                float maxFric = 0.0;
                for (uint ci = 0u; ci < solveParams.capsuleCount; ++ci) {
                    float3 hn;
                    if (projectDirectionCapsule(parent, u, segLen, capsules[capBase + ci], solveParams.contactMargin, hn)) {
                        anyHit = true;
                        lastN = hn;
                        maxFric = max(maxFric, capsules[capBase + ci].friction);
                    }
                }
                if (anyHit && solveParams.capsuleCount > 1u) {
                    for (uint ci = 0u; ci < solveParams.capsuleCount; ++ci) {
                        float3 hn;
                        if (projectDirectionCapsule(parent, u, segLen, capsules[capBase + ci], solveParams.contactMargin, hn)) {
                            lastN = hn;
                            maxFric = max(maxFric, capsules[capBase + ci].friction);
                        }
                    }
                }

                // Exact polygon-inequality reach annulus [remMin, remMax] for remaining edges i..n-1.
                if (tipPinned) {
                    float remMax = 0.0;
                    float remLongest = 0.0;
                    for (uint j = i; j + 1u < n; ++j) {
                        float ej = max(sOld[strandBaseL + j].w, 1e-4);
                        remMax += ej;
                        remLongest = max(remLongest, ej);
                    }
                    float remMin = max(0.0, 2.0 * remLongest - remMax);
                    float3 toTip = tipTarget - parent;
                    float distTip = length(toTip);
                    if (distTip > 1e-5) {
                        float3 dirTip = toTip / distTip;
                        float invDen = 1.0 / max(2.0 * distTip * segLen, 1e-6);
                        float cosLo = clamp((distTip * distTip + segLen * segLen - remMax * remMax) * invDen, -1.0, 1.0);
                        float cosHi = clamp((distTip * distTip + segLen * segLen - remMin * remMin) * invDen, -1.0, 1.0);
                        if (cosLo > cosHi) {
                            float mid = 0.5 * (cosLo + cosHi);
                            cosLo = cosHi = mid;
                        }
                        float curDot = dot(u, dirTip);
                        float clampedDot = clamp(curDot, cosLo, cosHi);
                        if (abs(clampedDot - curDot) > 1e-6) {
                            float3 perp = u - curDot * dirTip;
                            float pLen = length(perp);
                            if (pLen > 1e-6) {
                                perp /= pLen;
                            } else {
                                float3 ref = abs(dirTip.y) < 0.9 ? float3(0, 1, 0) : float3(1, 0, 0);
                                perp = safeNormalize(cross(dirTip, ref), float3(1, 0, 0));
                            }
                            u = safeNormalize(clampedDot * dirTip + sqrt(max(0.0, 1.0 - clampedDot * clampedDot)) * perp, dirTip);

                            // If clamping onto the reach annulus re-entered a capsule, slide along the feasible circle
                            // dot(u, dirTip) = clampedDot toward the capsule's outward normal component perpendicular to dirTip.
                            for (uint ci = 0u; ci < solveParams.capsuleCount; ++ci) {
                                float3 cn, cen;
                                float cTarget;
                                if (evalCapsuleContact(parent + u * segLen, capsules[capBase + ci], solveParams.contactMargin, cn, cTarget, cen)) {
                                    anyHit = true;
                                    lastN = cn;
                                    maxFric = max(maxFric, capsules[capBase + ci].friction);
                                    float3 nPerp = cn - dot(cn, dirTip) * dirTip;
                                    if (dot(nPerp, nPerp) > 1e-8) {
                                        nPerp = normalize(nPerp);
                                        u = safeNormalize(clampedDot * dirTip + sqrt(max(0.0, 1.0 - clampedDot * clampedDot)) * nPerp, dirTip);
                                    }
                                }
                            }
                        }
                    }
                }

                sContactN[idx] = anyHit ? float4(lastN, maxFric) : float4(0, 0, 0, 0);
                parent = parent + u * segLen;
                sPos[idx].xyz = parent;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 5. Parallel DFTL velocity history correction + tangential contact friction.
        if (active && !faultedIn) {
            float3 xNew = sPos[lid].xyz;
            if (k == 0u || gp.invMass <= 0.0) {
                v = float3(0, 0, 0);
                x = gp.restPosition;
            } else {
                float3 dNext = (k + 1u < n) ? sDLen[lid + 1u].xyz : float3(0, 0, 0);
                float3 vCand = (xNew - x - sd * dNext) / h;
                float4 cInfo = sContactN[lid];
                if (cInfo.w > 0.0) {
                    float3 cn = cInfo.xyz;
                    float vn = dot(vCand, cn);
                    float3 vt = vCand - vn * cn;
                    vt *= max(0.0, 1.0 - 0.15 * cInfo.w);
                    vCand = max(0.0, vn) * cn + vt;
                }
                v = clipVec(vCand, solveParams.velCap);
                x = xNew;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Reconstruct final Bishop frames in shared memory.
    if (active) sPos[lid].xyz = x;
    GroupMemoryBarrierWithGroupSync();
    if (active && !faultedIn && k == 0u && n >= 2u) {
        buildBishopFrames(strandBaseL, n, sRestFrame0[strandLocal], true);
    }
    GroupMemoryBarrierWithGroupSync();

    // Final ADR 0013 bad-position check across the whole strand before writing out.
    float4 qOut = float4(0, 0, 0, 1);
    if (k == 0u) sStrandBad[strandLocal] = 0u;
    GroupMemoryBarrierWithGroupSync();

    if (active) {
        qOut = faultedIn
            ? (isValidQuat(gp.restFrame) ? gp.restFrame : float4(0, 0, 0, 1))
            : quatFromBasis(sBu[lid], sBv[lid], sBt[lid]);
        bool badOut = !isValidVec3(x, gp.restPosition, travelBound) || !all(isfinite(v)) || !isValidQuat(qOut);
        if (badOut) InterlockedOr(sStrandBad[strandLocal], 1u);
    }
    GroupMemoryBarrierWithGroupSync();

    if (active) {
        bool outOk = (sStrandBad[strandLocal] == 0u);
        float4 safeRestFrame = isValidQuat(gp.restFrame) ? gp.restFrame : float4(0, 0, 0, 1);
        float3 safePos = outOk ? x : gp.restPosition;
        float3 safeVel = outOk ? v : float3(0, 0, 0);
        float4 safeQ   = outOk ? qOut : safeRestFrame;
        currGuidePos[globalPt] = float4(safePos, gp.invMass);
        guideVel[globalPt] = float4(safeVel, 0.0);
        currGuideFrames[globalPt] = safeQ;
        if (k == 0u) {
            // If we caught a fault at input and cleanly reset, clear the flag; if output faulted, flag for next tick.
            guideFaults[gIdx] = outOk ? 0u : 1u;
        }
    }
}

// Helper: sample one guide at arc coordinate arcS and displayAlpha, checking ADR 0013 validity.
bool sampleGuideAt(uint gid, float arcS, float alpha,
                   out float3 outPos, out float3 outRestPos, out float4 outQRest, out float4 outQCurr, out float outBound) {
    outPos = float3(0, 0, 0);
    outRestPos = float3(0, 0, 0);
    outQRest = float4(0, 0, 0, 1);
    outQCurr = float4(0, 0, 0, 1);
    outBound = 0.5;
    if (gid >= displayParams.guideCount) return false;

    GuideStrand gs = guides[gid];
    if (gs.pointCount < 2u) return false;
    float bound = guideTravelBounds[gid];
    outBound = bound;

    float sClamped = clamp(arcS, 0.0, 1.0);
    float gf = sClamped * float(gs.pointCount - 1u);
    uint gi = min(gs.pointCount - 2u, uint(gf));
    float ft = gf - float(gi);
    uint idx0 = gs.firstPoint + gi;
    uint idx1 = idx0 + 1u;

    GuidePoint rp0 = restPoints[idx0];
    GuidePoint rp1 = restPoints[idx1];
    float3 pPrev0 = prevGuidePos[idx0].xyz;
    float3 pPrev1 = prevGuidePos[idx1].xyz;
    float3 pCurr0 = currGuidePos[idx0].xyz;
    float3 pCurr1 = currGuidePos[idx1].xyz;
    float4 qPrev0 = prevGuideFrames[idx0];
    float4 qPrev1 = prevGuideFrames[idx1];
    float4 qCurr0 = currGuideFrames[idx0];
    float4 qCurr1 = currGuideFrames[idx1];

    bool currOk = isValidVec3(pCurr0, rp0.restPosition, bound)
               && isValidVec3(pCurr1, rp1.restPosition, bound)
               && isValidQuat(qCurr0) && isValidQuat(qCurr1)
               && isValidQuat(rp0.restFrame) && isValidQuat(rp1.restFrame);
    if (!currOk) {
        InterlockedOr(guideFaults[gid], 1u);
        return false;
    }

    // If the previous tick snapshot held a poisoned state that the latest solve tick already
    // reset cleanly to rest, select the valid current snapshot instead of re-flagging a fault.
    bool prevOk = isValidVec3(pPrev0, rp0.restPosition, bound)
               && isValidVec3(pPrev1, rp1.restPosition, bound)
               && isValidQuat(qPrev0) && isValidQuat(qPrev1);
    float3 safePrev0 = prevOk ? pPrev0 : pCurr0;
    float3 safePrev1 = prevOk ? pPrev1 : pCurr1;
    float4 safeQPrev0 = prevOk ? qPrev0 : qCurr0;
    float4 safeQPrev1 = prevOk ? qPrev1 : qCurr1;

    float3 g0 = lerp(safePrev0, pCurr0, alpha);
    float3 g1 = lerp(safePrev1, pCurr1, alpha);
    outPos = lerp(g0, g1, ft);
    outRestPos = lerp(rp0.restPosition, rp1.restPosition, ft);

    float4 q0 = nlerpHemisphere(safeQPrev0, qCurr0, alpha);
    float4 q1 = nlerpHemisphere(safeQPrev1, qCurr1, alpha);
    outQCurr = nlerpHemisphere(q0, q1, ft);
    outQRest = nlerpHemisphere(rp0.restFrame, rp1.restFrame, ft);
    return true;
}

// Reconstruct display-alpha render strand vertices from 1..3 guides using Bishop frames.
// Writes renderPosCurr on every displayed frame and also renderPosPrev when resetHistory != 0.
[numthreads(64, 1, 1)]
void strandExpandCS(uint3 id : SV_DispatchThreadID) {
    uint ptIdx = id.x;
    uint totalPts = displayParams.strandCount * displayParams.pointsPerStrand;
    if (ptIdx >= totalPts) return;

    uint sIdx = ptIdx / displayParams.pointsPerStrand;
    uint k = ptIdx % displayParams.pointsPerStrand;
    RenderStrand rs = renderStrands[sIdx];
    uint outIdx = rs.firstPoint + k;
    if (outIdx >= displayParams.totalRenderPoints) return;

    RenderPoint rp = renderRestPoints[outIdx];
    uint gIds[3] = { rs.g0, rs.g1, rs.g2 };
    float ws[3] = { rs.w0, rs.w1, rs.w2 };

    float3 outPos = float3(0, 0, 0);
    float wSum = 0.0;
    float maxBound = 0.05;
    bool ok = true;

    [unroll] for (uint j = 0u; j < 3u; ++j) {
        uint gid = gIds[j];
        float w = ws[j];
        if (w <= 0.0 || gid >= displayParams.guideCount) continue;
        float3 gx, gr;
        float4 qRest, qCurr;
        float gBound;
        if (sampleGuideAt(gid, rp.arcS, displayParams.displayAlpha, gx, gr, qRest, qCurr, gBound)) {
            float3 localOff = quatInvRotate(qRest, rp.restPosition - gr);
            outPos += w * (gx + quatRotate(qCurr, localOff));
            wSum += w;
            maxBound = max(maxBound, gBound);
        } else {
            ok = false;
        }
    }

    bool valid = ok && (wSum > 1e-6);
    float3 candidate = valid ? (outPos / max(wSum, 1e-6)) : rp.restPosition;
    // Allow generous follower offset slack (+0.05 m) on top of guide travel bound.
    valid = valid && isValidVec3(candidate, rp.restPosition, maxBound + 0.05);
    float3 safePos = valid ? candidate : rp.restPosition;

    float radius = lerp(rs.rootRadius, rs.tipRadius, clamp(rp.arcS, 0.0, 1.0));
    float safeRadius = (isfinite(radius) && radius > 0.0) ? radius : 4e-5;
    float4 outVal = float4(safePos, safeRadius);

    renderPosCurr[outIdx] = outVal;
    if (displayParams.resetHistory != 0u) {
        renderPosPrev[outIdx] = outVal;
    }
}

// Deform ray-query proxy mesh vertices (opaque + masked) in head-local space for BLAS refit.
[numthreads(64, 1, 1)]
void proxyDeformCS(uint3 id : SV_DispatchThreadID) {
    uint vIdx = id.x;
    if (vIdx >= displayParams.proxyVertexCount) return;

    ProxyVertex rv = proxyRestVerts[vIdx];
    ProxyBinding b = proxyBindings[vIdx];

    uint gIds[3] = { b.g0, b.g1, b.g2 };
    float ws[3] = { b.w0, b.w1, b.w2 };

    float3 outPos = float3(0, 0, 0);
    float3 outNrm = float3(0, 0, 0);
    float3 outTan = float3(0, 0, 0);
    float wSum = 0.0;
    float maxBound = 0.05;
    bool ok = true;

    [unroll] for (uint j = 0u; j < 3u; ++j) {
        uint gid = gIds[j];
        float w = ws[j];
        if (w <= 0.0 || gid >= displayParams.guideCount) continue;
        float3 gx, gr;
        float4 qRest, qCurr;
        float gBound;
        if (sampleGuideAt(gid, b.arcS, displayParams.displayAlpha, gx, gr, qRest, qCurr, gBound)) {
            float3 localOff = quatInvRotate(qRest, rv.position - gr);
            outPos += w * (gx + quatRotate(qCurr, localOff));
            outNrm += w * quatRotate(qCurr, quatInvRotate(qRest, rv.normal));
            outTan += w * quatRotate(qCurr, quatInvRotate(qRest, rv.tangent.xyz));
            wSum += w;
            maxBound = max(maxBound, gBound);
        } else {
            ok = false;
        }
    }

    bool valid = ok && (wSum > 1e-6);
    float3 candPos = valid ? (outPos / max(wSum, 1e-6)) : rv.position;
    valid = valid && isValidVec3(candPos, rv.position, maxBound + 0.08);

    float nLen2 = dot(outNrm, outNrm);
    float tLen2 = dot(outTan, outTan);
    bool nOk = valid && all(isfinite(outNrm)) && isfinite(nLen2) && (nLen2 > 1e-8);
    bool tOk = valid && all(isfinite(outTan)) && isfinite(tLen2) && (tLen2 > 1e-8);

    ProxyVertex dst = rv;
    dst.position = valid ? candPos : rv.position;
    dst.normal = nOk ? (outNrm / sqrt(nLen2)) : rv.normal;
    dst.tangent = tOk ? float4(outTan / sqrt(tLen2), rv.tangent.w) : rv.tangent;
    proxyLiveVerts[vIdx] = dst;
}
