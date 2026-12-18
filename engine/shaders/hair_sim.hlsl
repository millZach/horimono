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

struct PinnedPrecomp {
    float4 edgeTanL;   // xyz = unit rest tangent t_i, w = LDL^T subdiagonal L_i
    float4 edgeBInvD;  // x = strain budget B_i, y = 1 / D_i, z = 0.75 * guideOmega0, w = 0
};

struct DisplayGuidePoint {
    float4 dispPosOk;   // xyz = display-alpha head-local pos, w = travelBound (>= 0) or -1.0 on fault
    float4 restPosPad;  // xyz = authored head-local restPosition, w = 0
    float4 qDelta;      // xyzw = quatMul(qDisp(alpha), quatConj(restFrame))
};

struct DisplayParams {
    uint guideCount;
    uint strandCount;
    uint pointsPerStrand;
    uint proxyVertexCount;
    float displayAlpha;
    uint resetHistoryFromStrand;
    uint totalRenderPoints;
    uint slotStride;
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
[[vk::binding(19)]] StructuredBuffer<PinnedPrecomp> pinnedPrecomp;
[[vk::binding(20)]] RWStructuredBuffer<DisplayGuidePoint> displayGuides;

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
groupshared uint sStrandPinned[4];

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

float4 quatMul(float4 a, float4 b) {
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

float4 quatDelta(float4 qCurr, float4 qRest) {
    float4 q = quatMul(qCurr, float4(-qRest.xyz, qRest.w));
    float l2 = dot(q, q);
    return (l2 > 1e-12) ? (q / sqrt(l2)) : float4(0, 0, 0, 1);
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
        sStrandPinned[strandLocal] = (guideValid && n >= 2u && restPoints[g.firstPoint + n - 1u].invMass <= 0.0) ? 1u : 0u;
        sRestFrame0[strandLocal] = active ? gp.restFrame : float4(0, 0, 0, 1);
        float3 tan0 = float3(0, -1, 0);
        if (guideValid && n >= 2u) {
            tan0 = safeNormalize(restPoints[g.firstPoint + 1u].restPosition - restPoints[g.firstPoint].restPosition,
                                 float3(0, -1, 0));
        }
        sRestTan0[strandLocal] = tan0;
    }
    GroupMemoryBarrierWithGroupSync();

    const bool tipPinned = (sStrandPinned[strandLocal] != 0u);
    PinnedPrecomp pre = (PinnedPrecomp)0;
    if (active && tipPinned) {
        pre = pinnedPrecomp[globalPt];
    }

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
    // Cache precomputed LDL^T factors (L_i, 1/D_i) in sBt for pinned guides; unused until post-loop frame rebuild.
    if (active && tipPinned) {
        sBt[lid] = float3(pre.edgeTanL.w, pre.edgeBInvD.y, 0.0);
    }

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
            if (tipPinned) {
                float gk = 0.0;
                float3 uk = float3(0, 0, 0);
                if (k > 0u && gp.invMass > 0.0) {
                    gk = gp.invMass / (1.0 + h2 * gp.globalOmega * gp.globalOmega);
                    float3 rotInertial = mulCols(st.mdCol0.xyz, st.mdCol1.xyz, st.mdCol2.xyz, x);
                    float3 inertial = st.linInertial.xyz + rotInertial;
                    float3 vRel = st.windMinusHead.xyz - cross(st.headAngVel.xyz, x) - v;
                    float3 drag = dragCoeff * vRel;
                    float3 acc = clipVec(st.gDelta.xyz + drag + volA - gp.inertiaScale * inertial, solveParams.accelCap);
                    float damp = exp(-2.0 * zeta * pre.edgeBInvD.z * h);
                    float3 vRot = mulCols(st.qCol0.xyz, st.qCol1.xyz, st.qCol2.xyz, v);
                    uk = gk * ((x - gp.restPosition) + (h * damp) * vRot + h2 * acc);
                }
                sOld[lid].xyz = x;
                sPos[lid] = float4(uk, gk); // xyz = predicted offset u_k, w = effective inverse mass gain_k
            } else {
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
        }
        GroupMemoryBarrierWithGroupSync();

        // 2a. Free guides: parallel-transported Bishop frames; Pinned guides: simultaneous signed bend multipliers.
        if (active && !faultedIn) {
            if (tipPinned) {
                float3 dlk = float3(0, 0, 0);
                if (k >= 1u && k + 1u < n) {
                    float j0 = 1.0 / max(sOld[lid - 1u].w, 1e-4);
                    float j2 = 1.0 / max(sOld[lid].w, 1e-4);
                    float j1 = -(j0 + j2);
                    float4 um = sPos[lid - 1u];
                    float4 uc = sPos[lid];
                    float4 up = sPos[lid + 1u];
                    float S = um.w * j0 * j0 + uc.w * j1 * j1 + up.w * j2 * j2;
                    float3 C = j0 * um.xyz + j1 * uc.xyz + j2 * up.xyz;
                    float denom = 3.0 * (S + gp.bendCompliance / h2);
                    if (denom > 1e-8) dlk = -C / denom;
                }
                sDLen[lid] = float4(dlk, 0.0);
            } else if (k == 0u && n >= 2u) {
                buildBishopFrames(strandBaseL, n, sRestFrame0[strandLocal], false);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 2b. Free guides: brush exit-tangent constraint; Pinned guides: gather simultaneous bend into z_k (sBu).
        if (active && !faultedIn) {
            if (tipPinned) {
                float3 sumD = float3(0, 0, 0);
                if (k >= 2u) {
                    float j2Prev = 1.0 / max(sOld[lid - 1u].w, 1e-4);
                    sumD += j2Prev * sDLen[lid - 1u].xyz;
                }
                if (k >= 1u && k + 1u < n) {
                    float j1Cur = -(1.0 / max(sOld[lid - 1u].w, 1e-4) + 1.0 / max(sOld[lid].w, 1e-4));
                    sumD += j1Cur * sDLen[lid].xyz;
                }
                if (k + 2u < n) {
                    float j0Next = 1.0 / max(sOld[lid].w, 1e-4);
                    sumD += j0Next * sDLen[lid + 1u].xyz;
                }
                float4 uc = sPos[lid];
                sBu[lid] = uc.xyz + uc.w * sumD;
            } else if (k == 1u && (g.flags & GROOM_BRUSH_TAIL) != 0u && gp.invMass > 0.0) {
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
        }
        GroupMemoryBarrierWithGroupSync();

        // 3. Free guides: 3-color Gauss-Seidel signed bend; Pinned guides: tridiagonal LDL^T stretch projection
        //    interleaved across the same 3 uniform workgroup barriers (zero extra barriers!).
        [unroll] for (uint color = 0u; color < 3u; ++color) {
            if (active && !faultedIn) {
                if (tipPinned) {
                    if (color == 0u) {
                        // Publish t_k into sDLen and RHS c_k = dot(t_k, z_{k+1} - z_k) into sContactN.x.
                        sDLen[lid].xyz = pre.edgeTanL.xyz;
                        float cVal = (k + 1u < n) ? dot(pre.edgeTanL.xyz, sBu[lid + 1u] - sBu[lid]) : 0.0;
                        sContactN[lid].x = cVal;
                    } else if (color == 1u) {
                        // Lane 0 performs exact precomputed LDL^T forward/backward substitution.
                        if (k == 0u && n >= 2u) {
                            float prevRhs = sContactN[strandBaseL].x;
                            sContactN[strandBaseL].y = prevRhs;
                            for (uint i = 1u; i + 1u < n; ++i) {
                                float L = sBt[strandBaseL + i].x;
                                prevRhs = sContactN[strandBaseL + i].x - L * prevRhs;
                                sContactN[strandBaseL + i].y = prevRhs;
                            }
                            float nextLam = 0.0;
                            for (int i = int(n) - 2; i >= 0; --i) {
                                uint ui = uint(i);
                                float invD = sBt[strandBaseL + ui].y;
                                float nextL = (ui + 2u < n) ? sBt[strandBaseL + ui + 1u].x : 0.0;
                                float lam = sContactN[strandBaseL + ui].y * invD - nextL * nextLam;
                                sContactN[strandBaseL + ui].y = lam;
                                nextLam = lam;
                            }
                        }
                    } else {
                        // Gather adjacent multipliers into projected displacement d_k (sBv).
                        float3 dk = float3(0, 0, 0);
                        if (k >= 1u && k + 1u < n && gp.invMass > 0.0) {
                            float3 tCurr = sDLen[lid].xyz;
                            float3 tPrev = sDLen[lid - 1u].xyz;
                            float lamCurr = sContactN[lid].y;
                            float lamPrev = sContactN[lid - 1u].y;
                            dk = sBu[lid] + gp.invMass * (tCurr * lamCurr - tPrev * lamPrev);
                        }
                        sBv[lid] = dk;
                    }
                } else if (k >= 1u && k + 1u < n && ((k - 1u) % 3u) == color) {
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
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // 4. Free guides: root-to-tip DFTL + capsule contact; Pinned guides: parallel edge-strain & capsule support bounds.
        if (active && !faultedIn) {
            const uint capBase = sub * solveParams.capsuleCount;
            if (tipPinned) {
                float sLocal = 1.0;
                if (k + 1u < n) {
                    float3 e = restPoints[globalPt + 1u].restPosition - gp.restPosition;
                    float3 dy = sBv[lid + 1u] - sBv[lid];
                    float B = pre.edgeBInvD.x;
                    float nu = abs(dot(e, dy));
                    float rho = dot(dy, dy);
                    if (2.0 * nu + rho > B) {
                        if (B <= 0.0) {
                            sLocal = 0.0;
                        } else {
                            float den = nu + sqrt(max(0.0, nu * nu + rho * B));
                            sLocal = min(sLocal, den > 1e-20 ? (B / den) : 0.0);
                        }
                    }
                }
                if (k > 0u && k + 1u < n && gp.invMass > 0.0) {
                    float3 dk = sBv[lid];
                    for (uint ci = 0u; ci < solveParams.capsuleCount; ++ci) {
                        HeadCapsule co = capsules[capBase + ci];
                        float3 cn, cen;
                        float cTarget;
                        evalCapsuleContact(gp.restPosition, co, solveParams.contactMargin, cn, cTarget, cen);
                        float gap = min(dot(cn, gp.restPosition - co.a) - co.radiusA,
                                        dot(cn, gp.restPosition - co.b) - co.radiusB) - solveParams.contactMargin;
                        float approach = -dot(cn, dk);
                        if (approach > gap) {
                            sLocal = min(sLocal, max(gap, 0.0) / max(approach, 1e-15));
                        }
                    }
                }
                sContactN[lid].z = sLocal;
            } else if (k == 0u && n >= 2u) {
                float3 parent = sPos[strandBaseL].xyz;
                sDLen[strandBaseL] = float4(0, 0, 0, 0);
                sContactN[strandBaseL] = float4(0, 0, 0, 0);

                for (uint i = 1u; i < n; ++i) {
                    uint idx = strandBaseL + i;
                    float segLen = max(sOld[idx - 1u].w, 1e-4);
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

                    sContactN[idx] = anyHit ? float4(lastN, maxFric) : float4(0, 0, 0, 0);
                    parent = parent + u * segLen;
                    sPos[idx].xyz = parent;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 5. Velocity update (DFTL history + friction on free guides; shared-s displacement & uniform speed cap on pinned guides).
        float3 vCandPinned = float3(0, 0, 0);
        if (active && !faultedIn) {
            if (tipPinned) {
                float s = 1.0;
                for (uint j = 0u; j < n; ++j) s = min(s, sContactN[strandBaseL + j].z);
                if (k == 0u || gp.invMass <= 0.0) {
                    x = gp.restPosition;
                    vCandPinned = float3(0, 0, 0);
                } else {
                    float3 xNew = gp.restPosition + s * sBv[lid];
                    vCandPinned = (xNew - x) / h;
                    x = xNew;
                }
                sDLen[lid].w = dot(vCandPinned, vCandPinned);
            } else {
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
        }
        GroupMemoryBarrierWithGroupSync();

        if (active && !faultedIn && tipPinned) {
            float maxV2 = solveParams.velCap * solveParams.velCap;
            for (uint j = 0u; j < n; ++j) maxV2 = max(maxV2, sDLen[strandBaseL + j].w);
            float vScale = solveParams.velCap / sqrt(maxV2);
            v = (k == 0u || gp.invMass <= 0.0) ? float3(0, 0, 0) : (vCandPinned * vScale);
        }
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

// Precompute display-alpha guide positions, validity flags, and frame deltas once per displayed frame
// (48k threads instead of 2.4M per-strand evaluations), keeping the working set compact in L2 cache.
[numthreads(64, 1, 1)]
void guideInterpCS(uint3 tid : SV_DispatchThreadID) {
    const uint stride = max(1u, displayParams.slotStride);
    const uint gIdx = tid.x / stride;
    const uint k = tid.x % stride;
    if (gIdx >= displayParams.guideCount) return;

    GuideStrand gs = guides[gIdx];
    if (k >= gs.pointCount) return;
    const uint pt = gs.firstPoint + k;

    GuidePoint rp = restPoints[pt];
    float bound = guideTravelBounds[gIdx];
    float3 pPrev = prevGuidePos[pt].xyz;
    float3 pCurr = currGuidePos[pt].xyz;
    float4 qPrev = prevGuideFrames[pt];
    float4 qCurr = currGuideFrames[pt];

    bool currOk = isValidVec3(pCurr, rp.restPosition, bound)
               && isValidQuat(qCurr)
               && isValidQuat(rp.restFrame);
    DisplayGuidePoint outPt;
    outPt.restPosPad = float4(rp.restPosition, 0.0);
    if (!currOk) {
        InterlockedOr(guideFaults[gIdx], 1u);
        outPt.dispPosOk = float4(rp.restPosition, -1.0);
        outPt.qDelta = float4(0, 0, 0, 1);
        displayGuides[pt] = outPt;
        return;
    }

    // If the previous tick snapshot held a poisoned state that the latest solve tick already
    // reset cleanly to rest, select the valid current snapshot instead of re-flagging a fault.
    bool prevOk = isValidVec3(pPrev, rp.restPosition, bound) && isValidQuat(qPrev);
    float3 safePrev = prevOk ? pPrev : pCurr;
    float4 safeQPrev = prevOk ? qPrev : qCurr;

    float alpha = displayParams.displayAlpha;
    float3 pDisp = lerp(safePrev, pCurr, alpha);
    float4 qDisp = nlerpHemisphere(safeQPrev, qCurr, alpha);
    float4 qDel = quatDelta(qDisp, rp.restFrame);
    bool dispOk = isValidVec3(pDisp, rp.restPosition, bound) && isValidQuat(qDel);
    if (!dispOk) {
        InterlockedOr(guideFaults[gIdx], 1u);
        outPt.dispPosOk = float4(rp.restPosition, -1.0);
        outPt.qDelta = float4(0, 0, 0, 1);
        displayGuides[pt] = outPt;
        return;
    }
    outPt.dispPosOk = float4(pDisp, bound);
    outPt.qDelta = qDel;
    displayGuides[pt] = outPt;
}

// Helper: sample pre-interpolated guide state at arc coordinate arcS (1 read on exact vertex hits, 2 on fractional).
bool sampleDisplayGuideAt(uint gid, float arcS,
                          out float3 outPos, out float3 outRestPos, out float4 outQDelta, out float outBound) {
    outPos = float3(0, 0, 0);
    outRestPos = float3(0, 0, 0);
    outQDelta = float4(0, 0, 0, 1);
    outBound = 0.5;
    if (gid >= displayParams.guideCount) return false;

    GuideStrand gs = guides[gid];
    if (gs.pointCount < 2u) return false;

    float sClamped = clamp(arcS, 0.0, 1.0);
    float gf = sClamped * float(gs.pointCount - 1u);
    uint gi = min(gs.pointCount - 2u, uint(gf));
    float ft = gf - float(gi);
    uint idx0 = gs.firstPoint + gi;

    if (ft < 1e-5 || ft > (1.0 - 1e-5)) {
        uint idx = (ft > 0.5) ? (idx0 + 1u) : idx0;
        DisplayGuidePoint dp = displayGuides[idx];
        if (dp.dispPosOk.w < 0.0) return false;
        outPos = dp.dispPosOk.xyz;
        outRestPos = dp.restPosPad.xyz;
        outQDelta = dp.qDelta;
        outBound = dp.dispPosOk.w;
        return true;
    }

    DisplayGuidePoint dp0 = displayGuides[idx0];
    DisplayGuidePoint dp1 = displayGuides[idx0 + 1u];
    if (dp0.dispPosOk.w < 0.0 || dp1.dispPosOk.w < 0.0) return false;
    outPos = lerp(dp0.dispPosOk.xyz, dp1.dispPosOk.xyz, ft);
    outRestPos = lerp(dp0.restPosPad.xyz, dp1.restPosPad.xyz, ft);
    outQDelta = nlerpHemisphere(dp0.qDelta, dp1.qDelta, ft);
    outBound = max(dp0.dispPosOk.w, dp1.dispPosOk.w);
    return true;
}

// Reconstruct display-alpha render strand vertices from 1..3 guides using pre-interpolated Bishop frame deltas.
// Writes renderPosCurr on every displayed frame and also renderPosPrev when sIdx >= resetHistoryFromStrand.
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
        if (!(w > 0.0) || gid >= displayParams.guideCount) continue;
        float3 gx, gr;
        float4 qDel;
        float gBound;
        if (sampleDisplayGuideAt(gid, rp.arcS, gx, gr, qDel, gBound)) {
            outPos += w * (gx + quatRotate(qDel, rp.restPosition - gr));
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
    if (sIdx >= displayParams.resetHistoryFromStrand) {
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
        if (!(w > 0.0) || gid >= displayParams.guideCount) continue;
        float3 gx, gr;
        float4 qDel;
        float gBound;
        if (sampleDisplayGuideAt(gid, b.arcS, gx, gr, qDel, gBound)) {
            outPos += w * (gx + quatRotate(qDel, rv.position - gr));
            outNrm += w * quatRotate(qDel, rv.normal);
            outTan += w * quatRotate(qDel, rv.tangent.xyz);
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
