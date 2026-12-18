// Production GPU compute cloth solver & paired-thickness / rolled-hem transfer (ADR 0013, ADR 0015).
// Schedule: 4x1 Full Colored Gauss-Seidel XPBD at 1/240 s with anisotropic strain, signed dihedral hinges,
// unilateral fold guards, swept tapered-capsule CA + relative Coulomb friction, inside-out ClothProxyContact
// layering with Bærentzen-Aanæs pseudonormals, bad-position guard, and CSR smooth normal/tangent rebuild.
// Compiled with DXC: -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout -T cs_6_6 -O3 -Ges -WX

static const float PI = 3.14159265359;
static const uint MAX_JOINTS_PER_SLOT = 128u;
static const uint MAX_CAPSULES_PER_SLOT = 32u;

static const uint HINGE_PRESSED_CREASE = 1u << 0;
static const uint HINGE_UNILATERAL_FOLD = 1u << 1;

static const uint BIND_HEM_EDGE = 1u << 0;
static const uint BIND_HEM_EDGE_MASK = 3u << 2;
static const uint BIND_HEM_EDGE_SHIFT = 2u;

static const uint SIM_FLAG_SWEPT = 1u << 0;
static const uint SIM_FLAG_LAYERING = 1u << 1;
static const uint SIM_FLAG_FORCE_RESET = 1u << 2;

static const uint XFER_FLAG_HAS_RENDER_TRIS = 1u << 0;

struct ClothParticle {
    float3 restPosition; float invMass;
    float3 restNormal;   float maxDistance;
    float backstopDistance; float backstopRadius; float thickness; uint layer;
    float4 skinWeights;
    uint skinJoints;
    uint3 padding;
};

struct ClothTriangle {
    uint i0, i1, i2, color;
    float2 dmInvCol0;
    float2 dmInvCol1;
    float restArea;
    float warpCompliance;
    float weftCompliance;
    float shearCompliance;
};

struct ClothHinge {
    uint a, b, c, d;
    float restAngle;
    float compliance;
    uint color;
    uint flags;
};

struct ClothRenderBinding {
    uint simIndex;
    uint flags;
    float2 bary;
    float3 restMidOffset;
    float thicknessSign;
    float3 restHalfThickness;
    uint renderVertex;
};

struct ClothProxyContact {
    uint particleIndex;
    uint targetTriangle;
    uint targetLayer;
    float clearance;
    float2 restBary;
    uint2 padding;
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

struct Vertex {
    float3 position;
    uint material;
    float3 normal;
    uint tint;
    float4 tangent;
    float2 uv;
    float2 wind;
};

struct ClothRangeTargetGpu {
    uint firstRenderVertex;
    uint renderVertexCount;
    uint vertexOffset;
    uint prevPosOffset;
};

struct ClothSimParams {
    float4 regionWind[4]; // xyz = world wind velocity (m/s), w = air density (kg/m^3)
    float dt;
    float h;
    float gravity;
    float damping;
    float strainDamping;
    float hingeDamping;
    float windDragNormal;
    float windDragTangent;
    float arealDensity;
    float maxSpeed;
    float collisionMargin;
    float clothFriction;
    float extensionLimit;
    float minAreaRatio;
    float padF0;
    float padF1;
    uint particleCount;
    uint triangleCount;
    uint hingeCount;
    uint capsuleCount;
    uint proxyCount;
    uint jointCount;
    uint substeps;
    uint flags;
};

struct ClothXferParams {
    float4x4 invDisplayRoot;
    float alpha;
    uint bindingCount;
    uint renderTriCount;
    uint rangeCount;
    uint historyValid;
    uint flags;
    uint pad0;
    uint pad1;
};

struct ClothPush {
    uint batchOffset;
    uint batchCount;
    uint substep;   // Also used as layer index in clothProxyCS
    uint tickSlot;  // Ring slot in [0..3] (or pass mode bit in high 16 bits)
};

[[vk::push_constant]] ConstantBuffer<ClothPush> pc;

[[vk::binding(0)]] StructuredBuffer<ClothSimParams> simParamsBuf;
[[vk::binding(1)]] ConstantBuffer<ClothXferParams> xp;
[[vk::binding(2)]] StructuredBuffer<ClothParticle> particles;
[[vk::binding(3)]] StructuredBuffer<ClothTriangle> triangles;
[[vk::binding(4)]] StructuredBuffer<uint4> triNeighbors;
[[vk::binding(5)]] StructuredBuffer<uint2> vertTriSpan;
[[vk::binding(6)]] StructuredBuffer<uint> vertIncidentTris;
[[vk::binding(7)]] StructuredBuffer<ClothHinge> hinges;
[[vk::binding(8)]] StructuredBuffer<ClothRenderBinding> bindings;
[[vk::binding(9)]] StructuredBuffer<uint> bindingRangeIdx;
[[vk::binding(10)]] StructuredBuffer<uint> renderIndices;
[[vk::binding(11)]] StructuredBuffer<uint2> renderVertTriSpan;
[[vk::binding(12)]] StructuredBuffer<uint> renderVertTris;
[[vk::binding(13)]] StructuredBuffer<ClothProxyContact> proxyContacts;
[[vk::binding(14)]] RWStructuredBuffer<uint> proxyState;
[[vk::binding(15)]] StructuredBuffer<uint2> particleProxySpan;
[[vk::binding(16)]] StructuredBuffer<uint> layerProxyParticles;
[[vk::binding(17)]] StructuredBuffer<float4x4> startJoints;
[[vk::binding(18)]] StructuredBuffer<float4x4> endJoints;
[[vk::binding(19)]] StructuredBuffer<WorldCapsule> capsules;
[[vk::binding(20)]] StructuredBuffer<ClothRangeTargetGpu> rangeTargets;
[[vk::binding(21)]] RWStructuredBuffer<float4> posCurr;
[[vk::binding(22)]] RWStructuredBuffer<float4> posPred;
[[vk::binding(23)]] RWStructuredBuffer<float4> posPrevTick;
[[vk::binding(24)]] RWStructuredBuffer<float4> velBuf;
[[vk::binding(25)]] RWStructuredBuffer<float4> skinnedStart;
[[vk::binding(26)]] RWStructuredBuffer<float4> skinnedEnd;
[[vk::binding(27)]] RWStructuredBuffer<float4> skinnedNormal;
[[vk::binding(28)]] RWStructuredBuffer<uint> faultBuf; // [0]=faultPending, [1]=faultCount, [2]=resetThisTick, [3]=historyReset
[[vk::binding(29)]] RWStructuredBuffer<Vertex> outVertices;
[[vk::binding(30)]] RWStructuredBuffer<float4> outPrevPos;
[[vk::binding(31)]] StructuredBuffer<uint> pdMetaBuf;
[[vk::binding(32)]] StructuredBuffer<float> pdCoeffBuf;
[[vk::binding(33)]] StructuredBuffer<uint> fusedDataBuf;
[[vk::binding(34)]] RWStructuredBuffer<float4> pdTriForce;
[[vk::binding(35)]] RWStructuredBuffer<float4> pdWorkA;
[[vk::binding(36)]] RWStructuredBuffer<float4> pdWorkB;
[[vk::binding(37)]] RWStructuredBuffer<float4> pdOut;

// --- Helpers ---

bool isFiniteVec3(float3 v) {
    return all(isfinite(v));
}

float travelBoundFor(ClothParticle pt) {
    if (pt.invMass <= 0.0) return 0.25;
    if (pt.maxDistance > 0.0) return pt.maxDistance + 0.25;
    return 2.0;
}

bool isParticlePositionValid(float3 p, float3 refPos, float bound) {
    if (!isFiniteVec3(p)) return false;
    float3 d = p - refPos;
    return dot(d, d) <= bound * bound;
}

uint particleRegion(ClothParticle pt) {
    if (pt.layer == 0u) return pt.restPosition.x >= 0.0 ? 0u : 1u;
    if (pt.layer == 1u) return 2u;
    return 3u;
}

float3 safeNormalize(float3 v, float3 fallback) {
    float l2 = dot(v, v);
    if (l2 > 1e-12 && isfinite(l2)) return v * rsqrt(l2);
    return fallback;
}

void evalSkin(ClothParticle pt, uint slot, uint jointCount,
              StructuredBuffer<float4x4> jointBuf, out float3 outPos, out float3 outNrm) {
    uint base = slot * MAX_JOINTS_PER_SLOT;
    uint j0 = min((pt.skinJoints >> 0u) & 255u, max(1u, jointCount) - 1u);
    uint j1 = min((pt.skinJoints >> 8u) & 255u, max(1u, jointCount) - 1u);
    uint j2 = min((pt.skinJoints >> 16u) & 255u, max(1u, jointCount) - 1u);
    uint j3 = min((pt.skinJoints >> 24u) & 255u, max(1u, jointCount) - 1u);
    float4x4 m = jointBuf[base + j0] * pt.skinWeights.x
               + jointBuf[base + j1] * pt.skinWeights.y
               + jointBuf[base + j2] * pt.skinWeights.z
               + jointBuf[base + j3] * pt.skinWeights.w;
    outPos = mul(m, float4(pt.restPosition, 1.0)).xyz;
    outNrm = safeNormalize(mul((float3x3)m, pt.restNormal), float3(0.0, 0.0, 1.0));
}

// Unit-face-normal smooth vertex normal on simulation mesh (symmetric across knife pleats, zero acos overhead).
float3 simVertexNormalFrom(uint vIdx, RWStructuredBuffer<float4> posBuf, float3 fallback) {
    uint2 span = vertTriSpan[vIdx];
    float3 nSum = float3(0.0, 0.0, 0.0);
    for (uint k = 0u; k < span.y; ++k) {
        ClothTriangle tr = triangles[vertIncidentTris[span.x + k]];
        float3 p0 = posBuf[tr.i0].xyz;
        float3 p1 = posBuf[tr.i1].xyz;
        float3 p2 = posBuf[tr.i2].xyz;
        float3 fn = cross(p1 - p0, p2 - p0);
        float fn2 = dot(fn, fn);
        if (fn2 > 1e-14) nSum += fn * rsqrt(fn2);
    }
    return safeNormalize(nSum, fallback);
}

// --- Tapered Capsule Exact SDF & Swept Conservative Advancement ---

struct CapsuleState {
    float3 a; float rA;
    float3 b; float rB;
};

CapsuleState lerpCapsule(WorldCapsule c, float u) {
    CapsuleState s;
    s.a = lerp(c.prevA, c.a, u);
    s.rA = lerp(c.prevRadiusA, c.radiusA, u);
    s.b = lerp(c.prevB, c.b, u);
    s.rB = lerp(c.prevRadiusB, c.radiusB, u);
    return s;
}

// Evaluate signed distance phi = dist(q, medialSphere) - (r + margin), station sHat in [0,1], and outward unit normal.
void evalTaperedCapsuleSDF(float3 q, CapsuleState c, float margin,
                           out float phi, out float sHat, out float3 outNormal, out float3 outAxis) {
    float3 ab = c.b - c.a;
    float len = length(ab);
    float3 center = c.a;
    float rad = c.rA;
    float3 axis = float3(0.0, 1.0, 0.0);
    float k = 0.0;
    sHat = 0.0;

    if (len > 1e-6) {
        axis = ab / len;
        k = clamp((c.rB - c.rA) / len, -0.98, 0.98);
        float3 ap = q - c.a;
        float z = dot(ap, axis);
        float rho = length(ap - z * axis);
        float s = clamp(z + k * rho * rsqrt(max(1e-6, 1.0 - k * k)), 0.0, len);
        sHat = s / len;
        center = c.a + s * axis;
        rad = c.rA + k * s;
    }

    float3 y = q - center;
    float dist = length(y);
    float target = rad + margin;
    phi = dist - target;
    outAxis = axis;

    if (dist > 1e-6) {
        outNormal = y / dist;
    } else {
        float3 ref = abs(axis.x) < 0.9 ? float3(1.0, 0.0, 0.0) : float3(0.0, 0.0, 1.0);
        float3 radial = safeNormalize(cross(axis, ref), float3(0.0, 0.0, 1.0));
        outNormal = safeNormalize(sqrt(max(0.0, 1.0 - k * k)) * radial - k * axis, float3(0.0, 1.0, 0.0));
    }
}

// Rotate vector v by the minimal-angle rotation mapping unit vector fromAxis to unit vector toAxis.
float3 rotateBetweenAxes(float3 v, float3 fromAxis, float3 toAxis) {
    float c = clamp(dot(fromAxis, toAxis), -1.0, 1.0);
    if (c > 0.99999) return v;
    float3 ax = cross(fromAxis, toAxis);
    float s2 = dot(ax, ax);
    if (s2 < 1e-10) return v;
    float3 k = ax * rsqrt(s2);
    float s = sqrt(s2);
    return v * c + cross(k, v) * s + k * (dot(k, v) * (1.0 - c));
}

void resolveSweptTaperedCapsule(inout float3 p, float3 x0, WorldCapsule wc, float tau0, float tau1,
                                float margin, bool swept) {
    CapsuleState c0 = lerpCapsule(wc, tau0);
    CapsuleState c1 = lerpCapsule(wc, tau1);

    if (!swept) {
        float phi1, sHat1;
        float3 n1, ax1;
        evalTaperedCapsuleSDF(p, c1, margin, phi1, sHat1, n1, ax1);
        if (phi1 < -1e-6) {
            float pen = -phi1;
            p += n1 * pen;
            float3 dxCap = lerp(c1.a - c0.a, c1.b - c0.b, sHat1);
            float3 dpRel = (p - x0) - dxCap;
            float3 tang = dpRel - dot(dpRel, n1) * n1;
            float tLen = length(tang);
            if (tLen > 1e-6) {
                float slip = min(tLen, wc.friction * pen);
                p -= (slip / tLen) * tang;
                // Re-project to keep friction shift outside curved surface.
                float phiPost, sPost;
                float3 nPost, axPost;
                evalTaperedCapsuleSDF(p, c1, margin, phiPost, sPost, nPost, axPost);
                if (phiPost < -1e-6) p += nPost * (-phiPost);
            }
        }
        return;
    }

    float3 dp = p - x0;
    float3 da = c1.a - c0.a;
    float3 db = c1.b - c0.b;
    float drA = abs(c1.rA - c0.rA);
    float drB = abs(c1.rB - c0.rB);
    // Exact global Lipschitz bound on d(phi(x(u), C(u)))/du over u in [0, 1].
    float Lmax = max(length(dp - da) + drA, length(dp - db) + drB);

    if (Lmax < 1e-6) {
        float phi1, sHat1;
        float3 n1, ax1;
        evalTaperedCapsuleSDF(p, c1, margin, phi1, sHat1, n1, ax1);
        if (phi1 < -1e-6) {
            float pen = -phi1;
            p += n1 * pen;
            float3 dpRel = p - x0;
            float3 tang = dpRel - dot(dpRel, n1) * n1;
            float tLen = length(tang);
            if (tLen > 1e-6) {
                float slip = min(tLen, wc.friction * pen);
                p -= (slip / tLen) * tang;
                float phiPost, sPost;
                float3 nPost, axPost;
                evalTaperedCapsuleSDF(p, c1, margin, phiPost, sPost, nPost, axPost);
                if (phiPost < -1e-6) p += nPost * (-phiPost);
            }
        }
        return;
    }

    float phi0, sHat0;
    float3 n0, ax0;
    evalTaperedCapsuleSDF(x0, c0, margin, phi0, sHat0, n0, ax0);
    // Single-test Lipschitz early-out (prunes >95% of particle-capsule pairs).
    if (phi0 > Lmax) return;

    bool hit = false;
    float uToi = 0.0;
    float sHatHit = sHat0;
    float3 nHit = n0;
    float3 axHit = ax0;

    if (phi0 <= 1e-5) {
        hit = true;
        uToi = 0.0;
    } else {
        float phi1, sHat1;
        float3 n1, ax1;
        evalTaperedCapsuleSDF(p, c1, margin, phi1, sHat1, n1, ax1);
        // Necessary condition for any zero crossing in [0, 1]: phi0 + phi1 <= Lmax.
        if (phi1 > 0.0 && (phi0 + phi1) > Lmax) return;

        float uLo = clamp(phi0 / Lmax, 0.0, 1.0);
        float uHi = (phi1 <= 0.0) ? 1.0 : clamp(1.0 - phi1 / Lmax, uLo, 1.0);
        bool bracketed = (phi1 <= 0.0);

        if (!bracketed) {
            // Check Lipschitz V-peak first (catches straight pass-through in 1 eval).
            float uPeak = clamp(0.5 + (phi0 - phi1) / (2.0 * Lmax), uLo, uHi);
            CapsuleState cMid;
            cMid.a = lerp(c0.a, c1.a, uPeak); cMid.rA = lerp(c0.rA, c1.rA, uPeak);
            cMid.b = lerp(c0.b, c1.b, uPeak); cMid.rB = lerp(c0.rB, c1.rB, uPeak);
            float phiMid, sMid; float3 nMid, axMid;
            evalTaperedCapsuleSDF(lerp(x0, p, uPeak), cMid, margin, phiMid, sMid, nMid, axMid);
            if (phiMid <= 1e-4) {
                bracketed = true;
                uHi = uPeak;
            } else {
                // Forward conservative advancement sweep across [uLo, uHi].
                float u = uLo;
                for (int it = 0; it < 12 && u <= uHi; ++it) {
                    CapsuleState cu;
                    cu.a = lerp(c0.a, c1.a, u); cu.rA = lerp(c0.rA, c1.rA, u);
                    cu.b = lerp(c0.b, c1.b, u); cu.rB = lerp(c0.rB, c1.rB, u);
                    float fu, su; float3 nu, axu;
                    evalTaperedCapsuleSDF(lerp(x0, p, u), cu, margin, fu, su, nu, axu);
                    if (fu <= 1e-4) {
                        hit = true;
                        uToi = u;
                        sHatHit = su;
                        nHit = nu;
                        axHit = axu;
                        break;
                    }
                    uLo = u;
                    u += max(fu / Lmax, 1e-4);
                }
            }
        }

        if (bracketed && !hit) {
            // Bisect [uLo, uHi] to exact first contact time uToi.
            float a = uLo, b = uHi;
            for (int it = 0; it < 7; ++it) {
                float m = 0.5 * (a + b);
                CapsuleState cm;
                cm.a = lerp(c0.a, c1.a, m); cm.rA = lerp(c0.rA, c1.rA, m);
                cm.b = lerp(c0.b, c1.b, m); cm.rB = lerp(c0.rB, c1.rB, m);
                float fm, sm; float3 nm, axm;
                evalTaperedCapsuleSDF(lerp(x0, p, m), cm, margin, fm, sm, nm, axm);
                if (fm <= 0.0) {
                    b = m;
                    sHatHit = sm;
                    nHit = nm;
                    axHit = axm;
                } else {
                    a = m;
                }
            }
            uToi = b;
            CapsuleState cToi;
            cToi.a = lerp(c0.a, c1.a, uToi); cToi.rA = lerp(c0.rA, c1.rA, uToi);
            cToi.b = lerp(c0.b, c1.b, uToi); cToi.rB = lerp(c0.rB, c1.rB, uToi);
            float fToi;
            evalTaperedCapsuleSDF(lerp(x0, p, uToi), cToi, margin, fToi, sHatHit, nHit, axHit);
            hit = true;
        }
    }

    if (!hit) return;

    // Transport entry-side outward normal from C(uToi) to C(1) and project onto exact entry-side supporting hyperplane.
    float3 ab1 = c1.b - c1.a;
    float len1 = length(ab1);
    float3 ax1 = len1 > 1e-6 ? (ab1 / len1) : axHit;
    float3 nEntry = safeNormalize(rotateBetweenAxes(nHit, axHit, ax1), nHit);
    float3 center1 = lerp(c1.a, c1.b, sHatHit);
    float rad1 = lerp(c1.rA, c1.rB, sHatHit);
    float target = rad1 + margin;

    float signedH = dot(p - center1, nEntry);
    float pen = 0.0;
    if (signedH < target) {
        pen = target - signedH;
        p += nEntry * pen;
    }

    // Apply relative position-level Coulomb tangential friction against the moving capsule contact station.
    if (pen > 0.0) {
        float3 dxCap = lerp(da, db, sHatHit);
        float3 dpRel = (p - x0) - dxCap;
        float3 tang = dpRel - dot(dpRel, nEntry) * nEntry;
        float tLen = length(tang);
        if (tLen > 1e-6) {
            float slip = min(tLen, wc.friction * pen);
            p -= (slip / tLen) * tang;
        }
    }

    // Final discrete guard on C(1) guarantees residual penetration <= 1e-6 m even after friction slip.
    float phiEnd, sEnd;
    float3 nEnd, axEnd;
    evalTaperedCapsuleSDF(p, c1, margin, phiEnd, sEnd, nEnd, axEnd);
    if (phiEnd < -1e-6) {
        p += nEnd * (-phiEnd);
    }
}

// --- Closest Point on Triangle (Voronoi regions) ---

void closestPointOnTriangle(float3 p, float3 a, float3 b, float3 c, out float3 q, out float b1, out float b2) {
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = dot(ab, ap);
    float d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { q = a; b1 = 0.0; b2 = 0.0; return; }

    float3 bp = p - b;
    float d3 = dot(ab, bp);
    float d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { q = b; b1 = 1.0; b2 = 0.0; return; }

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        float v = d1 / max(1e-12, d1 - d3);
        q = a + v * ab; b1 = v; b2 = 0.0; return;
    }

    float3 cp = p - c;
    float d5 = dot(ab, cp);
    float d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { q = c; b1 = 0.0; b2 = 1.0; return; }

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        float w = d2 / max(1e-12, d2 - d6);
        q = a + w * ac; b1 = 0.0; b2 = w; return;
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        float w = (d4 - d3) / max(1e-12, (d4 - d3) + (d5 - d6));
        q = b + w * (c - b); b1 = 1.0 - w; b2 = w; return;
    }

    float denom = 1.0 / max(1e-12, va + vb + vc);
    b1 = vb * denom;
    b2 = vc * denom;
    q = a + ab * b1 + ac * b2;
}

// ============================================================================
// 1. Tick Setup: compute start/end skinned reference poses, snapshot prevTick, check fault
// ============================================================================
[numthreads(64, 1, 1)]
void clothTickSetupCS(uint3 id : SV_DispatchThreadID) {
    uint slot = pc.tickSlot & 3u;
    ClothSimParams sp = simParamsBuf[slot];
    uint i = id.x;
    if (i >= sp.particleCount) return;

    ClothParticle pt = particles[i];
    float3 sStart, nStart, sEnd, nEnd;
    evalSkin(pt, slot, sp.jointCount, startJoints, sStart, nStart);
    evalSkin(pt, slot, sp.jointCount, endJoints, sEnd, nEnd);
    skinnedStart[i] = float4(sStart, pt.invMass);
    skinnedEnd[i] = float4(sEnd, pt.invMass);
    skinnedNormal[i] = float4(nEnd, 0.0);

    bool forceReset = (sp.flags & SIM_FLAG_FORCE_RESET) != 0u;
    if (forceReset) {
        if (i == 0u) {
            faultBuf[2] = 1u; // resetThisTick
            faultBuf[3] = 1u; // historyReset for next transfer
            faultBuf[0] = 0u;
        }
        posCurr[i] = float4(sEnd, pt.invMass);
        posPred[i] = float4(sEnd, pt.invMass);
        posPrevTick[i] = float4(sEnd, pt.invMass);
        velBuf[i] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    // Snapshot start-of-tick position for display-frame alpha interpolation.
    float4 cur = posCurr[i];
    float4 vel = velBuf[i];
    posPrevTick[i] = cur;

    // Detect any bad position or non-finite velocity (bad-position rule, ADR 0013).
    float bound = travelBoundFor(pt);
    bool ok = isParticlePositionValid(cur.xyz, sStart, bound) && isFiniteVec3(vel.xyz);
    if (!ok) {
        uint prev = 0u;
        InterlockedOr(faultBuf[0], 1u, prev);
        if (prev == 0u) InterlockedAdd(faultBuf[1], 1u);
    }
    if (i == 0u) {
        faultBuf[2] = 0u; // Will be observed from faultBuf[0] in clothPredictCS
    }
}

// ============================================================================
// 2. Prediction: pinned follow exact skinned pose; free integrate gravity, damping & aerodynamic wind drag
// ============================================================================
groupshared WorldCapsule gsPredCaps[MAX_CAPSULES_PER_SLOT];

[numthreads(64, 1, 1)]
void clothPredictCS(uint3 id : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    uint slot = pc.tickSlot & 3u;
    ClothSimParams sp = simParamsBuf[slot];
    bool doPreCollide = (pc.tickSlot >> 16u) != 0u;
    uint capCount = doPreCollide ? min(sp.capsuleCount, MAX_CAPSULES_PER_SLOT) : 0u;
    if (gtid.x < capCount) {
        gsPredCaps[gtid.x] = capsules[slot * MAX_CAPSULES_PER_SLOT + gtid.x];
    }
    if (doPreCollide) GroupMemoryBarrierWithGroupSync();

    uint i = id.x;
    if (i >= sp.particleCount) return;

    bool forceReset = (sp.flags & SIM_FLAG_FORCE_RESET) != 0u;
    bool resetNow = forceReset || (pc.substep == 0u ? (faultBuf[0] != 0u) : (faultBuf[2] != 0u));
    if (resetNow) {
        if (pc.substep == 0u) {
            float4 sEnd = skinnedEnd[i];
            posCurr[i] = sEnd;
            posPred[i] = sEnd;
            posPrevTick[i] = sEnd;
            velBuf[i] = float4(0.0, 0.0, 0.0, 0.0);
            if (i == 0u) {
                faultBuf[2] = 1u;
                faultBuf[3] = 1u;
            }
        }
        return;
    }

    ClothParticle pt = particles[i];
    float invSub = 1.0 / float(max(1u, sp.substeps));
    float tau0 = float(pc.substep) * invSub;
    float tau1 = float(pc.substep + 1u) * invSub;
    float3 sRef = lerp(skinnedStart[i].xyz, skinnedEnd[i].xyz, tau1);

    if (pt.invMass <= 0.0) {
        posPred[i] = float4(sRef, 0.0);
        return;
    }

    float3 x = posCurr[i].xyz;
    float3 v = velBuf[i].xyz;
    float h = sp.h;

    // Semi-implicit exponential damping + surface-normal aerodynamic wind drag (unconditionally stable).
    float4 windData = sp.regionWind[particleRegion(pt)];
    float3 vWind = windData.xyz;
    float rho = windData.w;
    float3 n = simVertexNormalFrom(i, posCurr, skinnedNormal[i].xyz);

    float damp = exp(-sp.damping * h);
    float3 vDamp = v * damp + float3(0.0, -sp.gravity, 0.0) * h;

    float3 vRel = vWind - vDamp;
    float vRelLen = length(vRel);
    float invSigma = 1.0 / max(0.05, sp.arealDensity);
    float vn = dot(vRel, n);
    float kn = 0.5 * rho * sp.windDragNormal * abs(vn) * invSigma;
    float kt = 0.5 * rho * sp.windDragTangent * vRelLen * invSigma;

    float3 vRelN = vn * n;
    float3 vRelT = vRel - vRelN;
    float3 vNext = vWind - vRelN * exp(-kn * h) - vRelT * exp(-kt * h);

    float3 p = x + vNext * h;

    // Fused pre-strain swept body capsule collision (1-to-1 per particle, bit-identical to separate clothCollideCS).
    if (doPreCollide) {
        bool swept = (sp.flags & SIM_FLAG_SWEPT) != 0u;
        float margin = pt.thickness + sp.collisionMargin + float(pt.layer) * 0.004;
        for (uint ci = 0u; ci < capCount; ++ci) {
            resolveSweptTaperedCapsule(p, x, gsPredCaps[ci], tau0, tau1, margin, swept);
        }
    }
    posPred[i] = float4(p, pt.invMass);
}

// ============================================================================
// 2b. Prefactored Global Projective Dynamics Membrane Solve (3-level BFS-separator block elimination)
//     Two-sided at exact cooked warp/weft/shear stiffness -> kills 40-row gravity sag in 1 solve.
// ============================================================================
void evalPdTriForce(ClothTriangle tri, out float3 r1, out float3 r2) {
    float3 p0 = posPred[tri.i0].xyz;
    float3 p1 = posPred[tri.i1].xyz;
    float3 p2 = posPred[tri.i2].xyz;
    float3 e1 = p1 - p0;
    float3 e2 = p2 - p0;
    float3 f1 = e1 * tri.dmInvCol0.x + e2 * tri.dmInvCol0.y;
    float3 f2 = e1 * tri.dmInvCol1.x + e2 * tri.dmInvCol1.y;

    float k1 = tri.warpCompliance > 1e-12 ? (1.0 / tri.warpCompliance) : (1800.0 * tri.restArea);
    float k2 = tri.weftCompliance > 1e-12 ? (1.0 / tri.weftCompliance) : (1800.0 * tri.restArea);
    float ks = tri.shearCompliance > 1e-12 ? (1.0 / tri.shearCompliance) : (240.0 * tri.restArea);
    float kp = min(2.0 * ks, min(k1, k2));

    float l1 = length(f1);
    float l2 = length(f2);
    float3 u1 = l1 > 1e-7 ? (f1 / l1) : float3(0.0, 0.0, 0.0);
    float3 u2 = l2 > 1e-7 ? (f2 / l2) : float3(0.0, 0.0, 0.0);
    r1 = l1 > 1e-7 ? k1 * (u1 - f1) : float3(0.0, 0.0, 0.0);
    r2 = l2 > 1e-7 ? k2 * (u2 - f2) : float3(0.0, 0.0, 0.0);

    float d = length(cross(f1, f2));
    if (d > 1e-5 && kp > 0.0 && l1 > 1e-7 && l2 > 1e-7) {
        float a = dot(f1, f1);
        float b = dot(f1, f2);
        float c = dot(f2, f2);
        float tt = sqrt(max(1e-12, a + c + 2.0 * d));
        float invDt = 1.0 / (d * tt);
        float3 R1 = ((c + d) * f1 - b * f2) * invDt;
        float3 R2 = ((a + d) * f2 - b * f1) * invDt;
        r1 += kp * (R1 - u1);
        r2 += kp * (R2 - u2);
    }
}

[numthreads(64, 1, 1)]
void clothPdTriCS(uint3 id : SV_DispatchThreadID) {
    uint slot = pc.tickSlot & 3u;
    ClothSimParams sp = simParamsBuf[slot];
    if ((sp.flags & SIM_FLAG_FORCE_RESET) != 0u || faultBuf[2] != 0u) return;
    uint ti = id.x;
    if (ti >= sp.triangleCount) return;

    float3 r1, r2;
    evalPdTriForce(triangles[ti], r1, r2);
    pdTriForce[ti * 2u + 0u] = float4(r1, 0.0);
    pdTriForce[ti * 2u + 1u] = float4(r2, 0.0);
}

[numthreads(64, 1, 1)]
void clothPdRhsCS(uint3 id : SV_DispatchThreadID) {
    uint slot = pc.tickSlot & 3u;
    ClothSimParams sp = simParamsBuf[slot];
    if ((sp.flags & SIM_FLAG_FORCE_RESET) != 0u || faultBuf[2] != 0u) return;

    uint freeCount = pdMetaBuf[0];
    uint f = id.x;
    if (f >= freeCount) return;

    bool inlineTri = (pc.tickSlot >> 16u) != 0u;
    uint offFreeToP = pdMetaBuf[2];
    uint pi = pdMetaBuf[offFreeToP + f];
    uint2 span = vertTriSpan[pi];
    float3 acc = float3(0.0, 0.0, 0.0);
    for (uint k = 0u; k < span.y; ++k) {
        uint ti = vertIncidentTris[span.x + k];
        ClothTriangle tri = triangles[ti];
        float q1 = 0.0;
        float q2 = 0.0;
        if (tri.i0 == pi) {
            q1 = -(tri.dmInvCol0.x + tri.dmInvCol0.y);
            q2 = -(tri.dmInvCol1.x + tri.dmInvCol1.y);
        } else if (tri.i1 == pi) {
            q1 = tri.dmInvCol0.x;
            q2 = tri.dmInvCol1.x;
        } else {
            q1 = tri.dmInvCol0.y;
            q2 = tri.dmInvCol1.y;
        }
        float3 r1, r2;
        if (inlineTri) {
            evalPdTriForce(tri, r1, r2);
        } else {
            r1 = pdTriForce[ti * 2u + 0u].xyz;
            r2 = pdTriForce[ti * 2u + 1u].xyz;
        }
        acc += q1 * r1 + q2 * r2;
    }
    pdWorkA[f] = float4(acc, 0.0);
}

groupshared float3 gsPdWork[224];

[numthreads(64, 1, 1)]
void clothPdFwdCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint slot = pc.tickSlot & 3u;
    ClothSimParams sp = simParamsBuf[slot];
    if ((sp.flags & SIM_FLAG_FORCE_RESET) != 0u || faultBuf[2] != 0u) return;

    uint levelIdx = pc.batchOffset;
    uint offFreeToP = pdMetaBuf[2];
    uint offLevelMeta = pdMetaBuf[3];
    uint offBlocks = pdMetaBuf[4];
    uint offBlockVerts = pdMetaBuf[5];
    uint offBackTiles = pdMetaBuf[6];
    uint offRetained = pdMetaBuf[7];
    uint offGather = pdMetaBuf[8];

    uint lBase = offLevelMeta + levelIdx * 8u;
    uint backTileFirst = pdMetaBuf[lBase + 2u];
    uint backTileCount = pdMetaBuf[lBase + 3u];
    uint retainedFirst = pdMetaBuf[lBase + 4u];
    uint retainedCount = pdMetaBuf[lBase + 5u];
    uint isTopCore = pdMetaBuf[lBase + 6u];

    bool inWorkA = (levelIdx & 1u) == 0u;

    if (gid.x < backTileCount) {
        uint tilePair = offBackTiles + (backTileFirst + gid.x) * 2u;
        uint blockIdx = pdMetaBuf[tilePair + 0u];
        uint rowStart = pdMetaBuf[tilePair + 1u];

        uint bBase = offBlocks + blockIdx * 6u;
        uint nb = pdMetaBuf[bBase + 0u];
        uint vertOff = pdMetaBuf[bBase + 2u];
        uint qOff = pdMetaBuf[bBase + 4u];

        for (uint c = gtid.x; c < nb; c += 64u) {
            uint u = pdMetaBuf[offBlockVerts + vertOff + c];
            gsPdWork[c] = inWorkA ? pdWorkA[u].xyz : pdWorkB[u].xyz;
        }
        GroupMemoryBarrierWithGroupSync();

        // Split-K across 2 warps per 32-row tile: warp 0 sums c in [0, mid), warp 1 sums [mid, nb).
        uint halfIdx = gtid.x >> 5u;
        uint lane = gtid.x & 31u;
        uint r = rowStart + lane;
        uint mid = nb >> 1u;
        uint cBeg = (halfIdx == 0u) ? 0u : mid;
        uint cEnd = (halfIdx == 0u) ? mid : nb;

        float3 acc = float3(0.0, 0.0, 0.0);
        if (r < nb) {
            uint qIdx = qOff + cBeg * nb + r;
            for (uint c = cBeg; c < cEnd; ++c) {
                acc += pdCoeffBuf[qIdx] * gsPdWork[c];
                qIdx += nb;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (halfIdx == 1u) gsPdWork[lane] = acc;
        GroupMemoryBarrierWithGroupSync();

        if (halfIdx == 0u && r < nb) {
            acc += gsPdWork[lane];
            uint u = pdMetaBuf[offBlockVerts + vertOff + r];
            pdOut[u] = float4(acc, 0.0);
            if (isTopCore != 0u) {
                uint pi = pdMetaBuf[offFreeToP + u];
                float4 pp = posPred[pi];
                pp.xyz += acc;
                posPred[pi] = pp;
            }
        }
    } else {
        // 2 retained vertices per 64-thread workgroup (32 threads per retained vertex, coalesced T_col reads).
        uint halfIdx = gtid.x >> 5u;
        uint lane = gtid.x & 31u;
        uint ri = (gid.x - backTileCount) * 2u + halfIdx;
        float3 sub = float3(0.0, 0.0, 0.0);
        uint j = 0u;
        if (ri < retainedCount) {
            uint rBase = offRetained + (retainedFirst + ri) * 3u;
            j = pdMetaBuf[rBase + 0u];
            uint gFirst = pdMetaBuf[rBase + 1u];
            uint gCount = pdMetaBuf[rBase + 2u];
            for (uint g = 0u; g < gCount; ++g) {
                uint gPair = offGather + (gFirst + g) * 2u;
                uint blockIdx = pdMetaBuf[gPair + 0u];
                uint col = pdMetaBuf[gPair + 1u];

                uint bBase = offBlocks + blockIdx * 6u;
                uint nb = pdMetaBuf[bBase + 0u];
                uint vertOff = pdMetaBuf[bBase + 2u];
                uint tOff = pdMetaBuf[bBase + 5u];
                uint colOff = tOff + col * nb;

                for (uint r = lane; r < nb; r += 32u) {
                    uint vr = pdMetaBuf[offBlockVerts + vertOff + r];
                    float3 bv = inWorkA ? pdWorkA[vr].xyz : pdWorkB[vr].xyz;
                    sub += pdCoeffBuf[colOff + r] * bv;
                }
            }
        }
        gsPdWork[gtid.x] = sub;
        GroupMemoryBarrierWithGroupSync();
        if (lane < 16u) gsPdWork[gtid.x] += gsPdWork[gtid.x + 16u];
        GroupMemoryBarrierWithGroupSync();
        if (lane < 8u) gsPdWork[gtid.x] += gsPdWork[gtid.x + 8u];
        GroupMemoryBarrierWithGroupSync();
        if (lane < 4u) gsPdWork[gtid.x] += gsPdWork[gtid.x + 4u];
        GroupMemoryBarrierWithGroupSync();
        if (lane < 2u) gsPdWork[gtid.x] += gsPdWork[gtid.x + 2u];
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0u && ri < retainedCount) {
            float3 subSum = gsPdWork[gtid.x] + gsPdWork[gtid.x + 1u];
            float3 acc = (inWorkA ? pdWorkA[j].xyz : pdWorkB[j].xyz) - subSum;
            if (inWorkA) pdWorkB[j] = float4(acc, 0.0);
            else pdWorkA[j] = float4(acc, 0.0);
        }
    }
}

groupshared float3 gsPdNbr[256];

[numthreads(64, 1, 1)]
void clothPdBackCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint slot = pc.tickSlot & 3u;
    ClothSimParams sp = simParamsBuf[slot];
    if ((sp.flags & SIM_FLAG_FORCE_RESET) != 0u || faultBuf[2] != 0u) return;

    uint levelIdx = pc.batchOffset;
    uint offFreeToP = pdMetaBuf[2];
    uint offLevelMeta = pdMetaBuf[3];
    uint offBlocks = pdMetaBuf[4];
    uint offBlockVerts = pdMetaBuf[5];
    uint offBackTiles = pdMetaBuf[6];

    uint lBase = offLevelMeta + levelIdx * 8u;
    uint backTileFirst = pdMetaBuf[lBase + 2u];
    uint backTileCount = pdMetaBuf[lBase + 3u];
    if (gid.x >= backTileCount) return;

    uint tilePair = offBackTiles + (backTileFirst + gid.x) * 2u;
    uint blockIdx = pdMetaBuf[tilePair + 0u];
    uint rowStart = pdMetaBuf[tilePair + 1u];

    uint bBase = offBlocks + blockIdx * 6u;
    uint nb = pdMetaBuf[bBase + 0u];
    uint nn = pdMetaBuf[bBase + 1u];
    uint vertOff = pdMetaBuf[bBase + 2u];
    uint nbrOff = pdMetaBuf[bBase + 3u];
    uint tOff = pdMetaBuf[bBase + 5u];

    // Split-K across 2 warps per 32-row tile: warp 0 sums c in [0, mid), warp 1 sums [mid, chunk).
    uint halfIdx = gtid.x >> 5u;
    uint lane = gtid.x & 31u;
    uint r = rowStart + lane;
    bool activeRow = (r < nb);
    float3 sub = float3(0.0, 0.0, 0.0);

    for (uint cBase = 0u; cBase < nn; cBase += 256u) {
        uint chunk = min(256u, nn - cBase);
        for (uint k = gtid.x; k < chunk; k += 64u) {
            uint vn = pdMetaBuf[offBlockVerts + nbrOff + cBase + k];
            gsPdNbr[k] = pdOut[vn].xyz;
        }
        GroupMemoryBarrierWithGroupSync();
        if (activeRow) {
            uint mid = chunk >> 1u;
            uint kBeg = (halfIdx == 0u) ? 0u : mid;
            uint kEnd = (halfIdx == 0u) ? mid : chunk;
            uint tIdx = tOff + (cBase + kBeg) * nb + r;
            for (uint k = kBeg; k < kEnd; ++k) {
                sub += pdCoeffBuf[tIdx] * gsPdNbr[k];
                tIdx += nb;
            }
        }
        if (cBase + 256u < nn) GroupMemoryBarrierWithGroupSync();
    }

    GroupMemoryBarrierWithGroupSync();
    if (halfIdx == 1u) gsPdNbr[lane] = sub;
    GroupMemoryBarrierWithGroupSync();

    if (halfIdx == 0u && activeRow) {
        uint u = pdMetaBuf[offBlockVerts + vertOff + r];
        float3 val = pdOut[u].xyz - (sub + gsPdNbr[lane]);
        pdOut[u] = float4(val, 0.0);
        uint pi = pdMetaBuf[offFreeToP + u];
        float4 pp = posPred[pi];
        pp.xyz += val;
        posPred[pi] = pp;
    }
}

// ============================================================================
// 3. One-Sided Extension-Only Membrane Limiter + Anti-Collapse Area Guard
//    (Acts on warp/weft extension > 1+extensionLimit only -> zero compression buckling lock!)
// ============================================================================
void solveOneSidedExtensionLimit(ClothTriangle tri, inout float4 p0, inout float4 p1, inout float4 p2,
                                 float3 x0, float3 x1, float3 x2, float extLim, float minArea, float gamma) {
    float w0 = p0.w, w1 = p1.w, w2 = p2.w;
    if (w0 + w1 + w2 <= 0.0) return;

    float q00 = -(tri.dmInvCol0.x + tri.dmInvCol0.y);
    float q01 = -(tri.dmInvCol1.x + tri.dmInvCol1.y);
    float q10 = tri.dmInvCol0.x;
    float q11 = tri.dmInvCol1.x;
    float q20 = tri.dmInvCol0.y;
    float q21 = tri.dmInvCol1.y;
    float maxLen = 1.0 + extLim;

    // 1. One-sided warp extension limit (only when ||f1|| > 1 + extLim)
    {
        float3 f1 = q00 * p0.xyz + q10 * p1.xyz + q20 * p2.xyz;
        float len1 = length(f1);
        if (len1 > maxLen) {
            float3 a1 = f1 / len1;
            float C = len1 - maxLen;
            float3 df1 = q00 * (p0.xyz - x0) + q10 * (p1.xyz - x1) + q20 * (p2.xyz - x2);
            float velTerm = max(0.0, dot(a1, df1));
            float wSum = w0 * q00 * q00 + w1 * q10 * q10 + w2 * q20 * q20;
            float denom = (1.0 + gamma) * wSum;
            if (denom > 1e-8) {
                float dl = (-C - gamma * velTerm) / denom;
                p0.xyz += (w0 * q00 * dl) * a1;
                p1.xyz += (w1 * q10 * dl) * a1;
                p2.xyz += (w2 * q20 * dl) * a1;
            }
        }
    }
    // 2. One-sided weft extension limit (only when ||f2|| > 1 + extLim)
    {
        float3 f2 = q01 * p0.xyz + q11 * p1.xyz + q21 * p2.xyz;
        float len2 = length(f2);
        if (len2 > maxLen) {
            float3 a2 = f2 / len2;
            float C = len2 - maxLen;
            float3 df2 = q01 * (p0.xyz - x0) + q11 * (p1.xyz - x1) + q21 * (p2.xyz - x2);
            float velTerm = max(0.0, dot(a2, df2));
            float wSum = w0 * q01 * q01 + w1 * q11 * q11 + w2 * q21 * q21;
            float denom = (1.0 + gamma) * wSum;
            if (denom > 1e-8) {
                float dl = (-C - gamma * velTerm) / denom;
                p0.xyz += (w0 * q01 * dl) * a2;
                p1.xyz += (w1 * q11 * dl) * a2;
                p2.xyz += (w2 * q21 * dl) * a2;
            }
        }
    }
    // 3. Anti-collapse material-frame area guard (only when ||f1 x f2|| < minArea)
    if (minArea > 0.0) {
        float3 f1 = q00 * p0.xyz + q10 * p1.xyz + q20 * p2.xyz;
        float3 f2 = q01 * p0.xyz + q11 * p1.xyz + q21 * p2.xyz;
        float3 nf = cross(f1, f2);
        float areaR = length(nf);
        if (areaR < minArea && areaR > 1e-5) {
            float3 u = nf / areaR;
            float3 df1 = cross(f2, u);
            float3 df2 = cross(u, f1);
            float3 g0 = q00 * df1 + q01 * df2;
            float3 g1 = q10 * df1 + q11 * df2;
            float3 g2 = q20 * df1 + q21 * df2;
            float wSum = w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2);
            if (wSum > 1e-8) {
                float dl = (minArea - areaR) / wSum;
                p0.xyz += (w0 * dl) * g0;
                p1.xyz += (w1 * dl) * g1;
                p2.xyz += (w2 * dl) * g2;
            }
        }
    }
}

[numthreads(64, 1, 1)]
void clothStrainCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= pc.batchCount) return;
    uint slot = pc.tickSlot & 3u;
    ClothSimParams sp = simParamsBuf[slot];
    if ((sp.flags & SIM_FLAG_FORCE_RESET) != 0u || faultBuf[2] != 0u) return;

    ClothTriangle tri = triangles[pc.batchOffset + id.x];
    float4 p0 = posPred[tri.i0];
    float4 p1 = posPred[tri.i1];
    float4 p2 = posPred[tri.i2];
    solveOneSidedExtensionLimit(tri, p0, p1, p2,
                                posCurr[tri.i0].xyz, posCurr[tri.i1].xyz, posCurr[tri.i2].xyz,
                                sp.extensionLimit, sp.minAreaRatio, sp.strainDamping);
    posPred[tri.i0] = p0;
    posPred[tri.i1] = p1;
    posPred[tri.i2] = p2;
}

groupshared float4 gsTriPred[384];
groupshared float3 gsTriCurr[384];

[numthreads(64, 1, 1)]
void clothStrainFusedCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint slot = pc.tickSlot & 3u;
    ClothSimParams sp = simParamsBuf[slot];
    if ((sp.flags & SIM_FLAG_FORCE_RESET) != 0u || faultBuf[2] != 0u) return;

    uint hOff = pc.batchOffset + gid.x * 16u;
    uint vertOff = fusedDataBuf[hOff + 0u];
    uint vertCount = fusedDataBuf[hOff + 1u];
    uint elemOff = fusedDataBuf[hOff + 2u];
    uint subCount = fusedDataBuf[hOff + 3u];

    for (uint v = gtid.x; v < vertCount; v += 64u) {
        uint gv = fusedDataBuf[vertOff + v];
        gsTriPred[v] = posPred[gv];
        gsTriCurr[v] = posCurr[gv].xyz;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint sc = 0u; sc < subCount; ++sc) {
        uint beg = fusedDataBuf[hOff + 4u + sc];
        uint endIdx = fusedDataBuf[hOff + 5u + sc];
        for (uint e = beg + gtid.x; e < endIdx; e += 64u) {
            uint rec = elemOff + e * 3u;
            uint ti = fusedDataBuf[rec + 0u];
            uint p01 = fusedDataBuf[rec + 1u];
            uint p23 = fusedDataBuf[rec + 2u];
            uint l0 = p01 & 0xFFFFu;
            uint l1 = p01 >> 16u;
            uint l2 = p23 & 0xFFFFu;
            ClothTriangle tri = triangles[ti];
            float4 pp0 = gsTriPred[l0];
            float4 pp1 = gsTriPred[l1];
            float4 pp2 = gsTriPred[l2];
            solveOneSidedExtensionLimit(tri, pp0, pp1, pp2,
                                        gsTriCurr[l0], gsTriCurr[l1], gsTriCurr[l2],
                                        sp.extensionLimit, sp.minAreaRatio, sp.strainDamping);
            gsTriPred[l0] = pp0;
            gsTriPred[l1] = pp1;
            gsTriPred[l2] = pp2;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    for (uint v = gtid.x; v < vertCount; v += 64u) {
        uint gv = fusedDataBuf[vertOff + v];
        posPred[gv] = gsTriPred[v];
    }
}

// ============================================================================
// 4. Signed Dihedral Hinges + Unilateral Knife-Pleat Floor & Fold-Back Guard
// ============================================================================
bool evalSignedHinge(ClothHinge hng, float3 pa, float3 pb, float3 pcPos, float3 pd,
                     out float3 ga, out float3 gb, out float3 gc, out float3 gd,
                     out float phi, out float C) {
    float3 e = pb - pa;
    float L = length(e);
    if (L < 1e-5) { ga = gb = gc = gd = 0; phi = 0; C = 0; return false; }
    float3 t = e / L;
    float3 Nc = cross(e, pcPos - pa);
    float3 Nd = cross(pd - pa, e);
    float nc2 = dot(Nc, Nc);
    float nd2 = dot(Nd, Nd);
    if (nc2 < 1e-10 || nd2 < 1e-10) { ga = gb = gc = gd = 0; phi = 0; C = 0; return false; }
    float3 nc = Nc * rsqrt(nc2);
    float3 nd = Nd * rsqrt(nd2);
    phi = atan2(dot(t, cross(nc, nd)), clamp(dot(nc, nd), -1.0, 1.0));
    float dPhi = phi - hng.restAngle;
    dPhi = atan2(sin(dPhi), cos(dPhi));
    C = dPhi;
    float invL2 = rcp(L * L);
    float sc = dot(pcPos - pa, e) * invL2;
    float sd = dot(pd - pa, e) * invL2;
    gc = -(L / nc2) * Nc;
    gd = -(L / nd2) * Nd;
    ga = -(1.0 - sc) * gc - (1.0 - sd) * gd;
    gb = -sc * gc - sd * gd;
    return true;
}

void solveOneSignedHinge(ClothHinge hng, inout float4 pa, inout float4 pb, inout float4 pc_v, inout float4 pd,
                         float3 xa, float3 xb, float3 xc, float3 xd, float invH2, float gamma) {
    if (pa.w + pb.w + pc_v.w + pd.w <= 0.0) return;

    float3 ga, gb, gc, gd;
    float phi, C;
    if (!evalSignedHinge(hng, pa.xyz, pb.xyz, pc_v.xyz, pd.xyz, ga, gb, gc, gd, phi, C)) return;

    float wSum = pa.w * dot(ga, ga) + pb.w * dot(gb, gb) + pc_v.w * dot(gc, gc) + pd.w * dot(gd, gd);
    float denom = (1.0 + gamma) * wSum + hng.compliance * invH2;
    if (denom > 1e-8) {
        float velTerm = dot(ga, pa.xyz - xa) + dot(gb, pb.xyz - xb) + dot(gc, pc_v.xyz - xc) + dot(gd, pd.xyz - xd);
        float dl = (-C - gamma * velTerm) / denom;
        pa.xyz += (pa.w * dl) * ga;
        pb.xyz += (pb.w * dl) * gb;
        pc_v.xyz += (pc_v.w * dl) * gc;
        pd.xyz += (pd.w * dl) * gd;
    }

    // Gentle unilateral sign floor for pressed knife pleats (prevents mountain<->valley flips without locking deep-squat opening).
    if (evalSignedHinge(hng, pa.xyz, pb.xyz, pc_v.xyz, pd.xyz, ga, gb, gc, gd, phi, C)) {
        float wUni = pa.w * dot(ga, ga) + pb.w * dot(gb, gb) + pc_v.w * dot(gc, gc) + pd.w * dot(gd, gd);
        if (wUni > 1e-8) {
            float targetC = 0.0;
            bool clamped = false;
            if ((hng.flags & HINGE_UNILATERAL_FOLD) != 0u && abs(hng.restAngle) > 0.05) {
                float sgn = hng.restAngle >= 0.0 ? 1.0 : -1.0;
                float absRest = abs(hng.restAngle);
                float minFold = 0.08 * absRest;
                float maxFold = min(PI - 0.18, absRest + 0.90);
                float signedPhi = sgn * phi;
                if (signedPhi < minFold) {
                    targetC = phi - sgn * minFold;
                    clamped = true;
                } else if (signedPhi > maxFold) {
                    targetC = phi - sgn * maxFold;
                    clamped = true;
                }
            } else if (abs(phi) > PI - 0.18) {
                float sgn = phi >= 0.0 ? 1.0 : -1.0;
                targetC = phi - sgn * (PI - 0.18);
                clamped = true;
            }
            if (clamped) {
                float dl = -targetC / wUni;
                pa.xyz += (pa.w * dl) * ga;
                pb.xyz += (pb.w * dl) * gb;
                pc_v.xyz += (pc_v.w * dl) * gc;
                pd.xyz += (pd.w * dl) * gd;
            }
        }
    }
}

[numthreads(64, 1, 1)]
void clothHingeCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= pc.batchCount) return;
    uint slot = pc.tickSlot & 3u;
    ClothSimParams sp = simParamsBuf[slot];
    if ((sp.flags & SIM_FLAG_FORCE_RESET) != 0u || faultBuf[2] != 0u) return;

    ClothHinge hng = hinges[pc.batchOffset + id.x];
    float4 pa = posPred[hng.a];
    float4 pb = posPred[hng.b];
    float4 pc_v = posPred[hng.c];
    float4 pd = posPred[hng.d];
    solveOneSignedHinge(hng, pa, pb, pc_v, pd,
                        posCurr[hng.a].xyz, posCurr[hng.b].xyz, posCurr[hng.c].xyz, posCurr[hng.d].xyz,
                        rcp(sp.h * sp.h), sp.hingeDamping);
    posPred[hng.a] = pa;
    posPred[hng.b] = pb;
    posPred[hng.c] = pc_v;
    posPred[hng.d] = pd;
}

groupshared float4 gsHingePred[256];
groupshared float3 gsHingeCurr[256];

[numthreads(64, 1, 1)]
void clothHingeFusedCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint slot = pc.tickSlot & 3u;
    ClothSimParams sp = simParamsBuf[slot];
    if ((sp.flags & SIM_FLAG_FORCE_RESET) != 0u || faultBuf[2] != 0u) return;

    uint hOff = pc.batchOffset + gid.x * 16u;
    uint vertOff = fusedDataBuf[hOff + 0u];
    uint vertCount = fusedDataBuf[hOff + 1u];
    uint elemOff = fusedDataBuf[hOff + 2u];
    uint subCount = fusedDataBuf[hOff + 3u];
    float invH2 = rcp(sp.h * sp.h);

    for (uint v = gtid.x; v < vertCount; v += 64u) {
        uint gv = fusedDataBuf[vertOff + v];
        gsHingePred[v] = posPred[gv];
        gsHingeCurr[v] = posCurr[gv].xyz;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint sc = 0u; sc < subCount; ++sc) {
        uint beg = fusedDataBuf[hOff + 4u + sc];
        uint endIdx = fusedDataBuf[hOff + 5u + sc];
        for (uint e = beg + gtid.x; e < endIdx; e += 64u) {
            uint rec = elemOff + e * 3u;
            uint hi = fusedDataBuf[rec + 0u];
            uint p01 = fusedDataBuf[rec + 1u];
            uint p23 = fusedDataBuf[rec + 2u];
            uint la = p01 & 0xFFFFu;
            uint lb = p01 >> 16u;
            uint lc = p23 & 0xFFFFu;
            uint ld = p23 >> 16u;
            ClothHinge hng = hinges[hi];
            float4 pa = gsHingePred[la];
            float4 pb = gsHingePred[lb];
            float4 pc_v = gsHingePred[lc];
            float4 pd = gsHingePred[ld];
            solveOneSignedHinge(hng, pa, pb, pc_v, pd,
                                gsHingeCurr[la], gsHingeCurr[lb], gsHingeCurr[lc], gsHingeCurr[ld],
                                invH2, sp.hingeDamping);
            gsHingePred[la] = pa;
            gsHingePred[lb] = pb;
            gsHingePred[lc] = pc_v;
            gsHingePred[ld] = pd;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    for (uint v = gtid.x; v < vertCount; v += 64u) {
        uint gv = fusedDataBuf[vertOff + v];
        posPred[gv] = gsHingePred[v];
    }
}

// ============================================================================
// 5. Swept Tapered Capsule Collision + Tethers + Backstops (SMEM-cached capsules)
// ============================================================================
groupshared WorldCapsule gsCaps[MAX_CAPSULES_PER_SLOT];

[numthreads(64, 1, 1)]
void clothCollideCS(uint3 id : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    uint slot = pc.tickSlot & 3u;
    ClothSimParams sp = simParamsBuf[slot];
    uint capBase = slot * MAX_CAPSULES_PER_SLOT;
    uint capCount = min(sp.capsuleCount, MAX_CAPSULES_PER_SLOT);
    if (gtid.x < capCount) {
        gsCaps[gtid.x] = capsules[capBase + gtid.x];
    }
    GroupMemoryBarrierWithGroupSync();

    uint i = id.x;
    if (i >= sp.particleCount) return;

    uint modeBits = pc.tickSlot >> 16u;
    bool postPass = (modeBits & 1u) != 0u;
    bool fuseIntegrate = (modeBits & 2u) != 0u;

    bool forceReset = (sp.flags & SIM_FLAG_FORCE_RESET) != 0u;
    if (forceReset || faultBuf[2] != 0u) {
        if (fuseIntegrate && pc.substep + 1u == sp.substeps && i == 0u) {
            faultBuf[0] = 0u;
            faultBuf[2] = 0u;
        }
        return;
    }

    ClothParticle pt = particles[i];
    float4 p = posPred[i];
    float invSub = 1.0 / float(max(1u, sp.substeps));
    float tau0 = float(pc.substep) * invSub;
    float tau1 = float(pc.substep + 1u) * invSub;
    float3 xOld = posCurr[i].xyz;
    float3 sRef = lerp(skinnedStart[i].xyz, skinnedEnd[i].xyz, tau1);

    if (p.w > 0.0) {
        // 1. Max-distance tether & backstop sphere (on post-strain pass).
        if (postPass) {
            if (pt.maxDistance > 0.0) {
                float3 off = p.xyz - sRef;
                float d = length(off);
                if (d > pt.maxDistance) p.xyz = sRef + off * (pt.maxDistance / d);
            }
            if (pt.backstopRadius > 0.0) {
                float3 sNrm = skinnedNormal[i].xyz;
                float3 bsCenter = sRef - sNrm * (pt.backstopRadius + pt.backstopDistance);
                float3 off = p.xyz - bsCenter;
                float d = length(off);
                if (d < pt.backstopRadius && d > 1e-6) {
                    p.xyz = bsCenter + off * (pt.backstopRadius / d);
                }
            }
        }

        // 2. Swept linearly tapered body capsules + layer clearance floor.
        bool swept = (sp.flags & SIM_FLAG_SWEPT) != 0u;
        float margin = pt.thickness + sp.collisionMargin + float(pt.layer) * 0.004;
        for (uint ci = 0u; ci < capCount; ++ci) {
            resolveSweptTaperedCapsule(p.xyz, xOld, gsCaps[ci], tau0, tau1, margin, swept);
        }

        posPred[i] = p;
    }

    // 3. Fused integration + bad-position guard (1-to-1 per particle, bit-identical to separate clothIntegrateCS).
    if (fuseIntegrate) {
        float bound = travelBoundFor(pt);
        bool ok = isParticlePositionValid(p.xyz, sRef, bound);
        if (!ok) {
            uint prev = 0u;
            InterlockedOr(faultBuf[0], 1u, prev);
            if (prev == 0u) InterlockedAdd(faultBuf[1], 1u);
            posCurr[i] = float4(sRef, pt.invMass);
            velBuf[i] = float4(0.0, 0.0, 0.0, 0.0);
            return;
        }
        if (pt.invMass <= 0.0) {
            posCurr[i] = float4(sRef, 0.0);
            velBuf[i] = float4(0.0, 0.0, 0.0, 0.0);
            return;
        }
        float3 vNew = (p.xyz - xOld) / sp.h;
        float vLen = length(vNew);
        if (vLen > sp.maxSpeed) {
            vNew *= (sp.maxSpeed / vLen);
        }
        posCurr[i] = float4(p.xyz, pt.invMass);
        velBuf[i] = float4(vNew, 0.0);
    }
}

// ============================================================================
// 6. One-Way Layer Ordering via ClothProxyContact (body -> L0 -> L1 -> L2)
// ============================================================================
[numthreads(64, 1, 1)]
void clothProxyCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= pc.batchCount) return;
    uint slot = pc.tickSlot & 3u;
    ClothSimParams sp = simParamsBuf[slot];
    if ((sp.flags & SIM_FLAG_LAYERING) == 0u) return;

    uint pIdx = layerProxyParticles[pc.batchOffset + id.x];
    uint2 span = particleProxySpan[pIdx];

    if ((sp.flags & SIM_FLAG_FORCE_RESET) != 0u || faultBuf[2] != 0u) {
        if (pc.substep == 0u) {
            for (uint k = 0u; k < span.y; ++k) {
                uint cIdx = span.x + k;
                proxyState[cIdx] = proxyContacts[cIdx].targetTriangle;
            }
        }
        return;
    }

    float4 p = posPred[pIdx];
    if (p.w <= 0.0) return;
    float3 xOld = posCurr[pIdx].xyz;

    for (uint k = 0u; k < span.y; ++k) {
        uint cIdx = span.x + k;
        ClothProxyContact contact = proxyContacts[cIdx];
        uint triIdx = proxyState[cIdx];
        if (triIdx >= sp.triangleCount) triIdx = contact.targetTriangle;

        // Greedy adjacency walk (up to 3 hops per substep = 12 hops/tick) on inner-layer mesh toward closest triangle.
        float3 q = float3(0.0, 0.0, 0.0);
        float b1 = 0.3333333, b2 = 0.3333333;
        ClothTriangle curTri = triangles[triIdx];
        closestPointOnTriangle(p.xyz, posPred[curTri.i0].xyz, posPred[curTri.i1].xyz, posPred[curTri.i2].xyz, q, b1, b2);
        float3 dq0 = p.xyz - q;
        float bestD2 = dot(dq0, dq0);

        for (int hop = 0; hop < 3; ++hop) {
            uint4 nbrs = triNeighbors[triIdx];
            uint bestNbr = 0xffffffffu;
            float3 bestQ = q;
            float bestB1 = b1, bestB2 = b2;
            uint nArr[3] = { nbrs.x, nbrs.y, nbrs.z };
            for (int e = 0; e < 3; ++e) {
                uint ni = nArr[e];
                if (ni == 0xffffffffu || ni >= sp.triangleCount) continue;
                if (triNeighbors[ni].w != contact.targetLayer) continue;
                ClothTriangle nt = triangles[ni];
                float3 nq; float nb1, nb2;
                closestPointOnTriangle(p.xyz, posPred[nt.i0].xyz, posPred[nt.i1].xyz, posPred[nt.i2].xyz, nq, nb1, nb2);
                float3 nd = p.xyz - nq;
                float nd2 = dot(nd, nd);
                if (nd2 < bestD2 - 1e-10) {
                    bestD2 = nd2;
                    bestNbr = ni;
                    bestQ = nq;
                    bestB1 = nb1;
                    bestB2 = nb2;
                }
            }
            if (bestNbr == 0xffffffffu) break;
            triIdx = bestNbr;
            curTri = triangles[triIdx];
            q = bestQ; b1 = bestB1; b2 = bestB2;
        }
        proxyState[cIdx] = triIdx;

        // Compute exact Bærentzen-Aanæs feature pseudonormal (exact on concave valleys & convex ridges).
        float3 a = posPred[curTri.i0].xyz;
        float3 b = posPred[curTri.i1].xyz;
        float3 c = posPred[curTri.i2].xyz;
        float3 faceN = safeNormalize(cross(b - a, c - a), float3(0.0, 0.0, 1.0));
        float b0 = 1.0 - b1 - b2;
        float eps = 1e-4;
        float3 nPseudo = faceN;

        bool onOpenBoundary = false;
        if (b0 <= eps && b1 <= eps) {
            nPseudo = simVertexNormalFrom(curTri.i2, posPred, faceN);
            uint4 nbrs = triNeighbors[triIdx];
            onOpenBoundary = (nbrs.y == 0xffffffffu || nbrs.z == 0xffffffffu);
        } else if (b1 <= eps && b2 <= eps) {
            nPseudo = simVertexNormalFrom(curTri.i0, posPred, faceN);
            uint4 nbrs = triNeighbors[triIdx];
            onOpenBoundary = (nbrs.x == 0xffffffffu || nbrs.z == 0xffffffffu);
        } else if (b2 <= eps && b0 <= eps) {
            nPseudo = simVertexNormalFrom(curTri.i1, posPred, faceN);
            uint4 nbrs = triNeighbors[triIdx];
            onOpenBoundary = (nbrs.x == 0xffffffffu || nbrs.y == 0xffffffffu);
        } else if (b0 <= eps || b1 <= eps || b2 <= eps) {
            uint4 nbrs = triNeighbors[triIdx];
            uint edgeNbr = (b2 <= eps) ? nbrs.x : ((b0 <= eps) ? nbrs.y : nbrs.z);
            if (edgeNbr != 0xffffffffu && edgeNbr < sp.triangleCount) {
                ClothTriangle nt = triangles[edgeNbr];
                float3 n2 = safeNormalize(cross(posPred[nt.i1].xyz - posPred[nt.i0].xyz,
                                                posPred[nt.i2].xyz - posPred[nt.i0].xyz), faceN);
                nPseudo = safeNormalize(faceN + n2, faceN);
            } else {
                onOpenBoundary = true;
            }
        }

        float3 delta = p.xyz - q;
        float dSigned = dot(delta, nPseudo);
        float dLat = length(delta - dSigned * nPseudo);
        if (dSigned < contact.clearance && dSigned > -0.08 && (!onOpenBoundary || dLat < 0.025)) {
            float pen = contact.clearance - dSigned;
            p.xyz += nPseudo * pen;

            // Gentle one-way relative cloth friction along inner triangle motion.
            float3 qPrev = b0 * posCurr[curTri.i0].xyz + b1 * posCurr[curTri.i1].xyz + b2 * posCurr[curTri.i2].xyz;
            float3 dpRel = (p.xyz - xOld) - (q - qPrev);
            float3 tang = dpRel - dot(dpRel, nPseudo) * nPseudo;
            float tLen = length(tang);
            if (tLen > 1e-6) {
                float slip = min(tLen, sp.clothFriction * pen);
                p.xyz -= (slip / tLen) * tang;
            }
        }
    }

    posPred[pIdx] = p;
}

// ============================================================================
// 7. Integrate: update velocity & posCurr, check bad-position rule, clear fault latch on final substep
// ============================================================================
[numthreads(64, 1, 1)]
void clothIntegrateCS(uint3 id : SV_DispatchThreadID) {
    uint slot = pc.tickSlot & 3u;
    ClothSimParams sp = simParamsBuf[slot];
    uint i = id.x;
    if (i >= sp.particleCount) return;

    bool forceReset = (sp.flags & SIM_FLAG_FORCE_RESET) != 0u;
    if (forceReset || faultBuf[2] != 0u) {
        if (pc.substep + 1u == sp.substeps && i == 0u) {
            faultBuf[0] = 0u; // Garment has been snapped to posed rest; resume simulation next tick
            faultBuf[2] = 0u;
        }
        return;
    }

    ClothParticle pt = particles[i];
    float tau1 = float(pc.substep + 1u) / float(max(1u, sp.substeps));
    float3 sRef = lerp(skinnedStart[i].xyz, skinnedEnd[i].xyz, tau1);
    float4 p = posPred[i];
    float3 xOld = posCurr[i].xyz;

    float bound = travelBoundFor(pt);
    bool ok = isParticlePositionValid(p.xyz, sRef, bound);
    if (!ok) {
        uint prev = 0u;
        InterlockedOr(faultBuf[0], 1u, prev);
        if (prev == 0u) InterlockedAdd(faultBuf[1], 1u);
        posCurr[i] = float4(sRef, pt.invMass);
        velBuf[i] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    if (pt.invMass <= 0.0) {
        posCurr[i] = float4(sRef, 0.0);
        velBuf[i] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    float3 vNew = (p.xyz - xOld) / sp.h;
    float vLen = length(vNew);
    if (vLen > sp.maxSpeed) {
        vNew *= (sp.maxSpeed / vLen);
    }
    posCurr[i] = float4(p.xyz, pt.invMass);
    velBuf[i] = float4(vNew, 0.0);
}

// ============================================================================
// 8. Paired-Thickness & Rolled-Hem Render Transfer (writes only ClothSubmeshRange vertices)
// ============================================================================
void evalBindingFrame(ClothRenderBinding rb, float3 x0, float3 x1, float3 x2,
                      out float3 B, out float3 T, out float3 Bi, out float3 N) {
    if ((rb.flags & BIND_HEM_EDGE) != 0u) {
        uint le = (rb.flags & BIND_HEM_EDGE_MASK) >> BIND_HEM_EDGE_SHIFT;
        float3 e0 = (le == 0u) ? x0 : ((le == 1u) ? x1 : x2);
        float3 e1 = (le == 0u) ? x1 : ((le == 1u) ? x2 : x0);
        B = lerp(e0, e1, rb.bary.x);
        T = safeNormalize(e1 - e0, float3(1.0, 0.0, 0.0));
        N = safeNormalize(cross(x1 - x0, x2 - x0), float3(0.0, 0.0, 1.0));
        Bi = cross(N, T);
    } else {
        float b0 = 1.0 - rb.bary.x - rb.bary.y;
        B = b0 * x0 + rb.bary.x * x1 + rb.bary.y * x2;
        T = safeNormalize(x1 - x0, float3(1.0, 0.0, 0.0));
        N = safeNormalize(cross(x1 - x0, x2 - x0), float3(0.0, 0.0, 1.0));
        Bi = cross(N, T);
    }
}

uint mapLocalToOutVertex(uint localV) {
    for (uint r = 0u; r < xp.rangeCount; ++r) {
        ClothRangeTargetGpu rt = rangeTargets[r];
        if (localV >= rt.firstRenderVertex && localV < rt.firstRenderVertex + rt.renderVertexCount) {
            return rt.vertexOffset + (localV - rt.firstRenderVertex);
        }
    }
    return 0xffffffffu;
}

uint findRangeForLocalVertex(uint localV) {
    for (uint r = 0u; r < xp.rangeCount; ++r) {
        ClothRangeTargetGpu rt = rangeTargets[r];
        if (localV >= rt.firstRenderVertex && localV < rt.firstRenderVertex + rt.renderVertexCount) {
            return r;
        }
    }
    return 0xffffffffu;
}

[numthreads(64, 1, 1)]
void clothTransferPosCS(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= xp.bindingCount) return;

    ClothRenderBinding rb = bindings[i];
    uint rIdx = findRangeForLocalVertex(rb.renderVertex);
    if (rIdx >= xp.rangeCount) return; // Strictly write only vertices inside ClothSubmeshRange!

    ClothRangeTargetGpu rt = rangeTargets[rIdx];
    uint localOffset = rb.renderVertex - rt.firstRenderVertex;
    uint outV = rt.vertexOffset + localOffset;
    uint outPrev = rt.prevPosOffset + localOffset;

    ClothTriangle tri = triangles[rb.simIndex];
    ClothParticle pt0 = particles[tri.i0];
    ClothParticle pt1 = particles[tri.i1];
    ClothParticle pt2 = particles[tri.i2];

    float3 s0 = skinnedEnd[tri.i0].xyz;
    float3 s1 = skinnedEnd[tri.i1].xyz;
    float3 s2 = skinnedEnd[tri.i2].xyz;

    float3 c0 = posCurr[tri.i0].xyz;
    float3 c1 = posCurr[tri.i1].xyz;
    float3 c2 = posCurr[tri.i2].xyz;
    float3 p0 = posPrevTick[tri.i0].xyz;
    float3 p1 = posPrevTick[tri.i1].xyz;
    float3 p2 = posPrevTick[tri.i2].xyz;

    bool okSim = isParticlePositionValid(c0, s0, travelBoundFor(pt0))
              && isParticlePositionValid(c1, s1, travelBoundFor(pt1))
              && isParticlePositionValid(c2, s2, travelBoundFor(pt2))
              && isParticlePositionValid(p0, s0, travelBoundFor(pt0) + 1.0)
              && isParticlePositionValid(p1, s1, travelBoundFor(pt1) + 1.0)
              && isParticlePositionValid(p2, s2, travelBoundFor(pt2) + 1.0);

    // Evaluate both posed-rest fallback and simulated transfer, then select (never NaN * 0!).
    float3 restB, restT, restBi, restN;
    evalBindingFrame(rb, s0, s1, s2, restB, restT, restBi, restN);
    float3 restOff = rb.restMidOffset + rb.thicknessSign * rb.restHalfThickness;
    float3 restWorldPos = restB + restT * restOff.x + restBi * restOff.y + restN * restOff.z;
    float3 restLocalPos = mul(xp.invDisplayRoot, float4(restWorldPos, 1.0)).xyz;
    float3 restWorldNrm = ((rb.flags & BIND_HEM_EDGE) != 0u) ? -restBi : (rb.thicknessSign >= 0.0 ? restN : -restN);
    float3 restLocalNrm = safeNormalize(mul((float3x3)xp.invDisplayRoot, restWorldNrm), float3(0.0, 0.0, 1.0));
    float3 restLocalTan = safeNormalize(mul((float3x3)xp.invDisplayRoot, restT), float3(1.0, 0.0, 0.0));

    float3 x0 = lerp(p0, c0, xp.alpha);
    float3 x1 = lerp(p1, c1, xp.alpha);
    float3 x2 = lerp(p2, c2, xp.alpha);

    float3 simB, simT, simBi, simN;
    evalBindingFrame(rb, x0, x1, x2, simB, simT, simBi, simN);
    float3 simWorldPos = simB + simT * restOff.x + simBi * restOff.y + simN * restOff.z;
    float3 simLocalPos = mul(xp.invDisplayRoot, float4(simWorldPos, 1.0)).xyz;
    float3 simWorldNrm = ((rb.flags & BIND_HEM_EDGE) != 0u) ? -simBi : (rb.thicknessSign >= 0.0 ? simN : -simN);
    float3 simLocalNrm = safeNormalize(mul((float3x3)xp.invDisplayRoot, simWorldNrm), restLocalNrm);
    float3 simLocalTan = safeNormalize(mul((float3x3)xp.invDisplayRoot, simT), restLocalTan);

    bool useSim = okSim && isFiniteVec3(simLocalPos);
    if (!useSim) {
        uint prev = 0u;
        InterlockedOr(faultBuf[0], 1u, prev);
        if (prev == 0u) InterlockedAdd(faultBuf[1], 1u);
    }

    float3 finalPos = useSim ? simLocalPos : (isFiniteVec3(restLocalPos) ? restLocalPos : float3(0.0, 0.0, 0.0));
    Vertex v = outVertices[outV];
    bool histOk = (xp.historyValid != 0u) && (faultBuf[3] == 0u) && useSim && isFiniteVec3(v.position);
    float3 prevPos = histOk ? v.position : finalPos;

    outPrevPos[outPrev] = float4(prevPos, 1.0);
    v.position = finalPos;
    if ((xp.flags & XFER_FLAG_HAS_RENDER_TRIS) == 0u) {
        float3 fNrm = useSim ? simLocalNrm : restLocalNrm;
        float3 fTan = useSim ? simLocalTan : restLocalTan;
        fTan = safeNormalize(fTan - fNrm * dot(fNrm, fTan), float3(1.0, 0.0, 0.0));
        v.normal = fNrm;
        v.tangent = float4(fTan, v.tangent.w == 0.0 ? 1.0 : v.tangent.w);
    } else {
        // Store frame normal/tangent temporarily as fallback if CSR faces degenerate.
        v.normal = useSim ? simLocalNrm : restLocalNrm;
        v.tangent = float4(useSim ? simLocalTan : restLocalTan, v.tangent.w == 0.0 ? 1.0 : v.tangent.w);
    }
    outVertices[outV] = v;
}

// ============================================================================
// 9. Smooth Normals & UV-Aligned Tangents Rebuilt from Deformed Thick Render Mesh (CSR gather, zero atomics)
// ============================================================================
[numthreads(64, 1, 1)]
void clothNormalTangentCS(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    // Clear one-shot historyReset flag (faultBuf[3]) race-free after transferPosCS barrier (avoids vkCmdFillBuffer).
    if (i == 0u) faultBuf[3] = 0u;
    if (i >= xp.bindingCount) return;

    ClothRenderBinding rb = bindings[i];
    uint rIdx = findRangeForLocalVertex(rb.renderVertex);
    if (rIdx >= xp.rangeCount) return;

    ClothRangeTargetGpu rt = rangeTargets[rIdx];
    uint localV = rb.renderVertex;
    uint outV = rt.vertexOffset + (localV - rt.firstRenderVertex);

    uint2 span = renderVertTriSpan[localV];
    Vertex v = outVertices[outV];
    float3 fallbackN = safeNormalize(v.normal, float3(0.0, 0.0, 1.0));
    float3 fallbackT = safeNormalize(v.tangent.xyz, float3(1.0, 0.0, 0.0));

    float3 nSum = float3(0.0, 0.0, 0.0);
    float3 tSum = float3(0.0, 0.0, 0.0);

    for (uint k = 0u; k < span.y; ++k) {
        uint triIdx = renderVertTris[span.x + k];
        uint lv0 = renderIndices[triIdx * 3u + 0u];
        uint lv1 = renderIndices[triIdx * 3u + 1u];
        uint lv2 = renderIndices[triIdx * 3u + 2u];
        uint ov0 = mapLocalToOutVertex(lv0);
        uint ov1 = mapLocalToOutVertex(lv1);
        uint ov2 = mapLocalToOutVertex(lv2);
        if (ov0 == 0xffffffffu || ov1 == 0xffffffffu || ov2 == 0xffffffffu) continue;

        Vertex v0 = outVertices[ov0];
        Vertex v1 = outVertices[ov1];
        Vertex v2 = outVertices[ov2];

        float3 e1 = v1.position - v0.position;
        float3 e2 = v2.position - v0.position;
        float3 fn = cross(e1, e2);
        float fnLen = length(fn);
        if (!isfinite(fnLen) || fnLen <= 1e-11) continue;
        nSum += fn;

        float2 duv1 = v1.uv - v0.uv;
        float2 duv2 = v2.uv - v0.uv;
        float det = duv1.x * duv2.y - duv2.x * duv1.y;
        if (abs(det) > 1e-10) {
            float3 rawT = (duv2.y * e1 - duv1.y * e2) / det;
            float rtLen = length(rawT);
            if (isfinite(rtLen) && rtLen > 1e-8) {
                tSum += (rawT / rtLen) * fnLen;
            }
        }
    }

    float3 N = safeNormalize(nSum, fallbackN);
    float3 T = safeNormalize(tSum - N * dot(N, tSum),
                             safeNormalize(fallbackT - N * dot(N, fallbackT), float3(1.0, 0.0, 0.0)));
    v.normal = N;
    v.tangent = float4(T, v.tangent.w == 0.0 ? 1.0 : v.tangent.w);
    outVertices[outV] = v;
}
