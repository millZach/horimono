// Layered pleated cloth XPBD benchmark shaders (C2: anisotropic strain + signed dihedral hinges + swept capsules + thickness transfer).
// Supports both full Colored Gauss-Seidel and Hybrid (GS for membrane & pressed creases + Damped Jacobi for ordinary bends).
// Compiled with DXC: -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout -T cs_6_6 -O3 -Ges -WX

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
    uint flags; // bit 0 = pressed knife-pleat crease, bit 1 = unilateral fold floor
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

struct WorldCapsule {
    float3 a; float radiusA;
    float3 b; float radiusB;
    float3 prevA; float prevRadiusA;
    float3 prevB; float prevRadiusB;
    uint layers;
    float friction;
    uint2 padding;
};

struct ClothParams {
    float4 windAndGravity; // xyz = wind m/s, w = gravity m/s^2
    float h;               // substep dt (1/240 s)
    float damping;
    uint particleCount;
    uint triangleCount;
    uint hingeCount;
    uint renderVertCount;
    uint capsuleCount;
    uint batchOffset;
    uint batchCount;
    float jacobiOmega;
    float timeSeconds;
    uint flags;
};

[[vk::binding(0)]] ConstantBuffer<ClothParams> cp;
[[vk::binding(1)]] StructuredBuffer<ClothParticle> particles;
[[vk::binding(2)]] StructuredBuffer<ClothTriangle> triangles;
[[vk::binding(3)]] StructuredBuffer<ClothHinge> hinges;
[[vk::binding(4)]] StructuredBuffer<ClothRenderBinding> bindings;
[[vk::binding(5)]] StructuredBuffer<WorldCapsule> capsules;
[[vk::binding(6)]] RWStructuredBuffer<float4> posCurr;      // xyz = current x, w = invMass
[[vk::binding(7)]] RWStructuredBuffer<float4> posPred;      // xyz = predicted p, w = invMass
[[vk::binding(8)]] RWStructuredBuffer<float4> velBuf;       // xyz = velocity, w = pad
[[vk::binding(9)]] RWStructuredBuffer<int> jacobiAccum;     // fixed-point 3*particleCount accum for low-dispatch Jacobi
[[vk::binding(10)]] RWStructuredBuffer<float4> renderOut;   // 2 float4s per render vertex: pos + normal

static const float FIXED_SCALE = 1048576.0; // ~1e-6 m resolution for int32 Jacobi accumulation

[numthreads(64, 1, 1)]
void clothPredictCS(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= cp.particleCount) return;
    ClothParticle pt = particles[i];
    float4 x = posCurr[i];
    float3 v = velBuf[i].xyz;
    float h = cp.h;

    // Animated leg/pelvis motion for pins (oscillating stride motion in benchmark).
    float sway = sin(cp.timeSeconds * 5.0) * 0.04;
    float3 skinnedRef = pt.restPosition + float3(sway * (pt.restPosition.y < 1.0 ? 1.0 : 0.3), 0.0, 0.0);

    if (pt.invMass <= 0.0) {
        posPred[i] = float4(skinnedRef, 0.0);
    } else {
        float3 drag = 1.6 * (cp.windAndGravity.xyz - v);
        float3 acc = float3(0.0, -cp.windAndGravity.w, 0.0) + drag;
        float damp = exp(-cp.damping * h);
        float3 p = x.xyz + h * damp * v + (h * h) * acc;
        posPred[i] = float4(p, pt.invMass);
    }
    jacobiAccum[i * 3 + 0] = 0;
    jacobiAccum[i * 3 + 1] = 0;
    jacobiAccum[i * 3 + 2] = 0;
}

// Anisotropic triangle strain (warp, weft, shear; Müller et al. 2014) in graph-colored GS batch.
[numthreads(64, 1, 1)]
void clothStrainGSCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= cp.batchCount) return;
    ClothTriangle tri = triangles[cp.batchOffset + id.x];

    float4 p0 = posPred[tri.i0];
    float4 p1 = posPred[tri.i1];
    float4 p2 = posPred[tri.i2];
    float w0 = p0.w, w1 = p1.w, w2 = p2.w;
    if (w0 + w1 + w2 <= 0.0) return;

    // q = [-1 -1; 1 0; 0 1] * DmInv, where col0 = (dm00, dm10), col1 = (dm01, dm11)
    float q00 = -(tri.dmInvCol0.x + tri.dmInvCol0.y);
    float q01 = -(tri.dmInvCol1.x + tri.dmInvCol1.y);
    float q10 = tri.dmInvCol0.x;
    float q11 = tri.dmInvCol1.x;
    float q20 = tri.dmInvCol0.y;
    float q21 = tri.dmInvCol1.y;

    float invH2 = rcp(cp.h * cp.h);

    // 1. Warp stretch C_1 = ||f1|| - 1
    {
        float3 f1 = q00 * p0.xyz + q10 * p1.xyz + q20 * p2.xyz;
        float len1 = length(f1);
        if (len1 > 1e-6) {
            float3 a1 = f1 / len1;
            float C = len1 - 1.0;
            float denom = w0 * q00 * q00 + w1 * q10 * q10 + w2 * q20 * q20 + tri.warpCompliance * invH2;
            float dl = -C / max(denom, 1e-8);
            p0.xyz += (w0 * q00 * dl) * a1;
            p1.xyz += (w1 * q10 * dl) * a1;
            p2.xyz += (w2 * q20 * dl) * a1;
        }
    }
    // 2. Weft stretch C_2 = ||f2|| - 1
    {
        float3 f2 = q01 * p0.xyz + q11 * p1.xyz + q21 * p2.xyz;
        float len2 = length(f2);
        if (len2 > 1e-6) {
            float3 a2 = f2 / len2;
            float C = len2 - 1.0;
            float denom = w0 * q01 * q01 + w1 * q11 * q11 + w2 * q21 * q21 + tri.weftCompliance * invH2;
            float dl = -C / max(denom, 1e-8);
            p0.xyz += (w0 * q01 * dl) * a2;
            p1.xyz += (w1 * q11 * dl) * a2;
            p2.xyz += (w2 * q21 * dl) * a2;
        }
    }
    // 3. Shear C_s = a1 . a2
    {
        float3 f1 = q00 * p0.xyz + q10 * p1.xyz + q20 * p2.xyz;
        float3 f2 = q01 * p0.xyz + q11 * p1.xyz + q21 * p2.xyz;
        float l1 = length(f1), l2 = length(f2);
        if (l1 > 1e-6 && l2 > 1e-6) {
            float3 a1 = f1 / l1;
            float3 a2 = f2 / l2;
            float S = dot(a1, a2);
            float3 v1 = (a2 - S * a1) / l1;
            float3 v2 = (a1 - S * a2) / l2;
            float3 g0 = q00 * v1 + q01 * v2;
            float3 g1 = q10 * v1 + q11 * v2;
            float3 g2 = q20 * v1 + q21 * v2;
            float denom = w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2) + tri.shearCompliance * invH2;
            float dl = -S / max(denom, 1e-8);
            p0.xyz += (w0 * dl) * g0;
            p1.xyz += (w1 * dl) * g1;
            p2.xyz += (w2 * dl) * g2;
        }
    }

    posPred[tri.i0] = p0;
    posPred[tri.i1] = p1;
    posPred[tri.i2] = p2;
}

bool evalSignedHinge(ClothHinge hng, float4 pa, float4 pb, float4 pc, float4 pd,
                     out float3 ga, out float3 gb, out float3 gc, out float3 gd, out float C) {
    float3 e = pb.xyz - pa.xyz;
    float L = length(e);
    if (L < 1e-5) { ga = gb = gc = gd = 0; C = 0; return false; }
    float3 t = e / L;
    float3 Nc = cross(e, pc.xyz - pa.xyz);
    float3 Nd = cross(pd.xyz - pa.xyz, e);
    float nc2 = dot(Nc, Nc);
    float nd2 = dot(Nd, Nd);
    if (nc2 < 1e-10 || nd2 < 1e-10) { ga = gb = gc = gd = 0; C = 0; return false; }
    float3 nc = Nc * rsqrt(nc2);
    float3 nd = Nd * rsqrt(nd2);
    float phi = atan2(dot(t, cross(nc, nd)), clamp(dot(nc, nd), -1.0, 1.0));
    float dPhi = phi - hng.restAngle;
    // Unwrap to principal continuous delta around restAngle
    dPhi = atan2(sin(dPhi), cos(dPhi));
    C = dPhi;
    float invL2 = rcp(L * L);
    float sc = dot(pc.xyz - pa.xyz, e) * invL2;
    float sd = dot(pd.xyz - pa.xyz, e) * invL2;
    gc = -(L / nc2) * Nc;
    gd = -(L / nd2) * Nd;
    ga = -(1.0 - sc) * gc - (1.0 - sd) * gd;
    gb = -sc * gc - sd * gd;
    return true;
}

// Signed dihedral hinges solved in graph-colored Gauss-Seidel batch.
[numthreads(64, 1, 1)]
void clothHingeGSCS(uint3 id : SV_DispatchThreadID) {
    if (id.x >= cp.batchCount) return;
    ClothHinge hng = hinges[cp.batchOffset + id.x];
    // In hybrid mode (flags & 1), GS solves only pressed knife-pleat creases.
    if ((cp.flags & 1u) != 0u && (hng.flags & 1u) == 0u) return;

    float4 pa = posPred[hng.a];
    float4 pb = posPred[hng.b];
    float4 pc = posPred[hng.c];
    float4 pd = posPred[hng.d];
    float3 ga, gb, gc, gd;
    float C;
    if (!evalSignedHinge(hng, pa, pb, pc, pd, ga, gb, gc, gd, C)) return;

    float denom = pa.w * dot(ga, ga) + pb.w * dot(gb, gb) + pc.w * dot(gc, gc) + pd.w * dot(gd, gd)
                + hng.compliance / (cp.h * cp.h);
    if (denom <= 1e-8) return;
    float dl = -C / denom;
    posPred[hng.a].xyz = pa.xyz + (pa.w * dl) * ga;
    posPred[hng.b].xyz = pb.xyz + (pb.w * dl) * gb;
    posPred[hng.c].xyz = pc.xyz + (pc.w * dl) * gc;
    posPred[hng.d].xyz = pd.xyz + (pd.w * dl) * gd;
}

void atomicAddVec3(uint pIdx, float3 d) {
    int3 q = int3(round(clamp(d, -0.05, 0.05) * FIXED_SCALE));
    InterlockedAdd(jacobiAccum[pIdx * 3 + 0], q.x);
    InterlockedAdd(jacobiAccum[pIdx * 3 + 1], q.y);
    InterlockedAdd(jacobiAccum[pIdx * 3 + 2], q.z);
}

// Hybrid mode: Damped Jacobi for all ordinary (non-crease) hinges in a single dispatch!
[numthreads(64, 1, 1)]
void clothHingeJacobiCS(uint3 id : SV_DispatchThreadID) {
    uint hIdx = id.x;
    if (hIdx >= cp.hingeCount) return;
    ClothHinge hng = hinges[hIdx];
    if ((hng.flags & 1u) != 0u) return; // Pressed creases already solved by GS

    float4 pa = posPred[hng.a];
    float4 pb = posPred[hng.b];
    float4 pc = posPred[hng.c];
    float4 pd = posPred[hng.d];
    float3 ga, gb, gc, gd;
    float C;
    if (!evalSignedHinge(hng, pa, pb, pc, pd, ga, gb, gc, gd, C)) return;

    // Conservative incident-degree factor (~6 ordinary hinges per interior vertex).
    const float deg = 6.0;
    float denom = deg * (pa.w * dot(ga, ga) + pb.w * dot(gb, gb) + pc.w * dot(gc, gc) + pd.w * dot(gd, gd))
                + hng.compliance / (cp.h * cp.h);
    if (denom <= 1e-8) return;
    float dl = -cp.jacobiOmega * C / denom;
    if (pa.w > 0.0) atomicAddVec3(hng.a, (pa.w * dl) * ga);
    if (pb.w > 0.0) atomicAddVec3(hng.b, (pb.w * dl) * gb);
    if (pc.w > 0.0) atomicAddVec3(hng.c, (pc.w * dl) * gc);
    if (pd.w > 0.0) atomicAddVec3(hng.d, (pd.w * dl) * gd);
}

[numthreads(64, 1, 1)]
void clothJacobiApplyCS(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= cp.particleCount) return;
    float4 p = posPred[i];
    if (p.w > 0.0) {
        float3 d = float3(jacobiAccum[i * 3 + 0], jacobiAccum[i * 3 + 1], jacobiAccum[i * 3 + 2]) / FIXED_SCALE;
        p.xyz += d;
        posPred[i] = p;
    }
    jacobiAccum[i * 3 + 0] = 0;
    jacobiAccum[i * 3 + 1] = 0;
    jacobiAccum[i * 3 + 2] = 0;
}

// Tapered capsule body collision + Coulomb friction + max-distance tether + backstop + velocity update.
[numthreads(64, 1, 1)]
void clothCollideCS(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= cp.particleCount) return;
    ClothParticle pt = particles[i];
    float4 p = posPred[i];
    float3 xOld = posCurr[i].xyz;
    if (p.w <= 0.0) {
        posCurr[i] = p;
        velBuf[i] = float4(0, 0, 0, 0);
        return;
    }

    // 1. Max-distance tether & backstop sphere relative to animated skinned reference.
    float sway = sin(cp.timeSeconds * 5.0) * 0.04;
    float3 sRef = pt.restPosition + float3(sway * (pt.restPosition.y < 1.0 ? 1.0 : 0.3), 0.0, 0.0);
    if (pt.maxDistance > 0.0) {
        float3 off = p.xyz - sRef;
        float d = length(off);
        if (d > pt.maxDistance) p.xyz = sRef + off * (pt.maxDistance / d);
    }
    if (pt.backstopRadius > 0.0) {
        float3 bsCenter = sRef - pt.restNormal * (pt.backstopRadius + pt.backstopDistance);
        float3 off = p.xyz - bsCenter;
        float d = length(off);
        if (d < pt.backstopRadius && d > 1e-6) {
            p.xyz = bsCenter + off * (pt.backstopRadius / d);
        }
    }

    // 2. Linearly tapered body capsules + layer offset (layer 0 = hakama, 1 = gi, 2 = obi tail).
    float margin = pt.thickness + 0.0005 + float(pt.layer) * 0.004;
    for (uint ci = 0; ci < cp.capsuleCount; ++ci) {
        WorldCapsule c = capsules[ci];
        float3 ab = c.b - c.a;
        float len = length(ab);
        float3 center = c.a;
        float rad = c.radiusA;
        if (len > 1e-5) {
            float3 axis = ab / len;
            float k = clamp((c.radiusB - c.radiusA) / len, -0.95, 0.95);
            float3 ap = p.xyz - c.a;
            float z = dot(ap, axis);
            float rho = length(ap - z * axis);
            float s = clamp(z + k * rho * rsqrt(max(1e-5, 1.0 - k * k)), 0.0, len);
            center = c.a + s * axis;
            rad = c.radiusA + k * s;
        }
        float3 y = p.xyz - center;
        float dist = length(y);
        float target = rad + margin;
        if (dist < target) {
            float3 n = dist > 1e-6 ? (y / dist) : float3(0, 0, 1);
            float pen = target - dist;
            p.xyz += n * pen;
            // Position-level Coulomb tangential friction.
            float3 dpMove = p.xyz - xOld;
            float3 tang = dpMove - dot(dpMove, n) * n;
            float tLen = length(tang);
            if (tLen > 1e-6) {
                float slip = min(tLen, c.friction * pen);
                p.xyz -= (slip / tLen) * tang;
            }
        }
    }

    float3 vNew = (p.xyz - xOld) / cp.h;
    float vLen = length(vNew);
    if (vLen > 8.0) vNew *= (8.0 / vLen);
    posCurr[i] = p;
    velBuf[i] = float4(vNew, 0.0);
}

// Paired-thickness watertight render-mesh transfer: r+- = B + R(m0 - B0) +- R d0.
[numthreads(64, 1, 1)]
void clothTransferCS(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= cp.renderVertCount) return;
    ClothRenderBinding rb = bindings[i];
    ClothTriangle tri = triangles[rb.simIndex];

    float3 x0 = posCurr[tri.i0].xyz;
    float3 x1 = posCurr[tri.i1].xyz;
    float3 x2 = posCurr[tri.i2].xyz;
    float b0 = 1.0 - rb.bary.x - rb.bary.y;
    float3 B = b0 * x0 + rb.bary.x * x1 + rb.bary.y * x2;

    float3 T = normalize(x1 - x0 + float3(1e-6, 0, 0));
    float3 N = normalize(cross(x1 - x0, x2 - x0) + float3(0, 0, 1e-6));
    float3 Bi = cross(N, T);

    // Transform rest local offsets into deformed triangle frame Q = [T, Bi, N].
    float3 midOff = T * rb.restMidOffset.x + Bi * rb.restMidOffset.y + N * rb.restMidOffset.z;
    float3 halfTh = T * rb.restHalfThickness.x + Bi * rb.restHalfThickness.y + N * rb.restHalfThickness.z;
    float3 rPos = B + midOff + rb.thicknessSign * halfTh;
    float3 rNrm = rb.thicknessSign >= 0.0 ? N : -N;

    uint outIdx = rb.renderVertex * 2;
    renderOut[outIdx + 0] = float4(rPos, 1.0);
    renderOut[outIdx + 1] = float4(rNrm, 0.0);
}
