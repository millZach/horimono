#include "cloth_sim.hpp"
#include "buffer.hpp"
#include "gpu.hpp"
#include <tatara/application.hpp>
#include <glm/gtc/matrix_inverse.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <queue>
#include <stdexcept>
#include <utility>

namespace tatara {
namespace {
constexpr float kPi = 3.14159265359f;
constexpr uint32_t kMaxJointsPerSlot = 128u;
constexpr uint32_t kMaxCapsulesPerSlot = 32u;
constexpr uint32_t kRingSlots = 4u;

constexpr uint32_t kSimFlagSwept = 1u << 0;
constexpr uint32_t kSimFlagLayering = 1u << 1;
constexpr uint32_t kSimFlagForceReset = 1u << 2;
constexpr uint32_t kXferFlagHasRenderTris = 1u << 0;

struct ClothRangeTargetGpu {
    uint32_t firstRenderVertex{};
    uint32_t renderVertexCount{};
    uint32_t vertexOffset{};
    uint32_t prevPosOffset{};
};
static_assert(sizeof(ClothRangeTargetGpu) == 16);

struct ClothSimParamsGpu {
    glm::vec4 regionWind[4]{};
    float dt{};
    float h{};
    float gravity{};
    float damping{};
    float strainDamping{};
    float hingeDamping{};
    float windDragNormal{};
    float windDragTangent{};
    float arealDensity{};
    float maxSpeed{};
    float collisionMargin{};
    float clothFriction{};
    float extensionLimit{};
    float minAreaRatio{};
    float padF0{};
    float padF1{};
    uint32_t particleCount{};
    uint32_t triangleCount{};
    uint32_t hingeCount{};
    uint32_t capsuleCount{};
    uint32_t proxyCount{};
    uint32_t jointCount{};
    uint32_t substeps{};
    uint32_t flags{};
};
static_assert(sizeof(ClothSimParamsGpu) == 160);

struct ClothXferParamsGpu {
    glm::mat4 invDisplayRoot{1.f};
    float alpha = 1.f;
    uint32_t bindingCount{};
    uint32_t renderTriCount{};
    uint32_t rangeCount{};
    uint32_t historyValid = 1u;
    uint32_t flags{};
    uint32_t pad0{};
    uint32_t pad1{};
};
static_assert(sizeof(ClothXferParamsGpu) == 96);

struct ClothPushGpu {
    uint32_t batchOffset{};
    uint32_t batchCount{};
    uint32_t substep{};
    uint32_t tickSlot{};
};
static_assert(sizeof(ClothPushGpu) == 16);

bool isFiniteVec3(glm::vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

glm::vec3 safeNormalize(glm::vec3 v, glm::vec3 fallback) {
    const float l2 = glm::dot(v, v);
    if (l2 > 1e-12f && std::isfinite(l2)) return v / std::sqrt(l2);
    return fallback;
}

uint32_t particleRegion(const ClothParticle& pt) {
    if (pt.layer == 0u) return pt.restPosition.x >= 0.f ? 0u : 1u;
    if (pt.layer == 1u) return 2u;
    return 3u;
}

float travelBoundFor(const ClothParticle& pt) {
    if (pt.invMass <= 0.f) return 0.25f;
    if (pt.maxDistance > 0.f) return pt.maxDistance + 0.25f;
    return 2.0f;
}

bool isParticlePositionValid(glm::vec3 p, glm::vec3 refPos, float bound) {
    if (!isFiniteVec3(p)) return false;
    const glm::vec3 d = p - refPos;
    return glm::dot(d, d) <= bound * bound;
}

struct CapsuleState {
    glm::vec3 a{};
    float rA{};
    glm::vec3 b{};
    float rB{};
};

CapsuleState lerpCapsule(const WorldCapsule& c, float u) {
    return {
        glm::mix(c.prevA, c.a, u),
        glm::mix(c.prevRadiusA, c.radiusA, u),
        glm::mix(c.prevB, c.b, u),
        glm::mix(c.prevRadiusB, c.radiusB, u),
    };
}

void evalTaperedCapsuleSDF(glm::vec3 q, const CapsuleState& c, float margin,
                           float& phi, float& sHat, glm::vec3& outNormal, glm::vec3& outAxis) {
    const glm::vec3 ab = c.b - c.a;
    const float len = glm::length(ab);
    glm::vec3 center = c.a;
    float rad = c.rA;
    glm::vec3 axis{0.f, 1.f, 0.f};
    float k = 0.f;
    sHat = 0.f;

    if (len > 1e-6f) {
        axis = ab / len;
        k = std::clamp((c.rB - c.rA) / len, -0.98f, 0.98f);
        const glm::vec3 ap = q - c.a;
        const float z = glm::dot(ap, axis);
        const float rho = glm::length(ap - z * axis);
        const float s = std::clamp(z + k * rho / std::sqrt(std::max(1e-6f, 1.f - k * k)), 0.f, len);
        sHat = s / len;
        center = c.a + s * axis;
        rad = c.rA + k * s;
    }

    const glm::vec3 y = q - center;
    const float dist = glm::length(y);
    const float target = rad + margin;
    phi = dist - target;
    outAxis = axis;

    if (dist > 1e-6f) {
        outNormal = y / dist;
    } else {
        const glm::vec3 ref = std::abs(axis.x) < 0.9f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 0.f, 1.f);
        const glm::vec3 radial = safeNormalize(glm::cross(axis, ref), glm::vec3(0.f, 0.f, 1.f));
        outNormal = safeNormalize(std::sqrt(std::max(0.f, 1.f - k * k)) * radial - k * axis, glm::vec3(0.f, 1.f, 0.f));
    }
}

glm::vec3 rotateBetweenAxes(glm::vec3 v, glm::vec3 fromAxis, glm::vec3 toAxis) {
    const float c = std::clamp(glm::dot(fromAxis, toAxis), -1.f, 1.f);
    if (c > 0.99999f) return v;
    const glm::vec3 ax = glm::cross(fromAxis, toAxis);
    const float s2 = glm::dot(ax, ax);
    if (s2 < 1e-10f) return v;
    const float s = std::sqrt(s2);
    const glm::vec3 k = ax / s;
    return v * c + glm::cross(k, v) * s + k * (glm::dot(k, v) * (1.f - c));
}

void resolveSweptTaperedCapsule(glm::vec3& p, glm::vec3 x0, const WorldCapsule& wc, float tau0, float tau1,
                                float margin, bool swept) {
    const CapsuleState c0 = lerpCapsule(wc, tau0);
    const CapsuleState c1 = lerpCapsule(wc, tau1);

    if (!swept) {
        float phi1 = 0.f, sHat1 = 0.f;
        glm::vec3 n1{}, ax1{};
        evalTaperedCapsuleSDF(p, c1, margin, phi1, sHat1, n1, ax1);
        if (phi1 < -1e-6f) {
            const float pen = -phi1;
            p += n1 * pen;
            const glm::vec3 dxCap = glm::mix(c1.a - c0.a, c1.b - c0.b, sHat1);
            const glm::vec3 dpRel = (p - x0) - dxCap;
            const glm::vec3 tang = dpRel - glm::dot(dpRel, n1) * n1;
            const float tLen = glm::length(tang);
            if (tLen > 1e-6f) {
                const float slip = std::min(tLen, wc.friction * pen);
                p -= (slip / tLen) * tang;
                float phiPost = 0.f, sPost = 0.f;
                glm::vec3 nPost{}, axPost{};
                evalTaperedCapsuleSDF(p, c1, margin, phiPost, sPost, nPost, axPost);
                if (phiPost < -1e-6f) p += nPost * (-phiPost);
            }
        }
        return;
    }

    const glm::vec3 dp = p - x0;
    const glm::vec3 da = c1.a - c0.a;
    const glm::vec3 db = c1.b - c0.b;
    const float drA = std::abs(c1.rA - c0.rA);
    const float drB = std::abs(c1.rB - c0.rB);
    const float Lmax = std::max(glm::length(dp - da) + drA, glm::length(dp - db) + drB);

    if (Lmax < 1e-6f) {
        float phi1 = 0.f, sHat1 = 0.f;
        glm::vec3 n1{}, ax1{};
        evalTaperedCapsuleSDF(p, c1, margin, phi1, sHat1, n1, ax1);
        if (phi1 < -1e-6f) {
            const float pen = -phi1;
            p += n1 * pen;
            const glm::vec3 dpRel = p - x0;
            const glm::vec3 tang = dpRel - glm::dot(dpRel, n1) * n1;
            const float tLen = glm::length(tang);
            if (tLen > 1e-6f) {
                const float slip = std::min(tLen, wc.friction * pen);
                p -= (slip / tLen) * tang;
                float phiPost = 0.f, sPost = 0.f;
                glm::vec3 nPost{}, axPost{};
                evalTaperedCapsuleSDF(p, c1, margin, phiPost, sPost, nPost, axPost);
                if (phiPost < -1e-6f) p += nPost * (-phiPost);
            }
        }
        return;
    }

    float phi0 = 0.f, sHat0 = 0.f;
    glm::vec3 n0{}, ax0{};
    evalTaperedCapsuleSDF(x0, c0, margin, phi0, sHat0, n0, ax0);
    if (phi0 > Lmax) return;

    bool hit = false;
    float uToi = 0.f;
    float sHatHit = sHat0;
    glm::vec3 nHit = n0;
    glm::vec3 axHit = ax0;

    if (phi0 <= 1e-5f) {
        hit = true;
        uToi = 0.f;
    } else {
        float phi1 = 0.f, sHat1 = 0.f;
        glm::vec3 n1{}, ax1{};
        evalTaperedCapsuleSDF(p, c1, margin, phi1, sHat1, n1, ax1);
        if (phi1 > 0.f && (phi0 + phi1) > Lmax) return;

        float uLo = std::clamp(phi0 / Lmax, 0.f, 1.f);
        float uHi = (phi1 <= 0.f) ? 1.f : std::clamp(1.f - phi1 / Lmax, uLo, 1.f);
        bool bracketed = (phi1 <= 0.f);

        auto evalAt = [&](float u, float& fu, float& su, glm::vec3& nu, glm::vec3& axu) {
            CapsuleState cu{
                glm::mix(c0.a, c1.a, u), glm::mix(c0.rA, c1.rA, u),
                glm::mix(c0.b, c1.b, u), glm::mix(c0.rB, c1.rB, u),
            };
            evalTaperedCapsuleSDF(glm::mix(x0, p, u), cu, margin, fu, su, nu, axu);
        };

        if (!bracketed) {
            const float uPeak = std::clamp(0.5f + (phi0 - phi1) / (2.f * Lmax), uLo, uHi);
            float phiMid = 0.f, sMid = 0.f;
            glm::vec3 nMid{}, axMid{};
            evalAt(uPeak, phiMid, sMid, nMid, axMid);
            if (phiMid <= 1e-4f) {
                bracketed = true;
                uHi = uPeak;
            } else {
                float u = uLo;
                for (int it = 0; it < 12 && u <= uHi; ++it) {
                    float fu = 0.f, su = 0.f;
                    glm::vec3 nu{}, axu{};
                    evalAt(u, fu, su, nu, axu);
                    if (fu <= 1e-4f) {
                        hit = true;
                        uToi = u;
                        sHatHit = su;
                        nHit = nu;
                        axHit = axu;
                        break;
                    }
                    uLo = u;
                    u += std::max(fu / Lmax, 1e-4f);
                }
            }
        }

        if (bracketed && !hit) {
            float a = uLo, b = uHi;
            for (int it = 0; it < 7; ++it) {
                const float m = 0.5f * (a + b);
                float fm = 0.f, sm = 0.f;
                glm::vec3 nm{}, axm{};
                evalAt(m, fm, sm, nm, axm);
                if (fm <= 0.f) {
                    b = m;
                    sHatHit = sm;
                    nHit = nm;
                    axHit = axm;
                } else {
                    a = m;
                }
            }
            uToi = b;
            float fToi = 0.f;
            evalAt(uToi, fToi, sHatHit, nHit, axHit);
            hit = true;
        }
    }

    if (!hit) return;

    const glm::vec3 ab1 = c1.b - c1.a;
    const float len1 = glm::length(ab1);
    const glm::vec3 ax1 = len1 > 1e-6f ? (ab1 / len1) : axHit;
    const glm::vec3 nEntry = safeNormalize(rotateBetweenAxes(nHit, axHit, ax1), nHit);
    const glm::vec3 center1 = glm::mix(c1.a, c1.b, sHatHit);
    const float rad1 = glm::mix(c1.rA, c1.rB, sHatHit);
    const float target = rad1 + margin;

    const float signedH = glm::dot(p - center1, nEntry);
    float pen = 0.f;
    if (signedH < target) {
        pen = target - signedH;
        p += nEntry * pen;
    }

    if (pen > 0.f) {
        const glm::vec3 dxCap = glm::mix(da, db, sHatHit);
        const glm::vec3 dpRel = (p - x0) - dxCap;
        const glm::vec3 tang = dpRel - glm::dot(dpRel, nEntry) * nEntry;
        const float tLen = glm::length(tang);
        if (tLen > 1e-6f) {
            const float slip = std::min(tLen, wc.friction * pen);
            p -= (slip / tLen) * tang;
        }
    }

    float phiEnd = 0.f, sEnd = 0.f;
    glm::vec3 nEnd{}, axEnd{};
    evalTaperedCapsuleSDF(p, c1, margin, phiEnd, sEnd, nEnd, axEnd);
    if (phiEnd < -1e-6f) p += nEnd * (-phiEnd);
}

void closestPointOnTriangle(glm::vec3 p, glm::vec3 a, glm::vec3 b, glm::vec3 c,
                            glm::vec3& q, float& b1, float& b2) {
    const glm::vec3 ab = b - a;
    const glm::vec3 ac = c - a;
    const glm::vec3 ap = p - a;
    const float d1 = glm::dot(ab, ap);
    const float d2 = glm::dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) { q = a; b1 = 0.f; b2 = 0.f; return; }

    const glm::vec3 bp = p - b;
    const float d3 = glm::dot(ab, bp);
    const float d4 = glm::dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) { q = b; b1 = 1.f; b2 = 0.f; return; }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
        const float v = d1 / std::max(1e-12f, d1 - d3);
        q = a + v * ab; b1 = v; b2 = 0.f; return;
    }

    const glm::vec3 cp = p - c;
    const float d5 = glm::dot(ab, cp);
    const float d6 = glm::dot(ac, cp);
    if (d6 >= 0.f && d5 <= d6) { q = c; b1 = 0.f; b2 = 1.f; return; }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.f && d2 >= 0.f && d6 <= 0.f) {
        const float w = d2 / std::max(1e-12f, d2 - d6);
        q = a + w * ac; b1 = 0.f; b2 = w; return;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.f && (d4 - d3) >= 0.f && (d5 - d6) >= 0.f) {
        const float w = (d4 - d3) / std::max(1e-12f, (d4 - d3) + (d5 - d6));
        q = b + w * (c - b); b1 = 1.f - w; b2 = w; return;
    }

    const float denom = 1.f / std::max(1e-12f, va + vb + vc);
    b1 = vb * denom;
    b2 = vc * denom;
    q = a + ab * b1 + ac * b2;
}

void evalBindingFrame(const ClothRenderBinding& rb, glm::vec3 x0, glm::vec3 x1, glm::vec3 x2,
                      glm::vec3& B, glm::vec3& T, glm::vec3& Bi, glm::vec3& N) {
    if ((rb.flags & clothBindHemEdge) != 0u) {
        const uint32_t le = (rb.flags & clothHemEdgeMask) >> clothHemEdgeShift;
        const glm::vec3 e0 = (le == 0u) ? x0 : ((le == 1u) ? x1 : x2);
        const glm::vec3 e1 = (le == 0u) ? x1 : ((le == 1u) ? x2 : x0);
        B = glm::mix(e0, e1, rb.bary.x);
        T = safeNormalize(e1 - e0, glm::vec3(1.f, 0.f, 0.f));
        N = safeNormalize(glm::cross(x1 - x0, x2 - x0), glm::vec3(0.f, 0.f, 1.f));
        Bi = glm::cross(N, T);
    } else {
        const float b0 = 1.f - rb.bary.x - rb.bary.y;
        B = b0 * x0 + rb.bary.x * x1 + rb.bary.y * x2;
        T = safeNormalize(x1 - x0, glm::vec3(1.f, 0.f, 0.f));
        N = safeNormalize(glm::cross(x1 - x0, x2 - x0), glm::vec3(0.f, 0.f, 1.f));
        Bi = glm::cross(N, T);
    }
}

struct SharedTopology {
    std::vector<glm::uvec4> triNeighbors;
    std::vector<glm::uvec2> vertTriSpan;
    std::vector<uint32_t> vertIncidentTris;
    std::vector<uint32_t> bindingRangeIdx;
    std::vector<glm::uvec2> renderVertTriSpan;
    std::vector<uint32_t> renderVertTris;
    uint32_t maxRenderVert{};
    std::vector<ClothProxyContact> sortedProxies;
    std::vector<glm::uvec2> particleProxySpan;
    std::vector<uint32_t> layerProxyParticles[3];
    glm::vec3 regionCentroid[4]{};
    bool regionActive[4]{};
};

SharedTopology buildSharedTopology(const ClothAsset& asset, std::span<const uint32_t> renderTriangles) {
    SharedTopology topo;
    const uint32_t pCount = static_cast<uint32_t>(asset.particles.size());
    const uint32_t tCount = static_cast<uint32_t>(asset.triangles.size());

    // 1. Region bind-space centroids (up to 4 garment regions for WindField sampling).
    uint32_t regCounts[4]{};
    for (uint32_t i = 0; i < pCount; ++i) {
        const uint32_t r = particleRegion(asset.particles[i]);
        topo.regionCentroid[r] += asset.particles[i].restPosition;
        ++regCounts[r];
    }
    for (uint32_t r = 0; r < 4; ++r) {
        if (regCounts[r] > 0) {
            topo.regionCentroid[r] /= static_cast<float>(regCounts[r]);
            topo.regionActive[r] = true;
        }
    }

    // 2. Simulation triangle edge adjacency + vertex-to-incident-triangle CSR.
    topo.triNeighbors.assign(tCount, glm::uvec4(UINT32_MAX, UINT32_MAX, UINT32_MAX, 0u));
    std::map<std::pair<uint32_t, uint32_t>, std::vector<std::pair<uint32_t, uint32_t>>> edgeMap;
    std::vector<std::vector<uint32_t>> vertTris(pCount);
    for (uint32_t ti = 0; ti < tCount; ++ti) {
        const auto& tr = asset.triangles[ti];
        const uint32_t lyr = tr.indices[0] < pCount ? asset.particles[tr.indices[0]].layer : 0u;
        topo.triNeighbors[ti].w = lyr;
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t a = tr.indices[k];
            const uint32_t b = tr.indices[(k + 1u) % 3u];
            if (a < pCount) vertTris[a].push_back(ti);
            edgeMap[{std::min(a, b), std::max(a, b)}].push_back({ti, k});
        }
    }
    for (const auto& [edge, uses] : edgeMap) {
        if (uses.size() == 2) {
            const auto [t0, e0] = uses[0];
            const auto [t1, e1] = uses[1];
            topo.triNeighbors[t0][e0] = t1;
            topo.triNeighbors[t1][e1] = t0;
        }
    }
    topo.vertTriSpan.resize(pCount);
    for (uint32_t v = 0; v < pCount; ++v) {
        topo.vertTriSpan[v] = {static_cast<uint32_t>(topo.vertIncidentTris.size()),
                               static_cast<uint32_t>(vertTris[v].size())};
        topo.vertIncidentTris.insert(topo.vertIncidentTris.end(), vertTris[v].begin(), vertTris[v].end());
    }

    // 3. Map each ClothRenderBinding to its owning ClothSubmeshRange (or UINT32_MAX if outside all ranges).
    topo.bindingRangeIdx.assign(asset.renderBindings.size(), UINT32_MAX);
    topo.maxRenderVert = 0;
    for (size_t i = 0; i < asset.renderBindings.size(); ++i) {
        const uint32_t rv = asset.renderBindings[i].renderVertex;
        topo.maxRenderVert = std::max(topo.maxRenderVert, rv + 1u);
        for (uint32_t r = 0; r < asset.renderRanges.size(); ++r) {
            const auto& rr = asset.renderRanges[r];
            if (rv >= rr.firstRenderVertex && rv < rr.firstRenderVertex + rr.renderVertexCount) {
                topo.bindingRangeIdx[i] = r;
                break;
            }
        }
    }

    // 4. Render-mesh CSR (vertex -> incident render triangles) for smooth normals & UV tangents.
    const uint32_t rTriCount = static_cast<uint32_t>(renderTriangles.size() / 3u);
    for (uint32_t idx : renderTriangles) topo.maxRenderVert = std::max(topo.maxRenderVert, idx + 1u);
    std::vector<std::vector<uint32_t>> rVertTris(std::max(1u, topo.maxRenderVert));
    for (uint32_t ti = 0; ti < rTriCount; ++ti) {
        const uint32_t v0 = renderTriangles[ti * 3u + 0u];
        const uint32_t v1 = renderTriangles[ti * 3u + 1u];
        const uint32_t v2 = renderTriangles[ti * 3u + 2u];
        if (v0 < rVertTris.size()) rVertTris[v0].push_back(ti);
        if (v1 < rVertTris.size()) rVertTris[v1].push_back(ti);
        if (v2 < rVertTris.size()) rVertTris[v2].push_back(ti);
    }
    topo.renderVertTriSpan.resize(rVertTris.size());
    for (size_t v = 0; v < rVertTris.size(); ++v) {
        topo.renderVertTriSpan[v] = {static_cast<uint32_t>(topo.renderVertTris.size()),
                                     static_cast<uint32_t>(rVertTris[v].size())};
        topo.renderVertTris.insert(topo.renderVertTris.end(), rVertTris[v].begin(), rVertTris[v].end());
    }

    // 5. Group ClothProxyContacts by (particleIndex, targetLayer) so each outer particle resolves ascending inner layers.
    std::vector<ClothProxyContact> validProxies;
    validProxies.reserve(asset.proxyContacts.size());
    for (const auto& pc : asset.proxyContacts) {
        if (pc.particleIndex < pCount && pc.targetTriangle < tCount) validProxies.push_back(pc);
    }
    std::sort(validProxies.begin(), validProxies.end(), [&](const ClothProxyContact& a, const ClothProxyContact& b) {
        if (a.particleIndex != b.particleIndex) return a.particleIndex < b.particleIndex;
        if (a.targetLayer != b.targetLayer) return a.targetLayer < b.targetLayer;
        return a.targetTriangle < b.targetTriangle;
    });
    topo.sortedProxies = std::move(validProxies);
    topo.particleProxySpan.assign(pCount, glm::uvec2(0u, 0u));
    size_t cursor = 0;
    while (cursor < topo.sortedProxies.size()) {
        const uint32_t pIdx = topo.sortedProxies[cursor].particleIndex;
        const size_t start = cursor;
        while (cursor < topo.sortedProxies.size() && topo.sortedProxies[cursor].particleIndex == pIdx) ++cursor;
        topo.particleProxySpan[pIdx] = {static_cast<uint32_t>(start), static_cast<uint32_t>(cursor - start)};
        const uint32_t lyr = std::min(asset.particles[pIdx].layer, 2u);
        topo.layerProxyParticles[lyr].push_back(pIdx);
    }

    return topo;
}

void computeBarrier(VkCommandBuffer cmd,
                    VkPipelineStageFlags2 srcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VkAccessFlags2 srcAccess = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VkPipelineStageFlags2 dstStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VkAccessFlags2 dstAccess = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT) {
    auto b = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
    b.srcStageMask = srcStage;
    b.srcAccessMask = srcAccess;
    b.dstStageMask = dstStage;
    b.dstAccessMask = dstAccess;
    auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void writeTimer(VkCommandBuffer cmd, const ClothGpuTimers* timers, uint32_t offset) {
    if (!timers || !timers->pool || timers->dispatchLabels) return;
    const uint32_t idx = timers->firstQuery + offset;
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, timers->pool, idx);
    if (timers->writtenMask && idx < 64u) *timers->writtenMask |= (1ULL << idx);
}

void writeDispatchTimer(VkCommandBuffer cmd, const ClothGpuTimers* timers, const std::string& label,
                        VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) {
    if (!timers || !timers->pool || !timers->dispatchLabels || !timers->nextQuery) return;
    const uint32_t idx = timers->firstQuery + (*timers->nextQuery)++;
    vkCmdWriteTimestamp2(cmd, stage, timers->pool, idx);
    if (!label.empty()) timers->dispatchLabels->push_back(label);
}

bool choleskyInvertDouble(const std::vector<double>& A, size_t n, std::vector<double>& invOut) {
    std::vector<double> L(n * n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (size_t k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (s <= 1e-18) return false;
                L[i * n + j] = std::sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    std::vector<double> Linv(n * n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        Linv[i * n + i] = 1.0 / L[i * n + i];
        for (size_t j = 0; j < i; ++j) {
            double s = 0.0;
            for (size_t k = j; k < i; ++k) s -= L[i * n + k] * Linv[k * n + j];
            Linv[i * n + j] = s / L[i * n + i];
        }
    }
    invOut.assign(n * n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double s = 0.0;
            for (size_t k = i; k < n; ++k) s += Linv[k * n + i] * Linv[k * n + j];
            invOut[i * n + j] = invOut[j * n + i] = s;
        }
    }
    return true;
}

// Build general-topology 3-level BFS-separator block-elimination factor of A = M/h^2 + D^T K D
// in FP64, packed into FP32 `outCoeff` + uint `outMeta` shared identically by CPU and GPU.
struct PackedPdFactor {
    uint32_t freeCount{};
    uint32_t numLevels{};
    std::vector<uint32_t> meta;
    std::vector<float> coeff;
    std::vector<uint32_t> levelFwdGroups;
    std::vector<uint32_t> levelBackGroups;
    std::vector<ClothGpuPdLevelStats> levelStats;
};

PackedPdFactor buildPackedPdFactor(const ClothAsset& asset, float h) {
    PackedPdFactor out{};
    const uint32_t pCount = static_cast<uint32_t>(asset.particles.size());
    std::vector<int32_t> freeIdx(pCount, -1);
    std::vector<uint32_t> freeToP;
    freeToP.reserve(pCount);
    for (uint32_t i = 0; i < pCount; ++i) {
        if (asset.particles[i].invMass > 0.f) {
            freeIdx[i] = static_cast<int32_t>(freeToP.size());
            freeToP.push_back(i);
        }
    }
    const uint32_t N = static_cast<uint32_t>(freeToP.size());
    out.freeCount = N;
    if (N == 0u || asset.triangles.empty() || h <= 0.f) {
        out.meta.assign(16u, 0u);
        return out;
    }

    std::vector<std::map<uint32_t, double>> A(N);
    std::vector<bool> pinAdj(N, false);
    const double invH2 = 1.0 / (double(h) * double(h));
    for (uint32_t f = 0; f < N; ++f) {
        A[f][f] = invH2 / double(asset.particles[freeToP[f]].invMass);
    }
    for (const auto& tri : asset.triangles) {
        const double k1 = tri.warpCompliance > 1e-12f ? (1.0 / double(tri.warpCompliance)) : (1800.0 * double(tri.restArea));
        const double k2 = tri.weftCompliance > 1e-12f ? (1.0 / double(tri.weftCompliance)) : (1800.0 * double(tri.restArea));
        const double qw[3] = {
            -(double(tri.dmInvCol0.x) + double(tri.dmInvCol0.y)),
            double(tri.dmInvCol0.x),
            double(tri.dmInvCol0.y),
        };
        const double qf[3] = {
            -(double(tri.dmInvCol1.x) + double(tri.dmInvCol1.y)),
            double(tri.dmInvCol1.x),
            double(tri.dmInvCol1.y),
        };
        bool hasPin = false;
        for (int a = 0; a < 3; ++a) if (freeIdx[tri.indices[a]] < 0) hasPin = true;
        for (int a = 0; a < 3; ++a) {
            const int fa = freeIdx[tri.indices[a]];
            if (fa < 0) continue;
            if (hasPin) pinAdj[static_cast<size_t>(fa)] = true;
            for (int b = 0; b < 3; ++b) {
                const int fb = freeIdx[tri.indices[b]];
                if (fb < 0) continue;
                A[static_cast<size_t>(fa)][static_cast<uint32_t>(fb)] += k1 * qw[a] * qw[b] + k2 * qf[a] * qf[b];
            }
        }
    }

    auto getComponents = [&](const std::vector<bool>& inSet) {
        std::vector<std::vector<uint32_t>> comps;
        std::vector<bool> vis(N, false);
        std::queue<uint32_t> q;
        for (uint32_t i = 0; i < N; ++i) {
            if (!inSet[i] || vis[i]) continue;
            comps.emplace_back();
            auto& comp = comps.back();
            vis[i] = true;
            q.push(i);
            while (!q.empty()) {
                const uint32_t u = q.front();
                q.pop();
                comp.push_back(u);
                for (const auto& kv : A[u]) {
                    if (inSet[kv.first] && !vis[kv.first] && std::abs(kv.second) > 0.0) {
                        vis[kv.first] = true;
                        q.push(kv.first);
                    }
                }
            }
            std::sort(comp.begin(), comp.end());
        }
        return comps;
    };

    auto bfsDist = [&](const std::vector<uint32_t>& seeds, const std::vector<bool>& allowed, std::vector<int>& dist) {
        dist.assign(N, -1);
        std::queue<uint32_t> q;
        for (uint32_t s : seeds) {
            if (allowed[s] && dist[s] < 0) {
                dist[s] = 0;
                q.push(s);
            }
        }
        int maxD = 0;
        while (!q.empty()) {
            const uint32_t u = q.front();
            q.pop();
            maxD = std::max(maxD, dist[u]);
            for (const auto& kv : A[u]) {
                if (allowed[kv.first] && dist[kv.first] < 0 && std::abs(kv.second) > 0.0) {
                    dist[kv.first] = dist[u] + 1;
                    q.push(kv.first);
                }
            }
        }
        return maxD;
    };

    struct TmpBlock {
        uint32_t nb{}, nn{}, vertOff{}, nbrOff{}, qOff{}, tOff{};
    };
    struct TmpLevel {
        uint32_t blockFirst{}, blockCount{}, backTileFirst{}, backTileCount{};
        uint32_t retainedFirst{}, retainedCount{}, isTopCore{}, fwdRowCount{};
    };

    const std::array<int, 2> strides{4, 3};
    constexpr size_t kMaxBlock = 220u; // Fits inside 7 * 32 = 224 rows/WG in clothPdFwdCS
    std::vector<bool> live(N, true);
    std::vector<TmpLevel> levels;
    std::vector<TmpBlock> blocks;
    std::vector<uint32_t> blockVerts;
    std::vector<uint32_t> backTiles;
    std::vector<uint32_t> retained;
    std::vector<uint32_t> gather;
    std::vector<float> coeffs;

    size_t lvlIdx = 0;
    while (true) {
        auto comps = getComponents(live);
        if (comps.empty()) break;
        size_t maxComp = 0;
        for (const auto& c : comps) maxComp = std::max(maxComp, c.size());
        std::vector<std::vector<uint32_t>> levelBlocks;
        if (maxComp <= kMaxBlock) {
            levelBlocks = std::move(comps);
        } else {
            const int stride = strides[std::min(lvlIdx, strides.size() - 1u)];
            std::vector<bool> interiorMask(N, false);
            for (const auto& comp : comps) {
                if (comp.size() <= kMaxBlock) {
                    for (uint32_t u : comp) interiorMask[u] = true;
                    continue;
                }
                std::vector<bool> inComp(N, false);
                for (uint32_t u : comp) inComp[u] = true;
                std::vector<uint32_t> seeds;
                if (lvlIdx == 0) {
                    for (uint32_t u : comp) if (pinAdj[u]) seeds.push_back(u);
                }
                if (seeds.empty()) {
                    std::vector<int> d0;
                    const int md = bfsDist({comp[0]}, inComp, d0);
                    uint32_t farU = comp[0];
                    for (uint32_t u : comp) if (d0[u] == md) { farU = u; break; }
                    seeds.push_back(farU);
                }
                std::vector<int> dist;
                const int maxD = bfsDist(seeds, inComp, dist);
                for (uint32_t u : comp) {
                    if (!(dist[u] % stride == stride - 1 && dist[u] < maxD)) interiorMask[u] = true;
                }
            }
            while (true) {
                auto icomps = getComponents(interiorMask);
                bool splitAny = false;
                for (const auto& ic : icomps) {
                    if (ic.size() <= kMaxBlock) continue;
                    splitAny = true;
                    std::vector<bool> inIc(N, false);
                    for (uint32_t u : ic) inIc[u] = true;
                    std::vector<int> d0, d1;
                    const int md0 = bfsDist({ic[0]}, inIc, d0);
                    uint32_t farU = ic[0];
                    for (uint32_t u : ic) if (d0[u] == md0) { farU = u; break; }
                    const int md1 = bfsDist({farU}, inIc, d1);
                    const int mid = std::max(1, md1 / 2);
                    for (uint32_t u : ic) if (d1[u] == mid) interiorMask[u] = false;
                }
                if (!splitAny) {
                    levelBlocks = std::move(icomps);
                    break;
                }
            }
        }

        TmpLevel tl{};
        tl.blockFirst = static_cast<uint32_t>(blocks.size());
        tl.blockCount = static_cast<uint32_t>(levelBlocks.size());
        tl.backTileFirst = static_cast<uint32_t>(backTiles.size() / 2u);
        tl.retainedFirst = static_cast<uint32_t>(retained.size() / 3u);

        std::vector<int32_t> blkOf(N, -1);
        for (size_t bi = 0; bi < levelBlocks.size(); ++bi) {
            for (uint32_t u : levelBlocks[bi]) blkOf[u] = static_cast<int32_t>(tl.blockFirst + bi);
        }
        std::map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> retGather;
        // Include every live vertex not eliminated at this level so ping-pong workA/workB always carries its RHS forward.
        for (uint32_t u = 0; u < N; ++u) {
            if (live[u] && blkOf[u] < 0) retGather[u];
        }

        for (size_t bi = 0; bi < levelBlocks.size(); ++bi) {
            const auto& b = levelBlocks[bi];
            const size_t nb = b.size();
            const uint32_t globalBi = tl.blockFirst + static_cast<uint32_t>(bi);
            std::vector<uint32_t> nbrs;
            for (uint32_t u : b) {
                for (const auto& kv : A[u]) {
                    if (live[kv.first] && blkOf[kv.first] < 0 && std::abs(kv.second) > 0.0) nbrs.push_back(kv.first);
                }
            }
            std::sort(nbrs.begin(), nbrs.end());
            nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
            const size_t nn = nbrs.size();

            std::vector<double> Abb(nb * nb, 0.0), Q, E(nb * nn, 0.0), T(nb * nn, 0.0);
            for (size_t r = 0; r < nb; ++r) {
                const auto& row = A[b[r]];
                for (size_t c = 0; c < nb; ++c) {
                    auto it = row.find(b[c]);
                    if (it != row.end()) Abb[r * nb + c] = it->second;
                }
                for (size_t c = 0; c < nn; ++c) {
                    auto it = row.find(nbrs[c]);
                    if (it != row.end()) E[r * nn + c] = it->second;
                }
            }
            if (!choleskyInvertDouble(Abb, nb, Q)) {
                throw std::runtime_error("Cloth global PD block factorization failed (non-SPD block)");
            }
            for (size_t r = 0; r < nb; ++r) {
                for (size_t k = 0; k < nb; ++k) {
                    const double qrk = Q[r * nb + k];
                    for (size_t c = 0; c < nn; ++c) T[r * nn + c] += qrk * E[k * nn + c];
                }
            }
            for (size_t r = 0; r < nn; ++r) {
                const uint32_t ur = nbrs[r];
                for (size_t c = r; c < nn; ++c) {
                    double s = 0.0;
                    for (size_t k = 0; k < nb; ++k) s += E[k * nn + r] * T[k * nn + c];
                    if (std::abs(s) > 1e-18) {
                        const uint32_t uc = nbrs[c];
                        A[ur][uc] -= s;
                        if (ur != uc) A[uc][ur] -= s;
                    }
                }
            }

            TmpBlock tb{};
            tb.nb = static_cast<uint32_t>(nb);
            tb.nn = static_cast<uint32_t>(nn);
            tb.vertOff = static_cast<uint32_t>(blockVerts.size());
            blockVerts.insert(blockVerts.end(), b.begin(), b.end());
            tb.nbrOff = static_cast<uint32_t>(blockVerts.size());
            blockVerts.insert(blockVerts.end(), nbrs.begin(), nbrs.end());
            // Pack Q full column-major: col c stores Q[r, c] for r = 0..nb-1 contiguously (100% coalesced, zero branch/quad math).
            tb.qOff = static_cast<uint32_t>(coeffs.size());
            for (size_t c = 0; c < nb; ++c) {
                for (size_t r = 0; r < nb; ++r) coeffs.push_back(static_cast<float>(Q[r * nb + c]));
            }
            // Pack T column-major: col c stores T[r, c] for r = 0..nb-1 contiguously.
            tb.tOff = static_cast<uint32_t>(coeffs.size());
            for (size_t c = 0; c < nn; ++c) {
                for (size_t r = 0; r < nb; ++r) coeffs.push_back(static_cast<float>(T[r * nn + c]));
            }
            blocks.push_back(tb);

            tl.fwdRowCount += tb.nb;
            for (uint32_t r0 = 0; r0 < tb.nb; r0 += 32u) {
                backTiles.push_back(globalBi);
                backTiles.push_back(r0);
            }
            for (uint32_t ci = 0; ci < tb.nn; ++ci) {
                retGather[nbrs[ci]].push_back({globalBi, ci});
            }
        }
        for (const auto& b : levelBlocks) {
            for (uint32_t u : b) {
                live[u] = false;
                A[u].clear();
            }
        }
        tl.backTileCount = static_cast<uint32_t>(backTiles.size() / 2u) - tl.backTileFirst;
        for (const auto& kv : retGather) {
            const uint32_t gFirst = static_cast<uint32_t>(gather.size() / 2u);
            for (const auto& pr : kv.second) {
                gather.push_back(pr.first);
                gather.push_back(pr.second);
            }
            retained.push_back(kv.first);
            retained.push_back(gFirst);
            retained.push_back(static_cast<uint32_t>(kv.second.size()));
        }
        tl.retainedCount = static_cast<uint32_t>(retained.size() / 3u) - tl.retainedFirst;
        levels.push_back(tl);
        ClothGpuPdLevelStats ls{};
        ls.numBlocks = tl.blockCount;
        ls.fwdRows = tl.fwdRowCount;
        ls.retainedRows = tl.retainedCount;
        for (uint32_t bi = tl.blockFirst; bi < static_cast<uint32_t>(blocks.size()); ++bi) {
            const auto& tb = blocks[bi];
            ls.maxNb = std::max(ls.maxNb, tb.nb);
            ls.maxNn = std::max(ls.maxNn, tb.nn);
            ls.sumNb2 += static_cast<uint64_t>(tb.nb) * tb.nb;
            ls.sumNbNn += static_cast<uint64_t>(tb.nb) * tb.nn;
            ls.qFloats += static_cast<uint64_t>(tb.nb) * tb.nb;
            ls.tFloats += static_cast<uint64_t>(tb.nb) * tb.nn;
        }
        out.levelStats.push_back(ls);
        ++lvlIdx;
    }

    if (!levels.empty()) levels.back().isTopCore = 1u;
    out.numLevels = static_cast<uint32_t>(levels.size());
    for (const auto& tl : levels) {
        out.levelFwdGroups.push_back(tl.backTileCount + (tl.retainedCount + 1u) / 2u);
        out.levelBackGroups.push_back(tl.backTileCount);
    }

    // Pack metadata buffer: header[16] + freeToP + levelMeta(8/lvl) + blocks(6/blk) + blockVerts + backTiles + retained + gather
    out.meta.assign(16u, 0u);
    out.meta[0] = N;
    out.meta[1] = out.numLevels;
    out.meta[2] = static_cast<uint32_t>(out.meta.size());
    out.meta.insert(out.meta.end(), freeToP.begin(), freeToP.end());
    out.meta[3] = static_cast<uint32_t>(out.meta.size());
    for (const auto& tl : levels) {
        out.meta.push_back(tl.blockFirst);
        out.meta.push_back(tl.blockCount);
        out.meta.push_back(tl.backTileFirst);
        out.meta.push_back(tl.backTileCount);
        out.meta.push_back(tl.retainedFirst);
        out.meta.push_back(tl.retainedCount);
        out.meta.push_back(tl.isTopCore);
        out.meta.push_back(tl.fwdRowCount);
    }
    out.meta[4] = static_cast<uint32_t>(out.meta.size());
    for (const auto& tb : blocks) {
        out.meta.push_back(tb.nb);
        out.meta.push_back(tb.nn);
        out.meta.push_back(tb.vertOff);
        out.meta.push_back(tb.nbrOff);
        out.meta.push_back(tb.qOff);
        out.meta.push_back(tb.tOff);
    }
    out.meta[5] = static_cast<uint32_t>(out.meta.size());
    out.meta.insert(out.meta.end(), blockVerts.begin(), blockVerts.end());
    out.meta[6] = static_cast<uint32_t>(out.meta.size());
    out.meta.insert(out.meta.end(), backTiles.begin(), backTiles.end());
    out.meta[7] = static_cast<uint32_t>(out.meta.size());
    out.meta.insert(out.meta.end(), retained.begin(), retained.end());
    out.meta[8] = static_cast<uint32_t>(out.meta.size());
    out.meta.insert(out.meta.end(), gather.begin(), gather.end());
    out.coeff = std::move(coeffs);
    return out;
}

// Lossless groupshared suffix-color bin-packer (preserves exact colored-GS order with zero data races).
struct FusedSuffixResult {
    uint32_t splitColor{};
    uint32_t groupCount{};
    uint32_t headerOffset{};
    uint32_t totalGroupVerts{};
};

template <typename GetVertsFn>
FusedSuffixResult appendFusedSuffix(std::vector<uint32_t>& fusedBuf, uint32_t particleCount,
                                    const std::vector<uint32_t>& colorOffsets, uint32_t vertsPerElem,
                                    uint32_t maxGroupVerts, uint32_t maxGroupElems,
                                    GetVertsFn&& getVerts) {
    FusedSuffixResult res{};
    const uint32_t numColors = colorOffsets.size() > 1 ? static_cast<uint32_t>(colorOffsets.size() - 1u) : 0u;
    res.splitColor = numColors;
    if (numColors < 2u) return res;

    constexpr uint32_t kMaxSubColors = 8u;
    // Find earliest splitColor such that suffix [splitColor .. numColors-1] decomposes into components
    // each fitting inside maxGroupElems and maxGroupVerts (and <= kMaxSubColors colors).
    struct Comp {
        std::vector<uint32_t> elems;
        std::vector<uint32_t> colors;
        std::vector<uint32_t> verts;
    };
    std::vector<Comp> bestComps;
    uint32_t bestSplit = numColors;

    const uint32_t minCandidate = numColors > kMaxSubColors ? (numColors - kMaxSubColors) : 0u;
    for (uint32_t cand = minCandidate; cand + 1u < numColors; ++cand) {
        const uint32_t beg = colorOffsets[cand];
        const uint32_t end = colorOffsets[numColors];
        const uint32_t count = end - beg;
        if (count == 0u) continue;

        std::vector<std::vector<uint32_t>> vToE(particleCount);
        std::vector<uint32_t> elemColor(count, 0u);
        for (uint32_t c = cand; c < numColors; ++c) {
            for (uint32_t ei = colorOffsets[c]; ei < colorOffsets[c + 1u]; ++ei) {
                elemColor[ei - beg] = c - cand;
                std::array<uint32_t, 4> vs{};
                getVerts(ei, vs);
                for (uint32_t k = 0; k < vertsPerElem; ++k) vToE[vs[k]].push_back(ei - beg);
            }
        }
        std::vector<uint8_t> vis(count, 0u);
        std::vector<Comp> comps;
        bool ok = true;
        std::queue<uint32_t> q;
        for (uint32_t le = 0; le < count; ++le) {
            if (vis[le]) continue;
            Comp comp;
            vis[le] = 1u;
            q.push(le);
            while (!q.empty()) {
                const uint32_t cur = q.front();
                q.pop();
                comp.elems.push_back(beg + cur);
                comp.colors.push_back(elemColor[cur]);
                std::array<uint32_t, 4> vs{};
                getVerts(beg + cur, vs);
                for (uint32_t k = 0; k < vertsPerElem; ++k) {
                    comp.verts.push_back(vs[k]);
                    for (uint32_t nb : vToE[vs[k]]) {
                        if (!vis[nb]) {
                            vis[nb] = 1u;
                            q.push(nb);
                        }
                    }
                }
            }
            std::sort(comp.verts.begin(), comp.verts.end());
            comp.verts.erase(std::unique(comp.verts.begin(), comp.verts.end()), comp.verts.end());
            if (comp.elems.size() > maxGroupElems || comp.verts.size() > maxGroupVerts) {
                ok = false;
                break;
            }
            comps.push_back(std::move(comp));
        }
        if (ok) {
            bestSplit = cand;
            bestComps = std::move(comps);
            break;
        }
    }

    if (bestSplit + 1u >= numColors || bestComps.empty()) return res;

    // First-fit-decreasing bin packing of whole components into workgroups.
    std::sort(bestComps.begin(), bestComps.end(), [](const Comp& a, const Comp& b) {
        return a.verts.size() > b.verts.size();
    });
    struct Group {
        std::vector<uint32_t> verts;
        std::vector<std::pair<uint32_t, uint32_t>> elems; // (subColor, globalElemIdx)
    };
    std::vector<Group> groups;
    for (auto& comp : bestComps) {
        size_t target = groups.size();
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            if (groups[gi].verts.size() + comp.verts.size() <= maxGroupVerts
                && groups[gi].elems.size() + comp.elems.size() <= maxGroupElems) {
                target = gi;
                break;
            }
        }
        if (target == groups.size()) groups.emplace_back();
        auto& g = groups[target];
        g.verts.insert(g.verts.end(), comp.verts.begin(), comp.verts.end());
        for (size_t i = 0; i < comp.elems.size(); ++i) g.elems.push_back({comp.colors[i], comp.elems[i]});
    }

    const uint32_t subCount = numColors - bestSplit;
    res.splitColor = bestSplit;
    res.groupCount = static_cast<uint32_t>(groups.size());
    res.headerOffset = static_cast<uint32_t>(fusedBuf.size());
    fusedBuf.resize(res.headerOffset + res.groupCount * 16u, 0u);

    for (uint32_t gi = 0; gi < res.groupCount; ++gi) {
        auto& g = groups[gi];
        std::sort(g.verts.begin(), g.verts.end());
        g.verts.erase(std::unique(g.verts.begin(), g.verts.end()), g.verts.end());
        std::map<uint32_t, uint32_t> gToL;
        for (uint32_t lv = 0; lv < static_cast<uint32_t>(g.verts.size()); ++lv) gToL[g.verts[lv]] = lv;
        std::sort(g.elems.begin(), g.elems.end());

        const uint32_t vertOff = static_cast<uint32_t>(fusedBuf.size());
        fusedBuf.insert(fusedBuf.end(), g.verts.begin(), g.verts.end());
        const uint32_t elemOff = static_cast<uint32_t>(fusedBuf.size());

        std::array<uint32_t, kMaxSubColors + 1u> subOff{};
        uint32_t cursor = 0u;
        for (uint32_t sc = 0; sc < subCount; ++sc) {
            subOff[sc] = cursor;
            while (cursor < g.elems.size() && g.elems[cursor].first == sc) {
                const uint32_t gei = g.elems[cursor].second;
                std::array<uint32_t, 4> vs{};
                getVerts(gei, vs);
                const uint32_t l0 = gToL[vs[0]];
                const uint32_t l1 = gToL[vs[1]];
                const uint32_t l2 = gToL[vs[2]];
                const uint32_t l3 = vertsPerElem > 3u ? gToL[vs[3]] : 0u;
                fusedBuf.push_back(gei);
                fusedBuf.push_back(l0 | (l1 << 16u));
                fusedBuf.push_back(l2 | (l3 << 16u));
                ++cursor;
            }
        }
        subOff[subCount] = cursor;

        const uint32_t hOff = res.headerOffset + gi * 16u;
        fusedBuf[hOff + 0u] = vertOff;
        fusedBuf[hOff + 1u] = static_cast<uint32_t>(g.verts.size());
        res.totalGroupVerts += static_cast<uint32_t>(g.verts.size());
        fusedBuf[hOff + 2u] = elemOff;
        fusedBuf[hOff + 3u] = subCount;
        for (uint32_t sc = 0; sc <= subCount; ++sc) fusedBuf[hOff + 4u + sc] = subOff[sc];
    }
    return res;
}

float updateQuietDamping(float dt, const SimPose& start, const SimPose& end,
                         std::span<const WorldCapsule> worldCaps,
                         const WindSample (&regionWind)[4], const bool (&regionActive)[4],
                         const ClothSimConfig& cfg, float& quietSec) {
    float maxJointDiff = 0.f;
    const size_t availStart = start.skinJoints.size() > start.firstJoint ? (start.skinJoints.size() - start.firstJoint) : 0u;
    const size_t availEnd = end.skinJoints.size() > end.firstJoint ? (end.skinJoints.size() - end.firstJoint) : 0u;
    const size_t nJ = std::min(availStart, availEnd);
    auto matMaxDiff = [](const glm::mat4& a, const glm::mat4& b) {
        float m = 0.f;
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                m = std::max(m, std::abs(a[c][r] - b[c][r]));
        return m;
    };
    maxJointDiff = std::max(maxJointDiff, matMaxDiff(start.root, end.root));
    for (size_t j = 0; j < nJ; ++j) {
        const glm::mat4 ms = start.root * start.skinJoints[start.firstJoint + j];
        const glm::mat4 me = end.root * end.skinJoints[end.firstJoint + j];
        maxJointDiff = std::max(maxJointDiff, matMaxDiff(ms, me));
    }
    float maxCapMove = 0.f;
    for (const auto& c : worldCaps) {
        maxCapMove = std::max(maxCapMove, glm::distance(c.a, c.prevA));
        maxCapMove = std::max(maxCapMove, glm::distance(c.b, c.prevB));
    }
    float maxWind = 0.f;
    for (uint32_t r = 0; r < 4u; ++r) {
        if (regionActive[r]) maxWind = std::max(maxWind, glm::length(regionWind[r].velocity));
    }
    if (maxJointDiff < 1e-5f && maxCapMove < 1e-5f && maxWind < 0.05f) quietSec += dt;
    else quietSec = 0.f;
    const float blend = std::clamp((quietSec - 0.10f) / 0.25f, 0.f, 1.f);
    return glm::mix(cfg.damping, cfg.quietDamping, blend);
}

VkShaderModule loadClothShader(Gpu& gpu, const char* entry) {
    const auto path = executableDirectory() / "shaders" / (std::string(entry) + ".spv");
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto len = static_cast<std::streamoff>(file.tellg());
    if (len <= 0 || len % 4 != 0) throw std::runtime_error("Missing or invalid cloth shader: " + path.string());
    std::vector<uint32_t> code(static_cast<size_t>(len) / 4u);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), len))
        throw std::runtime_error("Cannot read cloth shader: " + path.string());
    auto info = vkInfo<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    info.codeSize = static_cast<size_t>(len);
    info.pCode = code.data();
    VkShaderModule mod{};
    VK_CHECK(vkCreateShaderModule(gpu.device, &info, nullptr, &mod));
    return mod;
}
} // namespace

// ============================================================================
// Exposed Exact Constraint & Frame Primitives
// ============================================================================

ClothStrainEval evaluateClothStrain(const ClothTriangle& tri, glm::vec3 p0, glm::vec3 p1, glm::vec3 p2) {
    ClothStrainEval out{};
    const float q00 = -(tri.dmInvCol0.x + tri.dmInvCol0.y);
    const float q01 = -(tri.dmInvCol1.x + tri.dmInvCol1.y);
    const float q10 = tri.dmInvCol0.x;
    const float q11 = tri.dmInvCol1.x;
    const float q20 = tri.dmInvCol0.y;
    const float q21 = tri.dmInvCol1.y;

    const glm::vec3 f1 = q00 * p0 + q10 * p1 + q20 * p2;
    const glm::vec3 f2 = q01 * p0 + q11 * p1 + q21 * p2;
    const float l1 = glm::length(f1);
    const float l2 = glm::length(f2);
    if (l1 > 1e-6f) {
        const glm::vec3 a1 = f1 / l1;
        out.warpC = l1 - 1.f;
        out.warpGrad[0] = q00 * a1;
        out.warpGrad[1] = q10 * a1;
        out.warpGrad[2] = q20 * a1;
    }
    if (l2 > 1e-6f) {
        const glm::vec3 a2 = f2 / l2;
        out.weftC = l2 - 1.f;
        out.weftGrad[0] = q01 * a2;
        out.weftGrad[1] = q11 * a2;
        out.weftGrad[2] = q21 * a2;
    }
    if (l1 > 1e-6f && l2 > 1e-6f) {
        const glm::vec3 a1 = f1 / l1;
        const glm::vec3 a2 = f2 / l2;
        const float S = glm::dot(a1, a2);
        const glm::vec3 v1 = (a2 - S * a1) / l1;
        const glm::vec3 v2 = (a1 - S * a2) / l2;
        out.shearC = S;
        out.shearGrad[0] = q00 * v1 + q01 * v2;
        out.shearGrad[1] = q10 * v1 + q11 * v2;
        out.shearGrad[2] = q20 * v1 + q21 * v2;
    }
    return out;
}

ClothHingeEval evaluateClothHinge(const ClothHinge& hinge, glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d) {
    ClothHingeEval out{};
    const glm::vec3 e = b - a;
    const float L = glm::length(e);
    if (L < 1e-5f) return out;
    const glm::vec3 t = e / L;
    const glm::vec3 Nc = glm::cross(e, c - a);
    const glm::vec3 Nd = glm::cross(d - a, e);
    const float nc2 = glm::dot(Nc, Nc);
    const float nd2 = glm::dot(Nd, Nd);
    if (nc2 < 1e-10f || nd2 < 1e-10f) return out;
    const glm::vec3 nc = Nc / std::sqrt(nc2);
    const glm::vec3 nd = Nd / std::sqrt(nd2);
    const float phi = std::atan2(glm::dot(t, glm::cross(nc, nd)), std::clamp(glm::dot(nc, nd), -1.f, 1.f));
    const float dPhi = phi - hinge.restAngle;
    out.valid = true;
    out.phi = phi;
    out.C = std::atan2(std::sin(dPhi), std::cos(dPhi));
    const float invL2 = 1.f / (L * L);
    const float sc = glm::dot(c - a, e) * invL2;
    const float sd = glm::dot(d - a, e) * invL2;
    const glm::vec3 gc = -(L / nc2) * Nc;
    const glm::vec3 gd = -(L / nd2) * Nd;
    out.grad[0] = -(1.f - sc) * gc - (1.f - sd) * gd;
    out.grad[1] = -sc * gc - sd * gd;
    out.grad[2] = gc;
    out.grad[3] = gd;
    return out;
}

glm::mat3 clothTriangleFrame(glm::vec3 x0, glm::vec3 x1, glm::vec3 x2) {
    const glm::vec3 T = safeNormalize(x1 - x0, glm::vec3(1.f, 0.f, 0.f));
    const glm::vec3 N = safeNormalize(glm::cross(x1 - x0, x2 - x0), glm::vec3(0.f, 0.f, 1.f));
    const glm::vec3 Bi = glm::cross(N, T);
    return glm::mat3(T, Bi, N);
}

glm::mat3 clothHemEdgeFrame(glm::vec3 x0, glm::vec3 x1, glm::vec3 x2, uint32_t localEdge) {
    const uint32_t le = localEdge & 3u;
    const glm::vec3 e0 = (le == 0u) ? x0 : ((le == 1u) ? x1 : x2);
    const glm::vec3 e1 = (le == 0u) ? x1 : ((le == 1u) ? x2 : x0);
    const glm::vec3 T = safeNormalize(e1 - e0, glm::vec3(1.f, 0.f, 0.f));
    const glm::vec3 N = safeNormalize(glm::cross(x1 - x0, x2 - x0), glm::vec3(0.f, 0.f, 1.f));
    const glm::vec3 Bi = glm::cross(N, T);
    return glm::mat3(T, Bi, N);
}

// ============================================================================
// ClothCpuSolver (Deterministic Reference Solver)
// ============================================================================

ClothCpuSolver::ClothCpuSolver(const ClothAsset& asset, std::span<const uint32_t> renderTriangles, ClothSimConfig config)
    : asset_(asset), config_(config) {
    buildTopology(renderTriangles);
    const size_t n = asset_.particles.size();
    posCurr_.resize(n);
    posPred_.resize(n);
    posPrevTick_.resize(n);
    vel_.assign(n, glm::vec3(0.f));
    skinnedStart_.resize(n);
    skinnedEnd_.resize(n);
    skinnedNormal_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        posCurr_[i] = posPred_[i] = posPrevTick_[i] = skinnedStart_[i] = skinnedEnd_[i] = asset_.particles[i].restPosition;
        skinnedNormal_[i] = asset_.particles[i].restNormal;
    }
    activeProxyTri_.resize(sortedProxies_.size());
    for (size_t i = 0; i < sortedProxies_.size(); ++i) activeProxyTri_[i] = sortedProxies_[i].targetTriangle;
}

void ClothCpuSolver::buildTopology(std::span<const uint32_t> renderTriangles) {
    auto topo = buildSharedTopology(asset_, renderTriangles);
    triNeighbors_ = std::move(topo.triNeighbors);
    vertTriSpan_ = std::move(topo.vertTriSpan);
    vertIncidentTris_ = std::move(topo.vertIncidentTris);
    bindingRangeIdx_ = std::move(topo.bindingRangeIdx);
    renderTriangles_.assign(renderTriangles.begin(), renderTriangles.end());
    renderVertTriSpan_ = std::move(topo.renderVertTriSpan);
    renderVertTris_ = std::move(topo.renderVertTris);
    renderVertCount_ = topo.maxRenderVert;
    sortedProxies_ = std::move(topo.sortedProxies);
    particleProxySpan_ = std::move(topo.particleProxySpan);
    for (int l = 0; l < 3; ++l) layerProxyParticles_[l] = std::move(topo.layerProxyParticles[l]);
    for (int r = 0; r < 4; ++r) {
        regionCentroid_[r] = topo.regionCentroid[r];
        regionActive_[r] = topo.regionActive[r];
    }
}

void ClothCpuSolver::evaluateSkinnedPose(const SimPose& pose, std::vector<glm::vec3>& outPos,
                                         std::vector<glm::vec3>* outNormal) const {
    const size_t n = asset_.particles.size();
    outPos.resize(n);
    if (outNormal) outNormal->resize(n);
    const size_t avail = pose.skinJoints.size() > pose.firstJoint ? (pose.skinJoints.size() - pose.firstJoint) : 0u;
    std::vector<glm::mat4> worldJoints(std::max<size_t>(1u, avail), pose.root);
    for (size_t j = 0; j < avail; ++j) worldJoints[j] = pose.root * pose.skinJoints[pose.firstJoint + j];
    const uint32_t maxJ = static_cast<uint32_t>(worldJoints.size() - 1u);

    for (size_t i = 0; i < n; ++i) {
        const auto& pt = asset_.particles[i];
        const uint32_t j0 = std::min((pt.skinJoints >> 0u) & 255u, maxJ);
        const uint32_t j1 = std::min((pt.skinJoints >> 8u) & 255u, maxJ);
        const uint32_t j2 = std::min((pt.skinJoints >> 16u) & 255u, maxJ);
        const uint32_t j3 = std::min((pt.skinJoints >> 24u) & 255u, maxJ);
        const glm::mat4 m = worldJoints[j0] * pt.skinWeights.x
                          + worldJoints[j1] * pt.skinWeights.y
                          + worldJoints[j2] * pt.skinWeights.z
                          + worldJoints[j3] * pt.skinWeights.w;
        outPos[i] = glm::vec3(m * glm::vec4(pt.restPosition, 1.f));
        if (outNormal) (*outNormal)[i] = safeNormalize(glm::mat3(m) * pt.restNormal, glm::vec3(0.f, 0.f, 1.f));
    }
}

glm::vec3 ClothCpuSolver::simVertexNormal(uint32_t v, std::span<const glm::vec3> pos) const {
    const glm::uvec2 span = vertTriSpan_[v];
    glm::vec3 nSum{0.f};
    for (uint32_t k = 0; k < span.y; ++k) {
        const auto& tr = asset_.triangles[vertIncidentTris_[span.x + k]];
        const glm::vec3 p0 = pos[tr.indices[0]];
        const glm::vec3 p1 = pos[tr.indices[1]];
        const glm::vec3 p2 = pos[tr.indices[2]];
        const glm::vec3 fn = glm::cross(p1 - p0, p2 - p0);
        const float fn2 = glm::dot(fn, fn);
        if (fn2 > 1e-14f) nSum += fn / std::sqrt(fn2);
    }
    return safeNormalize(nSum, skinnedNormal_[v]);
}

float ClothCpuSolver::particleTravelBound(uint32_t i) const {
    return travelBoundFor(asset_.particles[i]);
}

void ClothCpuSolver::sampleRegionWind(const SimPose& pose, const WindField& wind) {
    for (uint32_t r = 0; r < 4; ++r) {
        if (regionActive_[r]) {
            const glm::vec3 worldPos = glm::vec3(pose.root * glm::vec4(regionCentroid_[r], 1.f));
            regionWind_[r] = wind.sample(worldPos, pose.seconds);
        } else {
            regionWind_[r] = {};
        }
    }
}

void ClothCpuSolver::reset(const SimPose& pose) {
    evaluateSkinnedPose(pose, skinnedEnd_, &skinnedNormal_);
    skinnedStart_ = skinnedEnd_;
    posCurr_ = skinnedEnd_;
    posPred_ = skinnedEnd_;
    posPrevTick_ = skinnedEnd_;
    std::fill(vel_.begin(), vel_.end(), glm::vec3(0.f));
    for (size_t i = 0; i < sortedProxies_.size(); ++i) activeProxyTri_[i] = sortedProxies_[i].targetTriangle;
    if (!asset_.colliders.empty()) {
        evaluateColliders(asset_.colliders, pose.skinJoints, pose.root, worldCapsules_, true, pose.firstJoint);
    }
    quietSec_ = 0.f;
    initialized_ = true;
    faultPending_ = false;
    historyResetPending_ = true;
}

void ClothCpuSolver::ensureGlobalFactor(float h) {
    if (!config_.enableGlobalMembrane || asset_.triangles.empty()) return;
    if (pdBuiltH_ > 0.f && std::abs(pdBuiltH_ - h) < 1e-7f) return;
    auto factor = buildPackedPdFactor(asset_, h);
    pdMeta_ = std::move(factor.meta);
    pdCoeff_ = std::move(factor.coeff);
    pdTriForce_.assign(asset_.triangles.size() * 2u, glm::vec3(0.f));
    pdWorkA_.assign(factor.freeCount, glm::vec3(0.f));
    pdWorkB_.assign(factor.freeCount, glm::vec3(0.f));
    pdOut_.assign(factor.freeCount, glm::vec3(0.f));
    pdBuiltH_ = h;
}

void ClothCpuSolver::solveGlobalMembrane() {
    if (pdMeta_.size() < 16u || pdMeta_[0] == 0u || pdMeta_[1] == 0u) return;
    const uint32_t freeCount = pdMeta_[0];
    const uint32_t numLevels = pdMeta_[1];
    const uint32_t offFreeToP = pdMeta_[2];
    const uint32_t offLevelMeta = pdMeta_[3];
    const uint32_t offBlocks = pdMeta_[4];
    const uint32_t offBlockVerts = pdMeta_[5];
    const uint32_t offRetained = pdMeta_[7];
    const uint32_t offGather = pdMeta_[8];

    // 1. Per-triangle local PD projection (matches clothPdTriCS exactly).
    const size_t tCount = asset_.triangles.size();
    for (size_t ti = 0; ti < tCount; ++ti) {
        const auto& tri = asset_.triangles[ti];
        const glm::vec3 p0 = posPred_[tri.indices[0]];
        const glm::vec3 p1 = posPred_[tri.indices[1]];
        const glm::vec3 p2 = posPred_[tri.indices[2]];
        const glm::vec3 e1 = p1 - p0;
        const glm::vec3 e2 = p2 - p0;
        const glm::vec3 f1 = e1 * tri.dmInvCol0.x + e2 * tri.dmInvCol0.y;
        const glm::vec3 f2 = e1 * tri.dmInvCol1.x + e2 * tri.dmInvCol1.y;

        const float k1 = tri.warpCompliance > 1e-12f ? (1.f / tri.warpCompliance) : (1800.f * tri.restArea);
        const float k2 = tri.weftCompliance > 1e-12f ? (1.f / tri.weftCompliance) : (1800.f * tri.restArea);
        const float ks = tri.shearCompliance > 1e-12f ? (1.f / tri.shearCompliance) : (240.f * tri.restArea);
        const float kp = std::min(2.f * ks, std::min(k1, k2));

        const float l1 = glm::length(f1);
        const float l2 = glm::length(f2);
        const glm::vec3 u1 = l1 > 1e-7f ? (f1 / l1) : glm::vec3(0.f);
        const glm::vec3 u2 = l2 > 1e-7f ? (f2 / l2) : glm::vec3(0.f);
        glm::vec3 r1 = l1 > 1e-7f ? k1 * (u1 - f1) : glm::vec3(0.f);
        glm::vec3 r2 = l2 > 1e-7f ? k2 * (u2 - f2) : glm::vec3(0.f);

        const float d = glm::length(glm::cross(f1, f2));
        if (d > 1e-5f && kp > 0.f && l1 > 1e-7f && l2 > 1e-7f) {
            const float a = glm::dot(f1, f1);
            const float b = glm::dot(f1, f2);
            const float c = glm::dot(f2, f2);
            const float tt = std::sqrt(std::max(1e-12f, a + c + 2.f * d));
            const float invDt = 1.f / (d * tt);
            const glm::vec3 R1 = ((c + d) * f1 - b * f2) * invDt;
            const glm::vec3 R2 = ((a + d) * f2 - b * f1) * invDt;
            r1 += kp * (R1 - u1);
            r2 += kp * (R2 - u2);
        }
        pdTriForce_[ti * 2u + 0u] = r1;
        pdTriForce_[ti * 2u + 1u] = r2;
    }

    // 2. Fixed-order CSR gather into pdWorkA_ (matches clothPdRhsCS exactly).
    for (uint32_t f = 0; f < freeCount; ++f) {
        const uint32_t pi = pdMeta_[offFreeToP + f];
        const glm::uvec2 span = vertTriSpan_[pi];
        glm::vec3 acc{0.f};
        for (uint32_t k = 0; k < span.y; ++k) {
            const uint32_t ti = vertIncidentTris_[span.x + k];
            const auto& tri = asset_.triangles[ti];
            float q1 = 0.f, q2 = 0.f;
            if (tri.indices[0] == pi) {
                q1 = -(tri.dmInvCol0.x + tri.dmInvCol0.y);
                q2 = -(tri.dmInvCol1.x + tri.dmInvCol1.y);
            } else if (tri.indices[1] == pi) {
                q1 = tri.dmInvCol0.x;
                q2 = tri.dmInvCol1.x;
            } else {
                q1 = tri.dmInvCol0.y;
                q2 = tri.dmInvCol1.y;
            }
            acc += q1 * pdTriForce_[ti * 2u + 0u] + q2 * pdTriForce_[ti * 2u + 1u];
        }
        pdWorkA_[f] = acc;
    }

    // 3. Forward block elimination (matches clothPdFwdCS levels 0 .. numLevels-1).
    for (uint32_t lvl = 0; lvl < numLevels; ++lvl) {
        const uint32_t lBase = offLevelMeta + lvl * 8u;
        const uint32_t blockFirst = pdMeta_[lBase + 0u];
        const uint32_t blockCount = pdMeta_[lBase + 1u];
        const uint32_t retainedFirst = pdMeta_[lBase + 4u];
        const uint32_t retainedCount = pdMeta_[lBase + 5u];
        const uint32_t isTopCore = pdMeta_[lBase + 6u];
        const auto& workIn = ((lvl & 1u) == 0u) ? pdWorkA_ : pdWorkB_;
        auto& workOut = ((lvl & 1u) == 0u) ? pdWorkB_ : pdWorkA_;

        for (uint32_t bi = 0; bi < blockCount; ++bi) {
            const uint32_t bBase = offBlocks + (blockFirst + bi) * 6u;
            const uint32_t nb = pdMeta_[bBase + 0u];
            const uint32_t vertOff = pdMeta_[bBase + 2u];
            const uint32_t qOff = pdMeta_[bBase + 4u];
            for (uint32_t r = 0; r < nb; ++r) {
                const uint32_t u = pdMeta_[offBlockVerts + vertOff + r];
                glm::vec3 acc{0.f};
                for (uint32_t c = 0; c < nb; ++c) {
                    acc += pdCoeff_[qOff + c * nb + r] * workIn[pdMeta_[offBlockVerts + vertOff + c]];
                }
                pdOut_[u] = acc;
                if (isTopCore != 0u) posPred_[pdMeta_[offFreeToP + u]] += acc;
            }
        }
        for (uint32_t ri = 0; ri < retainedCount; ++ri) {
            const uint32_t rBase = offRetained + (retainedFirst + ri) * 3u;
            const uint32_t j = pdMeta_[rBase + 0u];
            const uint32_t gFirst = pdMeta_[rBase + 1u];
            const uint32_t gCount = pdMeta_[rBase + 2u];
            glm::vec3 acc = workIn[j];
            for (uint32_t g = 0; g < gCount; ++g) {
                const uint32_t gPair = offGather + (gFirst + g) * 2u;
                const uint32_t blockIdx = pdMeta_[gPair + 0u];
                const uint32_t col = pdMeta_[gPair + 1u];
                const uint32_t bBase = offBlocks + blockIdx * 6u;
                const uint32_t nb = pdMeta_[bBase + 0u];
                const uint32_t vertOff = pdMeta_[bBase + 2u];
                const uint32_t tOff = pdMeta_[bBase + 5u];
                glm::vec3 sub{0.f};
                for (uint32_t r = 0; r < nb; ++r) {
                    sub += pdCoeff_[tOff + col * nb + r] * workIn[pdMeta_[offBlockVerts + vertOff + r]];
                }
                acc -= sub;
            }
            workOut[j] = acc;
        }
    }

    // 4. Backward substitution with fused scatter to posPred_ (matches clothPdBackCS).
    for (int lvl = static_cast<int>(numLevels) - 2; lvl >= 0; --lvl) {
        const uint32_t lBase = offLevelMeta + static_cast<uint32_t>(lvl) * 8u;
        const uint32_t blockFirst = pdMeta_[lBase + 0u];
        const uint32_t blockCount = pdMeta_[lBase + 1u];
        for (uint32_t bi = 0; bi < blockCount; ++bi) {
            const uint32_t bBase = offBlocks + (blockFirst + bi) * 6u;
            const uint32_t nb = pdMeta_[bBase + 0u];
            const uint32_t nn = pdMeta_[bBase + 1u];
            const uint32_t vertOff = pdMeta_[bBase + 2u];
            const uint32_t nbrOff = pdMeta_[bBase + 3u];
            const uint32_t tOff = pdMeta_[bBase + 5u];
            for (uint32_t r = 0; r < nb; ++r) {
                const uint32_t u = pdMeta_[offBlockVerts + vertOff + r];
                glm::vec3 val = pdOut_[u];
                for (uint32_t c = 0; c < nn; ++c) {
                    val -= pdCoeff_[tOff + c * nb + r] * pdOut_[pdMeta_[offBlockVerts + nbrOff + c]];
                }
                pdOut_[u] = val;
                posPred_[pdMeta_[offFreeToP + u]] += val;
            }
        }
    }
}

void ClothCpuSolver::solveExtensionLimitSweep(float /*h*/) {
    const uint32_t numTriColors = asset_.triangleColorOffsets.size() > 1
        ? static_cast<uint32_t>(asset_.triangleColorOffsets.size() - 1u) : 0u;
    const float maxLen = 1.f + config_.extensionLimit;
    const float minArea = config_.minAreaRatio;
    const float gammaS = config_.strainDamping;

    for (uint32_t c = 0; c < numTriColors; ++c) {
        const uint32_t beg = asset_.triangleColorOffsets[c];
        const uint32_t endIdx = asset_.triangleColorOffsets[c + 1u];
        for (uint32_t ti = beg; ti < endIdx; ++ti) {
            const auto& tri = asset_.triangles[ti];
            const uint32_t i0 = tri.indices[0], i1 = tri.indices[1], i2 = tri.indices[2];
            const float w0 = asset_.particles[i0].invMass;
            const float w1 = asset_.particles[i1].invMass;
            const float w2 = asset_.particles[i2].invMass;
            if (w0 + w1 + w2 <= 0.f) continue;

            glm::vec3 p0 = posPred_[i0], p1 = posPred_[i1], p2 = posPred_[i2];
            const glm::vec3 x0 = posCurr_[i0], x1 = posCurr_[i1], x2 = posCurr_[i2];
            const float q00 = -(tri.dmInvCol0.x + tri.dmInvCol0.y);
            const float q01 = -(tri.dmInvCol1.x + tri.dmInvCol1.y);
            const float q10 = tri.dmInvCol0.x;
            const float q11 = tri.dmInvCol1.x;
            const float q20 = tri.dmInvCol0.y;
            const float q21 = tri.dmInvCol1.y;

            // One-sided warp extension limit
            {
                const glm::vec3 f1 = q00 * p0 + q10 * p1 + q20 * p2;
                const float len1 = glm::length(f1);
                if (len1 > maxLen) {
                    const glm::vec3 a1 = f1 / len1;
                    const float C = len1 - maxLen;
                    const glm::vec3 df1 = q00 * (p0 - x0) + q10 * (p1 - x1) + q20 * (p2 - x2);
                    const float velTerm = std::max(0.f, glm::dot(a1, df1));
                    const float wSum = w0 * q00 * q00 + w1 * q10 * q10 + w2 * q20 * q20;
                    const float denom = (1.f + gammaS) * wSum;
                    if (denom > 1e-8f) {
                        const float dl = (-C - gammaS * velTerm) / denom;
                        p0 += (w0 * q00 * dl) * a1;
                        p1 += (w1 * q10 * dl) * a1;
                        p2 += (w2 * q20 * dl) * a1;
                    }
                }
            }
            // One-sided weft extension limit
            {
                const glm::vec3 f2 = q01 * p0 + q11 * p1 + q21 * p2;
                const float len2 = glm::length(f2);
                if (len2 > maxLen) {
                    const glm::vec3 a2 = f2 / len2;
                    const float C = len2 - maxLen;
                    const glm::vec3 df2 = q01 * (p0 - x0) + q11 * (p1 - x1) + q21 * (p2 - x2);
                    const float velTerm = std::max(0.f, glm::dot(a2, df2));
                    const float wSum = w0 * q01 * q01 + w1 * q11 * q11 + w2 * q21 * q21;
                    const float denom = (1.f + gammaS) * wSum;
                    if (denom > 1e-8f) {
                        const float dl = (-C - gammaS * velTerm) / denom;
                        p0 += (w0 * q01 * dl) * a2;
                        p1 += (w1 * q11 * dl) * a2;
                        p2 += (w2 * q21 * dl) * a2;
                    }
                }
            }
            // Anti-collapse area guard
            if (minArea > 0.f) {
                const glm::vec3 f1 = q00 * p0 + q10 * p1 + q20 * p2;
                const glm::vec3 f2 = q01 * p0 + q11 * p1 + q21 * p2;
                const glm::vec3 nf = glm::cross(f1, f2);
                const float areaR = glm::length(nf);
                if (areaR < minArea && areaR > 1e-5f) {
                    const glm::vec3 u = nf / areaR;
                    const glm::vec3 df1 = glm::cross(f2, u);
                    const glm::vec3 df2 = glm::cross(u, f1);
                    const glm::vec3 g0 = q00 * df1 + q01 * df2;
                    const glm::vec3 g1 = q10 * df1 + q11 * df2;
                    const glm::vec3 g2 = q20 * df1 + q21 * df2;
                    const float wSum = w0 * glm::dot(g0, g0) + w1 * glm::dot(g1, g1) + w2 * glm::dot(g2, g2);
                    if (wSum > 1e-8f) {
                        const float dl = (minArea - areaR) / wSum;
                        p0 += (w0 * dl) * g0;
                        p1 += (w1 * dl) * g1;
                        p2 += (w2 * dl) * g2;
                    }
                }
            }
            posPred_[i0] = p0;
            posPred_[i1] = p1;
            posPred_[i2] = p2;
        }
    }
}

void ClothCpuSolver::solveHingeSweep(float h) {
    const float invH2 = 1.f / (h * h);
    const float gammaH = config_.hingeDamping;
    const uint32_t numHingeColors = asset_.hingeColorOffsets.size() > 1
        ? static_cast<uint32_t>(asset_.hingeColorOffsets.size() - 1u) : 0u;
    for (uint32_t c = 0; c < numHingeColors; ++c) {
        const uint32_t beg = asset_.hingeColorOffsets[c];
        const uint32_t endIdx = asset_.hingeColorOffsets[c + 1u];
        for (uint32_t hi = beg; hi < endIdx; ++hi) {
            const auto& hng = asset_.hinges[hi];
            const float wa = asset_.particles[hng.a].invMass;
            const float wb = asset_.particles[hng.b].invMass;
            const float wc = asset_.particles[hng.c].invMass;
            const float wd = asset_.particles[hng.d].invMass;
            if (wa + wb + wc + wd <= 0.f) continue;

            glm::vec3 pa = posPred_[hng.a], pb = posPred_[hng.b], pc = posPred_[hng.c], pd = posPred_[hng.d];
            auto ev = evaluateClothHinge(hng, pa, pb, pc, pd);
            if (!ev.valid) continue;

            const float wSum = wa * glm::dot(ev.grad[0], ev.grad[0]) + wb * glm::dot(ev.grad[1], ev.grad[1])
                             + wc * glm::dot(ev.grad[2], ev.grad[2]) + wd * glm::dot(ev.grad[3], ev.grad[3]);
            const float denom = (1.f + gammaH) * wSum + hng.compliance * invH2;
            if (denom > 1e-8f) {
                const float velTerm = glm::dot(ev.grad[0], pa - posCurr_[hng.a])
                                    + glm::dot(ev.grad[1], pb - posCurr_[hng.b])
                                    + glm::dot(ev.grad[2], pc - posCurr_[hng.c])
                                    + glm::dot(ev.grad[3], pd - posCurr_[hng.d]);
                const float dl = (-ev.C - gammaH * velTerm) / denom;
                pa += (wa * dl) * ev.grad[0];
                pb += (wb * dl) * ev.grad[1];
                pc += (wc * dl) * ev.grad[2];
                pd += (wd * dl) * ev.grad[3];
            }

            auto ev2 = evaluateClothHinge(hng, pa, pb, pc, pd);
            if (ev2.valid) {
                const float wUni = wa * glm::dot(ev2.grad[0], ev2.grad[0]) + wb * glm::dot(ev2.grad[1], ev2.grad[1])
                                 + wc * glm::dot(ev2.grad[2], ev2.grad[2]) + wd * glm::dot(ev2.grad[3], ev2.grad[3]);
                if (wUni > 1e-8f) {
                    float targetC = 0.f;
                    bool clamped = false;
                    if ((hng.flags & clothUnilateralFold) != 0u && std::abs(hng.restAngle) > 0.05f) {
                        const float sgn = hng.restAngle >= 0.f ? 1.f : -1.f;
                        const float absRest = std::abs(hng.restAngle);
                        const float minFold = 0.08f * absRest;
                        const float maxFold = std::min(kPi - 0.18f, absRest + 0.90f);
                        const float signedPhi = sgn * ev2.phi;
                        if (signedPhi < minFold) {
                            targetC = ev2.phi - sgn * minFold;
                            clamped = true;
                        } else if (signedPhi > maxFold) {
                            targetC = ev2.phi - sgn * maxFold;
                            clamped = true;
                        }
                    } else if (std::abs(ev2.phi) > kPi - 0.18f) {
                        const float sgn = ev2.phi >= 0.f ? 1.f : -1.f;
                        targetC = ev2.phi - sgn * (kPi - 0.18f);
                        clamped = true;
                    }
                    if (clamped) {
                        const float dl = -targetC / wUni;
                        pa += (wa * dl) * ev2.grad[0];
                        pb += (wb * dl) * ev2.grad[1];
                        pc += (wc * dl) * ev2.grad[2];
                        pd += (wd * dl) * ev2.grad[3];
                    }
                }
            }
            posPred_[hng.a] = pa;
            posPred_[hng.b] = pb;
            posPred_[hng.c] = pc;
            posPred_[hng.d] = pd;
        }
    }
}

void ClothCpuSolver::poisonParticle(uint32_t index, glm::vec3 badPosition) {
    if (index < posCurr_.size()) posCurr_[index] = badPosition;
}

void ClothCpuSolver::solveCollideParticle(uint32_t i, float tau0, float tau1, float /*h*/) {
    const auto& pt = asset_.particles[i];
    if (pt.invMass <= 0.f) return;

    const float margin = pt.thickness + config_.collisionMargin + static_cast<float>(pt.layer) * 0.004f;
    for (const auto& cap : worldCapsules_) {
        resolveSweptTaperedCapsule(posPred_[i], posCurr_[i], cap, tau0, tau1, margin, config_.sweptCollision);
    }
}

void ClothCpuSolver::solveLayerProxies(uint32_t layer) {
    if (!config_.enableLayering || layer >= 3u) return;
    const uint32_t tCount = static_cast<uint32_t>(asset_.triangles.size());

    for (uint32_t pIdx : layerProxyParticles_[layer]) {
        if (asset_.particles[pIdx].invMass <= 0.f) continue;
        glm::vec3 p = posPred_[pIdx];
        const glm::vec3 xOld = posCurr_[pIdx];
        const glm::uvec2 span = particleProxySpan_[pIdx];

        for (uint32_t k = 0; k < span.y; ++k) {
            const uint32_t cIdx = span.x + k;
            const auto& contact = sortedProxies_[cIdx];
            uint32_t triIdx = activeProxyTri_[cIdx];
            if (triIdx >= tCount) triIdx = contact.targetTriangle;

            glm::vec3 q{};
            float b1 = 1.f / 3.f, b2 = 1.f / 3.f;
            const auto* curTri = &asset_.triangles[triIdx];
            closestPointOnTriangle(p, posPred_[curTri->indices[0]], posPred_[curTri->indices[1]],
                                   posPred_[curTri->indices[2]], q, b1, b2);
            float bestD2 = glm::dot(p - q, p - q);

            for (int hop = 0; hop < 3; ++hop) {
                const glm::uvec4 nbrs = triNeighbors_[triIdx];
                uint32_t bestNbr = UINT32_MAX;
                glm::vec3 bestQ = q;
                float bestB1 = b1, bestB2 = b2;
                for (int e = 0; e < 3; ++e) {
                    const uint32_t ni = nbrs[e];
                    if (ni == UINT32_MAX || ni >= tCount) continue;
                    if (triNeighbors_[ni].w != contact.targetLayer) continue;
                    const auto& nt = asset_.triangles[ni];
                    glm::vec3 nq{};
                    float nb1 = 0.f, nb2 = 0.f;
                    closestPointOnTriangle(p, posPred_[nt.indices[0]], posPred_[nt.indices[1]],
                                           posPred_[nt.indices[2]], nq, nb1, nb2);
                    const float nd2 = glm::dot(p - nq, p - nq);
                    if (nd2 < bestD2 - 1e-10f) {
                        bestD2 = nd2;
                        bestNbr = ni;
                        bestQ = nq;
                        bestB1 = nb1;
                        bestB2 = nb2;
                    }
                }
                if (bestNbr == UINT32_MAX) break;
                triIdx = bestNbr;
                curTri = &asset_.triangles[triIdx];
                q = bestQ; b1 = bestB1; b2 = bestB2;
            }
            activeProxyTri_[cIdx] = triIdx;

            const glm::vec3 a = posPred_[curTri->indices[0]];
            const glm::vec3 b = posPred_[curTri->indices[1]];
            const glm::vec3 c = posPred_[curTri->indices[2]];
            const glm::vec3 faceN = safeNormalize(glm::cross(b - a, c - a), glm::vec3(0.f, 0.f, 1.f));
            const float b0 = 1.f - b1 - b2;
            constexpr float eps = 1e-4f;
            glm::vec3 nPseudo = faceN;

            bool onOpenBoundary = false;
            if (b0 <= eps && b1 <= eps) {
                nPseudo = simVertexNormal(curTri->indices[2], posPred_);
                const glm::uvec4 nbrs = triNeighbors_[triIdx];
                onOpenBoundary = (nbrs.y == UINT32_MAX || nbrs.z == UINT32_MAX);
            } else if (b1 <= eps && b2 <= eps) {
                nPseudo = simVertexNormal(curTri->indices[0], posPred_);
                const glm::uvec4 nbrs = triNeighbors_[triIdx];
                onOpenBoundary = (nbrs.x == UINT32_MAX || nbrs.z == UINT32_MAX);
            } else if (b2 <= eps && b0 <= eps) {
                nPseudo = simVertexNormal(curTri->indices[1], posPred_);
                const glm::uvec4 nbrs = triNeighbors_[triIdx];
                onOpenBoundary = (nbrs.x == UINT32_MAX || nbrs.y == UINT32_MAX);
            } else if (b0 <= eps || b1 <= eps || b2 <= eps) {
                const glm::uvec4 nbrs = triNeighbors_[triIdx];
                const uint32_t edgeNbr = (b2 <= eps) ? nbrs.x : ((b0 <= eps) ? nbrs.y : nbrs.z);
                if (edgeNbr != UINT32_MAX && edgeNbr < tCount) {
                    const auto& nt = asset_.triangles[edgeNbr];
                    const glm::vec3 n2 = safeNormalize(glm::cross(posPred_[nt.indices[1]] - posPred_[nt.indices[0]],
                                                                  posPred_[nt.indices[2]] - posPred_[nt.indices[0]]),
                                                       faceN);
                    nPseudo = safeNormalize(faceN + n2, faceN);
                } else {
                    onOpenBoundary = true;
                }
            }

            const glm::vec3 delta = p - q;
            const float dSigned = glm::dot(delta, nPseudo);
            const float dLat = glm::length(delta - dSigned * nPseudo);
            if (dSigned < contact.clearance && dSigned > -0.08f && (!onOpenBoundary || dLat < 0.025f)) {
                const float pen = contact.clearance - dSigned;
                p += nPseudo * pen;
                const glm::vec3 qPrev = b0 * posCurr_[curTri->indices[0]]
                                      + b1 * posCurr_[curTri->indices[1]]
                                      + b2 * posCurr_[curTri->indices[2]];
                const glm::vec3 dpRel = (p - xOld) - (q - qPrev);
                const glm::vec3 tang = dpRel - glm::dot(dpRel, nPseudo) * nPseudo;
                const float tLen = glm::length(tang);
                if (tLen > 1e-6f) {
                    const float slip = std::min(tLen, config_.clothFriction * pen);
                    p -= (slip / tLen) * tang;
                }
            }
        }
        posPred_[pIdx] = p;
    }
}

void ClothCpuSolver::step(float dt, const SimPose& start, const SimPose& end, const WindField& wind) {
    if (dt <= 0.f || asset_.particles.empty()) return;
    if (!initialized_) {
        reset(end);
        return;
    }

    const uint32_t pCount = static_cast<uint32_t>(asset_.particles.size());
    const uint32_t substeps = std::max(1u, config_.substeps);
    const float h = dt / static_cast<float>(substeps);

    ensureGlobalFactor(h);
    evaluateSkinnedPose(start, skinnedStart_, nullptr);
    evaluateSkinnedPose(end, skinnedEnd_, &skinnedNormal_);
    sampleRegionWind(end, wind);

    if (!asset_.colliders.empty()) {
        evaluateColliders(asset_.colliders, start.skinJoints, start.root, worldCapsules_, true, start.firstJoint);
        evaluateColliders(asset_.colliders, end.skinJoints, end.root, worldCapsules_, false, end.firstJoint);
    }

    const float effDamp = updateQuietDamping(dt, start, end, worldCapsules_, regionWind_, regionActive_, config_, quietSec_);

    // Snapshot start-of-tick positions and run bad-position detection (ADR 0013).
    posPrevTick_ = posCurr_;
    for (uint32_t i = 0; i < pCount; ++i) {
        const bool ok = isParticlePositionValid(posCurr_[i], skinnedStart_[i], particleTravelBound(i))
                     && isFiniteVec3(vel_[i]);
        if (!ok) {
            if (!faultPending_) ++faultCount_;
            faultPending_ = true;
        }
    }

    // If a fault was detected (here or during the last transfer), snap garment to posed rest cleanly.
    if (faultPending_) {
        posCurr_ = skinnedEnd_;
        posPred_ = skinnedEnd_;
        posPrevTick_ = skinnedEnd_;
        std::fill(vel_.begin(), vel_.end(), glm::vec3(0.f));
        for (size_t i = 0; i < sortedProxies_.size(); ++i) activeProxyTri_[i] = sortedProxies_[i].targetTriangle;
        quietSec_ = 0.f;
        faultPending_ = false;
        historyResetPending_ = true;
        return;
    }

    for (uint32_t s = 0; s < substeps; ++s) {
        const float tau0 = static_cast<float>(s) / static_cast<float>(substeps);
        const float tau1 = static_cast<float>(s + 1u) / static_cast<float>(substeps);

        // 1. Prediction (pinned follow skinned pose; free integrate gravity, adaptive damping & wind drag).
        const float damp = std::exp(-effDamp * h);
        const float invSigma = 1.f / std::max(0.05f, config_.arealDensity);
        for (uint32_t i = 0; i < pCount; ++i) {
            const auto& pt = asset_.particles[i];
            const glm::vec3 sRef = glm::mix(skinnedStart_[i], skinnedEnd_[i], tau1);
            if (pt.invMass <= 0.f) {
                posPred_[i] = sRef;
                continue;
            }
            const WindSample& ws = regionWind_[particleRegion(pt)];
            const glm::vec3 n = simVertexNormal(i, posCurr_);
            const glm::vec3 vDamp = vel_[i] * damp + glm::vec3(0.f, -config_.gravity, 0.f) * h;
            const glm::vec3 vRel = ws.velocity - vDamp;
            const float vRelLen = glm::length(vRel);
            const float vn = glm::dot(vRel, n);
            const float kn = 0.5f * ws.airDensity * config_.windDragNormal * std::abs(vn) * invSigma;
            const float kt = 0.5f * ws.airDensity * config_.windDragTangent * vRelLen * invSigma;
            const glm::vec3 vRelN = vn * n;
            const glm::vec3 vRelT = vRel - vRelN;
            const glm::vec3 vNext = ws.velocity - vRelN * std::exp(-kn * h) - vRelT * std::exp(-kt * h);
            posPred_[i] = posCurr_[i] + vNext * h;
        }

        // 2. Pre-strain swept capsule collision (moves cloth ahead of fast limbs before membrane solve).
        if (config_.preStrainCollide && !worldCapsules_.empty()) {
            for (uint32_t i = 0; i < pCount; ++i) solveCollideParticle(i, tau0, tau1, h);
        }

        // 3. Prefactored global PD membrane solve (two-sided at exact cooked warp/weft/shear stiffness).
        if (config_.enableGlobalMembrane) {
            solveGlobalMembrane();
        }

        // 4. Signed dihedral hinges + gentle unilateral sign guard.
        solveHingeSweep(h);

        // 5. One-sided extension-only limiting sweeps + anti-collapse area guard.
        for (uint32_t sw = 0; sw < config_.extensionLimitSweeps; ++sw) {
            solveExtensionLimitSweep(h);
        }

        // 6. Priority order (Ruling 3): one-way layers, then body capsules LAST so body contact always wins.
        solveLayerProxies(1u);
        solveLayerProxies(2u);
        for (uint32_t i = 0; i < pCount; ++i) {
            const auto& pt = asset_.particles[i];
            if (pt.invMass <= 0.f) continue;
            const glm::vec3 sRef = glm::mix(skinnedStart_[i], skinnedEnd_[i], tau1);
            if (pt.maxDistance > 0.f) {
                const glm::vec3 off = posPred_[i] - sRef;
                const float d = glm::length(off);
                if (d > pt.maxDistance) posPred_[i] = sRef + off * (pt.maxDistance / d);
            }
            if (pt.backstopRadius > 0.f) {
                const glm::vec3 bsCenter = sRef - skinnedNormal_[i] * (pt.backstopRadius + pt.backstopDistance);
                const glm::vec3 off = posPred_[i] - bsCenter;
                const float d = glm::length(off);
                if (d < pt.backstopRadius && d > 1e-6f) posPred_[i] = bsCenter + off * (pt.backstopRadius / d);
            }
            solveCollideParticle(i, tau0, tau1, h);
        }

        // 7. Integrate velocities, guard against bad positions.
        for (uint32_t i = 0; i < pCount; ++i) {
            const auto& pt = asset_.particles[i];
            const glm::vec3 sRef = glm::mix(skinnedStart_[i], skinnedEnd_[i], tau1);
            if (!isParticlePositionValid(posPred_[i], sRef, particleTravelBound(i))) {
                if (!faultPending_) ++faultCount_;
                faultPending_ = true;
                posCurr_[i] = sRef;
                vel_[i] = glm::vec3(0.f);
                continue;
            }
            if (pt.invMass <= 0.f) {
                posCurr_[i] = sRef;
                vel_[i] = glm::vec3(0.f);
                continue;
            }
            glm::vec3 vNew = (posPred_[i] - posCurr_[i]) / h;
            const float vLen = glm::length(vNew);
            if (vLen > config_.maxSpeed) vNew *= (config_.maxSpeed / vLen);
            posCurr_[i] = posPred_[i];
            vel_[i] = vNew;
        }
    }
}

void ClothCpuSolver::transfer(const ClothCpuTransferTarget& target) {
    const float alpha = std::clamp(target.alpha, 0.f, 1.f);
    const glm::mat4 invRoot = glm::inverse(target.displayRoot);
    const glm::mat3 invRoot3 = glm::mat3(invRoot);
    const bool useIdentityRanges = target.ranges.empty();
    const bool hasRenderTris = !renderTriangles_.empty();
    const size_t rangeCount = asset_.renderRanges.size();

    auto mapLocalToOut = [&](uint32_t localV, uint32_t& outVert, uint32_t& outPrev) -> bool {
        for (size_t r = 0; r < rangeCount; ++r) {
            const auto& rr = asset_.renderRanges[r];
            if (localV >= rr.firstRenderVertex && localV < rr.firstRenderVertex + rr.renderVertexCount) {
                const uint32_t off = localV - rr.firstRenderVertex;
                if (useIdentityRanges) {
                    outVert = localV;
                    outPrev = localV;
                } else {
                    if (r >= target.ranges.size()) return false;
                    outVert = target.ranges[r].vertexOffset + off;
                    outPrev = target.ranges[r].prevPosOffset + off;
                }
                return outVert < target.vertices.size();
            }
        }
        return false;
    };

    // Pass 1: paired-thickness & rolled-hem positions + previousPositions (strictly inside ClothSubmeshRange).
    for (size_t i = 0; i < asset_.renderBindings.size(); ++i) {
        const uint32_t rIdx = bindingRangeIdx_[i];
        if (rIdx >= rangeCount) continue;
        const auto& rb = asset_.renderBindings[i];
        const auto& rr = asset_.renderRanges[rIdx];
        const uint32_t localOff = rb.renderVertex - rr.firstRenderVertex;
        const uint32_t outV = useIdentityRanges ? rb.renderVertex
                                                : (rIdx < target.ranges.size() ? target.ranges[rIdx].vertexOffset + localOff : UINT32_MAX);
        const uint32_t outPrev = useIdentityRanges ? rb.renderVertex
                                                   : (rIdx < target.ranges.size() ? target.ranges[rIdx].prevPosOffset + localOff : UINT32_MAX);
        if (outV >= target.vertices.size()) continue;

        const auto& tri = asset_.triangles[rb.simIndex];
        const uint32_t i0 = tri.indices[0], i1 = tri.indices[1], i2 = tri.indices[2];
        const glm::vec3 s0 = skinnedEnd_[i0], s1 = skinnedEnd_[i1], s2 = skinnedEnd_[i2];
        const glm::vec3 c0 = posCurr_[i0], c1 = posCurr_[i1], c2 = posCurr_[i2];
        const glm::vec3 p0 = posPrevTick_[i0], p1 = posPrevTick_[i1], p2 = posPrevTick_[i2];

        const bool okSim = isParticlePositionValid(c0, s0, particleTravelBound(i0))
                        && isParticlePositionValid(c1, s1, particleTravelBound(i1))
                        && isParticlePositionValid(c2, s2, particleTravelBound(i2))
                        && isParticlePositionValid(p0, s0, particleTravelBound(i0) + 1.f)
                        && isParticlePositionValid(p1, s1, particleTravelBound(i1) + 1.f)
                        && isParticlePositionValid(p2, s2, particleTravelBound(i2) + 1.f);

        const glm::vec3 restOff = rb.restMidOffset + rb.thicknessSign * rb.restHalfThickness;
        glm::vec3 restB{}, restT{}, restBi{}, restN{};
        evalBindingFrame(rb, s0, s1, s2, restB, restT, restBi, restN);
        const glm::vec3 restWorldPos = restB + restT * restOff.x + restBi * restOff.y + restN * restOff.z;
        const glm::vec3 restLocalPos = glm::vec3(invRoot * glm::vec4(restWorldPos, 1.f));
        const glm::vec3 restWorldNrm = ((rb.flags & clothBindHemEdge) != 0u) ? -restBi
                                       : (rb.thicknessSign >= 0.f ? restN : -restN);
        const glm::vec3 restLocalNrm = safeNormalize(invRoot3 * restWorldNrm, glm::vec3(0.f, 0.f, 1.f));
        const glm::vec3 restLocalTan = safeNormalize(invRoot3 * restT, glm::vec3(1.f, 0.f, 0.f));

        const glm::vec3 x0 = glm::mix(p0, c0, alpha);
        const glm::vec3 x1 = glm::mix(p1, c1, alpha);
        const glm::vec3 x2 = glm::mix(p2, c2, alpha);
        glm::vec3 simB{}, simT{}, simBi{}, simN{};
        evalBindingFrame(rb, x0, x1, x2, simB, simT, simBi, simN);
        const glm::vec3 simWorldPos = simB + simT * restOff.x + simBi * restOff.y + simN * restOff.z;
        const glm::vec3 simLocalPos = glm::vec3(invRoot * glm::vec4(simWorldPos, 1.f));
        const glm::vec3 simWorldNrm = ((rb.flags & clothBindHemEdge) != 0u) ? -simBi
                                      : (rb.thicknessSign >= 0.f ? simN : -simN);
        const glm::vec3 simLocalNrm = safeNormalize(invRoot3 * simWorldNrm, restLocalNrm);
        const glm::vec3 simLocalTan = safeNormalize(invRoot3 * simT, restLocalTan);

        const bool useSim = okSim && isFiniteVec3(simLocalPos);
        if (!useSim) {
            if (!faultPending_) ++faultCount_;
            faultPending_ = true;
        }

        // Select without ever multiplying NaN by 0 (ADR 0013 bad-position rule).
        const glm::vec3 finalPos = useSim ? simLocalPos : (isFiniteVec3(restLocalPos) ? restLocalPos : glm::vec3(0.f));
        Vertex& v = target.vertices[outV];
        const bool histOk = target.historyValid && !historyResetPending_ && useSim && isFiniteVec3(v.position);
        const glm::vec3 prevPos = histOk ? v.position : finalPos;
        if (outPrev < target.previousPositions.size()) target.previousPositions[outPrev] = glm::vec4(prevPos, 1.f);

        v.position = finalPos;
        const glm::vec3 fNrm = useSim ? simLocalNrm : restLocalNrm;
        glm::vec3 fTan = useSim ? simLocalTan : restLocalTan;
        fTan = safeNormalize(fTan - fNrm * glm::dot(fNrm, fTan), glm::vec3(1.f, 0.f, 0.f));
        v.normal = fNrm;
        v.tangent = glm::vec4(fTan, v.tangent.w == 0.f ? 1.f : v.tangent.w);
    }

    historyResetPending_ = false;
    if (!hasRenderTris) return;

    // Pass 2: smooth area-weighted vertex normals & UV-aligned tangents from deformed thick render mesh (CSR gather).
    for (size_t i = 0; i < asset_.renderBindings.size(); ++i) {
        const uint32_t rIdx = bindingRangeIdx_[i];
        if (rIdx >= rangeCount) continue;
        const auto& rb = asset_.renderBindings[i];
        const uint32_t localV = rb.renderVertex;
        if (localV >= renderVertTriSpan_.size()) continue;
        uint32_t outV = UINT32_MAX, outPrev = UINT32_MAX;
        if (!mapLocalToOut(localV, outV, outPrev)) continue;

        Vertex& v = target.vertices[outV];
        const glm::vec3 fallbackN = safeNormalize(v.normal, glm::vec3(0.f, 0.f, 1.f));
        const glm::vec3 fallbackT = safeNormalize(glm::vec3(v.tangent), glm::vec3(1.f, 0.f, 0.f));

        glm::vec3 nSum{0.f};
        glm::vec3 tSum{0.f};
        const glm::uvec2 span = renderVertTriSpan_[localV];
        for (uint32_t k = 0; k < span.y; ++k) {
            const uint32_t triIdx = renderVertTris_[span.x + k];
            uint32_t ov0{}, ov1{}, ov2{}, dummy{};
            if (!mapLocalToOut(renderTriangles_[triIdx * 3u + 0u], ov0, dummy)) continue;
            if (!mapLocalToOut(renderTriangles_[triIdx * 3u + 1u], ov1, dummy)) continue;
            if (!mapLocalToOut(renderTriangles_[triIdx * 3u + 2u], ov2, dummy)) continue;

            const Vertex& v0 = target.vertices[ov0];
            const Vertex& v1 = target.vertices[ov1];
            const Vertex& v2 = target.vertices[ov2];
            const glm::vec3 e1 = v1.position - v0.position;
            const glm::vec3 e2 = v2.position - v0.position;
            const glm::vec3 fn = glm::cross(e1, e2);
            const float fnLen = glm::length(fn);
            if (!std::isfinite(fnLen) || fnLen <= 1e-11f) continue;
            nSum += fn;

            const glm::vec2 duv1 = v1.uv - v0.uv;
            const glm::vec2 duv2 = v2.uv - v0.uv;
            const float det = duv1.x * duv2.y - duv2.x * duv1.y;
            if (std::abs(det) > 1e-10f) {
                const glm::vec3 rawT = (duv2.y * e1 - duv1.y * e2) / det;
                const float rtLen = glm::length(rawT);
                if (std::isfinite(rtLen) && rtLen > 1e-8f) tSum += (rawT / rtLen) * fnLen;
            }
        }

        const glm::vec3 N = safeNormalize(nSum, fallbackN);
        const glm::vec3 T = safeNormalize(tSum - N * glm::dot(N, tSum),
                                          safeNormalize(fallbackT - N * glm::dot(N, fallbackT), glm::vec3(1.f, 0.f, 0.f)));
        v.normal = N;
        v.tangent = glm::vec4(T, v.tangent.w == 0.f ? 1.f : v.tangent.w);
    }
}

// ============================================================================
// ClothGpuSolver (Production Vulkan 1.3 Compute Solver)
// ============================================================================

struct ClothGpuSolver::Buffers {
    Buffer partBuf_, triBuf_, triNbrBuf_, vertSpanBuf_, vertTriBuf_;
    Buffer hingeBuf_, bindBuf_, bindRangeBuf_;
    Buffer renderIdxBuf_, renderVertSpanBuf_, renderVertTriBuf_;
    Buffer proxyBuf_, proxyStateBuf_, proxySpanBuf_, layerListBuf_;
    Buffer posCurrBuf_, posPredBuf_, posPrevTickBuf_, velBuf_;
    Buffer skinStartBuf_, skinEndBuf_, skinNormBuf_, faultBuf_;
    Buffer pdMetaBuf_, pdCoeffBuf_, fusedDataBuf_;
    Buffer pdTriForceBuf_, pdWorkABuf_, pdWorkBBuf_, pdOutBuf_;

    Buffer simParamsBuf_, xferParamsBuf_;
    Buffer startJointsBuf_, endJointsBuf_, capsuleBuf_, rangeTargetBuf_;
    Buffer poisonScratchBuf_;
    Buffer dummyTargetBuf_;
};

ClothGpuSolver::ClothGpuSolver(Gpu& gpu, const ClothAsset& asset,
                               std::span<const uint32_t> renderTriangles, ClothSimConfig config)
    : gpu_(gpu), asset_(asset), config_(config), buf_(std::make_unique<Buffers>()) {
    if (asset_.particles.empty()) throw std::invalid_argument("ClothGpuSolver requires non-empty ClothAsset");
    buildTopologyAndUpload(renderTriangles);
    createPipelines();
}

ClothGpuSolver::~ClothGpuSolver() {
    if (!gpu_.device) return;
    auto destroyPipe = [&](VkPipeline& p) {
        if (p) { vkDestroyPipeline(gpu_.device, p, nullptr); p = {}; }
    };
    destroyPipe(tickSetupPipe_);
    destroyPipe(predictPipe_);
    destroyPipe(pdTriPipe_);
    destroyPipe(pdRhsPipe_);
    destroyPipe(pdFwdPipe_);
    destroyPipe(pdBackPipe_);
    destroyPipe(strainPipe_);
    destroyPipe(strainFusedPipe_);
    destroyPipe(hingePipe_);
    destroyPipe(hingeFusedPipe_);
    destroyPipe(collidePipe_);
    destroyPipe(proxyPipe_);
    destroyPipe(integratePipe_);
    destroyPipe(transferPosPipe_);
    destroyPipe(normalTanPipe_);
    if (pipeLayout_) vkDestroyPipelineLayout(gpu_.device, pipeLayout_, nullptr);
    if (dpool_) vkDestroyDescriptorPool(gpu_.device, dpool_, nullptr);
    if (dsl_) vkDestroyDescriptorSetLayout(gpu_.device, dsl_, nullptr);
}

void ClothGpuSolver::buildTopologyAndUpload(std::span<const uint32_t> renderTriangles) {
    auto topo = buildSharedTopology(asset_, renderTriangles);

    particleCount_ = static_cast<uint32_t>(asset_.particles.size());
    triangleCount_ = static_cast<uint32_t>(asset_.triangles.size());
    hingeCount_ = static_cast<uint32_t>(asset_.hinges.size());
    bindingCount_ = static_cast<uint32_t>(asset_.renderBindings.size());
    renderTriCount_ = static_cast<uint32_t>(renderTriangles.size() / 3u);
    renderVertCount_ = std::max(1u, topo.maxRenderVert);
    maxRenderVert_ = renderVertCount_;
    proxyCount_ = static_cast<uint32_t>(topo.sortedProxies.size());
    capsuleCount_ = static_cast<uint32_t>(asset_.colliders.size());
    layer1Count_ = static_cast<uint32_t>(topo.layerProxyParticles[1].size());
    layer2Count_ = static_cast<uint32_t>(topo.layerProxyParticles[2].size());
    totalVertIncidentTris_ = topo.vertIncidentTris.size();
    freeVertIncidentTris_ = 0u;
    for (uint32_t i = 0; i < particleCount_; ++i) {
        if (asset_.particles[i].invMass > 0.f) freeVertIncidentTris_ += topo.vertTriSpan[i].y;
    }
    totalRenderVertTris_ = topo.renderVertTris.size();

    for (int r = 0; r < 4; ++r) {
        regionCentroid_[r] = topo.regionCentroid[r];
        regionActive_[r] = topo.regionActive[r];
    }

    auto uploadOrDummy = [&](Buffer& buf, auto& vec, VkBufferUsageFlags usage) {
        using T = typename std::remove_reference_t<decltype(vec)>::value_type;
        if (!vec.empty()) {
            buf.upload(gpu_, std::as_bytes(std::span(vec)), usage);
        } else {
            T dummy{};
            buf.upload(gpu_, std::as_bytes(std::span(&dummy, 1)), usage);
        }
        totalGpuBytes_ += static_cast<size_t>(buf.bytes);
    };

    auto& b = *buf_;
    constexpr VkBufferUsageFlags kSB = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    uploadOrDummy(b.partBuf_, asset_.particles, kSB);
    uploadOrDummy(b.triBuf_, asset_.triangles, kSB);
    uploadOrDummy(b.triNbrBuf_, topo.triNeighbors, kSB);
    uploadOrDummy(b.vertSpanBuf_, topo.vertTriSpan, kSB);
    uploadOrDummy(b.vertTriBuf_, topo.vertIncidentTris, kSB);
    uploadOrDummy(b.hingeBuf_, asset_.hinges, kSB);
    uploadOrDummy(b.bindBuf_, asset_.renderBindings, kSB);
    // Transfer shaders look up owning ClothSubmeshRange directly in rangeTargets (<= 4 ranges) -> zero bindRangeBuf VRAM.
    b.bindRangeBuf_.create(gpu_, sizeof(uint32_t), kSB);
    totalGpuBytes_ += static_cast<size_t>(b.bindRangeBuf_.bytes);

    std::vector<uint32_t> rIdx(renderTriangles.begin(), renderTriangles.end());
    uploadOrDummy(b.renderIdxBuf_, rIdx, kSB);
    uploadOrDummy(b.renderVertSpanBuf_, topo.renderVertTriSpan, kSB);
    uploadOrDummy(b.renderVertTriBuf_, topo.renderVertTris, kSB);

    uploadOrDummy(b.proxyBuf_, topo.sortedProxies, kSB);
    std::vector<uint32_t> initProxyTri(std::max<size_t>(1u, topo.sortedProxies.size()), 0u);
    for (size_t i = 0; i < topo.sortedProxies.size(); ++i) initProxyTri[i] = topo.sortedProxies[i].targetTriangle;
    b.proxyStateBuf_.upload(gpu_, std::as_bytes(std::span(initProxyTri)), kSB);
    totalGpuBytes_ += static_cast<size_t>(b.proxyStateBuf_.bytes);
    uploadOrDummy(b.proxySpanBuf_, topo.particleProxySpan, kSB);

    std::vector<uint32_t> layerList;
    layerList.reserve(layer1Count_ + layer2Count_);
    layerList.insert(layerList.end(), topo.layerProxyParticles[1].begin(), topo.layerProxyParticles[1].end());
    layerList.insert(layerList.end(), topo.layerProxyParticles[2].begin(), topo.layerProxyParticles[2].end());
    uploadOrDummy(b.layerListBuf_, layerList, kSB);

    // Dynamic simulation state buffers (initialized to rest pose).
    std::vector<glm::vec4> initPos(particleCount_), initVel(particleCount_, glm::vec4(0.f)), initNrm(particleCount_);
    for (uint32_t i = 0; i < particleCount_; ++i) {
        initPos[i] = glm::vec4(asset_.particles[i].restPosition, asset_.particles[i].invMass);
        initNrm[i] = glm::vec4(asset_.particles[i].restNormal, 0.f);
    }
    b.posCurrBuf_.upload(gpu_, std::as_bytes(std::span(initPos)),
                         kSB | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    b.posPredBuf_.upload(gpu_, std::as_bytes(std::span(initPos)), kSB);
    b.posPrevTickBuf_.upload(gpu_, std::as_bytes(std::span(initPos)), kSB);
    b.velBuf_.upload(gpu_, std::as_bytes(std::span(initVel)), kSB);
    b.skinStartBuf_.upload(gpu_, std::as_bytes(std::span(initPos)), kSB);
    b.skinEndBuf_.upload(gpu_, std::as_bytes(std::span(initPos)), kSB);
    b.skinNormBuf_.upload(gpu_, std::as_bytes(std::span(initNrm)), kSB);
    std::array<uint32_t, 4> initFault{0u, 0u, 0u, 1u};
    b.faultBuf_.upload(gpu_, std::as_bytes(std::span(initFault)),
                       kSB | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    totalGpuBytes_ += static_cast<size_t>(b.posCurrBuf_.bytes + b.posPredBuf_.bytes + b.posPrevTickBuf_.bytes + b.velBuf_.bytes
                                        + b.skinStartBuf_.bytes + b.skinEndBuf_.bytes + b.skinNormBuf_.bytes + b.faultBuf_.bytes);

    // Prefactored 3-level BFS-separator block-elimination global PD factor (FP64->FP32) + lossless fused suffix groups.
    const float nomH = (1.f / 60.f) / static_cast<float>(std::max(1u, config_.substeps));
    auto pdFactor = buildPackedPdFactor(asset_, nomH);
    freeCount_ = pdFactor.freeCount;
    pdNumLevels_ = pdFactor.numLevels;
    pdLevelFwdGroups_ = std::move(pdFactor.levelFwdGroups);
    pdLevelBackGroups_ = std::move(pdFactor.levelBackGroups);
    pdLevelStats_ = std::move(pdFactor.levelStats);
    uploadOrDummy(b.pdMetaBuf_, pdFactor.meta, kSB);
    uploadOrDummy(b.pdCoeffBuf_, pdFactor.coeff, kSB);

    std::vector<uint32_t> fusedData;
    auto triFused = appendFusedSuffix(
        fusedData, particleCount_, asset_.triangleColorOffsets, 3u, 384u, 128u,
        [&](uint32_t ei, std::array<uint32_t, 4>& vs) {
            const auto& tr = asset_.triangles[ei];
            vs = {tr.indices[0], tr.indices[1], tr.indices[2], 0u};
        });
    triSplitColor_ = triFused.splitColor;
    triFusedGroupCount_ = triFused.groupCount;
    triFusedHeaderOff_ = triFused.headerOffset;
    triFusedVertSum_ = triFused.totalGroupVerts;

    auto hingeFused = appendFusedSuffix(
        fusedData, particleCount_, asset_.hingeColorOffsets, 4u, 256u, 128u,
        [&](uint32_t ei, std::array<uint32_t, 4>& vs) {
            const auto& hg = asset_.hinges[ei];
            vs = {hg.a, hg.b, hg.c, hg.d};
        });
    hingeSplitColor_ = hingeFused.splitColor;
    hingeFusedGroupCount_ = hingeFused.groupCount;
    hingeFusedHeaderOff_ = hingeFused.headerOffset;
    hingeFusedVertSum_ = hingeFused.totalGroupVerts;
    uploadOrDummy(b.fusedDataBuf_, fusedData, kSB);

    const size_t pdFreeElems = std::max<size_t>(1u, freeCount_);
    b.pdTriForceBuf_.create(gpu_, sizeof(glm::vec4), kSB); // Inline pd_tri in clothPdRhsCS eliminates full triangle force buffer
    b.pdWorkABuf_.create(gpu_, pdFreeElems * sizeof(glm::vec4), kSB);
    b.pdWorkBBuf_.create(gpu_, pdFreeElems * sizeof(glm::vec4), kSB);
    b.pdOutBuf_.create(gpu_, pdFreeElems * sizeof(glm::vec4), kSB);
    totalGpuBytes_ += static_cast<size_t>(b.pdTriForceBuf_.bytes + b.pdWorkABuf_.bytes + b.pdWorkBBuf_.bytes + b.pdOutBuf_.bytes);

    // Host-visible upload ring buffers for per-tick and per-frame parameters.
    b.simParamsBuf_.create(gpu_, sizeof(ClothSimParamsGpu) * kRingSlots, kSB, Memory::upload);
    b.xferParamsBuf_.create(gpu_, sizeof(ClothXferParamsGpu), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Memory::upload);
    b.startJointsBuf_.create(gpu_, sizeof(glm::mat4) * kMaxJointsPerSlot * kRingSlots, kSB, Memory::upload);
    b.endJointsBuf_.create(gpu_, sizeof(glm::mat4) * kMaxJointsPerSlot * kRingSlots, kSB, Memory::upload);
    b.capsuleBuf_.create(gpu_, sizeof(WorldCapsule) * kMaxCapsulesPerSlot * kRingSlots, kSB, Memory::upload);
    const size_t rangeSlots = std::max<size_t>(1u, asset_.renderRanges.size());
    b.rangeTargetBuf_.create(gpu_, sizeof(ClothRangeTargetGpu) * rangeSlots, kSB, Memory::upload);
    b.poisonScratchBuf_.create(gpu_, sizeof(glm::vec4), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
    b.dummyTargetBuf_.create(gpu_, sizeof(Vertex), kSB);
    totalGpuBytes_ += static_cast<size_t>(b.simParamsBuf_.bytes + b.xferParamsBuf_.bytes + b.startJointsBuf_.bytes
                                        + b.endJointsBuf_.bytes + b.capsuleBuf_.bytes + b.rangeTargetBuf_.bytes
                                        + b.poisonScratchBuf_.bytes + b.dummyTargetBuf_.bytes);
}

void ClothGpuSolver::createPipelines() {
    constexpr uint32_t kNumBindings = 38u;
    constexpr VkDescriptorType kSB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    constexpr VkDescriptorType kUB = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;

    std::array<VkDescriptorType, kNumBindings> types{};
    types.fill(kSB);
    types[1] = kUB; // xferParams

    std::array<VkDescriptorSetLayoutBinding, kNumBindings> layoutBindings{};
    for (uint32_t i = 0; i < kNumBindings; ++i) {
        layoutBindings[i] = {i, types[i], 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    auto dslInfo = vkInfo<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    dslInfo.bindingCount = kNumBindings;
    dslInfo.pBindings = layoutBindings.data();
    VK_CHECK(vkCreateDescriptorSetLayout(gpu_.device, &dslInfo, nullptr, &dsl_));

    VkDescriptorPoolSize poolSizes[]{{kUB, 2u}, {kSB, (kNumBindings - 1u) * 2u}};
    auto poolInfo = vkInfo<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    poolInfo.maxSets = 2u;
    poolInfo.poolSizeCount = 2u;
    poolInfo.pPoolSizes = poolSizes;
    VK_CHECK(vkCreateDescriptorPool(gpu_.device, &poolInfo, nullptr, &dpool_));

    VkDescriptorSetLayout layouts[2]{dsl_, dsl_};
    VkDescriptorSet sets[2]{};
    auto allocInfo = vkInfo<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    allocInfo.descriptorPool = dpool_;
    allocInfo.descriptorSetCount = 2u;
    allocInfo.pSetLayouts = layouts;
    VK_CHECK(vkAllocateDescriptorSets(gpu_.device, &allocInfo, sets));
    dsetSim_ = sets[0];
    dsetXfer_ = sets[1];

    const auto& b = *buf_;
    const std::array<const Buffer*, kNumBindings> bufs{
        &b.simParamsBuf_, &b.xferParamsBuf_, &b.partBuf_, &b.triBuf_, &b.triNbrBuf_, &b.vertSpanBuf_, &b.vertTriBuf_,
        &b.hingeBuf_, &b.bindBuf_, &b.bindRangeBuf_, &b.renderIdxBuf_, &b.renderVertSpanBuf_, &b.renderVertTriBuf_,
        &b.proxyBuf_, &b.proxyStateBuf_, &b.proxySpanBuf_, &b.layerListBuf_, &b.startJointsBuf_, &b.endJointsBuf_,
        &b.capsuleBuf_, &b.rangeTargetBuf_, &b.posCurrBuf_, &b.posPredBuf_, &b.posPrevTickBuf_, &b.velBuf_,
        &b.skinStartBuf_, &b.skinEndBuf_, &b.skinNormBuf_, &b.faultBuf_, &b.dummyTargetBuf_, &b.dummyTargetBuf_,
        &b.pdMetaBuf_, &b.pdCoeffBuf_, &b.fusedDataBuf_, &b.pdTriForceBuf_, &b.pdWorkABuf_, &b.pdWorkBBuf_, &b.pdOutBuf_,
    };
    auto writeAll = [&](VkDescriptorSet targetSet) {
        std::array<VkDescriptorBufferInfo, kNumBindings> infos{};
        std::array<VkWriteDescriptorSet, kNumBindings> writes{};
        for (uint32_t i = 0; i < kNumBindings; ++i) {
            infos[i] = {bufs[i]->handle, 0u, bufs[i]->bytes};
            writes[i] = vkInfo<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            writes[i].dstSet = targetSet;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1u;
            writes[i].descriptorType = types[i];
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(gpu_.device, kNumBindings, writes.data(), 0u, nullptr);
    };
    writeAll(dsetSim_);
    writeAll(dsetXfer_);

    VkPushConstantRange pushRange{VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(ClothPushGpu)};
    auto plInfo = vkInfo<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    plInfo.setLayoutCount = 1u;
    plInfo.pSetLayouts = &dsl_;
    plInfo.pushConstantRangeCount = 1u;
    plInfo.pPushConstantRanges = &pushRange;
    VK_CHECK(vkCreatePipelineLayout(gpu_.device, &plInfo, nullptr, &pipeLayout_));

    auto makePipe = [&](const char* entry) -> VkPipeline {
        VkShaderModule mod = loadClothShader(gpu_, entry);
        auto ci = vkInfo<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        ci.stage = vkInfo<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = mod;
        ci.stage.pName = entry;
        ci.layout = pipeLayout_;
        VkPipeline pipe{};
        VkResult r = vkCreateComputePipelines(gpu_.device, VK_NULL_HANDLE, 1u, &ci, nullptr, &pipe);
        vkDestroyShaderModule(gpu_.device, mod, nullptr);
        VK_CHECK(r);
        return pipe;
    };

    tickSetupPipe_ = makePipe("clothTickSetupCS");
    predictPipe_ = makePipe("clothPredictCS");
    pdTriPipe_ = makePipe("clothPdTriCS");
    pdRhsPipe_ = makePipe("clothPdRhsCS");
    pdFwdPipe_ = makePipe("clothPdFwdCS");
    pdBackPipe_ = makePipe("clothPdBackCS");
    strainPipe_ = makePipe("clothStrainCS");
    strainFusedPipe_ = makePipe("clothStrainFusedCS");
    hingePipe_ = makePipe("clothHingeCS");
    hingeFusedPipe_ = makePipe("clothHingeFusedCS");
    collidePipe_ = makePipe("clothCollideCS");
    proxyPipe_ = makePipe("clothProxyCS");
    integratePipe_ = makePipe("clothIntegrateCS");
    transferPosPipe_ = makePipe("clothTransferPosCS");
    normalTanPipe_ = makePipe("clothNormalTangentCS");
}

void ClothGpuSolver::recordReset(VkCommandBuffer cmd, const SimPose& pose) {
    tickSlot_ = (tickSlot_ + 1u) & (kRingSlots - 1u);
    const uint32_t slot = tickSlot_;

    const size_t avail = pose.skinJoints.size() > pose.firstJoint ? (pose.skinJoints.size() - pose.firstJoint) : 0u;
    const uint32_t jCount = static_cast<uint32_t>(std::min<size_t>(kMaxJointsPerSlot, std::max<size_t>(1u, avail)));
    std::vector<glm::mat4> worldJoints(jCount, pose.root);
    for (uint32_t j = 0; j < avail && j < kMaxJointsPerSlot; ++j) {
        worldJoints[j] = pose.root * pose.skinJoints[pose.firstJoint + j];
    }
    auto& b = *buf_;
    const size_t jOff = static_cast<size_t>(slot) * kMaxJointsPerSlot * sizeof(glm::mat4);
    b.startJointsBuf_.write(worldJoints.data(), worldJoints.size() * sizeof(glm::mat4), jOff);
    b.endJointsBuf_.write(worldJoints.data(), worldJoints.size() * sizeof(glm::mat4), jOff);

    if (!asset_.colliders.empty()) {
        evaluateColliders(asset_.colliders, pose.skinJoints, pose.root, worldCapsules_, true, pose.firstJoint);
        const uint32_t cCount = std::min<uint32_t>(capsuleCount_, kMaxCapsulesPerSlot);
        b.capsuleBuf_.write(worldCapsules_.data(), cCount * sizeof(WorldCapsule),
                            static_cast<size_t>(slot) * kMaxCapsulesPerSlot * sizeof(WorldCapsule));
    }

    ClothSimParamsGpu sp{};
    sp.dt = lastDt_;
    sp.h = lastDt_ / static_cast<float>(std::max(1u, config_.substeps));
    sp.extensionLimit = config_.extensionLimit;
    sp.minAreaRatio = config_.minAreaRatio;
    sp.particleCount = particleCount_;
    sp.triangleCount = triangleCount_;
    sp.hingeCount = hingeCount_;
    sp.capsuleCount = std::min<uint32_t>(capsuleCount_, kMaxCapsulesPerSlot);
    sp.proxyCount = proxyCount_;
    sp.jointCount = jCount;
    sp.substeps = std::max(1u, config_.substeps);
    sp.flags = kSimFlagForceReset | (config_.enableLayering ? kSimFlagLayering : 0u);
    b.simParamsBuf_.write(&sp, sizeof(sp), static_cast<size_t>(slot) * sizeof(ClothSimParamsGpu));

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0u, 1u, &dsetSim_, 0u, nullptr);
    ClothPushGpu push{0u, particleCount_, 0u, slot};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tickSetupPipe_);
    vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
    vkCmdDispatch(cmd, (particleCount_ + 63u) / 64u, 1u, 1u);
    computeBarrier(cmd);

    if (config_.enableLayering && (layer1Count_ + layer2Count_) > 0u) {
        ClothPushGpu pPush{0u, layer1Count_ + layer2Count_, 0u, slot};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, proxyPipe_);
        vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pPush), &pPush);
        vkCmdDispatch(cmd, (pPush.batchCount + 63u) / 64u, 1u, 1u);
        computeBarrier(cmd);
    }
    quietSec_ = 0.f;
    resetPending_ = false;
}

void ClothGpuSolver::prepareTick(float dt, const SimPose& start, const SimPose& end, const WindField& wind) {
    lastDt_ = dt > 0.f ? dt : (1.f / 60.f);
    tickSlot_ = (tickSlot_ + 1u) & (kRingSlots - 1u);
    const uint32_t slot = tickSlot_;

    auto uploadJoints = [&](const SimPose& pose, Buffer& dst) -> uint32_t {
        const size_t avail = pose.skinJoints.size() > pose.firstJoint ? (pose.skinJoints.size() - pose.firstJoint) : 0u;
        const uint32_t jCount = static_cast<uint32_t>(std::min<size_t>(kMaxJointsPerSlot, std::max<size_t>(1u, avail)));
        std::vector<glm::mat4> worldJoints(jCount, pose.root);
        for (uint32_t j = 0; j < avail && j < kMaxJointsPerSlot; ++j) {
            worldJoints[j] = pose.root * pose.skinJoints[pose.firstJoint + j];
        }
        dst.write(worldJoints.data(), worldJoints.size() * sizeof(glm::mat4),
                  static_cast<size_t>(slot) * kMaxJointsPerSlot * sizeof(glm::mat4));
        return jCount;
    };
    auto& b = *buf_;
    const uint32_t jCountStart = uploadJoints(start, b.startJointsBuf_);
    const uint32_t jCountEnd = uploadJoints(end, b.endJointsBuf_);

    if (!asset_.colliders.empty()) {
        evaluateColliders(asset_.colliders, start.skinJoints, start.root, worldCapsules_, true, start.firstJoint);
        evaluateColliders(asset_.colliders, end.skinJoints, end.root, worldCapsules_, false, end.firstJoint);
        const uint32_t cCount = std::min<uint32_t>(capsuleCount_, kMaxCapsulesPerSlot);
        b.capsuleBuf_.write(worldCapsules_.data(), cCount * sizeof(WorldCapsule),
                            static_cast<size_t>(slot) * kMaxCapsulesPerSlot * sizeof(WorldCapsule));
    }

    const uint32_t substeps = std::max(1u, config_.substeps);
    ClothSimParamsGpu sp{};
    WindSample regionWind[4]{};
    for (uint32_t r = 0; r < 4u; ++r) {
        if (regionActive_[r]) {
            const glm::vec3 worldPos = glm::vec3(end.root * glm::vec4(regionCentroid_[r], 1.f));
            regionWind[r] = wind.sample(worldPos, end.seconds);
            sp.regionWind[r] = glm::vec4(regionWind[r].velocity, regionWind[r].airDensity);
        } else {
            sp.regionWind[r] = glm::vec4(0.f, 0.f, 0.f, 1.225f);
        }
    }
    const float effDamp = updateQuietDamping(lastDt_, start, end, worldCapsules_, regionWind, regionActive_, config_, quietSec_);
    sp.dt = lastDt_;
    sp.h = lastDt_ / static_cast<float>(substeps);
    sp.gravity = config_.gravity;
    sp.damping = effDamp;
    sp.strainDamping = config_.strainDamping;
    sp.hingeDamping = config_.hingeDamping;
    sp.windDragNormal = config_.windDragNormal;
    sp.windDragTangent = config_.windDragTangent;
    sp.arealDensity = config_.arealDensity;
    sp.maxSpeed = config_.maxSpeed;
    sp.collisionMargin = config_.collisionMargin;
    sp.clothFriction = config_.clothFriction;
    sp.extensionLimit = config_.extensionLimit;
    sp.minAreaRatio = config_.minAreaRatio;
    sp.particleCount = particleCount_;
    sp.triangleCount = triangleCount_;
    sp.hingeCount = hingeCount_;
    sp.capsuleCount = std::min<uint32_t>(capsuleCount_, kMaxCapsulesPerSlot);
    sp.proxyCount = proxyCount_;
    sp.jointCount = std::min(jCountStart, jCountEnd);
    sp.substeps = substeps;
    sp.flags = (config_.sweptCollision ? kSimFlagSwept : 0u)
             | (config_.enableLayering ? kSimFlagLayering : 0u)
             | (resetPending_ ? kSimFlagForceReset : 0u);
    b.simParamsBuf_.write(&sp, sizeof(sp), static_cast<size_t>(slot) * sizeof(ClothSimParamsGpu));
    resetPending_ = false;
}

void ClothGpuSolver::recordStep(VkCommandBuffer cmd, const ClothGpuTimers* timers) {
    const uint32_t slot = tickSlot_;
    const uint32_t substeps = std::max(1u, config_.substeps);
    const uint32_t pGroups = (particleCount_ + 63u) / 64u;
    const uint32_t numTriColors = asset_.triangleColorOffsets.size() > 1
        ? static_cast<uint32_t>(asset_.triangleColorOffsets.size() - 1u) : 0u;
    const uint32_t numHingeColors = asset_.hingeColorOffsets.size() > 1
        ? static_cast<uint32_t>(asset_.hingeColorOffsets.size() - 1u) : 0u;

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0u, 1u, &dsetSim_, 0u, nullptr);

    uint32_t q = 0u;
    writeTimer(cmd, timers, q++); // [0] tick start
    writeDispatchTimer(cmd, timers, ""); // start of tick for per-dispatch profiling

    // 0. Tick setup
    {
        ClothPushGpu push{0u, particleCount_, 0u, slot};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, tickSetupPipe_);
        vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
        vkCmdDispatch(cmd, pGroups, 1u, 1u);
        computeBarrier(cmd);
        writeDispatchTimer(cmd, timers, "tick_setup");
    }
    writeTimer(cmd, timers, q++); // [1] end tick setup

    for (uint32_t s = 0; s < substeps; ++s) {
        const std::string spfx = "s" + std::to_string(s) + ".";
        // 1+2. Fused Predict (gravity, damping, wind drag) + Pre-strain swept capsule collision
        {
            const uint32_t preColFlag = (config_.preStrainCollide && capsuleCount_ > 0u) ? (1u << 16u) : 0u;
            ClothPushGpu push{0u, particleCount_, s, slot | preColFlag};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, predictPipe_);
            vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
            vkCmdDispatch(cmd, pGroups, 1u, 1u);
            computeBarrier(cmd);
            writeDispatchTimer(cmd, timers, spfx + "predict_precol");
        }
        writeTimer(cmd, timers, q++); // [+0] end predict (+ fused pre_collide)
        writeTimer(cmd, timers, q++); // [+1] end pre-collide (fused into predict -> 0 ms)

        // 3a. Fused Global PD local triangle forces + CSR RHS gather (zero pdTriForce round-trip)
        if (config_.enableGlobalMembrane && pdNumLevels_ > 0u && freeCount_ > 0u && triangleCount_ > 0u) {
            ClothPushGpu push{0u, freeCount_, s, slot | (1u << 16u)};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pdRhsPipe_);
            vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
            vkCmdDispatch(cmd, (freeCount_ + 63u) / 64u, 1u, 1u);
            computeBarrier(cmd);
            writeDispatchTimer(cmd, timers, spfx + "pd_tri_rhs");
        }
        writeTimer(cmd, timers, q++); // [+2] end pd_tri_rhs

        // 3b. Prefactored 3-level block-elimination forward + backsub passes (scatter fused into top core & backsub)
        if (config_.enableGlobalMembrane && pdNumLevels_ > 0u && freeCount_ > 0u && triangleCount_ > 0u) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pdFwdPipe_);
            for (uint32_t lvl = 0; lvl < pdNumLevels_; ++lvl) {
                const uint32_t groups = pdLevelFwdGroups_[lvl];
                if (!groups) continue;
                ClothPushGpu push{lvl, groups, s, slot};
                vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                vkCmdDispatch(cmd, groups, 1u, 1u);
                computeBarrier(cmd);
                writeDispatchTimer(cmd, timers, spfx + "pd_fwd_L" + std::to_string(lvl));
            }
            if (pdNumLevels_ > 1u) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pdBackPipe_);
                for (int lvl = static_cast<int>(pdNumLevels_) - 2; lvl >= 0; --lvl) {
                    const uint32_t groups = pdLevelBackGroups_[static_cast<size_t>(lvl)];
                    if (!groups) continue;
                    ClothPushGpu push{static_cast<uint32_t>(lvl), groups, s, slot};
                    vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                    vkCmdDispatch(cmd, groups, 1u, 1u);
                    computeBarrier(cmd);
                    writeDispatchTimer(cmd, timers, spfx + "pd_back_L" + std::to_string(lvl));
                }
            }
        }
        writeTimer(cmd, timers, q++); // [+3] end pd_factor

        // 4. Signed dihedral hinges (early colors + lossless groupshared fused suffix)
        if (numHingeColors > 0u) {
            const uint32_t splitC = std::min(hingeSplitColor_, numHingeColors);
            if (splitC > 0u) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hingePipe_);
                for (uint32_t c = 0; c < splitC; ++c) {
                    const uint32_t bOff = asset_.hingeColorOffsets[c];
                    const uint32_t bCnt = asset_.hingeColorOffsets[c + 1u] - bOff;
                    if (!bCnt) continue;
                    ClothPushGpu push{bOff, bCnt, s, slot};
                    vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                    vkCmdDispatch(cmd, (bCnt + 63u) / 64u, 1u, 1u);
                    computeBarrier(cmd);
                    writeDispatchTimer(cmd, timers, spfx + "hinge_c" + std::to_string(c));
                }
            }
            if (hingeFusedGroupCount_ > 0u) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hingeFusedPipe_);
                ClothPushGpu push{hingeFusedHeaderOff_, hingeFusedGroupCount_, s, slot};
                vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                vkCmdDispatch(cmd, hingeFusedGroupCount_, 1u, 1u);
                computeBarrier(cmd);
                writeDispatchTimer(cmd, timers, spfx + "hinge_fused");
            }
        }
        writeTimer(cmd, timers, q++); // [+4] end hinges

        // 5. One-sided extension-only limiting sweeps + anti-collapse area guard (early colors + fused suffix)
        if (numTriColors > 0u && config_.extensionLimitSweeps > 0u) {
            const uint32_t splitC = std::min(triSplitColor_, numTriColors);
            for (uint32_t sw = 0; sw < config_.extensionLimitSweeps; ++sw) {
                const std::string epfx = spfx + "ext" + std::to_string(sw) + "_";
                if (splitC > 0u) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, strainPipe_);
                    for (uint32_t c = 0; c < splitC; ++c) {
                        const uint32_t bOff = asset_.triangleColorOffsets[c];
                        const uint32_t bCnt = asset_.triangleColorOffsets[c + 1u] - bOff;
                        if (!bCnt) continue;
                        ClothPushGpu push{bOff, bCnt, s, slot};
                        vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                        vkCmdDispatch(cmd, (bCnt + 63u) / 64u, 1u, 1u);
                        computeBarrier(cmd);
                        writeDispatchTimer(cmd, timers, epfx + "c" + std::to_string(c));
                    }
                }
                if (triFusedGroupCount_ > 0u) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, strainFusedPipe_);
                    ClothPushGpu push{triFusedHeaderOff_, triFusedGroupCount_, s, slot};
                    vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                    vkCmdDispatch(cmd, triFusedGroupCount_, 1u, 1u);
                    computeBarrier(cmd);
                    writeDispatchTimer(cmd, timers, epfx + "fused");
                }
            }
        }
        writeTimer(cmd, timers, q++); // [+5] end ext_limit

        // 6. Priority order (Ruling 3): one-way layer ordering (L1 over L0, then L2 over L1) before final body contact
        if (config_.enableLayering) {
            if (layer1Count_ > 0u) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, proxyPipe_);
                ClothPushGpu push{0u, layer1Count_, s, slot};
                vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                vkCmdDispatch(cmd, (layer1Count_ + 63u) / 64u, 1u, 1u);
                computeBarrier(cmd);
                writeDispatchTimer(cmd, timers, spfx + "proxy_L1");
            }
            if (layer2Count_ > 0u) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, proxyPipe_);
                ClothPushGpu push{layer1Count_, layer2Count_, s, slot};
                vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
                vkCmdDispatch(cmd, (layer2Count_ + 63u) / 64u, 1u, 1u);
                computeBarrier(cmd);
                writeDispatchTimer(cmd, timers, spfx + "proxy_L2");
            }
        }
        writeTimer(cmd, timers, q++); // [+6] end proxy_layers

        // 7+8. Fused Post-solve tethers, backstops & swept body capsule collision LAST + Integrate velocity & fault guard
        {
            ClothPushGpu push{0u, particleCount_, s, slot | (3u << 16u)};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, collidePipe_);
            vkCmdPushConstants(cmd, pipeLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(push), &push);
            vkCmdDispatch(cmd, pGroups, 1u, 1u);
            computeBarrier(cmd);
            writeDispatchTimer(cmd, timers, spfx + "postcol_integ");
        }
        writeTimer(cmd, timers, q++); // [+7] end post_collide (+ fused integrate)
        writeTimer(cmd, timers, q++); // [+8] end integrate (fused into post_collide -> 0 ms)
    }
}

void ClothGpuSolver::updateTransferDescriptors(const ClothGpuTransferTarget& target) {
    if (boundVertices_ == target.vertices && boundVerticesBytes_ == target.verticesBytes
        && boundPrevPos_ == target.previousPositions && boundPrevPosBytes_ == target.previousPositionsBytes) {
        return;
    }
    VkDescriptorBufferInfo bi0{target.vertices, 0u, target.verticesBytes};
    VkDescriptorBufferInfo bi1{target.previousPositions, 0u, target.previousPositionsBytes};
    VkWriteDescriptorSet ws[2]{};
    ws[0] = vkInfo<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
    ws[0].dstSet = dsetXfer_;
    ws[0].dstBinding = 29u;
    ws[0].descriptorCount = 1u;
    ws[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ws[0].pBufferInfo = &bi0;
    ws[1] = vkInfo<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
    ws[1].dstSet = dsetXfer_;
    ws[1].dstBinding = 30u;
    ws[1].descriptorCount = 1u;
    ws[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    ws[1].pBufferInfo = &bi1;
    vkUpdateDescriptorSets(gpu_.device, 2u, ws, 0u, nullptr);
    boundVertices_ = target.vertices;
    boundVerticesBytes_ = target.verticesBytes;
    boundPrevPos_ = target.previousPositions;
    boundPrevPosBytes_ = target.previousPositionsBytes;
}

void ClothGpuSolver::recordTransfer(VkCommandBuffer cmd, const ClothGpuTransferTarget& target,
                                    const ClothGpuTimers* timers) {
    if (bindingCount_ == 0u || asset_.renderRanges.empty()) return;
    if (!target.vertices || !target.previousPositions)
        throw std::invalid_argument("ClothGpuSolver::recordTransfer requires valid vertex and previousPositions buffers");

    updateTransferDescriptors(target);

    const uint32_t rangeCount = static_cast<uint32_t>(asset_.renderRanges.size());
    std::vector<ClothRangeTargetGpu> gpuRanges(rangeCount);
    const bool useIdentity = target.ranges.empty();
    for (uint32_t r = 0; r < rangeCount; ++r) {
        const auto& rr = asset_.renderRanges[r];
        gpuRanges[r].firstRenderVertex = rr.firstRenderVertex;
        gpuRanges[r].renderVertexCount = rr.renderVertexCount;
        if (useIdentity) {
            gpuRanges[r].vertexOffset = rr.firstRenderVertex;
            gpuRanges[r].prevPosOffset = rr.firstRenderVertex;
        } else {
            if (r >= target.ranges.size()) throw std::invalid_argument("ClothGpuTransferTarget::ranges size mismatch");
            gpuRanges[r].vertexOffset = target.ranges[r].vertexOffset;
            gpuRanges[r].prevPosOffset = target.ranges[r].prevPosOffset;
        }
    }
    auto& b = *buf_;
    b.rangeTargetBuf_.write(gpuRanges.data(), gpuRanges.size() * sizeof(ClothRangeTargetGpu));

    ClothXferParamsGpu xp{};
    xp.invDisplayRoot = glm::inverse(target.displayRoot);
    xp.alpha = std::clamp(target.alpha, 0.f, 1.f);
    xp.bindingCount = bindingCount_;
    xp.renderTriCount = renderTriCount_;
    xp.rangeCount = rangeCount;
    xp.historyValid = target.historyValid ? 1u : 0u;
    xp.flags = renderTriCount_ > 0u ? kXferFlagHasRenderTris : 0u;
    b.xferParamsBuf_.write(&xp, sizeof(xp));

    const uint32_t bGroups = (bindingCount_ + 63u) / 64u;
    const uint32_t baseQ = 2u + std::max(1u, config_.substeps) * 9u;

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeLayout_, 0u, 1u, &dsetXfer_, 0u, nullptr);
    writeTimer(cmd, timers, baseQ + 0u); // start transfer

    // 1. Paired-thickness & rolled-hem positions + previousPositions (bad-position select).
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, transferPosPipe_);
    vkCmdDispatch(cmd, bGroups, 1u, 1u);
    if (renderTriCount_ > 0u) {
        computeBarrier(cmd);
        writeTimer(cmd, timers, baseQ + 1u); // end transfer pos
        writeDispatchTimer(cmd, timers, "transfer_pos");

        // 2. Smooth area-weighted normals & UV tangents + inline faultBuf[3] = 0 clear (zero vkCmdFillBuffer).
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, normalTanPipe_);
        vkCmdDispatch(cmd, bGroups, 1u, 1u);
        computeBarrier(cmd,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT
                           | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
                           | VK_ACCESS_2_TRANSFER_READ_BIT);
        writeTimer(cmd, timers, baseQ + 2u); // end transfer + normals/tangents
        writeDispatchTimer(cmd, timers, "normals_tangents");
    } else {
        computeBarrier(cmd,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        writeTimer(cmd, timers, baseQ + 1u);
        writeDispatchTimer(cmd, timers, "transfer_pos");
        vkCmdFillBuffer(cmd, b.faultBuf_.handle, 12u, 4u, 0u);
        writeDispatchTimer(cmd, timers, "fill_fault", VK_PIPELINE_STAGE_2_TRANSFER_BIT);
        computeBarrier(cmd,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT
                           | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
                           | VK_ACCESS_2_TRANSFER_READ_BIT);
        writeTimer(cmd, timers, baseQ + 2u);
    }
}

ClothGpuProfileStats ClothGpuSolver::profileStats() const {
    ClothGpuProfileStats st{};
    const uint32_t sub = std::max(1u, config_.substeps);
    const uint32_t numTriColors = asset_.triangleColorOffsets.size() > 1
        ? static_cast<uint32_t>(asset_.triangleColorOffsets.size() - 1u) : 0u;
    const uint32_t numHingeColors = asset_.hingeColorOffsets.size() > 1
        ? static_cast<uint32_t>(asset_.hingeColorOffsets.size() - 1u) : 0u;
    const uint32_t triSplit = std::min(triSplitColor_, numTriColors);
    const uint32_t hngSplit = std::min(hingeSplitColor_, numHingeColors);

    st.particleCount = particleCount_;
    st.freeCount = freeCount_;
    st.triangleCount = triangleCount_;
    st.hingeCount = hingeCount_;
    st.proxyCount = proxyCount_;
    st.layer1Count = layer1Count_;
    st.layer2Count = layer2Count_;
    st.capsuleCount = capsuleCount_;
    st.bindingCount = bindingCount_;
    st.renderTriCount = renderTriCount_;
    st.triColors = numTriColors;
    st.triSplitColor = triSplit;
    st.triFusedGroups = triFusedGroupCount_;
    st.hingeColors = numHingeColors;
    st.hingeSplitColor = hngSplit;
    st.hingeFusedGroups = hingeFusedGroupCount_;
    const auto& b = *buf_;
    st.pdMetaBytes = static_cast<size_t>(b.pdMetaBuf_.bytes);
    st.pdCoeffBytes = static_cast<size_t>(b.pdCoeffBuf_.bytes);
    st.fusedDataBytes = static_cast<size_t>(b.fusedDataBuf_.bytes);
    st.totalGpuBytes = totalGpuBytes_;
    st.pdLevels = pdLevelStats_;

    auto addPass = [&](const char* name, uint32_t disp, uint32_t bar, uint32_t fills, uint64_t rB, uint64_t wB) {
        st.passes.push_back({name, disp, bar, fills, rB, wB});
        st.totalDispatches += disp;
        st.totalBarriers += bar;
        st.totalBufferFills += fills;
        st.totalReadBytes += rB;
        st.totalWriteBytes += wB;
    };

    const uint64_t P = particleCount_;
    const uint64_t F = freeCount_;
    const uint64_t T = triangleCount_;
    const uint64_t B = bindingCount_;
    const uint64_t pWG = (P + 63u) / 64u;
    const uint64_t capBytesWG = pWG * std::min<uint64_t>(capsuleCount_, kMaxCapsulesPerSlot) * sizeof(WorldCapsule);

    // 1. tick_setup
    addPass("tick_setup", 1u, 1u, 0u, P * (80u + 16u + 16u), P * 64u);
    // 2+3. Fused predict + pre_collide (substeps)
    const uint64_t preColCap = (config_.preStrainCollide && capsuleCount_ > 0u) ? capBytesWG : 0u;
    addPass("predict_precol", sub, sub, 0u,
            sub * (P * (80u + 48u + 16u + 16u + 8u) + totalVertIncidentTris_ * (4u + 48u + 48u) + preColCap),
            sub * (P * 16u));
    // 4a. Fused pd_tri + pd_rhs (inline local triangle projection inside CSR gather)
    if (config_.enableGlobalMembrane && pdNumLevels_ > 0u && F > 0u && T > 0u) {
        addPass("pd_tri_rhs", sub, sub, 0u,
                sub * (F * (4u + 8u) + freeVertIncidentTris_ * (4u + 48u + 48u)),
                sub * (F * 16u));
        // 4b. pd_factor (Opt 1: coalesced lower-tri col-major Q read once + SMEM gsWork, col-major T + SMEM gsNbr)
        uint32_t pdDisp = 0u;
        uint64_t pdR = 0u, pdW = 0u;
        for (uint32_t lvl = 0; lvl < pdNumLevels_; ++lvl) {
            if (pdLevelFwdGroups_[lvl] > 0u) ++pdDisp;
            if (lvl + 1u < pdNumLevels_ && pdLevelBackGroups_[lvl] > 0u) ++pdDisp;
            const auto& ls = pdLevelStats_[lvl];
            // Fwd interior 64-row tiles: Q read (sumNb2 * 4B issued, 0 extra VRAM) + blockVerts/pdWork ONCE per tile
            const uint64_t avgNb = ls.numBlocks > 0u ? (ls.fwdRows / ls.numBlocks) : 0u;
            pdR += ls.sumNb2 * 4u + uint64_t(pdLevelBackGroups_[lvl]) * avgNb * 20u + uint64_t(ls.fwdRows) * 16u;
            pdW += uint64_t(ls.fwdRows) * 16u;
            if (lvl + 1u == pdNumLevels_) {
                pdR += uint64_t(ls.fwdRows) * 20u;
                pdW += uint64_t(ls.fwdRows) * 16u;
            }
            // Fwd retained (1 warp/retained): coalesced T_col (sumNbNn * 4B) + blockVerts/pdWork (sumNbNn * 20B) + workIn[j]
            pdR += ls.sumNbNn * 24u + uint64_t(ls.retainedRows) * 28u;
            pdW += uint64_t(ls.retainedRows) * 16u;
            // Backsub (1 WG per 64-row tile): coalesced T_col (sumNbNn * 4B) + nbrs loaded ONCE per tile + pdOut/posPred RMW
            if (lvl + 1u < pdNumLevels_) {
                const uint64_t avgNn = ls.numBlocks > 0u ? (ls.sumNbNn / std::max<uint64_t>(1u, ls.fwdRows)) : 0u;
                pdR += ls.sumNbNn * 4u + uint64_t(pdLevelBackGroups_[lvl]) * avgNn * 20u + uint64_t(ls.fwdRows) * 40u;
                pdW += uint64_t(ls.fwdRows) * 32u;
            }
        }
        addPass("pd_factor", sub * pdDisp, sub * pdDisp, 0u, sub * pdR, sub * pdW);
    }
    // 5. hinges
    if (numHingeColors > 0u) {
        uint32_t hDisp = 0u;
        uint64_t hSingle = 0u;
        for (uint32_t c = 0; c < hngSplit; ++c) {
            const uint32_t cnt = asset_.hingeColorOffsets[c + 1u] - asset_.hingeColorOffsets[c];
            if (cnt > 0u) { ++hDisp; hSingle += cnt; }
        }
        if (hingeFusedGroupCount_ > 0u) ++hDisp;
        const uint64_t hFused = hingeCount_ - hSingle;
        const uint64_t hR = hSingle * (32u + 64u + 64u) + hFused * (12u + 32u) + uint64_t(hingeFusedVertSum_) * 36u;
        const uint64_t hW = hSingle * 64u + uint64_t(hingeFusedVertSum_) * 16u;
        addPass("hinges", sub * hDisp, sub * hDisp, 0u, sub * hR, sub * hW);
    }
    // 6. ext_limit
    if (numTriColors > 0u && config_.extensionLimitSweeps > 0u) {
        uint32_t tDisp = 0u;
        uint64_t tSingle = 0u;
        for (uint32_t c = 0; c < triSplit; ++c) {
            const uint32_t cnt = asset_.triangleColorOffsets[c + 1u] - asset_.triangleColorOffsets[c];
            if (cnt > 0u) { ++tDisp; tSingle += cnt; }
        }
        if (triFusedGroupCount_ > 0u) ++tDisp;
        const uint64_t tFused = triangleCount_ - tSingle;
        const uint64_t tR = tSingle * (48u + 48u + 48u) + tFused * (12u + 48u) + uint64_t(triFusedVertSum_) * 36u;
        const uint64_t tW = tSingle * 48u + uint64_t(triFusedVertSum_) * 16u;
        const uint32_t sw = config_.extensionLimitSweeps;
        addPass("ext_limit", sub * sw * tDisp, sub * sw * tDisp, 0u, sub * sw * tR, sub * sw * tW);
    }
    // 7. proxy_layers (lower bound = 1-hop steady state check of 3 neighbors per proxy contact)
    if (config_.enableLayering) {
        const uint32_t lDisp = (layer1Count_ > 0u ? 1u : 0u) + (layer2Count_ > 0u ? 1u : 0u);
        const uint64_t lParts = uint64_t(layer1Count_) + layer2Count_;
        const uint64_t pxR = lParts * (4u + 8u + 32u) + uint64_t(proxyCount_) * (32u + 4u + 96u + 3u * (16u + 48u + 48u));
        const uint64_t pxW = lParts * 16u + uint64_t(proxyCount_) * 4u;
        addPass("proxy_layers", sub * lDisp, sub * lDisp, 0u, sub * pxR, sub * pxW);
    }
    // 8+9. Fused post_collide + integrate
    addPass("postcol_integ", sub, sub, 0u,
            sub * (P * (80u + 16u + 16u + 48u) + capBytesWG),
            sub * (F * 16u + P * 32u));
    // 10. transfer_pos + normals_tangents (faultBuf[3]=0 fused into normals_tangents; range lookup via rangeTargets)
    if (B > 0u && !asset_.renderRanges.empty()) {
        addPass("transfer_pos", 1u, 1u, 0u,
                B * (48u + 48u + 240u + 144u + 64u),
                B * (16u + 64u));
        if (renderTriCount_ > 0u) {
            addPass("normals_tangents", 1u, 1u, 0u,
                    B * (48u + 8u + 64u) + totalRenderVertTris_ * (4u + 12u + 192u),
                    B * 64u + 4u);
        } else {
            addPass("fault_fill", 0u, 0u, 1u, 0u, 4u);
        }
    }

    st.hostUploadBytes = 2u * std::min<uint64_t>(12u, kMaxJointsPerSlot) * sizeof(glm::mat4)
                       + std::min<uint64_t>(capsuleCount_, kMaxCapsulesPerSlot) * sizeof(WorldCapsule)
                       + sizeof(ClothSimParamsGpu)
                       + asset_.renderRanges.size() * sizeof(ClothRangeTargetGpu)
                       + sizeof(ClothXferParamsGpu);
    st.uniqueSubstepFootprintBytes = static_cast<uint64_t>(
        b.partBuf_.bytes + b.triBuf_.bytes + b.triNbrBuf_.bytes + b.vertSpanBuf_.bytes + b.vertTriBuf_.bytes
        + b.hingeBuf_.bytes + b.proxyBuf_.bytes + b.proxyStateBuf_.bytes + b.proxySpanBuf_.bytes + b.layerListBuf_.bytes
        + b.posCurrBuf_.bytes + b.posPredBuf_.bytes + b.velBuf_.bytes + b.skinStartBuf_.bytes + b.skinEndBuf_.bytes
        + b.skinNormBuf_.bytes + b.pdMetaBuf_.bytes + b.pdCoeffBuf_.bytes + b.fusedDataBuf_.bytes
        + b.pdTriForceBuf_.bytes + b.pdWorkABuf_.bytes + b.pdWorkBBuf_.bytes + b.pdOutBuf_.bytes);
    return st;
}

void ClothGpuSolver::recordReadbackPositions(VkCommandBuffer cmd, const Buffer& dstBuffer) const {
    const auto& b = *buf_;
    const VkDeviceSize copyBytes = std::min(b.posCurrBuf_.bytes, dstBuffer.bytes);
    computeBarrier(cmd,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferCopy region{0u, 0u, copyBytes};
    vkCmdCopyBuffer(cmd, b.posCurrBuf_.handle, dstBuffer.handle, 1u, &region);
}

void ClothGpuSolver::recordPoisonParticle(VkCommandBuffer cmd, uint32_t index, glm::vec3 badPosition) {
    if (index >= particleCount_) return;
    auto& b = *buf_;
    const glm::vec4 val(badPosition, asset_.particles[index].invMass);
    b.poisonScratchBuf_.write(&val, sizeof(val));
    computeBarrier(cmd,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkBufferCopy region{0u, static_cast<VkDeviceSize>(index) * sizeof(glm::vec4), sizeof(glm::vec4)};
    vkCmdCopyBuffer(cmd, b.poisonScratchBuf_.handle, b.posCurrBuf_.handle, 1u, &region);
    computeBarrier(cmd,
                   VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
}

void ClothGpuSolver::recordReadbackFaultState(VkCommandBuffer cmd, const Buffer& dstUint4Buffer) const {
    const auto& b = *buf_;
    const VkDeviceSize copyBytes = std::min<VkDeviceSize>(16u, dstUint4Buffer.bytes);
    computeBarrier(cmd,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                   VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferCopy region{0u, 0u, copyBytes};
    vkCmdCopyBuffer(cmd, b.faultBuf_.handle, dstUint4Buffer.handle, 1u, &region);
}

} // namespace tatara
