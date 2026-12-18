#pragma once
#include "cloth_sim.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <span>
#include <utility>
#include <vector>

namespace tatara {

// Shared cloth acceptance-check evaluator (restated 2026-12-17 checks).
// Called by both tests/cloth_sim.cpp (CPU) and tools/sim_bench/strip_cloth.cpp (GPU readback)
// so there is one definition of every check.

struct ClothPosView {
    const float* data{};
    size_t count{};
    size_t strideFloats{3u};

    static ClothPosView fromVec3(std::span<const glm::vec3> s) {
        return {s.empty() ? nullptr : &s[0].x, s.size(), 3u};
    }
    static ClothPosView fromVec4(std::span<const glm::vec4> s) {
        return {s.empty() ? nullptr : &s[0].x, s.size(), 4u};
    }
    glm::vec3 operator[](size_t i) const {
        const float* p = data + i * strideFloats;
        return {p[0], p[1], p[2]};
    }
};

struct ClothPanelPath {
    uint32_t layer{};
    std::vector<uint32_t> verts;
    float restLength{};
};

struct ClothAuditTopology {
    std::vector<std::vector<uint32_t>> layerTris; // [0..2]
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> edgeTris;
    std::vector<std::pair<uint32_t, uint32_t>> outerLiningPairs;
    std::vector<float> restThickness;
    std::vector<uint32_t> rTriParent;
    std::vector<glm::vec3> rTriRestLocalN;
    std::vector<ClothPanelPath> panelPaths; // Vertical mesh paths from pinned edge to free hem
};

struct ClothTickMetrics {
    // 1. One-sided extension + Ruling 2 contact exemption (<= +2% non-contact / still / gust;
    //    <= +4% for <= 3 consecutive ticks on triangles with a vertex in body/layer contact on tick t or t-1).
    float maxWarpExt{};
    uint32_t worstWarpExtTri{};
    uint32_t worstWarpExtTick{};
    float maxWeftExt{};
    uint32_t worstWeftExtTri{};
    uint32_t worstWeftExtTick{};
    float maxNonContactExt{};
    uint32_t worstNonContactExtTri{};
    uint32_t worstNonContactExtTick{};
    float maxContactExt{};
    uint32_t worstContactExtTri{};
    uint32_t worstContactExtTick{};
    uint32_t maxConsecOver2{};
    uint32_t worstConsecOver2Tri{};
    uint32_t worstConsecOver2Tick{};
    uint32_t extViolations{};
    float worstExtViolationVal{};
    uint32_t worstExtViolationTri{};
    uint32_t worstExtViolationTick{};
    uint32_t worstExtViolationConsec{};
    bool worstExtViolationContactAdj{};

    // 2. Panel path length from pinned edge to hem (<= +2%, no exception).
    float maxPanelExt{};
    uint32_t worstPanelIdx{};
    uint32_t worstPanelLayer{};
    uint32_t worstPanelStartVert{};
    uint32_t worstPanelEndVert{};
    uint32_t worstPanelTick{};

    // 3. Compression (reported fact only — never an assertion) + material-frame area/turnover (pass/fail).
    float maxWarpComp{};
    float maxWeftComp{};
    float maxComp{};
    uint32_t worstCompTri{};
    uint32_t worstCompTick{};
    float minAreaRatio{1e9f};
    uint32_t worstAreaTri{};
    uint32_t worstAreaTick{};
    uint32_t simTurnovers{};
    uint32_t firstTurnoverTri{UINT32_MAX};
    uint32_t firstTurnoverTick{};

    // 4. Body capsule penetration (vertex-only, <= 0.5 mm).
    float maxCapPen{};
    uint32_t worstPenVert{};
    uint32_t worstPenTick{};

    // 5. Pressed creases (0 flips every tick, <= 5 deg drift at end of motion).
    float maxCreaseDriftDeg{};
    uint32_t worstCreaseHinge{};
    uint32_t flippedCreases{};
    uint32_t firstFlipHinge{UINT32_MAX};
    uint32_t firstFlipTick{};

    // 6. Layer order via Bærentzen-Aanæs pseudonormal signed distance (L1/0 >= 0, L2/1 >= 0).
    float minLayer1Over0{1e9f};
    uint32_t worstL10Vert{};
    uint32_t worstL10Tick{};
    float minLayer2Over1{1e9f};
    uint32_t worstL21Vert{};
    uint32_t worstL21Tick{};

    // 7. Render transfer quality (paired thickness <= 5%, 0 inverted render tris, 0 non-finite).
    float maxThickRelErr{};
    uint32_t worstThickPair{};
    uint32_t worstThickTick{};
    uint32_t invertedTris{};
    uint32_t firstInvRenderTri{UINT32_MAX};
    uint32_t firstInvTick{};
    uint32_t nonFiniteCount{};
};

struct ClothMotionAuditState {
    std::vector<uint8_t> prevContactVert;
    std::vector<uint32_t> triConsecOver2;
    std::vector<glm::vec3> prevFaceN;
    bool allowContactExemption = true;

    ClothTickMetrics worst{};
    uint32_t totalFlippedCreases{};
    float endMaxCreaseDriftDeg{};
    uint32_t endWorstCreaseHinge{};
    uint32_t endFlippedCreases{};
};

namespace cloth_checks_detail {

inline void closestPointOnTriangle(glm::vec3 p, glm::vec3 a, glm::vec3 b, glm::vec3 c,
                                   glm::vec3& q, float& b1, float& b2) {
    const glm::vec3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = glm::dot(ab, ap), d2 = glm::dot(ac, ap);
    if (d1 <= 0.f && d2 <= 0.f) { q = a; b1 = 0.f; b2 = 0.f; return; }
    const glm::vec3 bp = p - b;
    const float d3 = glm::dot(ab, bp), d4 = glm::dot(ac, bp);
    if (d3 >= 0.f && d4 <= d3) { q = b; b1 = 1.f; b2 = 0.f; return; }
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.f && d1 >= 0.f && d3 <= 0.f) {
        const float v = d1 / std::max(1e-12f, d1 - d3);
        q = a + v * ab; b1 = v; b2 = 0.f; return;
    }
    const glm::vec3 cp = p - c;
    const float d5 = glm::dot(ab, cp), d6 = glm::dot(ac, cp);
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
    b1 = vb * denom; b2 = vc * denom;
    q = a + ab * b1 + ac * b2;
}

} // namespace cloth_checks_detail

inline ClothAuditTopology buildClothAuditTopology(const ClothAsset& asset,
                                                  std::span<const Vertex> restVerts,
                                                  std::span<const uint32_t> renderIndices) {
    ClothAuditTopology t;
    t.layerTris.resize(3u);
    std::vector<std::vector<uint32_t>> vertNbrs(asset.particles.size());
    for (uint32_t ti = 0; ti < asset.triangles.size(); ++ti) {
        const auto& tr = asset.triangles[ti];
        const uint32_t lyr = std::min(asset.particles[tr.indices[0]].layer, 2u);
        t.layerTris[lyr].push_back(ti);
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = tr.indices[k], b = tr.indices[(k + 1) % 3];
            t.edgeTris[{std::min(a, b), std::max(a, b)}].push_back(ti);
            vertNbrs[a].push_back(b);
            vertNbrs[b].push_back(a);
        }
    }
    for (auto& nb : vertNbrs) {
        std::sort(nb.begin(), nb.end());
        nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }

    // Trace every vertical warp/pleat line from each pinned vertex down to the free hem on the same layer.
    for (uint32_t v0 = 0; v0 < asset.particles.size(); ++v0) {
        if (asset.particles[v0].invMass > 0.f) continue;
        const uint32_t lyr = asset.particles[v0].layer;
        ClothPanelPath path{};
        path.layer = lyr;
        path.verts.push_back(v0);
        uint32_t cur = v0;
        for (uint32_t step = 0; step < 256u; ++step) {
            uint32_t bestNext = UINT32_MAX;
            float bestScore = 0.65f; // Predominantly vertical downward step (-dy / len > 0.65)
            const glm::vec3 pc = asset.particles[cur].restPosition;
            for (uint32_t nb : vertNbrs[cur]) {
                if (asset.particles[nb].layer != lyr) continue;
                const glm::vec3 d = asset.particles[nb].restPosition - pc;
                const float len = glm::length(d);
                if (len < 1e-4f || d.y >= -0.005f) continue;
                const float score = -d.y / len;
                if (score > bestScore) {
                    bestScore = score;
                    bestNext = nb;
                }
            }
            if (bestNext == UINT32_MAX) break;
            path.restLength += glm::distance(pc, asset.particles[bestNext].restPosition);
            path.verts.push_back(bestNext);
            cur = bestNext;
        }
        if (path.verts.size() >= 4u && path.restLength >= 0.15f && asset.particles[path.verts.back()].invMass > 0.f) {
            t.panelPaths.push_back(std::move(path));
        }
    }

    // Pair consecutive +1/-1 bindings targeting the same simIndex.
    std::vector<uint32_t> rvToSimTri(restVerts.size(), 0u);
    for (const auto& rb : asset.renderBindings) {
        if (rb.renderVertex < restVerts.size()) rvToSimTri[rb.renderVertex] = rb.simIndex;
    }
    for (size_t i = 0; i + 1 < asset.renderBindings.size(); ++i) {
        const auto& a = asset.renderBindings[i];
        const auto& b = asset.renderBindings[i + 1];
        if ((a.flags & clothBindHemEdge) == 0u && (b.flags & clothBindHemEdge) == 0u
            && a.simIndex == b.simIndex && a.thicknessSign > 0.f && b.thicknessSign < 0.f) {
            t.outerLiningPairs.push_back({a.renderVertex, b.renderVertex});
            t.restThickness.push_back(glm::distance(restVerts[a.renderVertex].position, restVerts[b.renderVertex].position));
            ++i;
        }
    }

    const size_t rTriCount = renderIndices.size() / 3u;
    t.rTriParent.resize(rTriCount, 0u);
    t.rTriRestLocalN.resize(rTriCount, glm::vec3(0.f, 0.f, 1.f));
    for (size_t ti = 0; ti < rTriCount; ++ti) {
        const uint32_t ia = renderIndices[ti * 3 + 0];
        const uint32_t ib = renderIndices[ti * 3 + 1];
        const uint32_t ic = renderIndices[ti * 3 + 2];
        const uint32_t st = rvToSimTri[ia];
        t.rTriParent[ti] = st;
        const auto& tr = asset.triangles[st];
        const glm::mat3 Q0 = clothTriangleFrame(asset.particles[tr.indices[0]].restPosition,
                                                asset.particles[tr.indices[1]].restPosition,
                                                asset.particles[tr.indices[2]].restPosition);
        const glm::vec3 fn = glm::cross(restVerts[ib].position - restVerts[ia].position,
                                        restVerts[ic].position - restVerts[ia].position);
        const float l = glm::length(fn);
        t.rTriRestLocalN[ti] = glm::transpose(Q0) * (l > 1e-10f ? fn / l : glm::vec3(0.f, 0.f, 1.f));
    }
    return t;
}

inline ClothTickMetrics evaluateClothTick(const ClothAsset& asset,
                                          const ClothAuditTopology& topo,
                                          const ClothSimConfig& cfg,
                                          ClothPosView posCurr,
                                          std::span<const WorldCapsule> caps,
                                          std::span<const Vertex> renderVerts,
                                          std::span<const uint32_t> renderIndices,
                                          const glm::mat4& root,
                                          uint32_t tick,
                                          ClothMotionAuditState& st,
                                          bool checkLayers = true,
                                          bool accumulate = true) {
    constexpr float kPi = 3.14159265359f;
    ClothTickMetrics m{};
    const size_t pCount = asset.particles.size();
    const size_t tCount = asset.triangles.size();
    if (st.prevContactVert.size() != pCount) st.prevContactVert.assign(pCount, 0u);
    if (st.triConsecOver2.size() != tCount) st.triConsecOver2.assign(tCount, 0u);

    for (size_t i = 0; i < posCurr.count; ++i) {
        const glm::vec3 p = posCurr[i];
        if (!std::isfinite(p.x + p.y + p.z)) ++m.nonFiniteCount;
    }
    for (const auto& v : renderVerts) {
        if (!std::isfinite(v.position.x + v.position.y + v.position.z + v.normal.x + v.normal.y + v.normal.z
                           + v.tangent.x + v.tangent.y + v.tangent.z + v.tangent.w)) {
            ++m.nonFiniteCount;
        }
    }

    // 1. Body capsule penetration (vertex-only, margin = 0) + active body-contact vertex tracking.
    std::vector<uint8_t> currContactVert(pCount, 0u);
    for (uint32_t i = 0; i < pCount; ++i) {
        if (asset.particles[i].invMass <= 0.f) continue;
        const glm::vec3 p = posCurr[i];
        const float contactMargin = asset.particles[i].thickness + cfg.collisionMargin
                                  + static_cast<float>(asset.particles[i].layer) * 0.004f + 0.0015f;
        for (const auto& cap : caps) {
            bool hitBare = false;
            const glm::vec3 pushed = projectTaperedCapsule(p, cap, 0.f, &hitBare);
            if (hitBare) {
                const float pen = glm::length(pushed - p);
                if (pen > m.maxCapPen) {
                    m.maxCapPen = pen;
                    m.worstPenVert = i;
                    m.worstPenTick = tick;
                }
            }
            bool hitContact = false;
            (void)projectTaperedCapsule(p, cap, contactMargin, &hitContact);
            if (hitContact) currContactVert[i] = 1u;
        }
    }

    // 2. Panel path length (pinned edge to hem along trouser pleat lines & jacket panels, <= +2% no exception).
    for (uint32_t pi = 0; pi < topo.panelPaths.size(); ++pi) {
        const auto& pp = topo.panelPaths[pi];
        float curLen = 0.f;
        for (size_t k = 0; k + 1 < pp.verts.size(); ++k) {
            curLen += glm::distance(posCurr[pp.verts[k]], posCurr[pp.verts[k + 1]]);
        }
        const float pExt = (curLen - pp.restLength) / std::max(1e-6f, pp.restLength);
        if (pExt > m.maxPanelExt) {
            m.maxPanelExt = pExt;
            m.worstPanelIdx = pi;
            m.worstPanelLayer = pp.layer;
            m.worstPanelStartVert = pp.verts.front();
            m.worstPanelEndVert = pp.verts.back();
            m.worstPanelTick = tick;
        }
    }

    // 3. Render thickness (<= 5%) and render triangle non-inversion (0).
    if (!renderVerts.empty()) {
        for (size_t k = 0; k < topo.outerLiningPairs.size(); ++k) {
            const auto [oRv, iRv] = topo.outerLiningPairs[k];
            const float d = glm::distance(renderVerts[oRv].position, renderVerts[iRv].position);
            const float rel = std::abs(d - topo.restThickness[k]) / std::max(1e-6f, topo.restThickness[k]);
            if (rel > m.maxThickRelErr) {
                m.maxThickRelErr = rel;
                m.worstThickPair = static_cast<uint32_t>(k);
                m.worstThickTick = tick;
            }
        }
        const glm::mat3 invRoot3 = glm::mat3(glm::inverse(root));
        for (size_t ti = 0; ti * 3 + 2 < renderIndices.size(); ++ti) {
            const auto& va = renderVerts[renderIndices[ti * 3 + 0]];
            const auto& vb = renderVerts[renderIndices[ti * 3 + 1]];
            const auto& vc = renderVerts[renderIndices[ti * 3 + 2]];
            const glm::vec3 fn = glm::cross(vb.position - va.position, vc.position - va.position);
            const float area = 0.5f * glm::length(fn);
            const auto& tr = asset.triangles[topo.rTriParent[ti]];
            const glm::mat3 Q1 = clothTriangleFrame(posCurr[tr.indices[0]], posCurr[tr.indices[1]], posCurr[tr.indices[2]]);
            const glm::vec3 expectedLocalN = invRoot3 * (Q1 * topo.rTriRestLocalN[ti]);
            if (area <= 1e-10f || glm::dot(fn, expectedLocalN) <= 0.f) {
                if (m.firstInvRenderTri == UINT32_MAX) {
                    m.firstInvRenderTri = static_cast<uint32_t>(ti);
                    m.firstInvTick = tick;
                }
                ++m.invertedTris;
            }
        }
    }

    // 4. Face normals (used for turnover check and exact Bærentzen-Aanæs layer check).
    std::vector<glm::vec3> faceN(tCount);
    for (uint32_t ti = 0; ti < tCount; ++ti) {
        const auto& tr = asset.triangles[ti];
        const glm::vec3 p0 = posCurr[tr.indices[0]], p1 = posCurr[tr.indices[1]], p2 = posCurr[tr.indices[2]];
        const glm::vec3 fn = glm::cross(p1 - p0, p2 - p0);
        const float l = glm::length(fn);
        faceN[ti] = l > 1e-9f ? fn / l : glm::vec3(0.f, 0.f, 1.f);
    }

    // 5. Pressed creases (checked EVERY tick: 0 flips every tick, <= 5 deg drift at end).
    for (uint32_t hi = 0; hi < asset.hinges.size(); ++hi) {
        const auto& hng = asset.hinges[hi];
        if ((hng.flags & clothPressedCrease) == 0u) continue;
        const auto ev = evaluateClothHinge(hng, posCurr[hng.a], posCurr[hng.b], posCurr[hng.c], posCurr[hng.d]);
        if (!ev.valid) continue;
        const float driftDeg = std::abs(ev.C) * (180.f / kPi);
        if (driftDeg > m.maxCreaseDriftDeg) {
            m.maxCreaseDriftDeg = driftDeg;
            m.worstCreaseHinge = hi;
        }
        if (std::abs(hng.restAngle) > 0.1f && (ev.phi * hng.restAngle) <= 0.f) {
            if (m.firstFlipHinge == UINT32_MAX) {
                m.firstFlipHinge = hi;
                m.firstFlipTick = tick;
            }
            ++m.flippedCreases;
        }
    }

    // 6. Exact Bærentzen-Aanæs pseudonormal layer order (also flags active layer-contact vertices).
    if (checkLayers && !asset.proxyContacts.empty()) {
        std::vector<glm::vec3> vNrm(pCount, glm::vec3(0.f));
        for (uint32_t ti = 0; ti < tCount; ++ti) {
            const auto& tr = asset.triangles[ti];
            for (int k = 0; k < 3; ++k) {
                const uint32_t a = tr.indices[k], b = tr.indices[(k + 1) % 3], c = tr.indices[(k + 2) % 3];
                const glm::vec3 ea = posCurr[b] - posCurr[a];
                const glm::vec3 eb = posCurr[c] - posCurr[a];
                const float la = glm::length(ea), lb = glm::length(eb);
                const float ang = (la > 1e-7f && lb > 1e-7f)
                    ? std::acos(std::clamp(glm::dot(ea, eb) / (la * lb), -1.f, 1.f)) : 1.f;
                vNrm[a] += faceN[ti] * ang;
            }
        }
        for (auto& n : vNrm) {
            const float l = glm::length(n);
            n = l > 1e-8f ? n / l : glm::vec3(0.f, 0.f, 1.f);
        }

        std::vector<glm::vec3> triMin(tCount), triMax(tCount);
        for (uint32_t ti = 0; ti < tCount; ++ti) {
            const auto& tr = asset.triangles[ti];
            const glm::vec3 p0 = posCurr[tr.indices[0]], p1 = posCurr[tr.indices[1]], p2 = posCurr[tr.indices[2]];
            triMin[ti] = glm::min(glm::min(p0, p1), p2);
            triMax[ti] = glm::max(glm::max(p0, p1), p2);
        }

        auto signedLayerDist = [&](glm::vec3 p, uint32_t targetLyr) -> float {
            float bestD2 = 1e30f;
            uint32_t bestTi = UINT32_MAX;
            glm::vec3 bestQ{};
            float bestB1 = 0.f, bestB2 = 0.f;
            for (uint32_t ti : topo.layerTris[targetLyr]) {
                const glm::vec3 clamped = glm::clamp(p, triMin[ti], triMax[ti]);
                const glm::vec3 bd = p - clamped;
                if (glm::dot(bd, bd) >= bestD2) continue;
                const auto& tr = asset.triangles[ti];
                glm::vec3 q{}; float b1 = 0.f, b2 = 0.f;
                cloth_checks_detail::closestPointOnTriangle(
                    p, posCurr[tr.indices[0]], posCurr[tr.indices[1]], posCurr[tr.indices[2]], q, b1, b2);
                const float d2 = glm::dot(p - q, p - q);
                if (d2 < bestD2) { bestD2 = d2; bestTi = ti; bestQ = q; bestB1 = b1; bestB2 = b2; }
            }
            if (bestTi == UINT32_MAX) return 1.f;
            const auto& tr = asset.triangles[bestTi];
            const float b0 = 1.f - bestB1 - bestB2;
            constexpr float eps = 1e-4f;
            glm::vec3 n = faceN[bestTi];
            if (b0 <= eps && bestB1 <= eps) n = vNrm[tr.indices[2]];
            else if (bestB1 <= eps && bestB2 <= eps) n = vNrm[tr.indices[0]];
            else if (bestB2 <= eps && b0 <= eps) n = vNrm[tr.indices[1]];
            else if (b0 <= eps || bestB1 <= eps || bestB2 <= eps) {
                const uint32_t eA = (bestB2 <= eps) ? tr.indices[0] : ((b0 <= eps) ? tr.indices[1] : tr.indices[2]);
                const uint32_t eB = (bestB2 <= eps) ? tr.indices[1] : ((b0 <= eps) ? tr.indices[2] : tr.indices[0]);
                auto it = topo.edgeTris.find({std::min(eA, eB), std::max(eA, eB)});
                if (it != topo.edgeTris.end()) {
                    glm::vec3 ns{0.f};
                    for (uint32_t ati : it->second) ns += faceN[ati];
                    const float l = glm::length(ns);
                    if (l > 1e-8f) n = ns / l;
                }
            }
            const glm::vec3 delta = p - bestQ;
            const float ds = glm::dot(delta, n);
            const float dLat = glm::length(delta - ds * n);
            return dLat < 0.025f ? ds : 1.f;
        };

        for (const auto& pc : asset.proxyContacts) {
            if (asset.particles[pc.particleIndex].invMass <= 0.f) continue;
            const uint32_t pLyr = asset.particles[pc.particleIndex].layer;
            const float sd = signedLayerDist(posCurr[pc.particleIndex], pc.targetLayer);
            if (sd <= pc.clearance + 0.0015f) currContactVert[pc.particleIndex] = 1u;
            if (pLyr == 1u && pc.targetLayer == 0u && sd < m.minLayer1Over0) {
                m.minLayer1Over0 = sd;
                m.worstL10Vert = pc.particleIndex;
                m.worstL10Tick = tick;
            }
            if (pLyr == 2u && pc.targetLayer == 1u && sd < m.minLayer2Over1) {
                m.minLayer2Over1 = sd;
                m.worstL21Vert = pc.particleIndex;
                m.worstL21Tick = tick;
            }
        }
    }

    // 7. One-sided extension (Ruling 2), contact-adjacent exemption, compression report, and area / turnover.
    const bool havePrevN = (st.prevFaceN.size() == tCount);
    for (uint32_t ti = 0; ti < tCount; ++ti) {
        const auto& tri = asset.triangles[ti];
        const uint32_t i0 = tri.indices[0], i1 = tri.indices[1], i2 = tri.indices[2];
        const glm::vec3 p0 = posCurr[i0], p1 = posCurr[i1], p2 = posCurr[i2];
        const auto ev = evaluateClothStrain(tri, p0, p1, p2);

        const float wExt = std::max(0.f, ev.warpC);
        const float fExt = std::max(0.f, ev.weftC);
        const float triExt = std::max(wExt, fExt);
        if (wExt > m.maxWarpExt) { m.maxWarpExt = wExt; m.worstWarpExtTri = ti; m.worstWarpExtTick = tick; }
        if (fExt > m.maxWeftExt) { m.maxWeftExt = fExt; m.worstWeftExtTri = ti; m.worstWeftExtTick = tick; }

        const bool contactAdj = (currContactVert[i0] | currContactVert[i1] | currContactVert[i2]
                               | st.prevContactVert[i0] | st.prevContactVert[i1] | st.prevContactVert[i2]) != 0u;
        if (st.allowContactExemption && contactAdj) {
            if (triExt > m.maxContactExt) { m.maxContactExt = triExt; m.worstContactExtTri = ti; m.worstContactExtTick = tick; }
        } else {
            if (triExt > m.maxNonContactExt) { m.maxNonContactExt = triExt; m.worstNonContactExtTri = ti; m.worstNonContactExtTick = tick; }
        }

        if (triExt > 0.02f) {
            st.triConsecOver2[ti] += 1u;
            if (st.triConsecOver2[ti] > m.maxConsecOver2) {
                m.maxConsecOver2 = st.triConsecOver2[ti];
                m.worstConsecOver2Tri = ti;
                m.worstConsecOver2Tick = tick;
            }
            if (!st.allowContactExemption || !contactAdj || triExt > 0.04f || st.triConsecOver2[ti] > 3u) {
                ++m.extViolations;
                if (triExt > m.worstExtViolationVal) {
                    m.worstExtViolationVal = triExt;
                    m.worstExtViolationTri = ti;
                    m.worstExtViolationTick = tick;
                    m.worstExtViolationConsec = st.triConsecOver2[ti];
                    m.worstExtViolationContactAdj = contactAdj;
                }
            }
        } else {
            st.triConsecOver2[ti] = 0u;
        }

        const float wComp = std::max(0.f, -ev.warpC);
        const float fComp = std::max(0.f, -ev.weftC);
        const float triComp = std::max(wComp, fComp);
        m.maxWarpComp = std::max(m.maxWarpComp, wComp);
        m.maxWeftComp = std::max(m.maxWeftComp, fComp);
        if (triComp > m.maxComp) {
            m.maxComp = triComp;
            m.worstCompTri = ti;
            m.worstCompTick = tick;
        }

        const glm::vec3 e1 = p1 - p0, e2 = p2 - p0;
        const glm::vec3 f1 = e1 * tri.dmInvCol0.x + e2 * tri.dmInvCol0.y;
        const glm::vec3 f2 = e1 * tri.dmInvCol1.x + e2 * tri.dmInvCol1.y;
        const float areaR = glm::length(glm::cross(f1, f2));
        if (areaR < m.minAreaRatio) {
            m.minAreaRatio = areaR;
            m.worstAreaTri = ti;
            m.worstAreaTick = tick;
        }
        if (areaR < 1e-4f || (havePrevN && glm::dot(faceN[ti], st.prevFaceN[ti]) < -0.5f)) {
            if (m.firstTurnoverTri == UINT32_MAX) {
                m.firstTurnoverTri = ti;
                m.firstTurnoverTick = tick;
            }
            ++m.simTurnovers;
        }
    }

    st.prevContactVert = std::move(currContactVert);
    st.prevFaceN = std::move(faceN);

    if (accumulate) {
        auto& w = st.worst;
        if (m.maxWarpExt > w.maxWarpExt) { w.maxWarpExt = m.maxWarpExt; w.worstWarpExtTri = m.worstWarpExtTri; w.worstWarpExtTick = m.worstWarpExtTick; }
        if (m.maxWeftExt > w.maxWeftExt) { w.maxWeftExt = m.maxWeftExt; w.worstWeftExtTri = m.worstWeftExtTri; w.worstWeftExtTick = m.worstWeftExtTick; }
        if (m.maxNonContactExt > w.maxNonContactExt) { w.maxNonContactExt = m.maxNonContactExt; w.worstNonContactExtTri = m.worstNonContactExtTri; w.worstNonContactExtTick = m.worstNonContactExtTick; }
        if (m.maxContactExt > w.maxContactExt) { w.maxContactExt = m.maxContactExt; w.worstContactExtTri = m.worstContactExtTri; w.worstContactExtTick = m.worstContactExtTick; }
        if (m.maxConsecOver2 > w.maxConsecOver2) { w.maxConsecOver2 = m.maxConsecOver2; w.worstConsecOver2Tri = m.worstConsecOver2Tri; w.worstConsecOver2Tick = m.worstConsecOver2Tick; }
        w.extViolations += m.extViolations;
        if (m.extViolations > 0u && m.worstExtViolationVal > w.worstExtViolationVal) {
            w.worstExtViolationVal = m.worstExtViolationVal;
            w.worstExtViolationTri = m.worstExtViolationTri;
            w.worstExtViolationTick = m.worstExtViolationTick;
            w.worstExtViolationConsec = m.worstExtViolationConsec;
            w.worstExtViolationContactAdj = m.worstExtViolationContactAdj;
        }
        if (m.maxPanelExt > w.maxPanelExt) {
            w.maxPanelExt = m.maxPanelExt;
            w.worstPanelIdx = m.worstPanelIdx;
            w.worstPanelLayer = m.worstPanelLayer;
            w.worstPanelStartVert = m.worstPanelStartVert;
            w.worstPanelEndVert = m.worstPanelEndVert;
            w.worstPanelTick = m.worstPanelTick;
        }
        w.maxWarpComp = std::max(w.maxWarpComp, m.maxWarpComp);
        w.maxWeftComp = std::max(w.maxWeftComp, m.maxWeftComp);
        if (m.maxComp > w.maxComp) {
            w.maxComp = m.maxComp;
            w.worstCompTri = m.worstCompTri;
            w.worstCompTick = m.worstCompTick;
        }
        if (m.minAreaRatio < w.minAreaRatio) {
            w.minAreaRatio = m.minAreaRatio;
            w.worstAreaTri = m.worstAreaTri;
            w.worstAreaTick = m.worstAreaTick;
        }
        if (m.simTurnovers > 0u && w.firstTurnoverTri == UINT32_MAX) {
            w.firstTurnoverTri = m.firstTurnoverTri;
            w.firstTurnoverTick = m.firstTurnoverTick;
        }
        w.simTurnovers += m.simTurnovers;
        if (m.maxCapPen > w.maxCapPen) {
            w.maxCapPen = m.maxCapPen;
            w.worstPenVert = m.worstPenVert;
            w.worstPenTick = m.worstPenTick;
        }
        if (m.flippedCreases > 0u && w.firstFlipHinge == UINT32_MAX) {
            w.firstFlipHinge = m.firstFlipHinge;
            w.firstFlipTick = m.firstFlipTick;
        }
        st.totalFlippedCreases += m.flippedCreases;
        st.endMaxCreaseDriftDeg = m.maxCreaseDriftDeg;
        st.endWorstCreaseHinge = m.worstCreaseHinge;
        st.endFlippedCreases = m.flippedCreases;
        if (checkLayers) {
            if (m.minLayer1Over0 < w.minLayer1Over0) {
                w.minLayer1Over0 = m.minLayer1Over0;
                w.worstL10Vert = m.worstL10Vert;
                w.worstL10Tick = m.worstL10Tick;
            }
            if (m.minLayer2Over1 < w.minLayer2Over1) {
                w.minLayer2Over1 = m.minLayer2Over1;
                w.worstL21Vert = m.worstL21Vert;
                w.worstL21Tick = m.worstL21Tick;
            }
        }
        if (m.maxThickRelErr > w.maxThickRelErr) {
            w.maxThickRelErr = m.maxThickRelErr;
            w.worstThickPair = m.worstThickPair;
            w.worstThickTick = m.worstThickTick;
        }
        if (m.invertedTris > 0u && w.firstInvRenderTri == UINT32_MAX) {
            w.firstInvRenderTri = m.firstInvRenderTri;
            w.firstInvTick = m.firstInvTick;
        }
        w.invertedTris = std::max(w.invertedTris, m.invertedTris);
        w.nonFiniteCount += m.nonFiniteCount;
    }

    return m;
}

} // namespace tatara
