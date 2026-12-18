#include "cloth_sim.hpp"
#include <doctest/doctest.h>
#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <vector>

using namespace tatara;

namespace {

constexpr float kPi = 3.14159265359f;

struct ScriptedWind final : WindField {
    glm::vec3 velocity{};
    float density = 1.225f;
    bool gustMode = false;
    float gustStart = 0.2f;
    float gustDuration = 2.0f;
    float gustPeak = 6.0f;
    mutable uint32_t queries{};

    WindSample sample(glm::vec3 worldPos, float seconds) const override {
        ++queries;
        if (!gustMode) return {velocity, density};
        const float t = seconds - gustStart - worldPos.x * 0.08f;
        if (t <= 0.f || t >= gustDuration) return {{0.f, 0.f, 0.f}, density};
        const float env = 0.5f * (1.f - std::cos(2.f * kPi * t / gustDuration));
        return {{gustPeak * 0.45f * env, 0.f, -gustPeak * 0.89f * env}, density};
    }
};

struct GeneratedTestGarment {
    ClothAsset asset;
    std::vector<Vertex> restRenderVerts;
    std::vector<uint32_t> renderIndices;
    std::vector<std::pair<uint32_t, uint32_t>> pairedOuterLining; // (outerRv, liningRv)
    std::vector<float> pairedRestThickness;
    std::vector<uint32_t> hemRenderVerts;
};

glm::vec3 safeNorm(glm::vec3 v, glm::vec3 fb = {0.f, 0.f, 1.f}) {
    const float l = glm::length(v);
    return l > 1e-8f ? v / l : fb;
}

void greedyColorTris(std::vector<ClothTriangle>& tris, std::vector<uint32_t>& offsets) {
    std::map<uint32_t, uint64_t> used;
    std::vector<std::vector<ClothTriangle>> buckets;
    for (auto t : tris) {
        uint64_t forb = used[t.indices[0]] | used[t.indices[1]] | used[t.indices[2]];
        uint32_t c = 0;
        while (c < 63 && ((forb >> c) & 1ULL)) ++c;
        if (buckets.size() <= c) buckets.resize(c + 1);
        t.color = c;
        buckets[c].push_back(t);
        const uint64_t bit = 1ULL << c;
        used[t.indices[0]] |= bit;
        used[t.indices[1]] |= bit;
        used[t.indices[2]] |= bit;
    }
    tris.clear();
    offsets = {0u};
    for (auto& b : buckets) {
        for (const auto& t : b) tris.push_back(t);
        offsets.push_back(static_cast<uint32_t>(tris.size()));
    }
}

void greedyColorHinges(std::vector<ClothHinge>& hinges, std::vector<uint32_t>& offsets) {
    std::map<uint32_t, uint64_t> used;
    std::vector<std::vector<ClothHinge>> buckets;
    for (auto h : hinges) {
        uint64_t forb = used[h.a] | used[h.b] | used[h.c] | used[h.d];
        uint32_t c = 0;
        while (c < 63 && ((forb >> c) & 1ULL)) ++c;
        if (buckets.size() <= c) buckets.resize(c + 1);
        h.color = c;
        buckets[c].push_back(h);
        const uint64_t bit = 1ULL << c;
        used[h.a] |= bit; used[h.b] |= bit; used[h.c] |= bit; used[h.d] |= bit;
    }
    hinges.clear();
    offsets = {0u};
    for (auto& b : buckets) {
        for (const auto& h : b) hinges.push_back(h);
        offsets.push_back(static_cast<uint32_t>(hinges.size()));
    }
}

void closestOnTri(glm::vec3 p, glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3& q, float& b1, float& b2) {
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

// Build a compact, physically clean 3-layer pleated test garment (trouser leg with knife pleats,
// vented jacket panel over it, hanging sash tail over the jacket, tapered leg capsules, and a
// watertight paired-thickness + rolled-hem render mesh). Fast enough for 10+ seconds of CPU sim in CI.
GeneratedTestGarment buildLayeredPleatedGarment() {
    GeneratedTestGarment g;
    auto& asset = g.asset;
    asset.skeletonKey = 0x5441544152413132ULL;

    // 4-joint mini-skeleton: 0 = hips/pelvis, 1 = thigh, 2 = shin, 3 = chest.
    asset.colliders = {
        {{0.f, 0.96f, 0.f}, 0.088f, {0.f, 1.04f, 0.f}, 0.092f, 0u, colliderCloth, 0.35f},
        {{0.f, 0.90f, 0.f}, 0.072f, {0.f, 0.50f, 0.005f}, 0.055f, 1u, colliderCloth, 0.35f},
        {{0.f, 0.50f, 0.005f}, 0.053f, {0.f, 0.14f, -0.01f}, 0.040f, 2u, colliderCloth, 0.35f},
    };

    std::vector<glm::vec2> uvs;
    struct RawTri { uint32_t a, b, c, layer; };
    std::vector<RawTri> rawTris;
    std::map<std::pair<uint32_t, uint32_t>, bool> creaseEdges;

    auto addPart = [&](glm::vec3 pos, bool pinned, float maxD, float thick, uint32_t layer,
                       uint32_t j0, uint32_t j1, float w0, float w1, glm::vec2 uv) -> uint32_t {
        ClothParticle pt{};
        pt.restPosition = pos;
        pt.invMass = pinned ? 0.f : 1.f; // Replaced with true area mass below
        pt.restNormal = {0.f, 0.f, 1.f};
        pt.maxDistance = pinned ? 0.f : maxD;
        pt.backstopDistance = 0.f;
        pt.backstopRadius = 0.f;
        pt.thickness = thick;
        pt.layer = layer;
        pt.skinJoints = (j0 & 0xFFu) | ((j1 & 0xFFu) << 8u);
        pt.skinWeights = {w0, w1, 0.f, 0.f};
        asset.particles.push_back(pt);
        uvs.push_back(uv);
        return static_cast<uint32_t>(asset.particles.size() - 1u);
    };

    // Layer 0: Pleated trouser leg cylinder (16 cols x 14 rows = 224 particles, 4 sharp knife pleats front + 4 back)
    constexpr uint32_t tCols = 16, tRows = 14;
    std::vector<std::vector<uint32_t>> tGrid(tRows, std::vector<uint32_t>(tCols));
    for (uint32_t r = 0; r < tRows; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(tRows - 1u);
        const float y = 1.03f - 0.65f * v; // 1.03 down to 0.38
        const float rx = 0.125f - 0.015f * v;
        const float rz = 0.138f - 0.018f * v;
        for (uint32_t c = 0; c < tCols; ++c) {
            const float theta = (static_cast<float>(c) / static_cast<float>(tCols)) * 2.f * kPi;
            const float pleat = ((c % 2u) == 0u ? 0.012f : -0.010f);
            const float px = (rx + pleat) * std::sin(theta);
            const float pz = (rz + pleat) * std::cos(theta);
            const bool pinned = (r == 0u);
            const uint32_t j0 = 0u;
            const uint32_t j1 = 1u;
            const uint32_t j2 = 2u;
            float w0 = 0.f, w1 = 0.f, w2 = 0.f;
            if (r == 0u) {
                w0 = 1.f;
            } else if (v < 0.35f) {
                w1 = v / 0.35f;
                w0 = 1.f - w1;
            } else {
                w2 = std::clamp((v - 0.35f) / 0.40f, 0.f, 1.f);
                w1 = 1.f - w2;
            }
            ClothParticle pt{};
            pt.restPosition = {px, y, pz};
            pt.invMass = pinned ? 0.f : 1.f;
            pt.restNormal = {0.f, 0.f, 1.f};
            pt.maxDistance = pinned ? 0.f : (0.28f + 0.32f * v);
            pt.thickness = 0.0018f;
            pt.layer = 0u;
            pt.skinJoints = (j0 & 0xFFu) | ((j1 & 0xFFu) << 8u) | ((j2 & 0xFFu) << 16u);
            pt.skinWeights = {w0, w1, w2, 0.f};
            asset.particles.push_back(pt);
            uvs.push_back({static_cast<float>(c) / static_cast<float>(tCols), v});
            tGrid[r][c] = static_cast<uint32_t>(asset.particles.size() - 1u);
        }
    }
    for (uint32_t r = 0; r + 1 < tRows; ++r) {
        for (uint32_t c = 0; c < tCols; ++c) {
            const uint32_t cn = (c + 1u) % tCols;
            const uint32_t i00 = tGrid[r][c], i10 = tGrid[r][cn], i01 = tGrid[r + 1u][c], i11 = tGrid[r + 1u][cn];
            rawTris.push_back({i00, i01, i10, 0u});
            rawTris.push_back({i10, i01, i11, 0u});
            creaseEdges[{std::min(i00, i01), std::max(i00, i01)}] = true;
        }
    }

    // Layer 1: Front vented jacket panel hanging outside the pleated trousers (7 cols x 8 rows = 56 particles)
    constexpr uint32_t jCols = 7, jRows = 8;
    std::vector<std::vector<uint32_t>> jGrid(jRows, std::vector<uint32_t>(jCols));
    for (uint32_t r = 0; r < jRows; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(jRows - 1u);
        const float y = 1.03f - 0.25f * v; // 1.03 down to 0.78
        const float rx = 0.165f + 0.015f * v;
        const float rz = 0.172f + 0.018f * v;
        for (uint32_t c = 0; c < jCols; ++c) {
            const float u = static_cast<float>(c) / static_cast<float>(jCols - 1u);
            const float theta = (u - 0.5f) * 1.15f; // front arc centered on +Z
            const bool pinned = (r == 0u);
            jGrid[r][c] = addPart({rx * std::sin(theta), y, rz * std::cos(theta)}, pinned,
                                  0.18f + 0.35f * v, 0.0022f, 1u, 0u, 0u, 1.f, 0.f, {u, v});
        }
    }
    for (uint32_t r = 0; r + 1 < jRows; ++r) {
        for (uint32_t c = 0; c + 1 < jCols; ++c) {
            const uint32_t i00 = jGrid[r][c], i10 = jGrid[r][c + 1u], i01 = jGrid[r + 1u][c], i11 = jGrid[r + 1u][c + 1u];
            rawTris.push_back({i00, i01, i10, 1u});
            rawTris.push_back({i10, i01, i11, 1u});
        }
    }

    // Layer 2: Hanging sash end over front of jacket panel (4 cols x 8 rows = 32 particles)
    constexpr uint32_t sCols = 4, sRows = 8;
    std::vector<std::vector<uint32_t>> sGrid(sRows, std::vector<uint32_t>(sCols));
    for (uint32_t r = 0; r < sRows; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(sRows - 1u);
        const float y = 1.02f - 0.24f * v;
        for (uint32_t c = 0; c < sCols; ++c) {
            const float u = static_cast<float>(c) / static_cast<float>(sCols - 1u);
            const float px = (u - 0.5f) * 0.06f;
            const float pz = 0.205f + 0.015f * v;
            const bool pinned = (r == 0u);
            sGrid[r][c] = addPart({px, y, pz}, pinned, 0.45f * v, 0.0024f, 2u, 0u, 0u, 1.f, 0.f, {u, v});
        }
    }
    for (uint32_t r = 0; r + 1 < sRows; ++r) {
        for (uint32_t c = 0; c + 1 < sCols; ++c) {
            const uint32_t i00 = sGrid[r][c], i10 = sGrid[r][c + 1u], i01 = sGrid[r + 1u][c], i11 = sGrid[r + 1u][c + 1u];
            rawTris.push_back({i00, i01, i10, 2u});
            rawTris.push_back({i10, i01, i11, 2u});
        }
    }

    // Area-weighted masses & smooth rest normals
    std::vector<float> vArea(asset.particles.size(), 0.f);
    std::vector<glm::vec3> vNrm(asset.particles.size(), glm::vec3(0.f));
    for (const auto& rt : rawTris) {
        const glm::vec3 pa = asset.particles[rt.a].restPosition;
        const glm::vec3 pb = asset.particles[rt.b].restPosition;
        const glm::vec3 pc = asset.particles[rt.c].restPosition;
        const glm::vec3 fn = glm::cross(pb - pa, pc - pa);
        const float area = 0.5f * glm::length(fn);
        for (uint32_t vi : {rt.a, rt.b, rt.c}) {
            vArea[vi] += area / 3.f;
            vNrm[vi] += fn;
        }
    }
    for (size_t i = 0; i < asset.particles.size(); ++i) {
        asset.particles[i].restNormal = safeNorm(vNrm[i]);
        if (asset.particles[i].invMass > 0.f) {
            const float mass = std::max(1e-4f, vArea[i] * 0.26f);
            asset.particles[i].invMass = 1.f / mass;
        }
    }

    // Isometric per-triangle Dm^-1 + hinges
    struct EdgeAdj { uint32_t e0, e1, opp; float area; };
    std::map<std::pair<uint32_t, uint32_t>, std::vector<EdgeAdj>> edgeMap;
    for (const auto& rt : rawTris) {
        const glm::vec3 pa = asset.particles[rt.a].restPosition;
        const glm::vec3 pb = asset.particles[rt.b].restPosition;
        const glm::vec3 pc = asset.particles[rt.c].restPosition;
        const glm::vec3 e1 = pb - pa, e2 = pc - pa;
        const glm::vec3 fn = glm::cross(e1, e2);
        const float area = std::max(1e-7f, 0.5f * glm::length(fn));
        const glm::vec3 n = safeNorm(fn);
        glm::vec3 gv = glm::vec3(0.f, -1.f, 0.f) - n * glm::dot(glm::vec3(0.f, -1.f, 0.f), n);
        gv = glm::length(gv) < 1e-4f ? safeNorm(e1, {1, 0, 0}) : safeNorm(gv);
        const glm::vec3 gu = safeNorm(glm::cross(gv, n), {1, 0, 0});
        const float du1 = glm::dot(e1, gu), dv1 = glm::dot(e1, gv);
        const float du2 = glm::dot(e2, gu), dv2 = glm::dot(e2, gv);
        float det = du1 * dv2 - du2 * dv1;
        if (std::abs(det) < 1e-10f) det = det >= 0.f ? 1e-10f : -1e-10f;
        const float invDet = 1.f / det;

        ClothTriangle ct{};
        ct.indices[0] = rt.a; ct.indices[1] = rt.b; ct.indices[2] = rt.c;
        ct.dmInvCol0 = {dv2 * invDet, -dv1 * invDet};
        ct.dmInvCol1 = {-du2 * invDet, du1 * invDet};
        ct.restArea = area;
        ct.warpCompliance = 1.f / (area * 2200.f);
        ct.weftCompliance = 1.f / (area * 2200.f);
        ct.shearCompliance = 1.f / (area * 280.f);
        asset.triangles.push_back(ct);

        const std::pair<uint32_t, uint32_t> es[3]{{rt.a, rt.b}, {rt.b, rt.c}, {rt.c, rt.a}};
        const uint32_t opps[3]{rt.c, rt.a, rt.b};
        for (int k = 0; k < 3; ++k) {
            edgeMap[{std::min(es[k].first, es[k].second), std::max(es[k].first, es[k].second)}]
                .push_back({es[k].first, es[k].second, opps[k], area});
        }
    }

    for (const auto& [key, adj] : edgeMap) {
        if (adj.size() != 2) continue;
        const auto& a0 = adj[0];
        const auto& a1 = adj[1];
        const glm::vec3 pa = asset.particles[a0.e0].restPosition;
        const glm::vec3 pb = asset.particles[a0.e1].restPosition;
        const glm::vec3 pc = asset.particles[a0.opp].restPosition;
        const glm::vec3 pd = asset.particles[a1.opp].restPosition;
        const glm::vec3 e = pb - pa;
        const float el = std::max(1e-6f, glm::length(e));
        const glm::vec3 t = e / el;
        const glm::vec3 nc = safeNorm(glm::cross(e, pc - pa));
        const glm::vec3 nd = safeNorm(glm::cross(pd - pa, e));
        const float phi0 = std::atan2(glm::dot(t, glm::cross(nc, nd)), std::clamp(glm::dot(nc, nd), -1.f, 1.f));
        const bool pressed = creaseEdges.contains(key) && std::abs(phi0) > 0.15f;
        const float bRig = pressed ? 8.0e-3f : 1.5e-4f;
        const float rigidity = bRig * 3.f * el * el / std::max(1e-7f, a0.area + a1.area);

        ClothHinge h{};
        h.a = a0.e0; h.b = a0.e1; h.c = a0.opp; h.d = a1.opp;
        h.restAngle = phi0;
        h.compliance = 1.f / std::max(1e-8f, rigidity);
        h.flags = pressed ? (clothPressedCrease | clothUnilateralFold) : 0u;
        asset.hinges.push_back(h);
    }

    greedyColorTris(asset.triangles, asset.triangleColorOffsets);
    greedyColorHinges(asset.hinges, asset.hingeColorOffsets);

    // One-way ClothProxyContacts (L1 -> L0, L2 -> L1 and L0)
    auto findNearestTri = [&](glm::vec3 p, uint32_t targetLayer, glm::vec2& outBary) -> uint32_t {
        uint32_t best = UINT32_MAX;
        float bestD2 = 1e30f;
        for (uint32_t ti = 0; ti < asset.triangles.size(); ++ti) {
            const auto& tr = asset.triangles[ti];
            if (asset.particles[tr.indices[0]].layer != targetLayer) continue;
            glm::vec3 q{};
            float b1 = 0.f, b2 = 0.f;
            closestOnTri(p, asset.particles[tr.indices[0]].restPosition,
                         asset.particles[tr.indices[1]].restPosition,
                         asset.particles[tr.indices[2]].restPosition, q, b1, b2);
            const float d2 = glm::dot(p - q, p - q);
            if (d2 < bestD2) {
                bestD2 = d2;
                best = ti;
                outBary = {b1, b2};
            }
        }
        return best;
    };
    for (uint32_t pi = 0; pi < asset.particles.size(); ++pi) {
        const auto& pt = asset.particles[pi];
        if (pt.invMass <= 0.f) continue;
        if (pt.layer == 1u) {
            glm::vec2 b{};
            uint32_t t0 = findNearestTri(pt.restPosition, 0u, b);
            if (t0 != UINT32_MAX) asset.proxyContacts.push_back({pi, t0, 0u, 0.006f, b});
        } else if (pt.layer == 2u) {
            glm::vec2 b1{}, b0{};
            uint32_t t1 = findNearestTri(pt.restPosition, 1u, b1);
            if (t1 != UINT32_MAX) asset.proxyContacts.push_back({pi, t1, 1u, 0.005f, b1});
            uint32_t t0 = findNearestTri(pt.restPosition, 0u, b0);
            if (t0 != UINT32_MAX) asset.proxyContacts.push_back({pi, t0, 0u, 0.009f, b0});
        }
    }

    // Watertight paired-thickness + rolled-hem render mesh
    std::vector<std::pair<uint32_t, glm::vec2>> vertTri(asset.particles.size(), {UINT32_MAX, {}});
    struct TriEdgeUse { uint32_t ti, le, e0, e1; };
    std::map<std::pair<uint32_t, uint32_t>, std::vector<TriEdgeUse>> cEdgeUses;
    for (uint32_t ti = 0; ti < asset.triangles.size(); ++ti) {
        const auto& tr = asset.triangles[ti];
        const glm::vec2 bs[3]{{0, 0}, {1, 0}, {0, 1}};
        for (int k = 0; k < 3; ++k) {
            if (vertTri[tr.indices[k]].first == UINT32_MAX) vertTri[tr.indices[k]] = {ti, bs[k]};
            const uint32_t e0 = tr.indices[k], e1 = tr.indices[(k + 1) % 3];
            cEdgeUses[{std::min(e0, e1), std::max(e0, e1)}].push_back({ti, static_cast<uint32_t>(k), e0, e1});
        }
    }

    auto pushV = [&](glm::vec3 pos, glm::vec3 nrm, glm::vec3 tan, glm::vec2 uv, uint32_t mat) -> uint32_t {
        Vertex v{};
        v.position = pos; v.material = mat; v.normal = nrm; v.tint = 0xFFFFFFFFu;
        v.tangent = glm::vec4(tan, 1.f); v.uv = uv;
        g.restRenderVerts.push_back(v);
        return static_cast<uint32_t>(g.restRenderVerts.size() - 1u);
    };

    for (uint32_t layer = 0; layer < 3u; ++layer) {
        const uint32_t firstRv = static_cast<uint32_t>(g.restRenderVerts.size());
        const float hTh = 0.0016f + 0.0002f * static_cast<float>(layer);
        std::map<uint32_t, uint32_t> outerId, liningId, hemId;
        for (uint32_t vi = 0; vi < asset.particles.size(); ++vi) {
            if (asset.particles[vi].layer != layer) continue;
            const auto [ti, bary] = vertTri[vi];
            const auto& tr = asset.triangles[ti];
            const glm::mat3 Q0 = clothTriangleFrame(asset.particles[tr.indices[0]].restPosition,
                                                    asset.particles[tr.indices[1]].restPosition,
                                                    asset.particles[tr.indices[2]].restPosition);
            const glm::vec3 d0 = asset.particles[vi].restNormal * hTh;
            const glm::vec3 dLoc = glm::transpose(Q0) * d0;
            const glm::vec3 pBase = asset.particles[vi].restPosition;
            const uint32_t rvO = pushV(pBase + d0, asset.particles[vi].restNormal, Q0[0], uvs[vi], layer);
            const uint32_t rvI = pushV(pBase - d0, -asset.particles[vi].restNormal, Q0[0], uvs[vi], layer);
            outerId[vi] = rvO;
            liningId[vi] = rvI;
            g.pairedOuterLining.push_back({rvO, rvI});
            g.pairedRestThickness.push_back(2.f * hTh);
            asset.renderBindings.push_back({ti, clothBindTriangle, bary, {0, 0, 0}, 1.f, dLoc, rvO});
            asset.renderBindings.push_back({ti, clothBindTriangle, bary, {0, 0, 0}, -1.f, dLoc, rvI});
        }
        for (const auto& tr : asset.triangles) {
            if (asset.particles[tr.indices[0]].layer != layer) continue;
            const uint32_t oa = outerId[tr.indices[0]], ob = outerId[tr.indices[1]], oc = outerId[tr.indices[2]];
            const uint32_t ia = liningId[tr.indices[0]], ib = liningId[tr.indices[1]], ic = liningId[tr.indices[2]];
            g.renderIndices.insert(g.renderIndices.end(), {oa, ob, oc, ib, ia, ic});
        }
        std::vector<TriEdgeUse> bndEdges;
        for (const auto& [k, uses] : cEdgeUses) {
            if (uses.size() != 1) continue;
            if (asset.particles[uses[0].e0].layer != layer) continue;
            bndEdges.push_back(uses[0]);
            if (!hemId.contains(uses[0].e0)) {
                const auto& tr = asset.triangles[uses[0].ti];
                const glm::mat3 Qh = clothHemEdgeFrame(asset.particles[tr.indices[0]].restPosition,
                                                       asset.particles[tr.indices[1]].restPosition,
                                                       asset.particles[tr.indices[2]].restPosition, uses[0].le);
                const glm::vec3 pH = asset.particles[uses[0].e0].restPosition - Qh[1] * hTh;
                const uint32_t rvH = pushV(pH, -Qh[1], Qh[0], uvs[uses[0].e0], layer);
                hemId[uses[0].e0] = rvH;
                g.hemRenderVerts.push_back(rvH);
                const uint32_t flags = clothBindHemEdge | (uses[0].le << clothHemEdgeShift);
                asset.renderBindings.push_back({uses[0].ti, flags, {0.f, 0.f}, {0.f, -hTh, 0.f}, 0.f, {0, 0, 0}, rvH});
            }
        }
        for (const auto& be : bndEdges) {
            if (!hemId.contains(be.e1)) {
                const auto& tr = asset.triangles[be.ti];
                const glm::mat3 Qh = clothHemEdgeFrame(asset.particles[tr.indices[0]].restPosition,
                                                       asset.particles[tr.indices[1]].restPosition,
                                                       asset.particles[tr.indices[2]].restPosition, be.le);
                const glm::vec3 pH = asset.particles[be.e1].restPosition - Qh[1] * hTh;
                const uint32_t rvH = pushV(pH, -Qh[1], Qh[0], uvs[be.e1], layer);
                hemId[be.e1] = rvH;
                g.hemRenderVerts.push_back(rvH);
                const uint32_t flags = clothBindHemEdge | (be.le << clothHemEdgeShift);
                asset.renderBindings.push_back({be.ti, flags, {1.f, 0.f}, {0.f, -hTh, 0.f}, 0.f, {0, 0, 0}, rvH});
            }
            const uint32_t o0 = outerId[be.e0], o1 = outerId[be.e1];
            const uint32_t i0 = liningId[be.e0], i1 = liningId[be.e1];
            const uint32_t h0 = hemId[be.e0], h1 = hemId[be.e1];
            g.renderIndices.insert(g.renderIndices.end(), {o0, h0, h1, o0, h1, o1, h0, i0, i1, h0, i1, h1});
        }
        asset.renderRanges.push_back({0u, firstRv, static_cast<uint32_t>(g.restRenderVerts.size()) - firstRv, layer});
    }
    return g;
}

// Compute 4-joint skinning matrices (model * inverseBind) for the mini-skeleton:
// Hip pivot (0, 0.90, 0), knee pivot (0, 0.50, 0.005). Positive pitchX swings limb forward (+Z).
std::vector<glm::mat4> poseMiniLeg(float pelvisDrop, float pelvisTiltRad, float thighPitchRad, float kneeBendRad) {
    const glm::vec3 hipPivot{0.f, 0.90f, 0.f};
    const glm::vec3 kneePivot{0.f, 0.50f, 0.005f};
    const glm::mat4 mPelvis = glm::translate(glm::mat4(1.f), {0.f, -pelvisDrop, 0.f})
                            * glm::translate(glm::mat4(1.f), hipPivot)
                            * glm::rotate(glm::mat4(1.f), pelvisTiltRad, {1.f, 0.f, 0.f})
                            * glm::translate(glm::mat4(1.f), -hipPivot);
    const glm::mat4 mThigh = glm::translate(glm::mat4(1.f), {0.f, -pelvisDrop, 0.f})
                           * glm::translate(glm::mat4(1.f), hipPivot)
                           * glm::rotate(glm::mat4(1.f), -thighPitchRad, {1.f, 0.f, 0.f})
                           * glm::translate(glm::mat4(1.f), -hipPivot);
    const glm::mat4 mShin = mThigh
                          * glm::translate(glm::mat4(1.f), kneePivot)
                          * glm::rotate(glm::mat4(1.f), kneeBendRad, {1.f, 0.f, 0.f})
                          * glm::translate(glm::mat4(1.f), -kneePivot);
    return {mPelvis, mThigh, mShin, mPelvis};
}

struct ClothMetrics {
    float maxWarpStrain{};
    float maxWeftStrain{};
    float maxCapsulePen{};
    float maxCreaseDriftDeg{};
    uint32_t flippedCreases{};
    float minLayer1Over0{1e9f};
    float minLayer2Over1{1e9f};
};

ClothMetrics measureClothState(const ClothCpuSolver& solver, const ClothAsset& asset) {
    ClothMetrics m{};
    const auto pos = solver.positions();

    // 1. Warp & weft strain across all triangles.
    for (const auto& tri : asset.triangles) {
        const auto ev = evaluateClothStrain(tri, pos[tri.indices[0]], pos[tri.indices[1]], pos[tri.indices[2]]);
        m.maxWarpStrain = std::max(m.maxWarpStrain, std::abs(ev.warpC));
        m.maxWeftStrain = std::max(m.maxWeftStrain, std::abs(ev.weftC));
    }

    // 2. Capsule penetration (particle inside actual capsule surface, margin = 0).
    for (uint32_t i = 0; i < asset.particles.size(); ++i) {
        if (asset.particles[i].invMass <= 0.f) continue;
        for (const auto& cap : solver.worldCapsules()) {
            bool hit = false;
            const glm::vec3 pushed = projectTaperedCapsule(pos[i], cap, 0.f, &hit);
            if (hit) m.maxCapsulePen = std::max(m.maxCapsulePen, glm::length(pushed - pos[i]));
        }
    }

    // 3. Pressed crease angles and mountain/valley sign preservation.
    for (const auto& hng : asset.hinges) {
        if ((hng.flags & clothPressedCrease) == 0u) continue;
        const auto ev = evaluateClothHinge(hng, pos[hng.a], pos[hng.b], pos[hng.c], pos[hng.d]);
        if (!ev.valid) continue;
        m.maxCreaseDriftDeg = std::max(m.maxCreaseDriftDeg, std::abs(ev.C) * (180.f / kPi));
        if (std::abs(hng.restAngle) > 0.1f && (ev.phi * hng.restAngle) <= 0.f) ++m.flippedCreases;
    }

    // 4. Exact layer order via Bærentzen-Aanæs pseudonormal signed distance over inner surface.
    std::vector<glm::vec3> faceN(asset.triangles.size());
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> edgeTris;
    std::vector<glm::vec3> vNrm(asset.particles.size(), glm::vec3(0.f));
    for (uint32_t ti = 0; ti < asset.triangles.size(); ++ti) {
        const auto& tr = asset.triangles[ti];
        const glm::vec3 p0 = pos[tr.indices[0]], p1 = pos[tr.indices[1]], p2 = pos[tr.indices[2]];
        const glm::vec3 fn = glm::cross(p1 - p0, p2 - p0);
        faceN[ti] = safeNorm(fn);
        for (int k = 0; k < 3; ++k) {
            const uint32_t a = tr.indices[k], b = tr.indices[(k + 1) % 3], c = tr.indices[(k + 2) % 3];
            edgeTris[{std::min(a, b), std::max(a, b)}].push_back(ti);
            const float ang = std::acos(std::clamp(glm::dot(safeNorm(pos[b] - pos[a]), safeNorm(pos[c] - pos[a])), -1.f, 1.f));
            vNrm[a] += faceN[ti] * ang;
        }
    }
    for (auto& n : vNrm) n = safeNorm(n);

    auto signedDistToLayer = [&](glm::vec3 p, uint32_t targetLayer) -> float {
        float bestD2 = 1e30f;
        uint32_t bestTi = UINT32_MAX;
        glm::vec3 bestQ{};
        float bestB1 = 0.f, bestB2 = 0.f;
        for (uint32_t ti = 0; ti < asset.triangles.size(); ++ti) {
            const auto& tr = asset.triangles[ti];
            if (asset.particles[tr.indices[0]].layer != targetLayer) continue;
            glm::vec3 q{};
            float b1 = 0.f, b2 = 0.f;
            closestOnTri(p, pos[tr.indices[0]], pos[tr.indices[1]], pos[tr.indices[2]], q, b1, b2);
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
            glm::vec3 ns{0.f};
            for (uint32_t ati : edgeTris[{std::min(eA, eB), std::max(eA, eB)}]) ns += faceN[ati];
            n = safeNorm(ns, faceN[bestTi]);
        }
        return glm::dot(p - bestQ, n);
    };

    for (uint32_t i = 0; i < asset.particles.size(); ++i) {
        if (asset.particles[i].invMass <= 0.f) continue;
        if (asset.particles[i].layer == 1u) {
            m.minLayer1Over0 = std::min(m.minLayer1Over0, signedDistToLayer(pos[i], 0u));
        } else if (asset.particles[i].layer == 2u) {
            m.minLayer2Over1 = std::min(m.minLayer2Over1, signedDistToLayer(pos[i], 1u));
        }
    }
    return m;
}

} // namespace

TEST_CASE("cloth strain and hinge gradients match finite differences and are rigid-motion invariant") {
    // Non-axis-aligned deformed triangle with distinct warp/weft UVs.
    const glm::vec2 uv0{0.1f, -0.05f}, uv1{0.15f, -0.04f}, uv2{0.11f, 0.02f};
    const float du1 = uv1.x - uv0.x, dv1 = uv1.y - uv0.y;
    const float du2 = uv2.x - uv0.x, dv2 = uv2.y - uv0.y;
    const float invDet = 1.f / (du1 * dv2 - du2 * dv1);
    ClothTriangle tri{};
    tri.dmInvCol0 = {dv2 * invDet, -dv1 * invDet};
    tri.dmInvCol1 = {-du2 * invDet, du1 * invDet};

    glm::vec3 p[3]{
        {0.02f, -0.01f, 0.03f},
        {0.075f, 0.012f, 0.048f},
        {0.031f, 0.059f, 0.015f},
    };
    const auto ev = evaluateClothStrain(tri, p[0], p[1], p[2]);

    // Translation invariance (sum g == 0) & rotation invariance (sum p x g == 0).
    CHECK(glm::length(ev.warpGrad[0] + ev.warpGrad[1] + ev.warpGrad[2]) < 1e-4f);
    CHECK(glm::length(ev.weftGrad[0] + ev.weftGrad[1] + ev.weftGrad[2]) < 1e-4f);
    CHECK(glm::length(ev.shearGrad[0] + ev.shearGrad[1] + ev.shearGrad[2]) < 1e-4f);
    CHECK(glm::length(glm::cross(p[0], ev.warpGrad[0]) + glm::cross(p[1], ev.warpGrad[1]) + glm::cross(p[2], ev.warpGrad[2])) < 1e-4f);
    CHECK(glm::length(glm::cross(p[0], ev.weftGrad[0]) + glm::cross(p[1], ev.weftGrad[1]) + glm::cross(p[2], ev.weftGrad[2])) < 1e-4f);
    CHECK(glm::length(glm::cross(p[0], ev.shearGrad[0]) + glm::cross(p[1], ev.shearGrad[1]) + glm::cross(p[2], ev.shearGrad[2])) < 1e-4f);

    // Central finite differences on all 3 vertices x 3 axes for warp, weft, and shear.
    constexpr float eps = 1e-4f;
    for (int v = 0; v < 3; ++v) {
        for (int ax = 0; ax < 3; ++ax) {
            glm::vec3 pp[3]{p[0], p[1], p[2]}, pm[3]{p[0], p[1], p[2]};
            pp[v][ax] += eps;
            pm[v][ax] -= eps;
            const auto ep = evaluateClothStrain(tri, pp[0], pp[1], pp[2]);
            const auto em = evaluateClothStrain(tri, pm[0], pm[1], pm[2]);
            CHECK(ev.warpGrad[v][ax] == doctest::Approx((ep.warpC - em.warpC) / (2.f * eps)).epsilon(2e-3f));
            CHECK(ev.weftGrad[v][ax] == doctest::Approx((ep.weftC - em.weftC) / (2.f * eps)).epsilon(2e-3f));
            CHECK(ev.shearGrad[v][ax] == doctest::Approx((ep.shearC - em.shearC) / (2.f * eps)).epsilon(2e-3f));
        }
    }

    // Rigid transform invariance of constraint values and equivariance of gradients.
    const glm::mat4 rigid = glm::translate(glm::mat4(1.f), {2.5f, -1.3f, 4.1f})
                          * glm::rotate(glm::mat4(1.f), 1.37f, glm::normalize(glm::vec3(0.3f, -0.7f, 0.6f)));
    const glm::mat3 R = glm::mat3(rigid);
    glm::vec3 rp[3];
    for (int k = 0; k < 3; ++k) rp[k] = glm::vec3(rigid * glm::vec4(p[k], 1.f));
    const auto rev = evaluateClothStrain(tri, rp[0], rp[1], rp[2]);
    CHECK(rev.warpC == doctest::Approx(ev.warpC).epsilon(1e-5f));
    CHECK(rev.weftC == doctest::Approx(ev.weftC).epsilon(1e-5f));
    CHECK(rev.shearC == doctest::Approx(ev.shearC).epsilon(1e-5f));
    for (int k = 0; k < 3; ++k) {
        CHECK(glm::distance(rev.warpGrad[k], R * ev.warpGrad[k]) < 1e-4f);
        CHECK(glm::distance(rev.weftGrad[k], R * ev.weftGrad[k]) < 1e-4f);
        CHECK(glm::distance(rev.shearGrad[k], R * ev.shearGrad[k]) < 1e-4f);
    }

    // Signed dihedral hinge finite differences + rigid invariance via evaluateClothHinge.
    ClothHinge hng{};
    hng.restAngle = -0.85f;
    glm::vec3 q[4]{
        {0.0f, 0.0f, 0.0f},
        {0.022f, 0.005f, -0.004f},
        {0.009f, 0.024f, 0.011f},
        {0.012f, -0.019f, 0.016f},
    };
    const auto hev = evaluateClothHinge(hng, q[0], q[1], q[2], q[3]);
    REQUIRE(hev.valid);
    CHECK(glm::length(hev.grad[0] + hev.grad[1] + hev.grad[2] + hev.grad[3]) < 1e-4f);
    CHECK(glm::length(glm::cross(q[0], hev.grad[0]) + glm::cross(q[1], hev.grad[1])
                    + glm::cross(q[2], hev.grad[2]) + glm::cross(q[3], hev.grad[3])) < 1e-4f);
    for (int v = 0; v < 4; ++v) {
        for (int ax = 0; ax < 3; ++ax) {
            glm::vec3 qp[4]{q[0], q[1], q[2], q[3]}, qm[4]{q[0], q[1], q[2], q[3]};
            qp[v][ax] += eps; qm[v][ax] -= eps;
            const auto hp = evaluateClothHinge(hng, qp[0], qp[1], qp[2], qp[3]);
            const auto hm = evaluateClothHinge(hng, qm[0], qm[1], qm[2], qm[3]);
            CHECK(hev.grad[v][ax] == doctest::Approx((hp.C - hm.C) / (2.f * eps)).epsilon(2e-3f));
        }
    }
    glm::vec3 rq[4];
    for (int k = 0; k < 4; ++k) rq[k] = glm::vec3(rigid * glm::vec4(q[k], 1.f));
    const auto rhev = evaluateClothHinge(hng, rq[0], rq[1], rq[2], rq[3]);
    CHECK(rhev.C == doctest::Approx(hev.C).epsilon(1e-5f));
    for (int k = 0; k < 4; ++k) {
        const float relErr = glm::distance(rhev.grad[k], R * hev.grad[k]) / std::max(1.f, glm::length(hev.grad[k]));
        CHECK(relErr < 1e-4f);
    }
}

TEST_CASE("cloth settles within 2 s, stays under 0.01 mm/tick for 10 s, has no first-tick pop and holds pleats") {
    auto g = buildLayeredPleatedGarment();
    ClothCpuSolver solver(g.asset, g.renderIndices);
    ScriptedWind calm;
    auto joints = poseMiniLeg(0.f, 0.f, 0.f, 0.f);
    SimPose restPose{glm::mat4(1.f), joints, joints, 0u, 0.f};
    solver.reset(restPose);

    constexpr float dt = 1.f / 60.f;
    // Tick 1: verify no pop from authored bind pose.
    std::vector<glm::vec3> prevPos(solver.positions().begin(), solver.positions().end());
    SimPose nextPose = restPose;
    nextPose.seconds = dt;
    solver.step(dt, restPose, nextPose, calm);
    float firstTickMaxMove = 0.f;
    for (size_t i = 0; i < prevPos.size(); ++i)
        firstTickMaxMove = std::max(firstTickMaxMove, glm::distance(prevPos[i], solver.positions()[i]));
    CHECK(firstTickMaxMove < 0.004f); // Free fall 0.5*g*dt^2 = 1.36 mm; no spring pop

    // Settle for 2 seconds total (119 more ticks), verifying < 2% strain and 0 flips on every tick.
    float maxSettleWarp = 0.f, maxSettleWeft = 0.f, maxSettlePen = 0.f;
    uint32_t settleFlips = 0u;
    {
        const auto m1 = measureClothState(solver, g.asset);
        maxSettleWarp = std::max(maxSettleWarp, m1.maxWarpStrain);
        maxSettleWeft = std::max(maxSettleWeft, m1.maxWeftStrain);
        maxSettlePen = std::max(maxSettlePen, m1.maxCapsulePen);
        settleFlips += m1.flippedCreases;
    }
    for (int tick = 2; tick <= 120; ++tick) {
        SimPose p0 = restPose; p0.seconds = static_cast<float>(tick - 1) * dt;
        SimPose p1 = restPose; p1.seconds = static_cast<float>(tick) * dt;
        solver.step(dt, p0, p1, calm);
        const auto mt = measureClothState(solver, g.asset);
        maxSettleWarp = std::max(maxSettleWarp, mt.maxWarpStrain);
        maxSettleWeft = std::max(maxSettleWeft, mt.maxWeftStrain);
        maxSettlePen = std::max(maxSettlePen, mt.maxCapsulePen);
        settleFlips += mt.flippedCreases;
    }

    // Measure how far it settled from authored bind pose (largest and mean in mm).
    float maxSettleMm = 0.f, sumSettleMm = 0.f;
    uint32_t freeCount = 0;
    for (size_t i = 0; i < g.asset.particles.size(); ++i) {
        if (g.asset.particles[i].invMass <= 0.f) continue;
        const float dMm = glm::distance(solver.positions()[i], g.asset.particles[i].restPosition) * 1000.f;
        maxSettleMm = std::max(maxSettleMm, dMm);
        sumSettleMm += dMm;
        ++freeCount;
    }
    const float meanSettleMm = sumSettleMm / static_cast<float>(std::max(1u, freeCount));
    std::cout << "[cloth settle] first_tick_max=" << (firstTickMaxMove * 1000.f)
              << " mm, settled_max=" << maxSettleMm << " mm, settled_mean=" << meanSettleMm << " mm\n";

    // Run 10 seconds more (600 ticks): max per-tick displacement must stay < 0.01 mm.
    float maxTickDriftMm = 0.f;
    for (int tick = 121; tick <= 720; ++tick) {
        prevPos.assign(solver.positions().begin(), solver.positions().end());
        SimPose p0 = restPose; p0.seconds = static_cast<float>(tick - 1) * dt;
        SimPose p1 = restPose; p1.seconds = static_cast<float>(tick) * dt;
        solver.step(dt, p0, p1, calm);
        for (size_t i = 0; i < prevPos.size(); ++i) {
            maxTickDriftMm = std::max(maxTickDriftMm, glm::distance(prevPos[i], solver.positions()[i]) * 1000.f);
        }
        const auto mt = measureClothState(solver, g.asset);
        maxSettleWarp = std::max(maxSettleWarp, mt.maxWarpStrain);
        maxSettleWeft = std::max(maxSettleWeft, mt.maxWeftStrain);
        maxSettlePen = std::max(maxSettlePen, mt.maxCapsulePen);
        settleFlips += mt.flippedCreases;
    }
    std::cout << "[cloth stay 10s] max_tick_drift=" << maxTickDriftMm << " mm/tick\n";
    CHECK(maxTickDriftMm < 0.01f);

    const auto m = measureClothState(solver, g.asset);
    CHECK(maxSettleWarp < 0.02f);
    CHECK(maxSettleWeft < 0.02f);
    CHECK(maxSettlePen <= 0.0005f);
    CHECK(m.maxCreaseDriftDeg <= 5.0f);
    CHECK(settleFlips == 0u);
    CHECK(m.minLayer1Over0 >= 0.f);
    CHECK(m.minLayer2Over1 >= 0.f);
}

TEST_CASE("swept tapered-capsule contact blocks a 12 m/s kick while unswept fails the same case") {
    // Hanging pleated cloth sheet at z = 0; a tapered leg capsule sweeps from z = -0.10 to z = +0.10
    // at 12 m/s (0.20 m in one 1/60 s tick, 0.05 m per 1/240 s substep — larger than the capsule radius!).
    ClothAsset sheet;
    sheet.skeletonKey = 1u;
    constexpr uint32_t cols = 5, rows = 6;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const float x = (static_cast<float>(c) - 2.f) * 0.03f;
            const float y = 0.90f - static_cast<float>(r) * 0.04f;
            const float z = (c % 2u == 0u) ? 0.006f : -0.006f;
            ClothParticle pt{};
            pt.restPosition = {x, y, z};
            pt.invMass = (r == 0u) ? 0.f : 400.f;
            pt.restNormal = {0.f, 0.f, 1.f};
            pt.maxDistance = (r == 0u) ? 0.f : 0.60f;
            pt.thickness = 0.002f;
            pt.skinWeights = {1.f, 0.f, 0.f, 0.f};
            pt.skinJoints = 0u;
            sheet.particles.push_back(pt);
        }
    }
    for (uint32_t r = 0; r + 1 < rows; ++r) {
        for (uint32_t c = 0; c + 1 < cols; ++c) {
            const uint32_t i00 = r * cols + c, i10 = i00 + 1, i01 = i00 + cols, i11 = i01 + 1;
            auto makeTri = [&](uint32_t a, uint32_t b, uint32_t d) {
                const glm::vec3 pa = sheet.particles[a].restPosition;
                const glm::vec3 pb = sheet.particles[b].restPosition;
                const glm::vec3 pc = sheet.particles[d].restPosition;
                const glm::vec3 e1 = pb - pa, e2 = pc - pa;
                const glm::vec3 n = safeNorm(glm::cross(e1, e2));
                const glm::vec3 gv = safeNorm(glm::vec3(0, -1, 0) - n * glm::dot(glm::vec3(0, -1, 0), n));
                const glm::vec3 gu = safeNorm(glm::cross(gv, n));
                const float du1 = glm::dot(e1, gu), dv1 = glm::dot(e1, gv);
                const float du2 = glm::dot(e2, gu), dv2 = glm::dot(e2, gv);
                const float invD = 1.f / (du1 * dv2 - du2 * dv1);
                const float area = 0.5f * glm::length(glm::cross(e1, e2));
                ClothTriangle t{};
                t.indices[0] = a; t.indices[1] = b; t.indices[2] = d;
                t.dmInvCol0 = {dv2 * invD, -dv1 * invD};
                t.dmInvCol1 = {-du2 * invD, du1 * invD};
                t.restArea = area;
                t.warpCompliance = 1.f / (area * 1200.f);
                t.weftCompliance = 1.f / (area * 1200.f);
                t.shearCompliance = 1.f / (area * 200.f);
                sheet.triangles.push_back(t);
            };
            makeTri(i00, i01, i10);
            makeTri(i10, i01, i11);
        }
    }
    greedyColorTris(sheet.triangles, sheet.triangleColorOffsets);
    // Joint 0 = stationary anchor for pinned top row; Joint 1 = fast kicking shin capsule (r=0.022..0.018 m).
    sheet.colliders.push_back({{0.f, 0.85f, 0.f}, 0.022f, {0.f, 0.65f, 0.f}, 0.018f, 1u, colliderCloth, 0.25f});

    auto runKick = [&](bool swept) {
        ClothSimConfig cfg;
        cfg.sweptCollision = swept;
        cfg.substeps = 4;
        cfg.gravity = 0.f;
        cfg.maxSpeed = 30.f;
        ClothCpuSolver solver(sheet, {}, cfg);
        ScriptedWind calm;
        constexpr float dt = 1.f / 60.f;
        // Start capsule behind the sheet at z = -0.04 m, kick straight through +Z at 12 m/s for 1 tick (+0.20 m -> z = +0.16 m)!
        std::vector<glm::mat4> jStart{glm::mat4(1.f), glm::translate(glm::mat4(1.f), {0.f, 0.f, -0.04f})};
        std::vector<glm::mat4> jEnd{glm::mat4(1.f), glm::translate(glm::mat4(1.f), {0.f, 0.f, +0.16f})};
        SimPose pStart{glm::mat4(1.f), jStart, jStart, 0u, 0.f};
        SimPose pEnd{glm::mat4(1.f), jEnd, jEnd, 0u, dt};
        solver.reset(pStart);
        solver.step(dt, pStart, pEnd, calm);
        // Center particle at row 3, col 2 (y = 0.78, x = 0) lies directly in the path of the 12 m/s capsule!
        return solver.positions()[3 * cols + 2];
    };

    const glm::vec3 pSwept = runKick(true);
    const glm::vec3 pUnswept = runKick(false);
    // Capsule center ends at z = +0.16 m with radius ~0.020 m -> leading (entry) face is at z >= +0.18 m!
    CHECK(pSwept.z >= 0.1795f);   // Swept pushes cloth strictly ahead of the 12 m/s kicking leg!
    CHECK(pUnswept.z < 0.05f);    // Unswept tunnels right through (cloth left behind the capsule!), proving the test bites!
}

TEST_CASE("motions preserve pleats, under 2% strain, collider clearance, layer order, thickness and non-inverted transfer") {
    auto g = buildLayeredPleatedGarment();
    ClothCpuSolver solver(g.asset, g.renderIndices);

    // Allocate render buffer with sentinel vertices before/after ClothSubmeshRanges to prove range isolation.
    constexpr uint32_t kPrefix = 5u;
    constexpr uint32_t kSuffix = 5u;
    const uint32_t clothVertCount = static_cast<uint32_t>(g.restRenderVerts.size());
    std::vector<Vertex> verts(kPrefix + clothVertCount + kSuffix);
    std::vector<glm::vec4> prevPos(kPrefix + clothVertCount + kSuffix, glm::vec4(-999.f));
    for (uint32_t i = 0; i < clothVertCount; ++i) verts[kPrefix + i] = g.restRenderVerts[i];
    for (uint32_t i = 0; i < kPrefix; ++i) verts[i].position = {77.f, 88.f, static_cast<float>(i)};
    for (uint32_t i = 0; i < kSuffix; ++i) verts[kPrefix + clothVertCount + i].position = {-77.f, -88.f, static_cast<float>(i)};

    std::vector<ClothRangeTarget> rangeTargets;
    for (const auto& rr : g.asset.renderRanges) {
        rangeTargets.push_back({kPrefix + rr.firstRenderVertex, kPrefix + rr.firstRenderVertex});
    }

    // 1) Rest transfer reproduces rest render positions within 0.001 mm (including rolled hems!).
    auto idJoints = poseMiniLeg(0.f, 0.f, 0.f, 0.f);
    SimPose restPose{glm::mat4(1.f), idJoints, idJoints, 0u, 0.f};
    solver.reset(restPose);
    solver.transfer({verts, prevPos, rangeTargets, glm::mat4(1.f), 1.f, false});

    float maxRestErrMm = 0.f;
    for (uint32_t i = 0; i < clothVertCount; ++i) {
        maxRestErrMm = std::max(maxRestErrMm, glm::distance(verts[kPrefix + i].position, g.restRenderVerts[i].position) * 1000.f);
    }
    CHECK(maxRestErrMm < 0.001f);
    // Sentinel vertices outside ClothSubmeshRange must remain untouched.
    for (uint32_t i = 0; i < kPrefix; ++i) CHECK(verts[i].position.x == 77.f);
    for (uint32_t i = 0; i < kSuffix; ++i) CHECK(verts[kPrefix + clothVertCount + i].position.x == -77.f);

    // 2) Rigid motion of whole garment transfers identically (object-local space stays invariant under displayRoot!).
    const glm::mat4 rigidRoot = glm::translate(glm::mat4(1.f), {3.2f, 0.5f, -1.7f})
                              * glm::rotate(glm::mat4(1.f), 0.95f, glm::normalize(glm::vec3(0.2f, 1.f, -0.3f)));
    SimPose rigidPose{rigidRoot, idJoints, idJoints, 0u, 0.f};
    solver.reset(rigidPose);
    solver.transfer({verts, prevPos, rangeTargets, rigidRoot, 1.f, false});
    float maxRigidErrMm = 0.f;
    for (uint32_t i = 0; i < clothVertCount; ++i) {
        maxRigidErrMm = std::max(maxRigidErrMm, glm::distance(verts[kPrefix + i].position, g.restRenderVerts[i].position) * 1000.f);
    }
    CHECK(maxRigidErrMm < 0.001f);
    // Verify smooth normals and tangents are finite, unit length, and orthogonal.
    for (uint32_t i = 0; i < clothVertCount; ++i) {
        const auto& v = verts[kPrefix + i];
        CHECK(glm::length(v.normal) == doctest::Approx(1.f).epsilon(1e-4f));
        CHECK(glm::length(glm::vec3(v.tangent)) == doctest::Approx(1.f).epsilon(1e-4f));
        CHECK(std::abs(glm::dot(v.normal, glm::vec3(v.tangent))) < 1e-4f);
    }

    // 2b) Zero-tick displayed frame updates previousPositions from the prior displayed frame (not prev sim tick!).
    {
        solver.reset(restPose);
        ScriptedWind calm0;
        SimPose p1 = restPose; p1.seconds = 1.f / 60.f;
        solver.step(1.f / 60.f, restPose, p1, calm0);
        // Display frame A at alpha = 0.25 (first frame, historyValid = false)
        solver.transfer({verts, prevPos, rangeTargets, glm::mat4(1.f), 0.25f, false});
        std::vector<glm::vec3> frameAPos(clothVertCount);
        for (uint32_t i = 0; i < clothVertCount; ++i) frameAPos[i] = verts[kPrefix + i].position;
        // Display frame B at alpha = 0.75 WITHOUT stepping the simulation (zero-tick frame, historyValid = true)
        solver.transfer({verts, prevPos, rangeTargets, glm::mat4(1.f), 0.75f, true});
        float maxZeroTickPrevErr = 0.f;
        for (uint32_t i = 0; i < clothVertCount; ++i) {
            maxZeroTickPrevErr = std::max(maxZeroTickPrevErr, glm::distance(glm::vec3(prevPos[kPrefix + i]), frameAPos[i]));
        }
        CHECK(maxZeroTickPrevErr < 1e-6f);
        // Sentinel previousPositions outside ranges must remain untouched.
        for (uint32_t i = 0; i < kPrefix; ++i) CHECK(prevPos[i].x == -999.f);
        for (uint32_t i = 0; i < kSuffix; ++i) CHECK(prevPos[kPrefix + clothVertCount + i].x == -999.f);
    }

    // 3) Deep squat (0.5 s down to thighs level 90 deg, 1.0 s hold, 0.5 s up, 0.8 s settle),
    //    checking strain < 2%, capsule pen <= 0.5 mm, layer order, outer-lining thickness within 5%,
    //    zero inverted render triangles, and pressed creases within 5 deg at end!
    constexpr float dt = 1.f / 60.f;
    ScriptedWind calm;
    solver.reset(restPose);
    auto squatPose = [&](int tick) {
        const float t = static_cast<float>(tick) * dt;
        float k = 0.f;
        if (t < 0.5f) k = 0.5f * (1.f - std::cos(kPi * t / 0.5f));
        else if (t < 1.5f) k = 1.f;
        else if (t < 2.0f) k = 0.5f * (1.f + std::cos(kPi * (t - 1.5f) / 0.5f));
        return poseMiniLeg(0.36f * k, 0.25f * k, (kPi * 0.5f) * k, (kPi * 0.5f) * k);
    };

    // Precompute per-render-triangle parent sim triangle & rest face normal in rest sim-triangle frame Q0.
    std::vector<uint32_t> rvToSimTri(clothVertCount, 0u);
    for (const auto& rb : g.asset.renderBindings) {
        if (rb.renderVertex < clothVertCount) rvToSimTri[rb.renderVertex] = rb.simIndex;
    }
    const size_t rTriCount = g.renderIndices.size() / 3u;
    std::vector<uint32_t> rTriParent(rTriCount, 0u);
    std::vector<glm::vec3> rTriRestLocalN(rTriCount, glm::vec3(0.f, 0.f, 1.f));
    for (size_t ti = 0; ti < rTriCount; ++ti) {
        const uint32_t ia = g.renderIndices[ti * 3 + 0];
        const uint32_t ib = g.renderIndices[ti * 3 + 1];
        const uint32_t ic = g.renderIndices[ti * 3 + 2];
        const uint32_t st = rvToSimTri[ia];
        rTriParent[ti] = st;
        const auto& tr = g.asset.triangles[st];
        const glm::mat3 Q0 = clothTriangleFrame(g.asset.particles[tr.indices[0]].restPosition,
                                                g.asset.particles[tr.indices[1]].restPosition,
                                                g.asset.particles[tr.indices[2]].restPosition);
        const glm::vec3 fn0 = safeNorm(glm::cross(g.restRenderVerts[ib].position - g.restRenderVerts[ia].position,
                                                  g.restRenderVerts[ic].position - g.restRenderVerts[ia].position));
        rTriRestLocalN[ti] = glm::transpose(Q0) * fn0;
    }

    float maxWarp = 0.f, maxWeft = 0.f, maxPen = 0.f;
    float minL10 = 1e9f, minL21 = 1e9f;
    float maxThickRelErr = 0.f;
    uint32_t invertedTris = 0u;
    uint32_t squatFlipsTotal = 0u;
    auto prevJ = squatPose(0);
    for (int tick = 1; tick <= 168; ++tick) {
        auto curJ = squatPose(tick);
        SimPose p0{glm::mat4(1.f), prevJ, prevJ, 0u, static_cast<float>(tick - 1) * dt};
        SimPose p1{glm::mat4(1.f), curJ, curJ, 0u, static_cast<float>(tick) * dt};
        solver.step(dt, p0, p1, calm);
        prevJ = curJ;

        const auto m = measureClothState(solver, g.asset);
        maxWarp = std::max(maxWarp, m.maxWarpStrain);
        maxWeft = std::max(maxWeft, m.maxWeftStrain);
        maxPen = std::max(maxPen, m.maxCapsulePen);
        minL10 = std::min(minL10, m.minLayer1Over0);
        minL21 = std::min(minL21, m.minLayer2Over1);
        squatFlipsTotal += m.flippedCreases;

        // Check paired thickness and render triangle non-inversion at peak deep squat (tick 60) and end.
        if (tick == 60 || tick == 168) {
            solver.transfer({verts, prevPos, rangeTargets, glm::mat4(1.f), 1.f, true});
            for (size_t k = 0; k < g.pairedOuterLining.size(); ++k) {
                const auto [oRv, iRv] = g.pairedOuterLining[k];
                const float d = glm::distance(verts[kPrefix + oRv].position, verts[kPrefix + iRv].position);
                const float rel = std::abs(d - g.pairedRestThickness[k]) / g.pairedRestThickness[k];
                maxThickRelErr = std::max(maxThickRelErr, rel);
            }
            const auto simPos = solver.positions();
            for (size_t ti = 0; ti < rTriCount; ++ti) {
                const auto& va = verts[kPrefix + g.renderIndices[ti * 3 + 0]];
                const auto& vb = verts[kPrefix + g.renderIndices[ti * 3 + 1]];
                const auto& vc = verts[kPrefix + g.renderIndices[ti * 3 + 2]];
                const glm::vec3 fn = glm::cross(vb.position - va.position, vc.position - va.position);
                const float area = 0.5f * glm::length(fn);
                const auto& tr = g.asset.triangles[rTriParent[ti]];
                const glm::mat3 Q1 = clothTriangleFrame(simPos[tr.indices[0]], simPos[tr.indices[1]], simPos[tr.indices[2]]);
                const glm::vec3 expectedN = Q1 * rTriRestLocalN[ti];
                if (area <= 1e-10f || glm::dot(fn, expectedN) <= 0.f) ++invertedTris;
            }
        }
    }
    const auto endSquat = measureClothState(solver, g.asset);
    CHECK(maxWarp < 0.02f);
    CHECK(maxWeft < 0.02f);
    CHECK(maxPen <= 0.0005f);
    CHECK(minL10 >= 0.f);
    CHECK(minL21 >= 0.f);
    CHECK(maxThickRelErr < 0.05f);
    CHECK(invertedTris == 0u);
    CHECK(endSquat.maxCreaseDriftDeg <= 5.0f);
    CHECK(squatFlipsTotal == 0u);
    CHECK(endSquat.flippedCreases == 0u);

    // 4) Run stride (50 deg swing @ 3 steps/s = 1.5 cycles/leg/s) + 6 m/s gust: verify strain, collisions, layers & creases hold!
    solver.reset(restPose);
    ScriptedWind gust;
    gust.gustMode = true;
    auto runPose = [&](int tick) {
        const float t = static_cast<float>(tick) * dt;
        float amp = 0.f;
        if (t < 1.0f) amp = std::min(1.f, t / 0.25f);
        else if (t < 1.3f) amp = std::max(0.f, 1.f - (t - 1.0f) / 0.3f);
        const float ph = 2.f * kPi * 1.5f * t; // 3 steps/sec = 1.5 cycles/leg/sec
        const float thigh = (50.f * kPi / 180.f) * amp * std::sin(ph);
        const float knee = (55.f * kPi / 180.f) * amp * std::max(0.f, -std::sin(ph) * 0.7f + 0.35f);
        return poseMiniLeg(0.03f * amp, 0.06f * amp, thigh, knee);
    };
    prevJ = runPose(0);
    uint32_t runFlipsTotal = 0u;
    for (int tick = 1; tick <= 150; ++tick) {
        auto curJ = runPose(tick);
        SimPose p0{glm::mat4(1.f), prevJ, prevJ, 0u, static_cast<float>(tick - 1) * dt};
        SimPose p1{glm::mat4(1.f), curJ, curJ, 0u, static_cast<float>(tick) * dt};
        solver.step(dt, p0, p1, gust);
        prevJ = curJ;
        const auto m = measureClothState(solver, g.asset);
        CHECK(m.maxWarpStrain < 0.02f);
        CHECK(m.maxWeftStrain < 0.02f);
        CHECK(m.maxCapsulePen <= 0.0005f);
        CHECK(m.minLayer1Over0 >= 0.f);
        CHECK(m.minLayer2Over1 >= 0.f);
        runFlipsTotal += m.flippedCreases;
    }
    const auto endRun = measureClothState(solver, g.asset);
    CHECK(endRun.maxCreaseDriftDeg <= 5.0f);
    CHECK(runFlipsTotal == 0u);
    CHECK(endRun.flippedCreases == 0u);
    CHECK(gust.queries == 150u * 4u); // Exactly 1 wind sample per active garment region (4 regions) per tick!
}

TEST_CASE("cloth handles teleport, frame-rate invariance (60/90/144 Hz), bad-position poison, and bit-identical replay") {
    auto g = buildLayeredPleatedGarment();
    auto idJoints = poseMiniLeg(0.f, 0.f, 0.f, 0.f);
    ScriptedWind wind;
    wind.velocity = {2.5f, 0.f, -1.5f};

    // 1) Frame-rate invariance: 60, 90, 144 Hz through FixedStepDriver::advance() over 1.0 s -> same motion!
    auto runAtHz = [&](int hz) {
        ClothCpuSolver solver(g.asset, g.renderIndices);
        FixedStepDriver driver;
        const float frameDt = 1.f / static_cast<float>(hz);
        const int frames = hz; // Exactly 1.0 s = 60 ticks at 60 Hz
        for (int f = 0; f <= frames; ++f) {
            const float t = static_cast<float>(f) * frameDt;
            const glm::mat4 root = glm::translate(glm::mat4(1.f), {1.2f * t, 0.f, 0.f});
            driver.advance(frameDt, {root, idJoints, idJoints, 0u, t}, wind, solver);
        }
        return std::vector<glm::vec3>(solver.positions().begin(), solver.positions().end());
    };
    const auto pos60 = runAtHz(60);
    const auto pos90 = runAtHz(90);
    const auto pos144 = runAtHz(144);
    REQUIRE(pos60.size() == pos90.size());
    float maxDiff90 = 0.f, maxDiff144 = 0.f;
    for (size_t i = 0; i < pos60.size(); ++i) {
        maxDiff90 = std::max(maxDiff90, glm::distance(pos60[i], pos90[i]));
        maxDiff144 = std::max(maxDiff144, glm::distance(pos60[i], pos144[i]));
    }
    CHECK(maxDiff90 < 1e-4f);
    CHECK(maxDiff144 < 1e-4f);

    // 2) Bit-identical deterministic replay on CPU reference.
    const auto pos60Replay = runAtHz(60);
    CHECK(std::memcmp(pos60.data(), pos60Replay.data(), pos60.size() * sizeof(glm::vec3)) == 0);

    // 3) Teleport reset via FixedStepDriver + motion-history invalidation.
    {
        ClothCpuSolver solver(g.asset, g.renderIndices);
        FixedStepDriver driver;
        std::vector<Vertex> verts = g.restRenderVerts;
        std::vector<glm::vec4> prevPos(verts.size(), glm::vec4(0.f));

        driver.advance(1.f / 60.f, {glm::mat4(1.f), idJoints, idJoints, 0u, 0.f}, wind, solver);
        for (int f = 1; f <= 10; ++f) {
            driver.advance(1.f / 60.f, {glm::mat4(1.f), idJoints, idJoints, 0u, f / 60.f}, wind, solver);
        }
        solver.transfer({verts, prevPos, {}, glm::mat4(1.f), 1.f, true});

        // Teleport root by +10 m (> 1.5 m threshold).
        const glm::mat4 farRoot = glm::translate(glm::mat4(1.f), {10.f, 0.f, 0.f});
        const auto res = driver.advance(1.f / 60.f, {farRoot, idJoints, idJoints, 0u, 11.f / 60.f}, wind, solver);
        CHECK(res.resetOccurred);
        for (size_t i = 0; i < g.asset.particles.size(); ++i) {
            const glm::vec3 expected = g.asset.particles[i].restPosition + glm::vec3(10.f, 0.f, 0.f);
            CHECK(glm::distance(solver.positions()[i], expected) < 1e-5f);
            CHECK(glm::length(solver.velocities()[i]) == 0.f);
        }
        // First transfer after teleport invalidates previousPositions (previousPositions == current).
        solver.transfer({verts, prevPos, {}, farRoot, 1.f, true});
        for (size_t i = 0; i < verts.size(); ++i) {
            CHECK(glm::distance(glm::vec3(prevPos[i]), verts[i].position) < 1e-5f);
        }
    }

    // 4) Poison test (NaN and runaway): transfer stays 100% finite, garment resets to skinned pose by next tick!
    for (int mode = 0; mode < 2; ++mode) {
        ClothCpuSolver solver(g.asset, g.renderIndices);
        std::vector<Vertex> verts = g.restRenderVerts;
        std::vector<glm::vec4> prevPos(verts.size(), glm::vec4(0.f));
        SimPose p0{glm::mat4(1.f), idJoints, idJoints, 0u, 0.f};
        solver.reset(p0);
        for (int f = 1; f <= 5; ++f) {
            SimPose a = p0; a.seconds = (f - 1) / 60.f;
            SimPose b = p0; b.seconds = f / 60.f;
            solver.step(1.f / 60.f, a, b, wind);
        }

        // Inject invalid position into a free particle.
        const uint32_t victim = 35u;
        REQUIRE(g.asset.particles[victim].invMass > 0.f);
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        solver.poisonParticle(victim, mode == 0 ? glm::vec3(qnan, qnan, qnan) : glm::vec3(1e5f, -1e5f, 1e5f));

        // Transfer MUST produce 100% finite positions, normals, tangents, and previousPositions!
        solver.transfer({verts, prevPos, {}, glm::mat4(1.f), 1.f, true});
        for (size_t i = 0; i < verts.size(); ++i) {
            CHECK(std::isfinite(verts[i].position.x + verts[i].position.y + verts[i].position.z));
            CHECK(std::isfinite(verts[i].normal.x + verts[i].normal.y + verts[i].normal.z));
            CHECK(std::isfinite(verts[i].tangent.x + verts[i].tangent.y + verts[i].tangent.z + verts[i].tangent.w));
            CHECK(std::isfinite(prevPos[i].x + prevPos[i].y + prevPos[i].z + prevPos[i].w));
        }
        CHECK(solver.faultStats().faultCount >= 1u);

        // By the next tick, the entire garment MUST be reset to its exact skinned pose with zero velocity!
        SimPose pNext = p0; pNext.seconds = 6.f / 60.f;
        solver.step(1.f / 60.f, p0, pNext, wind);
        for (size_t i = 0; i < g.asset.particles.size(); ++i) {
            CHECK(glm::distance(solver.positions()[i], g.asset.particles[i].restPosition) < 1e-5f);
            CHECK(glm::length(solver.velocities()[i]) == 0.f);
        }
    }
}
