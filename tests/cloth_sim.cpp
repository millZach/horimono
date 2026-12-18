#include "cloth_checks.hpp"
#include "cloth_sim.hpp"
#include <doctest/doctest.h>
#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <vector>

using namespace tatara;

namespace {

constexpr float kPi = 3.14159265359f;

struct ScriptedWind final : WindField {
    glm::vec3 velocity{};
    float density = 1.225f;
    bool gustMode = false;
    float gustStart = 0.30f;
    float gustDuration = 2.00f;
    float gustPeak = 6.0f;
    mutable uint32_t queries{};

    WindSample sample(glm::vec3 worldPos, float seconds) const override {
        ++queries;
        if (!gustMode) return {velocity, density};
        const float t = seconds - gustStart - worldPos.x * 0.06f;
        if (t <= 0.f || t >= gustDuration) return {{0.f, 0.f, 0.f}, density};
        const float env = 0.5f * (1.f - std::cos(2.f * kPi * t / gustDuration));
        return {{gustPeak * 0.42f * env, 0.f, -gustPeak * 0.907f * env}, density};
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

struct TestMotionPose {
    glm::mat4 root{1.f};
    std::vector<glm::mat4> joints;
};

enum class TestMotionKind { still, gust, deepSquat, jumpLanding, runStartStop };

TestMotionPose evalTestMotionPose(TestMotionKind kind, uint32_t tick) {
    const float t = static_cast<float>(tick) / 60.f;
    switch (kind) {
    case TestMotionKind::deepSquat: {
        // 0.0-0.2 s stand; 0.2-0.7 s down to thighs 90 deg; 0.7-1.7 s hold 1.0 s; 1.7-2.2 s up; 2.2-2.8 s settle.
        float k = 0.f;
        if (t >= 0.20f && t < 0.70f) k = 0.5f * (1.f - std::cos(kPi * (t - 0.20f) / 0.50f));
        else if (t >= 0.70f && t < 1.70f) k = 1.f;
        else if (t >= 1.70f && t < 2.20f) k = 0.5f * (1.f + std::cos(kPi * (t - 1.70f) / 0.50f));
        return {glm::mat4(1.f),
                poseMiniLeg(0.36f * k, (20.f * kPi / 180.f) * k, (90.f * kPi / 180.f) * k, (92.f * kPi / 180.f) * k)};
    }
    case TestMotionKind::jumpLanding: {
        // 0.0-0.2 s stand; 0.2-0.5 s crouch; 0.5-0.65 s launch; 0.65-1.25 s 0.6 s flight; 1.25-1.45 s land; 1.45-2.2 s settle.
        float rootY = 0.f, drop = 0.f, thigh = 0.f, knee = 0.f, pitch = 0.f;
        if (t >= 0.20f && t < 0.50f) {
            const float k = 0.5f * (1.f - std::cos(kPi * (t - 0.20f) / 0.30f));
            drop = 0.20f * k; thigh = 0.85f * k; knee = 1.05f * k; pitch = 0.22f * k;
        } else if (t >= 0.50f && t < 0.65f) {
            const float k = 1.f - (t - 0.50f) / 0.15f;
            drop = 0.20f * k; thigh = 0.85f * k; knee = 1.05f * k; pitch = 0.22f * k;
        } else if (t >= 0.65f && t < 1.25f) {
            const float tf = t - 0.65f;
            const float v0 = 0.5f * 9.81f * 0.60f;
            rootY = std::max(0.f, v0 * tf - 0.5f * 9.81f * tf * tf);
            const float tuck = std::sin(kPi * tf / 0.60f);
            thigh = 0.45f * tuck; knee = 0.70f * tuck; pitch = 0.08f * tuck;
        } else if (t >= 1.25f && t < 1.45f) {
            const float k = std::sin(kPi * (t - 1.25f) / 0.20f);
            drop = 0.14f * k; thigh = 0.62f * k; knee = 0.78f * k; pitch = 0.15f * k;
        }
        return {glm::translate(glm::mat4(1.f), {0.f, rootY, 0.f}), poseMiniLeg(drop, pitch, thigh, knee)};
    }
    case TestMotionKind::runStartStop: {
        // 0.0-0.3 s stand; 0.3-2.3 s sprint 4.2 m/s (thigh +-50 deg @ 3 steps/s); 2.3-2.65 s stop; 2.65-3.5 s settle.
        float amp = 0.f, runT = 0.f;
        if (t >= 0.30f && t < 2.30f) {
            runT = t - 0.30f;
            amp = std::min(1.f, runT / 0.25f);
        } else if (t >= 2.30f && t < 2.65f) {
            runT = t - 0.30f;
            amp = 0.5f * (1.f + std::cos(kPi * (t - 2.30f) / 0.35f));
        }
        float rootZ = 0.f;
        if (t > 0.30f) {
            const float u1 = std::min(t - 0.30f, 0.25f);
            rootZ += 0.5f * 4.2f * (u1 * u1 / 0.25f);
            if (t > 0.55f) rootZ += 4.2f * std::min(t - 0.55f, 1.75f);
            if (t > 2.30f) {
                const float u2 = std::min(t - 2.30f, 0.35f);
                rootZ += 4.2f * (0.5f * u2 + 0.5f * (0.35f / kPi) * std::sin(kPi * u2 / 0.35f));
            }
        }
        const float ph = 2.f * kPi * 1.5f * runT;
        const float thigh = (50.f * kPi / 180.f) * amp * std::sin(ph);
        const float knee = (62.f * kPi / 180.f) * amp * std::max(0.f, -std::sin(ph) * 0.75f + 0.35f);
        const float bob = 0.025f * amp * (1.f - std::cos(2.f * ph));
        return {glm::translate(glm::mat4(1.f), {0.f, 0.f, rootZ}), poseMiniLeg(bob, 0.12f * amp, thigh, knee)};
    }
    case TestMotionKind::still:
    case TestMotionKind::gust:
    default:
        return {glm::mat4(1.f), poseMiniLeg(0.f, 0.f, 0.f, 0.f)};
    }
}

struct MotionRunResult {
    ClothMotionAuditState audit;
    float firstTickMaxMm{};
    uint32_t firstTickWorstVert{};
    float maxDriftAfter2sMm{};
    uint32_t worstDriftVert{};
    uint32_t worstDriftTick{};
    float maxSettleDistMm{};
    float meanSettleDistMm{};
    uint32_t windQueries{};
};

MotionRunResult runAuditedMotion(const char* name, TestMotionKind kind, uint32_t totalTicks,
                                 bool gustWind, bool allowContactExemption,
                                 uint32_t peakTransferTick, bool measureSettling) {
    auto g = buildLayeredPleatedGarment();
    const ClothAuditTopology topo = buildClothAuditTopology(g.asset, g.restRenderVerts, g.renderIndices);
    REQUIRE(!topo.panelPaths.empty());

    ClothSimConfig cfg{};
    ClothCpuSolver solver(g.asset, g.renderIndices, cfg);
    ScriptedWind wind;
    wind.gustMode = gustWind;

    const uint32_t clothVertCount = static_cast<uint32_t>(g.restRenderVerts.size());
    std::vector<Vertex> verts = g.restRenderVerts;
    std::vector<glm::vec4> prevPos(clothVertCount, glm::vec4(0.f));

    constexpr float dt = 1.f / 60.f;
    TestMotionPose pPrev = evalTestMotionPose(kind, 0u);
    SimPose spInit{pPrev.root, pPrev.joints, pPrev.joints, 0u, 0.f};
    solver.reset(spInit);

    MotionRunResult out{};
    out.audit.allowContactExemption = allowContactExemption;

    // Seed tick 0 rest state so tick-1 turnovers and contact-adjacent history are tracked consistently.
    (void)evaluateClothTick(g.asset, topo, cfg, ClothPosView::fromVec3(solver.positions()),
                            solver.worldCapsules(), {}, {}, pPrev.root, 0u, out.audit, true);

    std::vector<glm::vec3> prevSimPos(solver.positions().begin(), solver.positions().end());
    for (uint32_t tick = 1u; tick <= totalTicks; ++tick) {
        TestMotionPose pCur = evalTestMotionPose(kind, tick);
        SimPose sp0{pPrev.root, pPrev.joints, pPrev.joints, 0u, static_cast<float>(tick - 1u) * dt};
        SimPose sp1{pCur.root, pCur.joints, pCur.joints, 0u, static_cast<float>(tick) * dt};
        solver.step(dt, sp0, sp1, wind);

        if (measureSettling) {
            const auto curPos = solver.positions();
            float tickMaxMm = 0.f;
            uint32_t tickWorstV = 0u;
            for (uint32_t i = 0; i < curPos.size(); ++i) {
                const float dMm = glm::distance(prevSimPos[i], curPos[i]) * 1000.f;
                if (dMm > tickMaxMm) {
                    tickMaxMm = dMm;
                    tickWorstV = i;
                }
                prevSimPos[i] = curPos[i];
            }
            if (tick == 1u) {
                out.firstTickMaxMm = tickMaxMm;
                out.firstTickWorstVert = tickWorstV;
            } else if (tick > 120u && tickMaxMm > out.maxDriftAfter2sMm) {
                out.maxDriftAfter2sMm = tickMaxMm;
                out.worstDriftVert = tickWorstV;
                out.worstDriftTick = tick;
            }
            if (tick == 120u) {
                float sumMm = 0.f;
                uint32_t freeN = 0u;
                for (size_t i = 0; i < g.asset.particles.size(); ++i) {
                    if (g.asset.particles[i].invMass <= 0.f) continue;
                    const float dMm = glm::distance(curPos[i], g.asset.particles[i].restPosition) * 1000.f;
                    out.maxSettleDistMm = std::max(out.maxSettleDistMm, dMm);
                    sumMm += dMm;
                    ++freeN;
                }
                out.meanSettleDistMm = sumMm / static_cast<float>(std::max(1u, freeN));
            }
        }

        const bool checkRender = (tick == peakTransferTick || tick == totalTicks);
        std::span<const Vertex> rvSpan{};
        std::span<const uint32_t> riSpan{};
        if (checkRender) {
            solver.transfer({verts, prevPos, {}, pCur.root, 1.f, true});
            rvSpan = verts;
            riSpan = g.renderIndices;
        }
        (void)evaluateClothTick(g.asset, topo, cfg, ClothPosView::fromVec3(solver.positions()),
                                solver.worldCapsules(), rvSpan, riSpan, pCur.root, tick, out.audit, true);
        pPrev = std::move(pCur);
    }
    out.windQueries = wind.queries;

    const auto& w = out.audit.worst;
    // Compression is a reported fact, never an assertion (Lead ruling 2026-12-17 19:26).
    std::cout << std::fixed << std::setprecision(3)
              << "[cloth " << name << "] compression fact: max=" << (w.maxComp * 100.f)
              << "% (W-=" << (w.maxWarpComp * 100.f) << "%, F-=" << (w.maxWeftComp * 100.f)
              << "%) tri=" << w.worstCompTri << " tick=" << w.worstCompTick;
    if (measureSettling) {
        std::cout << " | first_tick=" << out.firstTickMaxMm << " mm (v" << out.firstTickWorstVert
                  << "), settled_2s(max/mean)=" << std::setprecision(2) << out.maxSettleDistMm
                  << "/" << out.meanSettleDistMm << " mm, drift_2_12s=" << std::setprecision(5)
                  << out.maxDriftAfter2sMm << " mm/tick (v" << out.worstDriftVert << "@t" << out.worstDriftTick << ")";
    }
    std::cout << "\n";
    return out;
}

void assertRestatedMotionChecks(const char* name, uint32_t totalTicks, const MotionRunResult& res) {
    const auto& audit = res.audit;
    const auto& w = audit.worst;

    // 1. Extension (one-sided, Ruling 2: <= +2% still/gust/non-contact; <= +4% for <= 3 consecutive ticks when contact-adjacent).
    {
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(3)
            << "[" << name << "] extension: violations=" << w.extViolations
            << " worst=" << (w.worstExtViolationVal * 100.f) << "% tri=" << w.worstExtViolationTri
            << " tick=" << w.worstExtViolationTick << " consec=" << w.worstExtViolationConsec
            << " contactAdj=" << (w.worstExtViolationContactAdj ? 1 : 0)
            << " (maxW+=" << (w.maxWarpExt * 100.f) << "%@T" << w.worstWarpExtTri << "@t" << w.worstWarpExtTick
            << ", maxF+=" << (w.maxWeftExt * 100.f) << "%@T" << w.worstWeftExtTri << "@t" << w.worstWeftExtTick
            << ", nonC=" << (w.maxNonContactExt * 100.f) << "%, C=" << (w.maxContactExt * 100.f)
            << "%, maxRun=" << w.maxConsecOver2 << ")";
        CHECK_MESSAGE(w.extViolations == 0u, msg.str());
    }
    // 2. Panel path length from pinned edge to hem (<= +2%, no exception).
    {
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(3)
            << "[" << name << "] panel_length: worst=" << (w.maxPanelExt * 100.f)
            << "% > 2.000% panel=" << w.worstPanelIdx << " layer=" << w.worstPanelLayer
            << " verts=" << w.worstPanelStartVert << "->" << w.worstPanelEndVert
            << " tick=" << w.worstPanelTick;
        CHECK_MESSAGE(w.maxPanelExt <= 0.02f, msg.str());
    }
    // 3. No sim triangle turns over or loses > 50% rest area in the material frame (compression itself is printed, not asserted).
    {
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(4)
            << "[" << name << "] min_area_ratio: worst=" << w.minAreaRatio
            << " < 0.5000 tri=" << w.worstAreaTri << " tick=" << w.worstAreaTick;
        CHECK_MESSAGE(w.minAreaRatio >= 0.50f, msg.str());
    }
    {
        std::ostringstream msg;
        msg << "[" << name << "] sim_turnover: count=" << w.simTurnovers
            << " first_tri=" << w.firstTurnoverTri << " tick=" << w.firstTurnoverTick;
        CHECK_MESSAGE(w.simTurnovers == 0u, msg.str());
    }
    // 4. Body capsule penetration (vertex-only certification, <= 0.5 mm).
    {
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(4)
            << "[" << name << "] body_penetration: worst=" << (w.maxCapPen * 1000.f)
            << " mm > 0.5000 mm vert=" << w.worstPenVert << " tick=" << w.worstPenTick;
        CHECK_MESSAGE(w.maxCapPen <= 0.0005f, msg.str());
    }
    // 5. Layer order (L1/0 >= 0, L2/1 >= 0 via Bærentzen-Aanæs pseudonormal signed distance).
    {
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(3)
            << "[" << name << "] layer_order_L1_over_L0: worst=" << (w.minLayer1Over0 * 1000.f)
            << " mm < 0.000 mm vert=" << w.worstL10Vert << " tick=" << w.worstL10Tick;
        CHECK_MESSAGE(w.minLayer1Over0 >= 0.f, msg.str());
    }
    {
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(3)
            << "[" << name << "] layer_order_L2_over_L1: worst=" << (w.minLayer2Over1 * 1000.f)
            << " mm < 0.000 mm vert=" << w.worstL21Vert << " tick=" << w.worstL21Tick;
        CHECK_MESSAGE(w.minLayer2Over1 >= 0.f, msg.str());
    }
    // 6. Pressed creases (0 flips every tick, <= 5 deg drift at end of motion).
    {
        std::ostringstream msg;
        msg << "[" << name << "] crease_flips: total=" << audit.totalFlippedCreases
            << " end=" << audit.endFlippedCreases
            << " first_hinge=" << w.firstFlipHinge << " tick=" << w.firstFlipTick;
        CHECK_MESSAGE(audit.totalFlippedCreases == 0u, msg.str());
    }
    {
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(3)
            << "[" << name << "] crease_drift_end: worst=" << audit.endMaxCreaseDriftDeg
            << " deg > 5.000 deg hinge=" << audit.endWorstCreaseHinge << " tick=" << totalTicks;
        CHECK_MESSAGE(audit.endMaxCreaseDriftDeg <= 5.0f, msg.str());
    }
    // 7. Render paired thickness (< 5%), non-inverted render triangles (0), finite positions/render outputs (0).
    {
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(3)
            << "[" << name << "] render_thickness: worst=" << (w.maxThickRelErr * 100.f)
            << "% >= 5.000% pair=" << w.worstThickPair << " tick=" << w.worstThickTick;
        CHECK_MESSAGE(w.maxThickRelErr < 0.05f, msg.str());
    }
    {
        std::ostringstream msg;
        msg << "[" << name << "] render_inverted_tris: worst_count=" << w.invertedTris
            << " first_rtri=" << w.firstInvRenderTri << " tick=" << w.firstInvTick;
        CHECK_MESSAGE(w.invertedTris == 0u, msg.str());
    }
    {
        std::ostringstream msg;
        msg << "[" << name << "] non_finite: count=" << w.nonFiniteCount;
        CHECK_MESSAGE(w.nonFiniteCount == 0u, msg.str());
    }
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

TEST_CASE("cloth render transfer reproduces rest, rigid motion, normals, range isolation and zero-tick history") {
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

    // 1) Rest transfer reproduces rest render positions within 0.001 mm (including rolled hems).
    auto idJoints = poseMiniLeg(0.f, 0.f, 0.f, 0.f);
    SimPose restPose{glm::mat4(1.f), idJoints, idJoints, 0u, 0.f};
    solver.reset(restPose);
    solver.transfer({verts, prevPos, rangeTargets, glm::mat4(1.f), 1.f, false});

    float maxRestErrMm = 0.f;
    uint32_t worstRestVert = 0u;
    for (uint32_t i = 0; i < clothVertCount; ++i) {
        const float errMm = glm::distance(verts[kPrefix + i].position, g.restRenderVerts[i].position) * 1000.f;
        if (errMm > maxRestErrMm) { maxRestErrMm = errMm; worstRestVert = i; }
    }
    CHECK_MESSAGE(maxRestErrMm < 0.001f,
                  "[transfer] rest_pos: worst=" << maxRestErrMm << " mm >= 0.001 mm rvert=" << worstRestVert);
    for (uint32_t i = 0; i < kPrefix; ++i) CHECK(verts[i].position.x == 77.f);
    for (uint32_t i = 0; i < kSuffix; ++i) CHECK(verts[kPrefix + clothVertCount + i].position.x == -77.f);

    // 2) Rigid motion of whole garment transfers identically (object-local invariance under displayRoot).
    const glm::mat4 rigidRoot = glm::translate(glm::mat4(1.f), {3.2f, 0.5f, -1.7f})
                              * glm::rotate(glm::mat4(1.f), 0.95f, glm::normalize(glm::vec3(0.2f, 1.f, -0.3f)));
    SimPose rigidPose{rigidRoot, idJoints, idJoints, 0u, 0.f};
    solver.reset(rigidPose);
    solver.transfer({verts, prevPos, rangeTargets, rigidRoot, 1.f, false});
    float maxRigidErrMm = 0.f;
    uint32_t worstRigidVert = 0u;
    for (uint32_t i = 0; i < clothVertCount; ++i) {
        const float errMm = glm::distance(verts[kPrefix + i].position, g.restRenderVerts[i].position) * 1000.f;
        if (errMm > maxRigidErrMm) { maxRigidErrMm = errMm; worstRigidVert = i; }
    }
    CHECK_MESSAGE(maxRigidErrMm < 0.001f,
                  "[transfer] rigid_motion: worst=" << maxRigidErrMm << " mm >= 0.001 mm rvert=" << worstRigidVert);
    for (uint32_t i = 0; i < clothVertCount; ++i) {
        const auto& v = verts[kPrefix + i];
        CHECK(glm::length(v.normal) == doctest::Approx(1.f).epsilon(1e-4f));
        CHECK(glm::length(glm::vec3(v.tangent)) == doctest::Approx(1.f).epsilon(1e-4f));
        CHECK(std::abs(glm::dot(v.normal, glm::vec3(v.tangent))) < 1e-4f);
    }

    // 3) Zero-tick displayed frame updates previousPositions from the prior displayed frame (not prev sim tick).
    solver.reset(restPose);
    ScriptedWind calm0;
    SimPose p1 = restPose; p1.seconds = 1.f / 60.f;
    solver.step(1.f / 60.f, restPose, p1, calm0);
    solver.transfer({verts, prevPos, rangeTargets, glm::mat4(1.f), 0.25f, false});
    std::vector<glm::vec3> frameAPos(clothVertCount);
    for (uint32_t i = 0; i < clothVertCount; ++i) frameAPos[i] = verts[kPrefix + i].position;
    solver.transfer({verts, prevPos, rangeTargets, glm::mat4(1.f), 0.75f, true});
    float maxZeroTickPrevErr = 0.f;
    for (uint32_t i = 0; i < clothVertCount; ++i) {
        maxZeroTickPrevErr = std::max(maxZeroTickPrevErr, glm::distance(glm::vec3(prevPos[kPrefix + i]), frameAPos[i]));
    }
    CHECK(maxZeroTickPrevErr < 1e-6f);
    for (uint32_t i = 0; i < kPrefix; ++i) CHECK(prevPos[i].x == -999.f);
    for (uint32_t i = 0; i < kSuffix; ++i) CHECK(prevPos[kPrefix + clothVertCount + i].x == -999.f);
}

TEST_CASE("cloth motion: still") {
    constexpr uint32_t kTicks = 720u; // 2 s settle + 10 s drift
    const auto res = runAuditedMotion("still", TestMotionKind::still, kTicks, false, false, 120u, true);
    {
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(4)
            << "[still] first_tick_pop: worst=" << res.firstTickMaxMm
            << " mm >= 4.0000 mm vert=" << res.firstTickWorstVert << " tick=1";
        CHECK_MESSAGE(res.firstTickMaxMm < 4.0f, msg.str());
    }
    {
        std::ostringstream msg;
        msg << std::fixed << std::setprecision(5)
            << "[still] settle_drift_2_12s: worst=" << res.maxDriftAfter2sMm
            << " mm/tick >= 0.01000 mm/tick vert=" << res.worstDriftVert << " tick=" << res.worstDriftTick;
        CHECK_MESSAGE(res.maxDriftAfter2sMm < 0.01f, msg.str());
    }
    assertRestatedMotionChecks("still", kTicks, res);
}

TEST_CASE("cloth motion: gust") {
    constexpr uint32_t kTicks = 228u; // 3.8 s: 6 m/s crossing gust (0.3-2.3 s) + settle
    const auto res = runAuditedMotion("gust", TestMotionKind::gust, kTicks, true, false, 78u, false);
    assertRestatedMotionChecks("gust", kTicks, res);
    CHECK_MESSAGE(res.windQueries == kTicks * 4u,
                  "[gust] region_wind_queries: got=" << res.windQueries << " expected=" << (kTicks * 4u));
}

TEST_CASE("cloth motion: deep_squat") {
    constexpr uint32_t kTicks = 168u; // 2.8 s: 90 deg thigh squat + 1 s hold + stand + settle
    const auto res = runAuditedMotion("deep_squat", TestMotionKind::deepSquat, kTicks, false, true, 60u, false);
    assertRestatedMotionChecks("deep_squat", kTicks, res);
}

TEST_CASE("cloth motion: jump_landing") {
    constexpr uint32_t kTicks = 132u; // 2.2 s: crouch + launch + 0.6 s flight + land + settle
    const auto res = runAuditedMotion("jump_landing", TestMotionKind::jumpLanding, kTicks, false, true, 81u, false);
    assertRestatedMotionChecks("jump_landing", kTicks, res);
}

TEST_CASE("cloth motion: run_start_stop") {
    constexpr uint32_t kTicks = 210u; // 3.5 s: 4.2 m/s sprint +-50 deg thighs + stop + settle
    const auto res = runAuditedMotion("run_start_stop", TestMotionKind::runStartStop, kTicks, false, true, 72u, false);
    assertRestatedMotionChecks("run_start_stop", kTicks, res);
}

TEST_CASE("cloth motion: 12 m/s kick sheet (swept contact only)") {
    // Hanging pleated cloth sheet at z = 0; a tapered leg capsule sweeps from z = -0.04 to z = +0.16
    // at 12 m/s (0.20 m in one 1/60 s tick, 0.05 m per 1/240 s substep — larger than the capsule radius).
    // Strain check does not apply to the kick sheet (swept contact only, Lead ruling 2026-12-17 19:26).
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
        std::vector<glm::mat4> jStart{glm::mat4(1.f), glm::translate(glm::mat4(1.f), {0.f, 0.f, -0.04f})};
        std::vector<glm::mat4> jEnd{glm::mat4(1.f), glm::translate(glm::mat4(1.f), {0.f, 0.f, +0.16f})};
        SimPose pStart{glm::mat4(1.f), jStart, jStart, 0u, 0.f};
        SimPose pEnd{glm::mat4(1.f), jEnd, jEnd, 0u, dt};
        solver.reset(pStart);
        solver.step(dt, pStart, pEnd, calm);
        return solver.positions()[3 * cols + 2];
    };

    const glm::vec3 pSwept = runKick(true);
    const glm::vec3 pUnswept = runKick(false);
    CHECK_MESSAGE(pSwept.z >= 0.1795f,
                  "[kick_sheet] swept_contact: center_z=" << (pSwept.z * 1000.f) << " mm < 179.5 mm vert=" << (3 * cols + 2) << " tick=1");
    CHECK_MESSAGE(pUnswept.z < 0.05f,
                  "[kick_sheet] unswept_control: center_z=" << (pUnswept.z * 1000.f) << " mm >= 50.0 mm vert=" << (3 * cols + 2) << " tick=1");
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
