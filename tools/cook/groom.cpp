#include "sim_cook.hpp"
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <set>

namespace cook {
namespace {
constexpr uint32_t kGroomSrcMagic = 0x53524754u; // "TGRS"
constexpr uint32_t kGroomSrcVersion = 1u;
constexpr uint32_t kFlagHasTiePin = 1u << 3;
constexpr uint32_t kValidGuideFlags = groomPinnedAtTie | groomBrushTail | groomHeroWisp | kFlagHasTiePin;
constexpr uint32_t kValidStrandFlags = groomPinnedAtTie | groomBrushTail | groomHeroWisp;
constexpr uint32_t kMaxProxyTris = 8192u;
constexpr float kMinSegmentLength = 1e-5f;
constexpr double kPi = 3.14159265358979323846;

struct SourceGroomHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t guideCount;
    uint32_t guidePointsPerStrand;
    uint32_t strandCount;
    uint32_t strandPointsPerStrand;
};

struct SourceGuideHeader {
    uint32_t clumpId;
    uint32_t flags;
    float frequencyHz;
    float bendCompliance;
    float inertiaScale;
    float rootRadius;
    float tipRadius;
    float tiePin[3];
};

struct SourceStrandHeader {
    uint32_t clumpId;
    uint32_t flags;
    uint32_t guides[3];
    float weights[3];
    float rootRadius;
    float tipRadius;
    uint32_t colorSeed;
    float roughnessShift;
    float cuticleTiltDegrees;
};

static_assert(sizeof(SourceGroomHeader) == 24);
static_assert(sizeof(SourceGuideHeader) == 40);
static_assert(sizeof(SourceStrandHeader) == 52);

uint32_t tieSide(uint32_t flags) {
    if (flags & groomPinnedAtTie) return 1u;
    if (flags & groomBrushTail) return 2u;
    return 0u;
}

uint32_t deterministicHash(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}

glm::vec4 quatFromBasis(const glm::dvec3& x, const glm::dvec3& y, const glm::dvec3& z) {
    glm::dmat3 m(x, y, z);
    glm::dquat q = glm::normalize(glm::quat_cast(m));
    return {static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z), static_cast<float>(q.w)};
}

struct GuideGeometry {
    std::vector<glm::dvec3> pts;
    std::vector<glm::dvec3> fu;
    std::vector<glm::dvec3> fv;
    std::vector<glm::dvec3> ft;
    glm::dvec3 root{};
    glm::dvec3 mid{};
    glm::dvec3 tip{};
    glm::dvec3 boxMin{std::numeric_limits<double>::max()};
    glm::dvec3 boxMax{std::numeric_limits<double>::lowest()};
};

double guideDistanceSq(const GuideGeometry& a, const GuideGeometry& b) {
    const glm::dvec3 dr = a.root - b.root;
    const glm::dvec3 dm = a.mid - b.mid;
    const glm::dvec3 dt = a.tip - b.tip;
    return (glm::dot(dr, dr) + glm::dot(dm, dm) + glm::dot(dt, dt)) / 3.0;
}

double pointToGuideDistanceSq(const glm::dvec3& root, const glm::dvec3& mid, const glm::dvec3& tip,
                              const GuideGeometry& g) {
    const glm::dvec3 dr = root - g.root;
    const glm::dvec3 dm = mid - g.mid;
    const glm::dvec3 dt = tip - g.tip;
    return (glm::dot(dr, dr) + glm::dot(dm, dm) + glm::dot(dt, dt)) / 3.0;
}

glm::vec3 sampleGuidePos(const GroomAsset& asset, uint32_t guideIdx, float arcS) {
    const auto& gs = asset.guides[guideIdx];
    const float gf = std::clamp(arcS, 0.f, 1.f) * static_cast<float>(gs.pointCount - 1u);
    const uint32_t gi = std::min(gs.pointCount - 2u, static_cast<uint32_t>(gf));
    const float ft = gf - static_cast<float>(gi);
    const glm::vec3 p0 = asset.guidePoints[gs.firstPoint + gi].restPosition;
    const glm::vec3 p1 = asset.guidePoints[gs.firstPoint + gi + 1u].restPosition;
    return glm::mix(p0, p1, ft);
}

void sampleGuideFrame(const GuideGeometry& g, float arcS, glm::vec3& outPos, glm::vec3& outU,
                      glm::vec3& outV, glm::vec3& outT) {
    const size_t n = g.pts.size();
    const float gf = std::clamp(arcS, 0.f, 1.f) * static_cast<float>(n - 1);
    const size_t gi = std::min(n - 2, static_cast<size_t>(gf));
    const double ft = static_cast<double>(gf) - static_cast<double>(gi);
    outPos = glm::vec3(glm::mix(g.pts[gi], g.pts[gi + 1], ft));
    glm::dvec3 t = glm::mix(g.ft[gi], g.ft[gi + 1], ft);
    const double tl = glm::length(t);
    t = tl > 1e-8 ? (t / tl) : g.ft[gi];
    glm::dvec3 u = glm::mix(g.fu[gi], g.fu[gi + 1], ft);
    u -= t * glm::dot(u, t);
    const double ul = glm::length(u);
    u = ul > 1e-8 ? (u / ul) : g.fu[gi];
    glm::dvec3 v = glm::cross(t, u);
    outU = glm::vec3(u);
    outV = glm::vec3(v);
    outT = glm::vec3(t);
}

Vertex makeProxyVertex(glm::vec3 pos, glm::vec3 normal, glm::vec3 tangent, glm::vec2 uv) {
    Vertex v{};
    v.position = pos;
    v.material = 0u;
    const float nl = glm::length(normal);
    v.normal = nl > 1e-6f ? (normal / nl) : glm::vec3(0.f, 1.f, 0.f);
    v.tint = 0xffffffffu;
    glm::vec3 t = tangent - v.normal * glm::dot(tangent, v.normal);
    const float tl = glm::length(t);
    if (tl > 1e-6f) {
        t /= tl;
    } else {
        glm::vec3 ref = std::abs(v.normal.x) < 0.9f ? glm::vec3(1.f, 0.f, 0.f) : glm::vec3(0.f, 1.f, 0.f);
        t = glm::normalize(glm::cross(v.normal, ref));
    }
    v.tangent = glm::vec4(t, 1.f);
    v.uv = uv;
    v.wind = {0.f, 0.f};
    return v;
}

void buildAutoProxy(GroomAsset& out, const std::vector<GuideGeometry>& geom,
                    const std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>>& clumpGroups) {
    const uint32_t numGuides = static_cast<uint32_t>(out.guides.size());
    const uint32_t guidePts = out.guides[0].pointCount;
    const uint32_t lockSegs = std::min(12u, guidePts - 1u);
    const uint32_t ribbonSegs = std::min(8u, guidePts - 1u);

    // Select up to 64 dense guides (one representative per non-wisp clump first, then largest clumps).
    struct ClumpEntry {
        uint32_t clumpId;
        uint32_t side;
        std::vector<uint32_t> members;
    };
    std::vector<ClumpEntry> denseClumps;
    std::vector<uint32_t> fringeGuides;
    for (const auto& [key, members] : clumpGroups) {
        const bool isWisp = (out.guides[members[0]].flags & groomHeroWisp) != 0u;
        if (isWisp) {
            fringeGuides.insert(fringeGuides.end(), members.begin(), members.end());
        } else {
            denseClumps.push_back({key.first, key.second, members});
        }
    }
    if (denseClumps.empty()) {
        for (const auto& [key, members] : clumpGroups)
            denseClumps.push_back({key.first, key.second, members});
    }

    // Sort dense clumps by member count descending, then clumpId ascending for determinism.
    std::ranges::sort(denseClumps, [](const ClumpEntry& a, const ClumpEntry& b) {
        if (a.members.size() != b.members.size()) return a.members.size() > b.members.size();
        if (a.clumpId != b.clumpId) return a.clumpId < b.clumpId;
        return a.side < b.side;
    });

    struct LockSpec {
        uint32_t guideIdx;
        float radius;
    };
    std::vector<LockSpec> locks;
    const uint32_t maxLocks = std::min<uint32_t>(64u, numGuides);
    // First pass: one lock per clump (centered guide with measured clump spread).
    for (size_t ci = 0; ci < denseClumps.size() && locks.size() < maxLocks; ++ci) {
        const auto& c = denseClumps[ci];
        glm::dvec3 meanMid(0.0);
        for (uint32_t g : c.members) meanMid += geom[g].mid;
        meanMid /= static_cast<double>(c.members.size());
        uint32_t bestG = c.members[0];
        double bestD2 = std::numeric_limits<double>::max();
        for (uint32_t g : c.members) {
            const glm::dvec3 d = geom[g].mid - meanMid;
            const double d2 = glm::dot(d, d);
            if (d2 < bestD2 || (d2 == bestD2 && g < bestG)) {
                bestD2 = d2;
                bestG = g;
            }
        }
        double sumSpread = 0.0;
        for (uint32_t g : c.members) sumSpread += glm::length(geom[g].mid - geom[bestG].mid);
        const float avgSpread = c.members.size() > 1
            ? static_cast<float>(sumSpread / static_cast<double>(c.members.size() - 1))
            : 0.008f;
        const float lockRad = std::clamp(avgSpread, 0.004f, 0.012f);
        locks.push_back({bestG, lockRad});
    }

    // Build opaque 4-sided tapered locks (<= 64 * 12 * 4 * 2 = 6,144 triangles).
    for (const auto& lock : locks) {
        const auto& g = geom[lock.guideIdx];
        const uint32_t baseV = static_cast<uint32_t>(out.proxyOpaque.vertices.size());
        for (uint32_t seg = 0; seg <= lockSegs; ++seg) {
            const float s = static_cast<float>(seg) / static_cast<float>(lockSegs);
            glm::vec3 c, u, v, t;
            sampleGuideFrame(g, s, c, u, v, t);
            const float rad = lock.radius * (1.f - 0.65f * s);
            for (uint32_t side = 0; side < 4u; ++side) {
                const float ang = static_cast<float>(side) * static_cast<float>(0.5 * kPi);
                const glm::vec3 off = u * (rad * std::cos(ang)) + v * (rad * std::sin(ang));
                out.proxyOpaque.vertices.push_back(makeProxyVertex(c + off, off, t, {side * 0.25f, s}));
                GroomProxyBinding pb{};
                pb.guides[0] = lock.guideIdx;
                pb.weights[0] = 1.f;
                pb.arcS = s;
                pb.restOffset = off;
                out.proxyBindings.push_back(pb);
            }
        }
        for (uint32_t seg = 0; seg < lockSegs; ++seg) {
            const uint32_t r0 = baseV + seg * 4u;
            const uint32_t r1 = r0 + 4u;
            for (uint32_t side = 0; side < 4u; ++side) {
                const uint32_t sn = (side + 1u) % 4u;
                out.proxyOpaque.indices.insert(out.proxyOpaque.indices.end(),
                                               {r0 + side, r1 + side, r1 + sn, r0 + side, r1 + sn, r0 + sn});
            }
        }
    }

    // Build masked silhouette/wisp ribbons (<= 128 * 8 * 2 = 2,048 triangles, staying within 8,192 total).
    if (fringeGuides.empty()) {
        for (uint32_t g = 0; g < numGuides; ++g) {
            if (out.guides[g].flags & groomBrushTail) fringeGuides.push_back(g);
        }
    }
    if (fringeGuides.empty()) {
        for (uint32_t g = 0; g < numGuides; ++g) fringeGuides.push_back(g);
    }
    std::ranges::sort(fringeGuides);
    const uint32_t opaqueTris = static_cast<uint32_t>(out.proxyOpaque.indices.size() / 3);
    const uint32_t trisPerRibbon = ribbonSegs * 2u;
    const uint32_t maxRibbons = std::min<uint32_t>(
        128u, std::min<uint32_t>(static_cast<uint32_t>(fringeGuides.size()),
                                 (kMaxProxyTris - opaqueTris) / std::max(1u, trisPerRibbon)));

    for (uint32_t ri = 0; ri < maxRibbons; ++ri) {
        const size_t pick = (static_cast<size_t>(ri) * fringeGuides.size()) / maxRibbons;
        const uint32_t gIdx = fringeGuides[pick];
        const auto& g = geom[gIdx];
        const uint32_t baseV = static_cast<uint32_t>(out.proxyMasked.vertices.size());
        for (uint32_t seg = 0; seg <= ribbonSegs; ++seg) {
            const float s = static_cast<float>(seg) / static_cast<float>(ribbonSegs);
            glm::vec3 c, u, v, t;
            sampleGuideFrame(g, s, c, u, v, t);
            const float hw = 0.006f * (1.f - 0.55f * s);
            for (uint32_t side = 0; side < 2u; ++side) {
                const float sgn = side == 0u ? -1.f : 1.f;
                const glm::vec3 off = u * (sgn * hw);
                out.proxyMasked.vertices.push_back(makeProxyVertex(c + off, v, t, {static_cast<float>(side), s}));
                GroomProxyBinding pb{};
                pb.guides[0] = gIdx;
                pb.weights[0] = 1.f;
                pb.arcS = s;
                pb.restOffset = off;
                out.proxyBindings.push_back(pb);
            }
        }
        for (uint32_t seg = 0; seg < ribbonSegs; ++seg) {
            const uint32_t r0 = baseV + seg * 2u;
            const uint32_t r1 = r0 + 2u;
            out.proxyMasked.indices.insert(out.proxyMasked.indices.end(),
                                           {r0, r1, r1 + 1u, r0, r1 + 1u, r0 + 1u});
        }
    }
}

void bindProxyVertex(const GroomAsset& out, const std::vector<GuideGeometry>& geom,
                     const std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>>& clumpGroups,
                     glm::vec3 pos, GroomProxyBinding& binding) {
    // Find closest point (guide, arcS) across all guide segments.
    const glm::dvec3 p(pos);
    uint32_t bestGuide = 0u;
    float bestArcS = 0.f;
    double bestDist2 = std::numeric_limits<double>::max();
    for (uint32_t gi = 0; gi < geom.size(); ++gi) {
        const glm::dvec3 clamped = glm::clamp(p, geom[gi].boxMin, geom[gi].boxMax);
        const glm::dvec3 bd = p - clamped;
        if (glm::dot(bd, bd) > bestDist2) continue;
        const auto& pts = geom[gi].pts;
        const size_t segs = pts.size() - 1;
        for (size_t k = 0; k < segs; ++k) {
            const glm::dvec3 a = pts[k];
            const glm::dvec3 ab = pts[k + 1] - a;
            const double ab2 = glm::dot(ab, ab);
            const double t = ab2 > 1e-14 ? std::clamp(glm::dot(p - a, ab) / ab2, 0.0, 1.0) : 0.0;
            const glm::dvec3 closest = a + ab * t;
            const glm::dvec3 d = p - closest;
            const double d2 = glm::dot(d, d);
            if (d2 < bestDist2) {
                bestDist2 = d2;
                bestGuide = gi;
                bestArcS = static_cast<float>((static_cast<double>(k) + t) / static_cast<double>(segs));
            }
        }
    }

    // Gather up to 3 nearest guides from the same clump and tie side at bestArcS.
    const auto key = std::make_pair(out.guides[bestGuide].clumpId, tieSide(out.guides[bestGuide].flags));
    const auto& members = clumpGroups.at(key);
    struct Cand {
        double dist;
        uint32_t guide;
    };
    std::vector<Cand> cands;
    cands.reserve(members.size());
    for (uint32_t g : members) {
        const glm::vec3 gp = sampleGuidePos(out, g, bestArcS);
        cands.push_back({static_cast<double>(glm::length(pos - gp)), g});
    }
    const size_t kBind = std::min<size_t>(3, cands.size());
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(kBind), cands.end(),
                      [](const Cand& a, const Cand& b) {
                          if (a.dist != b.dist) return a.dist < b.dist;
                          return a.guide < b.guide;
                      });

    binding = GroomProxyBinding{};
    binding.arcS = bestArcS;
    if (kBind == 1) {
        binding.guides[0] = cands[0].guide;
        binding.weights[0] = 1.f;
    } else {
        double wSum = 0.0;
        double ws[3]{0.0, 0.0, 0.0};
        for (size_t j = 0; j < kBind; ++j) {
            binding.guides[j] = cands[j].guide;
            ws[j] = 1.0 / (cands[j].dist + 1e-3);
            wSum += ws[j];
        }
        for (size_t j = 0; j < kBind; ++j) binding.weights[j] = static_cast<float>(ws[j] / wSum);
    }
    glm::vec3 anchor(0.f);
    for (size_t j = 0; j < kBind; ++j) anchor += binding.weights[j] * sampleGuidePos(out, binding.guides[j], bestArcS);
    binding.restOffset = pos - anchor;
}

void importCustomProxy(const fs::path& proxyPath, GroomAsset& out, const std::vector<GuideGeometry>& geom,
                       const std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>>& clumpGroups) {
    const std::string ctx = proxyPath.string();
    auto bytes = readBinaryFile(proxyPath);
    auto data = parseGlb(bytes);
    const auto* scene = data->scene ? data->scene : data->scenes;
    require(scene != nullptr, ctx + ": Missing glTF scene");

    auto visit = [&](auto& self, const cgltf_node& node) -> void {
        if (node.mesh) {
            glm::mat4 transform(1.f);
            cgltf_node_transform_world(&node, glm::value_ptr(transform));
            const glm::mat3 basis(transform);
            const float det = glm::determinant(basis);
            require(std::abs(det) > 1e-12f && isFinite(det), ctx + ": Singular proxy node transform");
            const glm::mat3 normMat = glm::transpose(glm::inverse(basis));
            for (const auto& prim : std::span(node.mesh->primitives, node.mesh->primitives_count)) {
                require(prim.type == cgltf_primitive_type_triangles, ctx + ": Proxy must use triangles only");
                const bool isMasked = prim.material && prim.material->alpha_mode == cgltf_alpha_mode_mask;
                if (prim.material) {
                    require(prim.material->alpha_mode != cgltf_alpha_mode_blend,
                            ctx + ": Proxy alpha blending is unsupported; use OPAQUE or MASK");
                }
                const auto* posAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_position, 0);
                require(posAcc && posAcc->type == cgltf_type_vec3 && posAcc->count > 0,
                        ctx + ": Proxy primitive missing vertex positions");
                const auto* nrmAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_normal, 0);
                const auto* uvAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_texcoord, 0);

                Mesh& dst = isMasked ? out.proxyMasked : out.proxyOpaque;
                const size_t baseV = dst.vertices.size();
                const size_t firstI = dst.indices.size();
                readPrimitiveIndices(prim, posAcc->count, baseV, dst.indices, ctx);

                for (size_t i = 0; i < posAcc->count; ++i) {
                    const glm::vec3 p = glm::vec3(transform * glm::vec4(glm::vec3(read(*posAcc, i)), 1.f));
                    require(isFinite(p), ctx + ": Non-finite proxy vertex " + std::to_string(i));
                    glm::vec3 n{0.f, 1.f, 0.f};
                    if (nrmAcc && nrmAcc->type == cgltf_type_vec3 && i < nrmAcc->count) {
                        n = normMat * glm::vec3(read(*nrmAcc, i));
                    }
                    glm::vec2 uv{0.f, 0.f};
                    if (uvAcc && uvAcc->type == cgltf_type_vec2 && i < uvAcc->count) {
                        uv = glm::vec2(read(*uvAcc, i));
                    }
                    dst.vertices.push_back(makeProxyVertex(p, n, {1.f, 0.f, 0.f}, uv));
                }
                // Verify non-zero area on every proxy triangle.
                for (size_t ti = firstI; ti < dst.indices.size(); ti += 3) {
                    const glm::vec3 a = dst.vertices[dst.indices[ti + 0]].position;
                    const glm::vec3 b = dst.vertices[dst.indices[ti + 1]].position;
                    const glm::vec3 c = dst.vertices[dst.indices[ti + 2]].position;
                    const float area = 0.5f * glm::length(glm::cross(b - a, c - a));
                    require(isFinite(area) && area >= 1e-8f,
                            ctx + ": Proxy triangle " + std::to_string(ti / 3) + " has zero area");
                }
            }
        }
        for (const auto* child : std::span(node.children, node.children_count)) self(self, *child);
    };
    for (const auto* root : std::span(scene->nodes, scene->nodes_count)) visit(visit, *root);

    const size_t totalTris = (out.proxyOpaque.indices.size() + out.proxyMasked.indices.size()) / 3;
    require(totalTris > 0, ctx + ": Custom proxy mesh has no triangles");
    require(totalTris <= kMaxProxyTris,
            ctx + ": Proxy exceeds " + std::to_string(kMaxProxyTris) + " triangles (" + std::to_string(totalTris) + ")");

    out.proxyBindings.reserve(out.proxyOpaque.vertices.size() + out.proxyMasked.vertices.size());
    for (const auto& v : out.proxyOpaque.vertices) {
        auto& pb = out.proxyBindings.emplace_back();
        bindProxyVertex(out, geom, clumpGroups, v.position, pb);
    }
    for (const auto& v : out.proxyMasked.vertices) {
        auto& pb = out.proxyBindings.emplace_back();
        bindProxyVertex(out, geom, clumpGroups, v.position, pb);
    }
}

void verifyCookedGroom(const GroomAsset& out, const std::string& ctx) {
    require(isFinite(out.bindGravity), ctx + ": Cooked bindGravity is non-finite");
    require(!out.guides.empty(), ctx + ": Cooked groom has no guides");
    for (size_t gi = 0; gi < out.guides.size(); ++gi) {
        const auto& g = out.guides[gi];
        require(g.pointCount >= 4 && size_t(g.firstPoint) + g.pointCount <= out.guidePoints.size(),
                ctx + ": Invalid guide point slice for guide " + std::to_string(gi));
        for (uint32_t k = 0; k < g.pointCount; ++k) {
            const auto& pt = out.guidePoints[g.firstPoint + k];
            require(isFinite(pt.restPosition) && isFinite(pt.invMass) && isFinite(pt.restBend) &&
                    isFinite(pt.restLength) && isFinite(pt.restFrame) && isFinite(pt.globalOmega) &&
                    isFinite(pt.bendCompliance) && isFinite(pt.inertiaScale) && isFinite(pt.radius),
                    ctx + ": Non-finite value in cooked guide " + std::to_string(gi) + " point " + std::to_string(k));
            if (k + 1 < g.pointCount) {
                require(pt.restLength >= kMinSegmentLength,
                        ctx + ": Zero-length cooked segment in guide " + std::to_string(gi));
            }
            const float qLen = glm::length(pt.restFrame);
            require(std::abs(qLen - 1.f) < 1e-4f,
                    ctx + ": Non-unit restFrame quaternion in guide " + std::to_string(gi));
        }
    }
    for (size_t si = 0; si < out.strands.size(); ++si) {
        const auto& s = out.strands[si];
        require(s.pointCount >= 2 && size_t(s.firstPoint) + s.pointCount <= out.strandPoints.size(),
                ctx + ": Invalid render strand slice for strand " + std::to_string(si));
        require(isFinite(s.rootRadius) && isFinite(s.tipRadius) && isFinite(s.roughnessShift) &&
                isFinite(s.cuticleTiltRad), ctx + ": Non-finite render strand metadata " + std::to_string(si));
        float wSum = 0.f;
        for (int j = 0; j < 3; ++j) {
            require(isFinite(s.weights[j]) && s.weights[j] >= 0.f,
                    ctx + ": Invalid render strand weight on strand " + std::to_string(si));
            wSum += s.weights[j];
            if (s.guides[j] != UINT32_MAX) {
                require(s.guides[j] < out.guides.size(),
                        ctx + ": Out-of-range guide binding on strand " + std::to_string(si));
            }
        }
        require(std::abs(wSum - 1.f) < 1e-4f, ctx + ": Unnormalized render strand weights on strand " + std::to_string(si));
        for (uint32_t k = 0; k < s.pointCount; ++k) {
            const auto& rp = out.strandPoints[s.firstPoint + k];
            require(isFinite(rp.restPosition) && isFinite(rp.arcS),
                    ctx + ": Non-finite render point in strand " + std::to_string(si));
        }
    }
    const size_t totalProxyTris = (out.proxyOpaque.indices.size() + out.proxyMasked.indices.size()) / 3;
    require(totalProxyTris <= kMaxProxyTris, ctx + ": Cooked proxy exceeds 8,192 triangles");
    require(out.proxyBindings.size() == out.proxyOpaque.vertices.size() + out.proxyMasked.vertices.size(),
            ctx + ": Proxy binding count does not match proxy vertex count");
    for (size_t bi = 0; bi < out.proxyBindings.size(); ++bi) {
        const auto& pb = out.proxyBindings[bi];
        require(isFinite(pb.arcS) && isFinite(pb.restOffset), ctx + ": Non-finite proxy binding " + std::to_string(bi));
        float wSum = 0.f;
        for (int j = 0; j < 3; ++j) {
            require(isFinite(pb.weights[j]) && pb.weights[j] >= 0.f,
                    ctx + ": Invalid proxy weight " + std::to_string(bi));
            if (pb.guides[j] != UINT32_MAX) require(pb.guides[j] < out.guides.size(), ctx + ": Invalid proxy guide");
            wSum += pb.weights[j];
        }
        require(std::abs(wSum - 1.f) < 1e-4f, ctx + ": Unnormalized proxy weights " + std::to_string(bi));
    }
}
} // namespace

std::vector<BodyCapsule> loadCharacterColliders(const fs::path& path, const Skeleton& skeleton) {
    const std::string ctx = path.string();
    const auto doc = readJsonFile(path);
    require(doc.is_object(), ctx + ": Root must be a JSON object");
    const int ver = doc.value("version", 1);
    require(ver == 1, ctx + ": Unsupported colliders version " + std::to_string(ver));
    require(doc.contains("capsules") && doc.at("capsules").is_array(), ctx + ": Missing capsules array");

    std::vector<BodyCapsule> result;
    const auto& caps = doc.at("capsules");
    result.reserve(caps.size());
    for (size_t i = 0; i < caps.size(); ++i) {
        const auto& c = caps[i];
        require(c.is_object(), ctx + ": Capsule " + std::to_string(i) + " must be an object");
        const std::string name = c.value("name", std::string{});
        const std::string itemCtx = ctx + " (" + (name.empty() ? "capsule " + std::to_string(i) : "capsule '" + name + "'") + ")";

        require(c.contains("joint") && c.at("joint").is_string(), itemCtx + ": Missing joint name");
        const uint32_t jointIdx = findJointIndex(skeleton, c.at("joint").get<std::string>(), itemCtx);

        require(c.contains("a") && c.contains("b"), itemCtx + ": Missing capsule endpoints a/b");
        const glm::vec3 a = readJsonVec3(c.at("a"), itemCtx + " a");
        const glm::vec3 b = readJsonVec3(c.at("b"), itemCtx + " b");
        require(c.contains("radius_a") && c.contains("radius_b"), itemCtx + ": Missing radius_a/radius_b");
        const float rA = c.at("radius_a").get<float>();
        const float rB = c.at("radius_b").get<float>();
        require(isFinite(rA) && rA > 0.f && rA <= 2.f, itemCtx + ": radius_a out of range (0, 2]");
        require(isFinite(rB) && rB > 0.f && rB <= 2.f, itemCtx + ": radius_b out of range (0, 2]");

        const float len = glm::length(b - a);
        if (len > 1e-6f) {
            require(std::abs(rB - rA) < 0.98f * len,
                    itemCtx + ": Taper slope |radius_b - radius_a| / |b - a| must be < 0.98");
        } else {
            require(std::abs(rB - rA) <= 1e-5f,
                    itemCtx + ": Zero-length sphere capsule must have matching radius_a and radius_b");
        }

        require(c.contains("layers") && c.at("layers").is_array() && !c.at("layers").empty(),
                itemCtx + ": Missing non-empty layers array");
        uint32_t mask = 0u;
        for (const auto& entry : c.at("layers")) {
            require(entry.is_string(), itemCtx + ": Layer entry must be a string");
            const std::string layerName = entry.get<std::string>();
            uint32_t bit = 0u;
            if (layerName == "hair") bit = colliderHair;
            else if (layerName == "cloth") bit = colliderCloth;
            else require(false, itemCtx + ": Unknown collider layer '" + layerName + "'");
            require((mask & bit) == 0u, itemCtx + ": Duplicate collider layer '" + layerName + "'");
            mask |= bit;
        }

        const float friction = c.value("friction", 0.35f);
        require(isFinite(friction) && friction >= 0.f && friction <= 2.f,
                itemCtx + ": friction must be finite in [0, 2]");

        BodyCapsule out{};
        out.a = a;
        out.radiusA = rA;
        out.b = b;
        out.radiusB = rB;
        out.joint = jointIdx;
        out.layers = mask;
        out.friction = friction;
        out.padding = 0u;
        result.push_back(out);
    }
    return result;
}

std::set<std::string> simExcludedGlbs(const fs::path& exportDir, const std::string& characterName) {
    std::set<std::string> excluded;
    excluded.insert(characterName + "-hair-proxy.glb");
    excluded.insert(characterName + "-cloth.glb");

    const fs::path groomJson = exportDir / (characterName + "-groom.json");
    if (fs::is_regular_file(groomJson)) {
        const auto doc = readJsonFile(groomJson);
        if (doc.is_object() && doc.contains("proxy") && doc.at("proxy").is_string()) {
            const std::string p = doc.at("proxy").get<std::string>();
            if (!p.empty()) {
                (void)localExportFile(exportDir, p, groomJson.string() + " proxy");
                require(exactFileExists(exportDir, fs::path(p)),
                        groomJson.string() + ": Missing custom proxy GLB '" + p +
                        "' (filenames must match case exactly)");
                excluded.insert(fs::path(p).filename().string());
            }
        }
    }
    const fs::path clothJson = exportDir / (characterName + "-cloth.json");
    if (fs::is_regular_file(clothJson)) {
        const auto doc = readJsonFile(clothJson);
        if (doc.is_object() && doc.contains("sim_glb") && doc.at("sim_glb").is_string()) {
            const std::string s = doc.at("sim_glb").get<std::string>();
            if (!s.empty()) {
                (void)localExportFile(exportDir, s, clothJson.string() + " sim_glb");
                require(exactFileExists(exportDir, fs::path(s)),
                        clothJson.string() + ": Missing sim_glb '" + s +
                        "' (filenames must match case exactly)");
                excluded.insert(fs::path(s).filename().string());
            }
        }
    }
    return excluded;
}

std::optional<std::string> groomFallbackPart(const fs::path& exportDir, const std::string& characterName) {
    const fs::path groomJson = exportDir / (characterName + "-groom.json");
    if (!fs::is_regular_file(groomJson)) return std::nullopt;
    const auto doc = readJsonFile(groomJson);
    if (!doc.is_object() || !doc.contains("fallback_part") || !doc.at("fallback_part").is_string()) {
        return std::nullopt;
    }
    const std::string part = doc.at("fallback_part").get<std::string>();
    if (part.empty()) return std::nullopt;
    const fs::path p(part);
    if (p.has_root_path() || p.filename().string() != part || part == "." || part == "..") {
        return std::nullopt;
    }
    return part;
}

std::optional<std::string> groomAutoSplitPrefix(const fs::path& exportDir, const std::string& characterName) {
    const fs::path groomJson = exportDir / (characterName + "-groom.json");
    if (!fs::is_regular_file(groomJson)) return std::nullopt;
    const auto doc = readJsonFile(groomJson);
    if (!doc.is_object()) return std::nullopt;
    if (doc.contains("fallback_part") && !doc.at("fallback_part").is_null()) {
        if (!doc.at("fallback_part").is_string()) return std::nullopt;
        if (!doc.at("fallback_part").get<std::string>().empty()) return std::nullopt;
    }
    std::string prefix = "m.hair-";
    if (doc.contains("fallback_material_prefix") && !doc.at("fallback_material_prefix").is_null()) {
        if (!doc.at("fallback_material_prefix").is_string()) return std::nullopt;
        const std::string p = doc.at("fallback_material_prefix").get<std::string>();
        if (!p.empty()) prefix = p;
    }
    return prefix;
}

namespace {
// Strip a trailing "." plus ASCII digits (Blender copy suffixes such as ".001").
std::string_view stripNumericSuffix(std::string_view name) {
    const size_t dot = name.rfind('.');
    if (dot == std::string_view::npos || dot + 1 >= name.size()) return name;
    for (size_t i = dot + 1; i < name.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(name[i]))) return name;
    }
    return name.substr(0, dot);
}

std::string joinNames(const std::vector<std::string>& names) {
    std::string out;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i) out += ", ";
        out += names[i];
    }
    return out;
}
} // namespace

GroomAsset cookGroom(const fs::path& groomJsonPath, const std::string& characterName, const Skeleton& skeleton,
                     std::span<const CharacterPartInfo> parts, std::span<const BodyCapsule> allColliders) {
    const std::string jsonCtx = groomJsonPath.string();
    const fs::path exportDir = groomJsonPath.parent_path();
    const auto doc = readJsonFile(groomJsonPath);
    require(doc.is_object(), jsonCtx + ": Root must be a JSON object");
    require(doc.value("version", 1) == 1, jsonCtx + ": Unsupported groom version");

    // Optional skeleton joint manifest verification.
    if (doc.contains("joints")) {
        const auto& jArr = doc.at("joints");
        require(jArr.is_array(), jsonCtx + ": joints must be an array of joint names");
        require(jArr.size() == skeleton.size(),
                jsonCtx + ": Skeleton joint count does not match (" + std::to_string(jArr.size()) +
                " vs " + std::to_string(skeleton.size()) + ")");
        std::set<std::string> seen;
        for (size_t i = 0; i < jArr.size(); ++i) {
            require(jArr[i].is_string(), jsonCtx + ": joints[" + std::to_string(i) + "] must be a string");
            const std::string jName = jArr[i].get<std::string>();
            require(seen.insert(jName).second, jsonCtx + ": Duplicate joint name in skeleton manifest: " + jName);
            findJointIndex(skeleton, jName, jsonCtx + " (skeleton does not match)");
        }
    }

    require(doc.contains("buffer") && doc.at("buffer").is_string(), jsonCtx + ": Missing buffer filename");
    const fs::path binPath = localExportFile(exportDir, doc.at("buffer").get<std::string>(), jsonCtx + " buffer");
    const std::string binCtx = binPath.string();

    require(doc.contains("root_joint") && doc.at("root_joint").is_string(), jsonCtx + ": Missing root_joint");
    const std::string rootJointName = doc.at("root_joint").get<std::string>();
    const uint32_t rootJoint = findJointIndex(skeleton, rootJointName, jsonCtx + " root_joint");

    uint32_t tieJoint = UINT32_MAX;
    if (doc.contains("tie_joint") && !doc.at("tie_joint").is_null()) {
        require(doc.at("tie_joint").is_string(), jsonCtx + ": tie_joint must be a string or null");
        const std::string tj = doc.at("tie_joint").get<std::string>();
        if (!tj.empty()) {
            tieJoint = findJointIndex(skeleton, tj, jsonCtx + " tie_joint");
            require(tieJoint == rootJoint,
                    jsonCtx + ": tie_joint '" + tj + "' differs from root_joint '" + rootJointName +
                    "' (a tie that moves independently of root_joint is not supported; leave tie_joint null or match root_joint)");
        }
    }

    // Resolve optional hair-card fallback mesh index.
    // Empty strings for fallback_part or fallback_material_prefix are treated as null (L3).
    std::string prefix = "m.hair-";
    if (doc.contains("fallback_material_prefix") && !doc.at("fallback_material_prefix").is_null()) {
        require(doc.at("fallback_material_prefix").is_string(),
                jsonCtx + ": fallback_material_prefix must be a string or null");
        const std::string configured = doc.at("fallback_material_prefix").get<std::string>();
        if (!configured.empty()) prefix = configured;
    }
    std::string partName;
    if (doc.contains("fallback_part") && !doc.at("fallback_part").is_null()) {
        require(doc.at("fallback_part").is_string(), jsonCtx + ": fallback_part must be a string or null");
        partName = doc.at("fallback_part").get<std::string>();
    }

    const CharacterPartInfo* assembledPart = nullptr;
    for (const auto& p : parts) {
        if (p.isAssembled) {
            assembledPart = &p;
            break;
        }
    }

    auto requireExclusiveHairMesh = [&](const CharacterPartInfo& p, bool picksMasked) {
        const auto& mats = picksMasked ? p.maskedMaterialNames : p.solidMaterialNames;
        bool hasAnyCard = false;
        std::vector<std::string> otherMats;
        for (const auto& m : mats) {
            if (isHairCardMaterial(m, prefix)) hasAnyCard = true;
            else otherMats.push_back(m);
        }
        if (!otherMats.empty() || !hasAnyCard) {
            const std::string meshKind = picksMasked ? "'s masked mesh" : "'s solid mesh";
            if (!hasAnyCard) {
                require(false,
                        jsonCtx + ": " + p.filename + meshKind + " holds no hair-card material (" +
                        joinNames(otherMats) + " not matching '" + prefix +
                        "'; check fallback_material_prefix); fallbackMeshIndex must name a mesh that holds "
                        "only hair cards (move the hair cards into a dedicated fallback_part GLB)");
            }
            require(false,
                    jsonCtx + ": " + p.filename + meshKind + " holds non-hair-card material(s) (" +
                    joinNames(otherMats) + ") alongside hair cards; fallbackMeshIndex must name a mesh that "
                    "holds only hair cards (move hair cards into a dedicated fallback_part GLB, put the hair "
                    "cards in a glTF mesh of their own in the same file, or move those materials out of that "
                    "mesh; if they are hair cards not matching '" + prefix +
                    "'; check fallback_material_prefix)");
        }
    };

    uint32_t fallbackMeshIndex = UINT32_MAX;
    if (!partName.empty()) {
        const fs::path fbRel(partName);
        require(!fbRel.has_root_path() && fbRel.filename().string() == partName &&
                partName != "." && partName != "..",
                jsonCtx + ": fallback_part '" + partName +
                "' must be a plain filename in the export folder, not a path with folders");
        require(partName != "skeleton.glb",
                jsonCtx + ": fallback_part 'skeleton.glb' cannot name the skeleton file "
                "(skeleton.glb has no drawable mesh)");
        const auto excluded = simExcludedGlbs(exportDir, characterName);
        require(!excluded.contains(partName),
                jsonCtx + ": fallback_part '" + partName +
                "' is a simulation input and cannot be used as a drawable hair-card fallback");
        require(exactFileExists(exportDir, fbRel),
                jsonCtx + ": fallback_part '" + partName +
                "' is missing from the export folder (filenames must match case exactly)");

        const CharacterPartInfo* fallbackPart = nullptr;
        for (const auto& p : parts) {
            if (p.filename == partName) {
                fallbackPart = &p;
                break;
            }
        }
        require(fallbackPart != nullptr,
                jsonCtx + ": fallback_part '" + partName + "' is not a drawable .glb character mesh");

        const bool hasMaskedHair = std::ranges::any_of(fallbackPart->maskedMaterialNames, [&](const std::string& m) {
            return isHairCardMaterial(m, prefix);
        });
        const bool hasSolidHair = std::ranges::any_of(fallbackPart->solidMaterialNames, [&](const std::string& m) {
            return isHairCardMaterial(m, prefix);
        });
        const bool picksMasked = (hasMaskedHair || hasSolidHair)
            ? hasMaskedHair
            : (fallbackPart->maskedMeshIndex != UINT32_MAX);
        fallbackMeshIndex = picksMasked ? fallbackPart->maskedMeshIndex : fallbackPart->solidMeshIndex;
        require(fallbackMeshIndex != UINT32_MAX,
                jsonCtx + ": fallback_part '" + partName + "' has no drawable mesh");

        if (assembledPart && assembledPart != fallbackPart) {
            std::vector<std::string> dupCards;
            for (const auto& m : assembledPart->maskedMaterialNames) {
                if (isHairCardMaterial(m, prefix)) dupCards.push_back(m);
            }
            for (const auto& m : assembledPart->solidMaterialNames) {
                if (isHairCardMaterial(m, prefix)) dupCards.push_back(m);
            }
            if (!dupCards.empty()) {
                require(false,
                        jsonCtx + ": " + assembledPart->filename + " holds hair-card material(s) (" +
                        joinNames(dupCards) + ") matching '" + prefix + "' while fallback_part '" +
                        fallbackPart->filename + "' is also loaded; the hair cards would be drawn twice "
                        "(remove hair cards from " + assembledPart->filename + " or omit fallback_part)");
            }

            // M2/L2: refuse any m.hair-* material duplicated across assembled file and fallback_part
            // (cards, tie cord, brows/lashes alike), ignoring trailing ".digits" suffixes (e.g. ".001").
            auto collectHairByBase = [](const CharacterPartInfo& p) {
                std::map<std::string, std::string> out;
                for (const auto& m : p.maskedMaterialNames) {
                    if (m.starts_with("m.hair-")) out.emplace(std::string(stripNumericSuffix(m)), m);
                }
                for (const auto& m : p.solidMaterialNames) {
                    if (m.starts_with("m.hair-")) out.emplace(std::string(stripNumericSuffix(m)), m);
                }
                return out;
            };
            const auto assembledHair = collectHairByBase(*assembledPart);
            const auto fallbackHair = collectHairByBase(*fallbackPart);
            std::vector<std::string> sharedHair;
            for (const auto& [baseName, asmName] : assembledHair) {
                if (const auto it = fallbackHair.find(baseName); it != fallbackHair.end()) {
                    if (asmName == it->second) sharedHair.push_back(asmName);
                    else sharedHair.push_back(asmName + " / " + it->second);
                }
            }
            if (!sharedHair.empty()) {
                require(false,
                        jsonCtx + ": material(s) (" + joinNames(sharedHair) + ") appear in both " +
                        assembledPart->filename + " and fallback_part '" + fallbackPart->filename +
                        "'; duplicate geometry would be drawn twice (remove the duplicate from one file)");
            }
        }

        // L1: run exclusive hair-card mesh check on the chosen mesh in every layout.
        requireExclusiveHairMesh(*fallbackPart, picksMasked);
        require(!(hasMaskedHair && hasSolidHair),
                jsonCtx + ": " + fallbackPart->filename +
                " holds hair-card materials in both its solid mesh and its masked mesh; "
                "fallbackMeshIndex can name only one mesh so the solid cards would stay drawn under strands "
                "(keep hair cards in one mesh, or rename non-card materials to m.hair-tie* / m.hair-brow* / m.hair-lash*)");

        // Print one line whenever a separate fallback_part holds any non-hair material
        // (neither m.hair-* nor matching fallback_material_prefix).
        if (fallbackPart != assembledPart) {
            std::vector<std::string> nonHairMats;
            auto collectNonHair = [&](const std::vector<std::string>& mats) {
                for (const auto& m : mats) {
                    if (!m.starts_with("m.hair-") && !isHairCardMaterial(m, prefix) &&
                        std::ranges::find(nonHairMats, m) == nonHairMats.end()) {
                        nonHairMats.push_back(m);
                    }
                }
            };
            collectNonHair(fallbackPart->solidMaterialNames);
            collectNonHair(fallbackPart->maskedMaterialNames);
            collectNonHair(fallbackPart->clearMaterialNames);
            if (!nonHairMats.empty()) {
                std::cout << characterName << ": fallback_part '" << fallbackPart->filename
                          << "' holds non-hair material(s) (" << joinNames(nonHairMats) << ")\n";
            }
        }
    } else {
        const CharacterPartInfo* firstHairPart = nullptr;
        for (const auto& p : parts) {
            const bool hasMaskedHair = std::ranges::any_of(p.maskedMaterialNames, [&](const std::string& m) {
                return isHairCardMaterial(m, prefix);
            });
            const bool hasSolidHair = std::ranges::any_of(p.solidMaterialNames, [&](const std::string& m) {
                return isHairCardMaterial(m, prefix);
            });
            if (!hasMaskedHair && !hasSolidHair) continue;

            firstHairPart = &p;
            const bool picksMasked = hasMaskedHair;
            fallbackMeshIndex = picksMasked ? p.maskedMeshIndex : p.solidMeshIndex;
            // L1: enforce exclusive hair-card mesh in every layout (assembled and separate parts alike).
            requireExclusiveHairMesh(p, picksMasked);
            require(!(hasMaskedHair && hasSolidHair),
                    jsonCtx + ": " + p.filename +
                    " holds hair-card materials in both its solid mesh and its masked mesh; "
                    "fallbackMeshIndex can name only one mesh so the solid cards would stay drawn under strands "
                    "(keep hair cards in one mesh, or rename non-card materials to m.hair-tie* / m.hair-brow* / m.hair-lash*)");
            break;
        }
        // M1: after splitting an assembled file, refuse if the main model still holds any
        // non-excluded m.hair- material that the configured fallback_material_prefix did not match.
        for (const auto& p : parts) {
            if (p.splitHairPrefix.empty()) continue;
            std::vector<std::string> leftBehind;
            auto collectLeftBehind = [&](const std::vector<std::string>& mats) {
                for (const auto& m : mats) {
                    if (m.starts_with("m.hair-") && !isNonCardHairMaterial(m) &&
                        std::ranges::find(leftBehind, m) == leftBehind.end()) {
                        leftBehind.push_back(m);
                    }
                }
            };
            collectLeftBehind(p.maskedMaterialNames);
            collectLeftBehind(p.solidMaterialNames);
            if (!leftBehind.empty()) {
                require(false,
                        jsonCtx + ": " + p.filename + " still holds hair-card material(s) (" +
                        joinNames(leftBehind) + ") not matching fallback_material_prefix '" + prefix +
                        "' in " + groomJsonPath.filename().string() +
                        " (widen fallback_material_prefix, remove those cards, or if a material is not a hair card "
                        "rename it out of 'm.hair-' so it is not left drawn under strands)");
            }
        }
        // L3: refuse a second character part that also holds hair-card materials when no fallback_part is named.
        if (firstHairPart != nullptr) {
            for (const auto& p : parts) {
                if (&p == firstHairPart) continue;
                const bool otherMasked = std::ranges::any_of(p.maskedMaterialNames, [&](const std::string& m) {
                    return isHairCardMaterial(m, prefix);
                });
                const bool otherSolid = std::ranges::any_of(p.solidMaterialNames, [&](const std::string& m) {
                    return isHairCardMaterial(m, prefix);
                });
                if (otherMasked || otherSolid) {
                    require(false,
                            jsonCtx + ": hair-card materials matching '" + prefix +
                            "' appear in more than one part (" + firstHairPart->filename + " and " +
                            p.filename + "); fallbackMeshIndex can name only one mesh so the second part's cards "
                            "would stay drawn under strands (merge hair cards into one part, remove the duplicate, "
                            "or if a material is not a hair card rename it out of 'm.hair-')");
                }
            }
        }
    }
    // In every layout, print one notice naming any non-excluded m.hair- or prefix-matching card
    // material outside the chosen fallback mesh so leftover cards never pass silently.
    {
        std::vector<std::string> unhiddenCards;
        bool anyMatchedPrefix = false;
        bool anyMissedPrefix = false;
        auto collectUnhidden = [&](const CharacterPartInfo& p, uint32_t meshIdx,
                                   const std::vector<std::string>& mats) {
            if (meshIdx == UINT32_MAX || meshIdx == fallbackMeshIndex) return;
            for (const auto& m : mats) {
                if ((m.starts_with("m.hair-") || isHairCardMaterial(m, prefix)) && !isNonCardHairMaterial(m)) {
                    if (isHairCardMaterial(m, prefix)) anyMatchedPrefix = true;
                    else anyMissedPrefix = true;
                    const std::string item = m + " in " + p.filename;
                    if (std::ranges::find(unhiddenCards, item) == unhiddenCards.end()) {
                        unhiddenCards.push_back(item);
                    }
                }
            }
        };
        for (const auto& p : parts) {
            collectUnhidden(p, p.solidMeshIndex, p.solidMaterialNames);
            collectUnhidden(p, p.maskedMeshIndex, p.maskedMaterialNames);
        }
        if (!unhiddenCards.empty()) {
            std::cout << characterName << ": hair-card material(s) left outside fallbackMeshIndex ("
                      << joinNames(unhiddenCards) << "; ";
            if (anyMissedPrefix && !anyMatchedPrefix) {
                std::cout << "check fallback_material_prefix '" << prefix
                          << "' in " << groomJsonPath.filename().string() << ")\n";
            } else if (anyMatchedPrefix && !anyMissedPrefix) {
                std::cout << "put the cards in one mesh or rename the material out of the card names)\n";
            } else {
                std::cout << "check fallback_material_prefix '" << prefix
                          << "' in " << groomJsonPath.filename().string()
                          << ", or put the cards in one mesh / rename the material out of the card names)\n";
            }
        }
    }
    if (fallbackMeshIndex == UINT32_MAX) {
        std::cout << characterName << ": no hair-card fallback mesh recorded\n";
    }

    const glm::vec3 bindGravity = doc.contains("bind_gravity")
        ? readJsonVec3(doc.at("bind_gravity"), jsonCtx + " bind_gravity")
        : glm::vec3(0.f, -9.81f, 0.f);

    const float freqFalloff = doc.value("frequency_tip_falloff", 0.55f);
    require(isFinite(freqFalloff) && freqFalloff >= 0.f && freqFalloff <= 0.99f,
            jsonCtx + ": frequency_tip_falloff must be in [0, 0.99]");

    bool hasTieBall = false;
    glm::dvec3 tieBallPos(0.0);
    double tieBallRadius = 0.025;
    if (doc.contains("tie") && !doc.at("tie").is_null()) {
        const auto& tie = doc.at("tie");
        require(tie.is_object() && tie.contains("position"), jsonCtx + ": tie must be an object with position");
        tieBallPos = glm::dvec3(readJsonVec3(tie.at("position"), jsonCtx + " tie.position"));
        tieBallRadius = static_cast<double>(tie.value("radius", 0.025f));
        require(std::isfinite(tieBallRadius) && tieBallRadius >= 0.0, jsonCtx + ": tie.radius must be finite >= 0");
        hasTieBall = true;
    }

    const uint32_t guideCount = doc.at("guide_count").get<uint32_t>();
    const uint32_t guidePts = doc.at("guide_points_per_strand").get<uint32_t>();
    const uint32_t strandCount = doc.at("strand_count").get<uint32_t>();
    const uint32_t strandPts = doc.at("strand_points_per_strand").get<uint32_t>();
    require(guideCount >= 1u && guideCount <= 16384u, jsonCtx + ": guide_count out of range [1, 16384]");
    require(guidePts == 4u || guidePts == 8u || guidePts == 16u || guidePts == 32u,
            jsonCtx + ": guide_points_per_strand must be 4, 8, 16, or 32");
    require(strandCount <= 200000u, jsonCtx + ": strand_count out of range [0, 200000]");
    require(strandPts >= 2u && strandPts <= 64u, jsonCtx + ": strand_points_per_strand out of range [2, 64]");

    // Read binary curve buffer.
    const std::vector<uint8_t> raw = readBinaryFile(binPath);
    const size_t expectedSize = sizeof(SourceGroomHeader)
        + size_t(guideCount) * sizeof(SourceGuideHeader)
        + size_t(guideCount) * size_t(guidePts) * 12u
        + size_t(strandCount) * sizeof(SourceStrandHeader)
        + size_t(strandCount) * size_t(strandPts) * 12u;
    require(raw.size() == expectedSize,
            binCtx + ": Binary size mismatch (got " + std::to_string(raw.size()) +
            ", expected " + std::to_string(expectedSize) + ")");

    size_t offset = 0;
    auto readSpan = [&](void* dst, size_t bytes) {
        if (bytes) std::memcpy(dst, raw.data() + offset, bytes);
        offset += bytes;
    };

    SourceGroomHeader hdr{};
    readSpan(&hdr, sizeof(hdr));
    require(hdr.magic == kGroomSrcMagic && hdr.version == kGroomSrcVersion,
            binCtx + ": Invalid groom binary header magic or version");
    require(hdr.guideCount == guideCount && hdr.guidePointsPerStrand == guidePts &&
            hdr.strandCount == strandCount && hdr.strandPointsPerStrand == strandPts,
            binCtx + ": Binary header counts do not match " + groomJsonPath.filename().string());

    std::vector<SourceGuideHeader> srcGuides(guideCount);
    readSpan(srcGuides.data(), srcGuides.size() * sizeof(SourceGuideHeader));
    std::vector<glm::vec3> srcGuidePts(size_t(guideCount) * guidePts);
    readSpan(srcGuidePts.data(), srcGuidePts.size() * sizeof(glm::vec3));

    std::vector<SourceStrandHeader> srcStrands(strandCount);
    readSpan(srcStrands.data(), srcStrands.size() * sizeof(SourceStrandHeader));
    std::vector<glm::vec3> srcStrandPts(size_t(strandCount) * strandPts);
    readSpan(srcStrandPts.data(), srcStrandPts.size() * sizeof(glm::vec3));

    GroomAsset out{};
    out.skeletonKey = skeletonCompatibilityKey(skeleton);
    out.rootJoint = rootJoint;
    out.tieJoint = tieJoint;
    out.fallbackMeshIndex = fallbackMeshIndex;
    out.bindGravity = bindGravity;
    out.guides.reserve(guideCount);
    out.guidePoints.reserve(size_t(guideCount) * guidePts);

    std::vector<GuideGeometry> geom(guideCount);
    std::map<std::pair<uint32_t, uint32_t>, std::vector<uint32_t>> clumpGroups;

    // 1. Process guides: validate, compute rest lengths, Bishop frames, signed rest bends and solver values.
    for (uint32_t gi = 0; gi < guideCount; ++gi) {
        const auto& sg = srcGuides[gi];
        const std::string gCtx = binCtx + " guide " + std::to_string(gi);
        require((sg.flags & ~kValidGuideFlags) == 0u, gCtx + ": Unknown guide flag bits");
        require(!((sg.flags & groomPinnedAtTie) && (sg.flags & groomBrushTail)),
                gCtx + ": Guide cannot set both pinned_at_tie and brush_tail");
        require(!(sg.flags & kFlagHasTiePin) || (sg.flags & groomPinnedAtTie),
                gCtx + ": has_tie_pin requires pinned_at_tie");
        require(isFinite(sg.frequencyHz) && sg.frequencyHz >= 0.f && sg.frequencyHz <= 100.f,
                gCtx + ": frequency_hz out of range [0, 100]");
        require(isFinite(sg.bendCompliance) && sg.bendCompliance >= 0.f, gCtx + ": bend_compliance must be >= 0");
        require(isFinite(sg.inertiaScale) && sg.inertiaScale >= 0.f && sg.inertiaScale <= 1.f,
                gCtx + ": inertia_scale out of range [0, 1]");
        require(isFinite(sg.rootRadius) && sg.rootRadius > 0.f && sg.rootRadius <= 0.01f,
                gCtx + ": root_radius out of range (0, 0.01]");
        require(isFinite(sg.tipRadius) && sg.tipRadius > 0.f && sg.tipRadius <= 0.01f,
                gCtx + ": tip_radius out of range (0, 0.01]");
        const glm::vec3 tiePinF{sg.tiePin[0], sg.tiePin[1], sg.tiePin[2]};
        require(isFinite(tiePinF), gCtx + ": tie_pin contains non-finite value");

        auto& gg = geom[gi];
        gg.pts.resize(guidePts);
        for (uint32_t k = 0; k < guidePts; ++k) {
            const glm::vec3 p = srcGuidePts[size_t(gi) * guidePts + k];
            require(isFinite(p), gCtx + " point " + std::to_string(k) + ": Non-finite position");
            gg.pts[k] = glm::dvec3(p);
            gg.boxMin = glm::min(gg.boxMin, gg.pts[k]);
            gg.boxMax = glm::max(gg.boxMax, gg.pts[k]);
        }

        std::vector<double> segLens(guidePts, 0.0);
        std::vector<double> cumLens(guidePts, 0.0);
        gg.ft.resize(guidePts);
        double totalLen = 0.0;
        double maxSegLen = 0.0;
        for (uint32_t k = 0; k + 1u < guidePts; ++k) {
            const glm::dvec3 d = gg.pts[k + 1u] - gg.pts[k];
            const double len = glm::length(d);
            require(std::isfinite(len) && len >= static_cast<double>(kMinSegmentLength),
                    gCtx + " segment " + std::to_string(k) + ": Zero-length guide segment (" + std::to_string(len) + " m)");
            segLens[k] = len;
            totalLen += len;
            cumLens[k + 1u] = totalLen;
            maxSegLen = std::max(maxSegLen, len);
            gg.ft[k] = d / len;
        }
        gg.ft[guidePts - 1u] = gg.ft[guidePts - 2u];
        gg.root = gg.pts.front();
        gg.mid = gg.pts[guidePts / 2u];
        gg.tip = gg.pts.back();

        // Doubly-pinned reach feasibility check.
        if (sg.flags & groomPinnedAtTie) {
            const double remMin = std::max(0.0, 2.0 * maxSegLen - totalLen);
            if (sg.flags & kFlagHasTiePin) {
                const glm::dvec3 pinEnd(tiePinF);
                const double pinDist = glm::length(pinEnd - gg.pts.front());
                require(totalLen + 1e-5 >= pinDist,
                        gCtx + ": Pinned at both ends and cannot reach tie_pin (curve length " +
                        std::to_string(totalLen) + " m < pin distance " + std::to_string(pinDist) + " m)");
                require(remMin <= pinDist + 1e-5,
                        gCtx + ": Pinned at both ends violates polygon inequality (min reach " +
                        std::to_string(remMin) + " m > pin distance " + std::to_string(pinDist) + " m)");
                const double tipErr = glm::length(gg.pts.back() - pinEnd);
                require(tipErr <= 1e-3,
                        gCtx + ": Pinned guide tip does not match tie_pin (offset " + std::to_string(tipErr) + " m)");
            }
            if (hasTieBall) {
                const double distToCenter = glm::length(tieBallPos - gg.pts.front());
                const double minRequired = std::max(0.0, distToCenter - tieBallRadius);
                require(totalLen + 1e-5 >= minRequired,
                        gCtx + ": Pinned at both ends and cannot reach tie (curve length " +
                        std::to_string(totalLen) + " m < required distance " + std::to_string(minRequired) + " m)");
                const double tipToTie = glm::length(gg.pts.back() - tieBallPos);
                require(tipToTie <= tieBallRadius + 1e-3,
                        gCtx + ": Pinned guide tip lies outside tie radius (" +
                        std::to_string(tipToTie) + " m > " + std::to_string(tieBallRadius) + " m)");
            }
        }

        // Parallel-transported Bishop frames in double precision.
        gg.fu.resize(guidePts);
        gg.fv.resize(guidePts);
        const glm::dvec3 t0 = gg.ft[0];
        const glm::dvec3 ref = std::abs(t0.x) < 0.85 ? glm::dvec3(1.0, 0.0, 0.0) : glm::dvec3(0.0, 1.0, 0.0);
        gg.fu[0] = glm::normalize(glm::cross(ref, t0));
        gg.fv[0] = glm::cross(t0, gg.fu[0]);
        for (uint32_t k = 1u; k < guidePts; ++k) {
            const glm::dvec3 tPrev = gg.ft[k - 1u];
            const glm::dvec3 tCurr = gg.ft[k];
            const glm::dvec3 axis = glm::cross(tPrev, tCurr);
            const double sinA = glm::length(axis);
            const double cosA = std::clamp(glm::dot(tPrev, tCurr), -1.0, 1.0);
            glm::dvec3 u = gg.fu[k - 1u];
            if (sinA > 1e-7) {
                const glm::dvec3 ax = axis / sinA;
                u = u * cosA + glm::cross(ax, u) * sinA + ax * (glm::dot(ax, u) * (1.0 - cosA));
            }
            u -= tCurr * glm::dot(u, tCurr);
            const double ul = glm::length(u);
            if (ul > 1e-8) {
                u /= ul;
            } else {
                const glm::dvec3 r = std::abs(tCurr.x) < 0.85 ? glm::dvec3(1.0, 0.0, 0.0) : glm::dvec3(0.0, 1.0, 0.0);
                u = glm::normalize(glm::cross(r, tCurr));
            }
            gg.fu[k] = u;
            gg.fv[k] = glm::cross(tCurr, u);
        }

        const uint32_t firstPt = static_cast<uint32_t>(out.guidePoints.size());
        const double omegaRoot = 2.0 * kPi * static_cast<double>(sg.frequencyHz);
        glm::vec4 prevQuat{0.f, 0.f, 0.f, 1.f};
        for (uint32_t k = 0; k < guidePts; ++k) {
            const double s = totalLen > 0.0 ? (cumLens[k] / totalLen)
                                            : (static_cast<double>(k) / static_cast<double>(guidePts - 1u));
            glm::vec3 bend{0.f};
            if (k > 0u && k + 1u < guidePts) {
                const glm::dvec3 dt = gg.ft[k] - gg.ft[k - 1u];
                bend = {
                    static_cast<float>(glm::dot(gg.fu[k - 1u], dt)),
                    static_cast<float>(glm::dot(gg.fv[k - 1u], dt)),
                    static_cast<float>(glm::dot(gg.ft[k - 1u], dt)),
                };
            }
            glm::vec4 q = quatFromBasis(gg.fu[k], gg.fv[k], gg.ft[k]);
            if (k > 0u && glm::dot(q, prevQuat) < 0.f) q = -q;
            prevQuat = q;

            const bool pinned = (k == 0u) || (((sg.flags & groomPinnedAtTie) != 0u) && (k + 1u == guidePts));
            GroomGuidePoint gp{};
            gp.restPosition = glm::vec3(gg.pts[k]);
            gp.invMass = pinned ? 0.f : 1.f;
            gp.restBend = bend;
            gp.restLength = static_cast<float>(segLens[k]);
            gp.restFrame = q;
            gp.globalOmega = static_cast<float>(omegaRoot * (1.0 - static_cast<double>(freqFalloff) * s));
            gp.bendCompliance = sg.bendCompliance;
            gp.inertiaScale = sg.inertiaScale;
            gp.radius = static_cast<float>(glm::mix(static_cast<double>(sg.rootRadius),
                                                    static_cast<double>(sg.tipRadius), s));
            out.guidePoints.push_back(gp);
        }

        GroomGuideStrand gs{};
        gs.firstPoint = firstPt;
        gs.pointCount = guidePts;
        gs.clumpId = sg.clumpId;
        gs.flags = sg.flags & kValidStrandFlags; // strip input-only has_tie_pin bit
        out.guides.push_back(gs);
        clumpGroups[{sg.clumpId, tieSide(gs.flags)}].push_back(gi);
    }

    // 2. Compute up to 4 nearest sibling guide neighbors inside each (clumpId, tieSide) group.
    for (const auto& [key, members] : clumpGroups) {
        (void)key;
        const size_t m = members.size();
        if (m <= 1) continue;
        std::vector<std::pair<double, uint32_t>> dists;
        dists.reserve(m - 1);
        for (uint32_t gi : members) {
            dists.clear();
            for (uint32_t gj : members) {
                if (gj == gi) continue;
                dists.emplace_back(guideDistanceSq(geom[gi], geom[gj]), gj);
            }
            const size_t keep = std::min<size_t>(4, dists.size());
            std::partial_sort(dists.begin(), dists.begin() + static_cast<std::ptrdiff_t>(keep), dists.end());
            for (size_t k = 0; k < keep; ++k) out.guides[gi].neighbors[k] = dists[k].second;
        }
    }

    // 3. Process render strands, validate/compute bindings, then stratify into nested order.
    struct PendingStrand {
        GroomRenderStrand header;
        std::vector<GroomRenderPoint> points;
        uint32_t originalIndex{};
    };
    std::vector<PendingStrand> pending;
    pending.reserve(strandCount);

    for (uint32_t si = 0; si < strandCount; ++si) {
        const auto& ss = srcStrands[si];
        const std::string sCtx = binCtx + " render strand " + std::to_string(si);
        require((ss.flags & ~kValidStrandFlags) == 0u, sCtx + ": Unknown render strand flag bits");
        require(!((ss.flags & groomPinnedAtTie) && (ss.flags & groomBrushTail)),
                sCtx + ": Render strand cannot set both pinned_at_tie and brush_tail");
        require(isFinite(ss.rootRadius) && ss.rootRadius > 0.f && ss.rootRadius <= 0.01f,
                sCtx + ": root_radius out of range (0, 0.01]");
        require(isFinite(ss.tipRadius) && ss.tipRadius > 0.f && ss.tipRadius <= 0.01f,
                sCtx + ": tip_radius out of range (0, 0.01]");
        require(isFinite(ss.roughnessShift) && ss.roughnessShift >= -0.5f && ss.roughnessShift <= 0.5f,
                sCtx + ": roughness_shift out of range [-0.5, 0.5]");
        require(isFinite(ss.cuticleTiltDegrees) && ss.cuticleTiltDegrees >= -15.f && ss.cuticleTiltDegrees <= 15.f,
                sCtx + ": cuticle_tilt_degrees out of range [-15, 15]");

        PendingStrand ps{};
        ps.originalIndex = si;
        ps.points.resize(strandPts);
        std::vector<double> cumLens(strandPts, 0.0);
        double totalLen = 0.0;
        for (uint32_t k = 0; k < strandPts; ++k) {
            const glm::vec3 p = srcStrandPts[size_t(si) * strandPts + k];
            require(isFinite(p), sCtx + " point " + std::to_string(k) + ": Non-finite position");
            ps.points[k].restPosition = p;
            if (k > 0u) {
                const double len = glm::length(glm::dvec3(p) - glm::dvec3(ps.points[k - 1u].restPosition));
                require(std::isfinite(len) && len >= static_cast<double>(kMinSegmentLength),
                        sCtx + " segment " + std::to_string(k - 1u) + ": Zero-length render strand segment (" +
                        std::to_string(len) + " m)");
                totalLen += len;
                cumLens[k] = totalLen;
            }
        }
        for (uint32_t k = 0; k < strandPts; ++k) {
            ps.points[k].arcS = k + 1u == strandPts ? 1.f : static_cast<float>(cumLens[k] / totalLen);
        }

        const uint32_t sSide = tieSide(ss.flags);
        const bool explicitBinding = (ss.guides[0] != UINT32_MAX || ss.guides[1] != UINT32_MAX ||
                                      ss.guides[2] != UINT32_MAX);
        uint32_t boundGuides[3]{UINT32_MAX, UINT32_MAX, UINT32_MAX};
        float boundWeights[3]{0.f, 0.f, 0.f};

        if (explicitBinding) {
            require(ss.guides[0] != UINT32_MAX, sCtx + ": First guide slot cannot be empty when binding explicitly");
            double wSum = 0.0;
            int outSlot = 0;
            for (int j = 0; j < 3; ++j) {
                const uint32_t g = ss.guides[j];
                const float w = ss.weights[j];
                require(isFinite(w) && w >= 0.f, sCtx + ": Invalid guide weight in slot " + std::to_string(j));
                if (g == UINT32_MAX) {
                    require(w == 0.f, sCtx + ": Unused guide slot " + std::to_string(j) + " must have zero weight");
                    continue;
                }
                require(g < guideCount,
                        sCtx + ": Guide index " + std::to_string(g) + " exceeds guide_count " + std::to_string(guideCount));
                for (int prev = 0; prev < outSlot; ++prev) {
                    require(boundGuides[prev] != g, sCtx + ": Duplicate guide index " + std::to_string(g));
                }
                const auto& gHdr = out.guides[g];
                require(gHdr.clumpId == ss.clumpId,
                        sCtx + ": Bound across clumps (strand clump " + std::to_string(ss.clumpId) +
                        ", guide " + std::to_string(g) + " clump " + std::to_string(gHdr.clumpId) + ")");
                require(tieSide(gHdr.flags) == sSide,
                        sCtx + ": Bound across the tie (strand flags " + std::to_string(ss.flags) +
                        ", guide " + std::to_string(g) + " flags " + std::to_string(gHdr.flags) + ")");
                boundGuides[outSlot] = g;
                boundWeights[outSlot] = w;
                wSum += static_cast<double>(w);
                ++outSlot;
            }
            require(outSlot >= 1 && wSum > 1e-6, sCtx + ": Positive guide weight sum required");
            for (int j = 0; j < outSlot; ++j) {
                boundWeights[j] = static_cast<float>(static_cast<double>(boundWeights[j]) / wSum);
            }
        } else {
            const auto it = clumpGroups.find({ss.clumpId, sSide});
            require(it != clumpGroups.end() && !it->second.empty(),
                    sCtx + ": No guide available in clump " + std::to_string(ss.clumpId) +
                    " on matching tie side " + std::to_string(sSide));
            const auto& members = it->second;
            const glm::dvec3 r0(ps.points.front().restPosition);
            const glm::dvec3 rm(ps.points[strandPts / 2u].restPosition);
            const glm::dvec3 rt(ps.points.back().restPosition);
            const size_t kBind = ((ss.flags & groomHeroWisp) != 0u || members.size() < 3) ? 1u : 3u;
            std::vector<std::pair<double, uint32_t>> cands;
            cands.reserve(members.size());
            for (uint32_t g : members) cands.emplace_back(pointToGuideDistanceSq(r0, rm, rt, geom[g]), g);
            std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(kBind), cands.end());
            if (kBind == 1u) {
                boundGuides[0] = cands[0].second;
                boundWeights[0] = 1.f;
            } else {
                double wSum = 0.0;
                double ws[3]{0.0, 0.0, 0.0};
                for (size_t j = 0; j < kBind; ++j) {
                    boundGuides[j] = cands[j].second;
                    ws[j] = 1.0 / (std::sqrt(cands[j].first) + 1e-3);
                    wSum += ws[j];
                }
                for (size_t j = 0; j < kBind; ++j) boundWeights[j] = static_cast<float>(ws[j] / wSum);
            }
        }

        auto& rh = ps.header;
        rh.pointCount = strandPts;
        for (int j = 0; j < 3; ++j) {
            rh.guides[j] = boundGuides[j];
            rh.weights[j] = boundWeights[j];
        }
        rh.clumpId = ss.clumpId;
        rh.flags = ss.flags;
        rh.rootRadius = ss.rootRadius;
        rh.tipRadius = ss.tipRadius;
        rh.colorSeed = ss.colorSeed != 0u ? ss.colorSeed : deterministicHash(si);
        rh.roughnessShift = ss.roughnessShift;
        rh.cuticleTiltRad = static_cast<float>(static_cast<double>(ss.cuticleTiltDegrees) * (kPi / 180.0));
        rh.padding = 0u;
        pending.push_back(std::move(ps));
    }

    // 4. Nested stratified ordering of render strands:
    //    First interleave clumps inside each region, then interleave regions using exact rational keys (2*j + 1)/(2*N).
    if (!pending.empty()) {
        struct StratifiedItem {
            uint64_t num;
            uint64_t den;
            uint32_t tieKey;
            uint32_t pendingIdx;
        };
        auto rationalLess = [](const StratifiedItem& a, const StratifiedItem& b) {
            const uint64_t lhs = a.num * b.den;
            const uint64_t rhs = b.num * a.den;
            if (lhs != rhs) return lhs < rhs;
            if (a.tieKey != b.tieKey) return a.tieKey < b.tieKey;
            return a.pendingIdx < b.pendingIdx;
        };

        std::map<uint32_t, std::map<uint32_t, std::vector<uint32_t>>> byRegionClump;
        for (uint32_t i = 0; i < pending.size(); ++i) {
            byRegionClump[pending[i].header.flags][pending[i].header.clumpId].push_back(i);
        }

        std::vector<StratifiedItem> finalOrder;
        finalOrder.reserve(pending.size());
        for (const auto& [regionFlags, clumpMap] : byRegionClump) {
            std::vector<StratifiedItem> regionItems;
            for (const auto& [clumpId, idxs] : clumpMap) {
                const uint64_t cSize = static_cast<uint64_t>(idxs.size());
                for (uint64_t j = 0; j < cSize; ++j) {
                    regionItems.push_back({2u * j + 1u, cSize, clumpId, idxs[static_cast<size_t>(j)]});
                }
            }
            std::ranges::sort(regionItems, rationalLess);
            const uint64_t rSize = static_cast<uint64_t>(regionItems.size());
            for (uint64_t j = 0; j < rSize; ++j) {
                finalOrder.push_back({2u * j + 1u, rSize, regionFlags, regionItems[static_cast<size_t>(j)].pendingIdx});
            }
        }
        std::ranges::sort(finalOrder, rationalLess);

        out.strands.reserve(pending.size());
        out.strandPoints.reserve(pending.size() * strandPts);
        for (const auto& item : finalOrder) {
            auto& ps = pending[item.pendingIdx];
            ps.header.firstPoint = static_cast<uint32_t>(out.strandPoints.size());
            out.strands.push_back(ps.header);
            out.strandPoints.insert(out.strandPoints.end(), ps.points.begin(), ps.points.end());
        }
    }

    // 5. Ray-query proxy: import custom GLB if provided/present, otherwise auto-build from guide clumps.
    fs::path customProxyPath;
    if (doc.contains("proxy") && !doc.at("proxy").is_null()) {
        require(doc.at("proxy").is_string(), jsonCtx + ": proxy must be a string or null");
        const std::string proxyName = doc.at("proxy").get<std::string>();
        if (!proxyName.empty()) {
            customProxyPath = localExportFile(exportDir, proxyName, jsonCtx + " proxy");
            require(exactFileExists(exportDir, fs::path(proxyName)),
                    jsonCtx + ": Missing custom proxy GLB '" + proxyName +
                    "' (filenames must match case exactly)");
        }
    } else {
        const std::string defaultProxyName = characterName + "-hair-proxy.glb";
        if (exactFileExists(exportDir, fs::path(defaultProxyName))) {
            customProxyPath = exportDir / defaultProxyName;
        }
    }

    if (!customProxyPath.empty()) {
        importCustomProxy(customProxyPath, out, geom, clumpGroups);
    } else {
        buildAutoProxy(out, geom, clumpGroups);
    }

    // 6. Hair colliders (bind-pose metres).
    for (const auto& c : allColliders) {
        if (c.layers & colliderHair) out.colliders.push_back(c);
    }

    verifyCookedGroom(out, jsonCtx);
    return out;
}
} // namespace cook
