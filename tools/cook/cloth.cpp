#include "sim_cook.hpp"
#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <tuple>

namespace cook {
namespace {
constexpr double kMinTriArea = 1e-8;
constexpr double kMinEdgeLen = 1e-5;
constexpr double kMinUvDet = 1e-10;
constexpr double kWeldPosTolerance = 1e-4;

struct Aabb {
    glm::dvec3 lo{std::numeric_limits<double>::max()};
    glm::dvec3 hi{std::numeric_limits<double>::lowest()};

    void expand(const glm::dvec3& p) {
        lo = glm::min(lo, p);
        hi = glm::max(hi, p);
    }
    void expand(const Aabb& other) {
        lo = glm::min(lo, other.lo);
        hi = glm::max(hi, other.hi);
    }
    double distSq(const glm::dvec3& p) const {
        const glm::dvec3 clamped = glm::clamp(p, lo, hi);
        const glm::dvec3 d = p - clamped;
        return glm::dot(d, d);
    }
};

struct ClosestTriHit {
    uint32_t triIndex = UINT32_MAX;
    glm::dvec2 bary{0.0};
    glm::dvec3 point{0.0};
    double distSq = std::numeric_limits<double>::max();
};

// Exact Voronoi-region closest point on triangle (a, b, c) to query p (Ericson, RTCD 5.1.5).
void closestPointOnTriangle(const glm::dvec3& p, const glm::dvec3& a, const glm::dvec3& b, const glm::dvec3& c,
                            glm::dvec2& outBary, glm::dvec3& outPoint, double& outDistSq) {
    const glm::dvec3 ab = b - a;
    const glm::dvec3 ac = c - a;
    const glm::dvec3 ap = p - a;
    const double d1 = glm::dot(ab, ap);
    const double d2 = glm::dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        outBary = {0.0, 0.0};
        outPoint = a;
        const glm::dvec3 d = p - outPoint;
        outDistSq = glm::dot(d, d);
        return;
    }

    const glm::dvec3 bp = p - b;
    const double d3 = glm::dot(ab, bp);
    const double d4 = glm::dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        outBary = {1.0, 0.0};
        outPoint = b;
        const glm::dvec3 d = p - outPoint;
        outDistSq = glm::dot(d, d);
        return;
    }

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double v = d1 / (d1 - d3);
        outBary = {v, 0.0};
        outPoint = a + v * ab;
        const glm::dvec3 d = p - outPoint;
        outDistSq = glm::dot(d, d);
        return;
    }

    const glm::dvec3 cp = p - c;
    const double d5 = glm::dot(ab, cp);
    const double d6 = glm::dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        outBary = {0.0, 1.0};
        outPoint = c;
        const glm::dvec3 d = p - outPoint;
        outDistSq = glm::dot(d, d);
        return;
    }

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double w = d2 / (d2 - d6);
        outBary = {0.0, w};
        outPoint = a + w * ac;
        const glm::dvec3 d = p - outPoint;
        outDistSq = glm::dot(d, d);
        return;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        outBary = {1.0 - w, w};
        outPoint = b + w * (c - b);
        const glm::dvec3 d = p - outPoint;
        outDistSq = glm::dot(d, d);
        return;
    }

    const double denom = 1.0 / (va + vb + vc);
    const double v = vb * denom;
    const double w = vc * denom;
    outBary = {v, w};
    outPoint = a + ab * v + ac * w;
    const glm::dvec3 d = p - outPoint;
    outDistSq = glm::dot(d, d);
}

class TriBvh {
public:
    struct Item {
        uint32_t triIndex{};
        glm::dvec3 a{}, b{}, c{};
        glm::dvec3 centroid{};
        Aabb box{};
    };

    void build(std::vector<Item> items) {
        items_ = std::move(items);
        nodes_.clear();
        if (items_.empty()) return;
        nodes_.reserve(items_.size() * 2);
        buildNode(0, static_cast<uint32_t>(items_.size()));
    }

    ClosestTriHit closest(const glm::dvec3& p, double maxDistSq = std::numeric_limits<double>::max()) const {
        ClosestTriHit best{};
        best.distSq = maxDistSq;
        if (nodes_.empty()) return best;

        uint32_t stack[64];
        int sp = 0;
        stack[sp++] = 0u;
        while (sp > 0) {
            const Node& node = nodes_[stack[--sp]];
            if (node.box.distSq(p) > best.distSq) continue;
            if (node.count > 0u) {
                for (uint32_t i = 0; i < node.count; ++i) {
                    const Item& it = items_[node.first + i];
                    glm::dvec2 bary;
                    glm::dvec3 pt;
                    double d2;
                    closestPointOnTriangle(p, it.a, it.b, it.c, bary, pt, d2);
                    if (d2 < best.distSq || (d2 == best.distSq && it.triIndex < best.triIndex)) {
                        best.triIndex = it.triIndex;
                        best.bary = bary;
                        best.point = pt;
                        best.distSq = d2;
                    }
                }
            } else {
                const double dL = nodes_[node.left].box.distSq(p);
                const double dR = nodes_[node.right].box.distSq(p);
                if (dL < dR) {
                    if (dR <= best.distSq) stack[sp++] = node.right;
                    if (dL <= best.distSq) stack[sp++] = node.left;
                } else {
                    if (dL <= best.distSq) stack[sp++] = node.left;
                    if (dR <= best.distSq) stack[sp++] = node.right;
                }
            }
        }
        return best;
    }

private:
    struct Node {
        Aabb box;
        uint32_t left{};
        uint32_t right{};
        uint32_t first{};
        uint32_t count{};
    };

    uint32_t buildNode(uint32_t first, uint32_t count) {
        const uint32_t idx = static_cast<uint32_t>(nodes_.size());
        nodes_.emplace_back();
        Aabb box{};
        Aabb cBox{};
        for (uint32_t i = 0; i < count; ++i) {
            box.expand(items_[first + i].box);
            cBox.expand(items_[first + i].centroid);
        }
        nodes_[idx].box = box;
        if (count <= 8u) {
            nodes_[idx].first = first;
            nodes_[idx].count = count;
            return idx;
        }
        const glm::dvec3 ext = cBox.hi - cBox.lo;
        int axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
        else if (ext.z > ext.x && ext.z > ext.y) axis = 2;

        const uint32_t mid = first + count / 2u;
        std::nth_element(items_.begin() + first, items_.begin() + mid, items_.begin() + first + count,
                         [axis](const Item& lhs, const Item& rhs) {
                             if (lhs.centroid[axis] != rhs.centroid[axis]) return lhs.centroid[axis] < rhs.centroid[axis];
                             return lhs.triIndex < rhs.triIndex;
                         });
        const uint32_t left = buildNode(first, mid - first);
        const uint32_t right = buildNode(mid, first + count - mid);
        nodes_[idx].left = left;
        nodes_[idx].right = right;
        return idx;
    }

    std::vector<Item> items_;
    std::vector<Node> nodes_;
};

glm::dmat3 triangleFrame(const glm::dvec3& x0, const glm::dvec3& x1, const glm::dvec3& x2) {
    const glm::dvec3 T = glm::normalize(x1 - x0);
    const glm::dvec3 N = glm::normalize(glm::cross(x1 - x0, x2 - x0));
    const glm::dvec3 Bi = glm::cross(N, T);
    return glm::dmat3(T, Bi, N);
}

glm::dmat3 hemEdgeFrame(const glm::dvec3& x0, const glm::dvec3& x1, const glm::dvec3& x2, uint32_t localEdge) {
    const glm::dvec3 eA = localEdge == 0u ? x0 : (localEdge == 1u ? x1 : x2);
    const glm::dvec3 eB = localEdge == 0u ? x1 : (localEdge == 1u ? x2 : x0);
    const glm::dvec3 T = glm::normalize(eB - eA);
    const glm::dvec3 N = glm::normalize(glm::cross(x1 - x0, x2 - x0));
    const glm::dvec3 Bi = glm::cross(N, T);
    return glm::dmat3(T, Bi, N);
}

const cgltf_accessor* findCustomAccessor(const cgltf_primitive& prim, std::string_view name) {
    for (const auto& attr : std::span(prim.attributes, prim.attributes_count)) {
        if (attr.name && std::string_view(attr.name) == name) return attr.data;
    }
    return nullptr;
}

uint32_t readExactUint(const cgltf_accessor& acc, size_t i, uint32_t maxAllowed, const std::string& ctx) {
    const float v = read(acc, i).x;
    require(isFinite(v) && v >= 0.f && v <= static_cast<float>(maxAllowed),
            ctx + ": Value out of range (" + std::to_string(v) + ")");
    const float rounded = std::round(v);
    require(std::abs(v - rounded) <= 1e-3f, ctx + ": Expected integer value (got " + std::to_string(v) + ")");
    return static_cast<uint32_t>(rounded);
}

struct GarmentSpec {
    std::string name;
    std::string simMesh;
    std::string renderGlb;
    std::vector<std::string> renderMeshes;
    uint32_t layer = 0u;
    float areaDensity = 0.24f;
    float particleMass = 0.f;
    float thickness = 0.0020f;
    float warpStiffness = 600.f;
    float weftStiffness = 600.f;
    float shearStiffness = 180.f;
    float bendRigidity = 7.0e-5f;
    float creaseRigidity = 4.0e-4f;
    bool unilateralCreases = true;
    float maxBindDistance = 0.05f;
    float hemDistance = 0.01f;
    float defaultMaxDistance = 0.05f;
};

struct LayerContactSpec {
    std::string outerGarment;
    std::string innerGarment;
    float clearance = 0.004f;
    float maxDistance = 0.05f;
};

struct BoundaryEdgeInfo {
    uint32_t rawTriIndex{};
    uint32_t finalTriIndex{};
    uint32_t localEdge{}; // 0=(i0,i1), 1=(i1,i2), 2=(i2,i0)
    glm::dvec3 a{};
    glm::dvec3 b{};
    glm::dvec3 triNormal{};
    glm::dvec3 outwardInPlane{};
};

struct GarmentRuntime {
    GarmentSpec spec;
    uint32_t firstParticle{};
    uint32_t particleCount{};
    std::vector<uint32_t> rawTriIndices;
    std::vector<uint32_t> finalTriIndices;
    std::vector<BoundaryEdgeInfo> boundaryEdges;
    TriBvh triBvh;
};

struct RenderSlice {
    std::string nodeName;
    std::string meshName;
    bool isMasked{};
    uint32_t meshIndex{};
    uint32_t firstVertex{};
    uint32_t vertexCount{};
    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> normals;
};

// Walk a render GLB in tools/cook/gltf.cpp's exact node/primitive order to obtain identical vertex indices.
std::vector<RenderSlice> extractRenderSlices(const fs::path& glbPath, const CharacterPartInfo& partInfo,
                                             const Skeleton& skeleton) {
    const std::string ctx = glbPath.string();
    const auto bytes = readBinaryFile(glbPath);
    const auto data = parseGlb(bytes);
    const auto* scene = data->scene ? data->scene : data->scenes;
    require(scene != nullptr, ctx + ": Missing glTF scene");
    if (data->skins_count) {
        match(skeleton, bindPose(*data).skeleton);
    }

    uint32_t solidCursor = 0u;
    uint32_t maskedCursor = 0u;
    uint32_t clearCursor = 0u;
    std::vector<RenderSlice> slices;

    auto visit = [&](auto& self, const cgltf_node& node) -> void {
        if (node.mesh) {
            glm::mat4 transform(1.f);
            cgltf_node_transform_world(&node, glm::value_ptr(transform));
            std::string nodeName = node.name ? node.name : "";
            std::string meshName = node.mesh->name ? node.mesh->name : "";
            std::string effective = nodeName;
            if (!effective.starts_with("col.") && !meshName.empty()) effective = meshName;
            const bool isHull = effective.starts_with("col.");
            bool skipSplitHairMesh = false;
            if (!isHull && !partInfo.splitHairPrefix.empty() && node.mesh->primitives_count > 0) {
                bool allCards = true;
                for (const auto& prim : std::span(node.mesh->primitives, node.mesh->primitives_count)) {
                    const std::string_view mn = (prim.material && prim.material->name)
                        ? std::string_view(prim.material->name) : std::string_view{};
                    if (!isHairCardMaterial(mn, partInfo.splitHairPrefix)) {
                        allCards = false;
                        break;
                    }
                }
                skipSplitHairMesh = allCards;
            }
            if (!isHull && !skipSplitHairMesh) {
                if (data->skins_count > 0) transform = glm::mat4(1.f);
                const glm::mat3 basis(transform);
                const float det = glm::determinant(basis);
                require(std::abs(det) > 1e-12f && isFinite(det), ctx + ": Singular render node transform");
                const glm::mat3 normMat = glm::transpose(glm::inverse(basis));

                for (const auto& prim : std::span(node.mesh->primitives, node.mesh->primitives_count)) {
                    require(prim.type == cgltf_primitive_type_triangles, ctx + ": Render mesh must use triangles");
                    const auto* posAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_position, 0);
                    const auto* nrmAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_normal, 0);
                    require(posAcc && posAcc->type == cgltf_type_vec3 && posAcc->count > 0,
                            ctx + ": Render primitive missing positions");
                    require(nrmAcc && nrmAcc->type == cgltf_type_vec3 && nrmAcc->count == posAcc->count,
                            ctx + ": Render primitive missing normals");
                    require(prim.material != nullptr, ctx + ": Render primitive missing material");

                    const std::string_view matName = prim.material->name ? std::string_view(prim.material->name) : std::string_view{};
                    const bool isMasked = prim.material->alpha_mode == cgltf_alpha_mode_mask;
                    const MeshStream stream = materialMeshStream(matName, isMasked);
                    if (stream == MeshStream::clear) {
                        clearCursor += static_cast<uint32_t>(posAcc->count);
                        continue;
                    }
                    const uint32_t meshIdx = stream == MeshStream::masked ? partInfo.maskedMeshIndex : partInfo.solidMeshIndex;
                    require(meshIdx != UINT32_MAX, ctx + ": Render mesh index missing in cooked character");
                    uint32_t& cursor = stream == MeshStream::masked ? maskedCursor : solidCursor;

                    RenderSlice slice{};
                    slice.nodeName = nodeName;
                    slice.meshName = meshName;
                    slice.isMasked = isMasked;
                    slice.meshIndex = meshIdx;
                    slice.firstVertex = cursor;
                    slice.vertexCount = static_cast<uint32_t>(posAcc->count);
                    slice.positions.reserve(posAcc->count);
                    slice.normals.reserve(posAcc->count);
                    for (size_t i = 0; i < posAcc->count; ++i) {
                        const glm::vec3 p = glm::vec3(transform * glm::vec4(glm::vec3(read(*posAcc, i)), 1.f));
                        require(isFinite(p), ctx + ": Non-finite render vertex position");
                        glm::vec3 n = normMat * glm::vec3(read(*nrmAcc, i));
                        const float nl = glm::length(n);
                        n = nl > 1e-6f ? (n / nl) : glm::vec3(0.f, 1.f, 0.f);
                        slice.positions.push_back(p);
                        slice.normals.push_back(n);
                    }
                    cursor += slice.vertexCount;
                    slices.push_back(std::move(slice));
                }
            }
        }
        for (const auto* child : std::span(node.children, node.children_count)) self(self, *child);
    };

    for (const auto* root : std::span(scene->nodes, scene->nodes_count)) visit(visit, *root);
    require(solidCursor == partInfo.solidVertexCount,
            ctx + ": Cloth solid vertex count (" + std::to_string(solidCursor) +
            ") disagrees with cooked mesh (" + std::to_string(partInfo.solidVertexCount) + ")");
    require(maskedCursor == partInfo.maskedVertexCount,
            ctx + ": Cloth masked vertex count (" + std::to_string(maskedCursor) +
            ") disagrees with cooked mesh (" + std::to_string(partInfo.maskedVertexCount) + ")");
    require(clearCursor == partInfo.clearVertexCount &&
            ((clearCursor > 0u) == (partInfo.clearMeshIndex != UINT32_MAX)),
            ctx + ": Cloth clear vertex count (" + std::to_string(clearCursor) +
            ") disagrees with cooked mesh (" + std::to_string(partInfo.clearVertexCount) + ")");
    return slices;
}

template <typename Item, typename VertFn>
std::vector<uint32_t> greedyColor(std::vector<Item>& items, uint32_t numParticles, VertFn&& getVerts,
                                  std::vector<uint32_t>* outOldToNew = nullptr) {
    // Dynamic per-vertex used color sets (supports arbitrary color counts cleanly).
    std::vector<std::vector<uint32_t>> usedColors(numParticles);
    std::vector<std::vector<uint32_t>> buckets;
    for (uint32_t idx = 0; idx < items.size(); ++idx) {
        const auto verts = getVerts(items[idx]);
        uint32_t c = 0u;
        for (;;) {
            bool conflict = false;
            for (uint32_t v : verts) {
                const auto& uc = usedColors[v];
                if (std::ranges::find(uc, c) != uc.end()) {
                    conflict = true;
                    break;
                }
            }
            if (!conflict) break;
            ++c;
        }
        if (buckets.size() <= c) buckets.resize(size_t(c) + 1u);
        buckets[c].push_back(idx);
        for (uint32_t v : verts) usedColors[v].push_back(c);
    }

    std::vector<Item> reordered;
    reordered.reserve(items.size());
    std::vector<uint32_t> offsets;
    offsets.reserve(buckets.size() + 1u);
    offsets.push_back(0u);
    if (outOldToNew) outOldToNew->assign(items.size(), UINT32_MAX);

    for (uint32_t cid = 0; cid < buckets.size(); ++cid) {
        for (uint32_t oldIdx : buckets[cid]) {
            const uint32_t newIdx = static_cast<uint32_t>(reordered.size());
            Item copy = items[oldIdx];
            copy.color = cid;
            reordered.push_back(copy);
            if (outOldToNew) (*outOldToNew)[oldIdx] = newIdx;
        }
        offsets.push_back(static_cast<uint32_t>(reordered.size()));
    }
    items = std::move(reordered);
    return offsets;
}

void verifyCookedCloth(const ClothAsset& out, const std::string& ctx) {
    require(!out.particles.empty(), ctx + ": Cooked cloth has no particles");
    require(!out.triangles.empty(), ctx + ": Cooked cloth has no triangles");
    for (size_t i = 0; i < out.particles.size(); ++i) {
        const auto& p = out.particles[i];
        require(isFinite(p.restPosition) && isFinite(p.invMass) && isFinite(p.restNormal) &&
                isFinite(p.maxDistance) && isFinite(p.backstopDistance) && isFinite(p.backstopRadius) &&
                isFinite(p.thickness) && isFinite(p.skinWeights),
                ctx + ": Non-finite field in cooked particle " + std::to_string(i));
        require(std::abs(glm::length(p.restNormal) - 1.f) < 1e-4f,
                ctx + ": Non-unit restNormal in cooked particle " + std::to_string(i));
    }
    for (size_t i = 0; i < out.triangles.size(); ++i) {
        const auto& t = out.triangles[i];
        require(t.indices[0] < out.particles.size() && t.indices[1] < out.particles.size() &&
                t.indices[2] < out.particles.size(), ctx + ": Out-of-range triangle vertex");
        require(isFinite(t.dmInvCol0) && isFinite(t.dmInvCol1) && isFinite(t.restArea) &&
                t.restArea >= static_cast<float>(kMinTriArea) && isFinite(t.warpCompliance) &&
                isFinite(t.weftCompliance) && isFinite(t.shearCompliance),
                ctx + ": Invalid cooked triangle " + std::to_string(i));
    }
    for (size_t i = 0; i < out.hinges.size(); ++i) {
        const auto& h = out.hinges[i];
        require(h.a < out.particles.size() && h.b < out.particles.size() &&
                h.c < out.particles.size() && h.d < out.particles.size(), ctx + ": Out-of-range hinge vertex");
        require(isFinite(h.restAngle) && isFinite(h.compliance) && h.compliance >= 0.f,
                ctx + ": Invalid cooked hinge " + std::to_string(i));
    }
    for (size_t i = 0; i < out.renderBindings.size(); ++i) {
        const auto& rb = out.renderBindings[i];
        require(rb.simIndex < out.triangles.size(), ctx + ": Out-of-range render binding triangle");
        require(isFinite(rb.bary) && isFinite(rb.restMidOffset) && isFinite(rb.thicknessSign) &&
                isFinite(rb.restHalfThickness), ctx + ": Non-finite render binding " + std::to_string(i));
    }
    for (size_t i = 0; i < out.proxyContacts.size(); ++i) {
        const auto& pc = out.proxyContacts[i];
        require(pc.particleIndex < out.particles.size() && pc.targetTriangle < out.triangles.size() &&
                pc.targetLayer < out.particles[pc.particleIndex].layer && isFinite(pc.clearance) &&
                isFinite(pc.restBary), ctx + ": Invalid cooked proxy contact " + std::to_string(i));
    }
}
} // namespace

ClothAsset cookCloth(const fs::path& clothJsonPath, const Skeleton& skeleton,
                     std::span<const CharacterPartInfo> parts, std::span<const BodyCapsule> allColliders) {
    const std::string jsonCtx = clothJsonPath.string();
    const fs::path exportDir = clothJsonPath.parent_path();
    const auto doc = readJsonFile(clothJsonPath);
    require(doc.is_object(), jsonCtx + ": Root must be a JSON object");
    require(doc.value("version", 1) == 1, jsonCtx + ": Unsupported cloth version");

    require(doc.contains("sim_glb") && doc.at("sim_glb").is_string(), jsonCtx + ": Missing sim_glb");
    const std::string simGlbName = doc.at("sim_glb").get<std::string>();
    const fs::path simGlbPath = localExportFile(exportDir, simGlbName, jsonCtx + " sim_glb");
    require(exactFileExists(exportDir, fs::path(simGlbName)),
            jsonCtx + ": Missing sim_glb '" + simGlbName + "' (filenames must match case exactly)");
    const std::string simCtx = simGlbPath.string();

    require(doc.contains("garments") && doc.at("garments").is_array() && !doc.at("garments").empty(),
            jsonCtx + ": Missing non-empty garments array");

    std::vector<GarmentRuntime> garments;
    std::map<std::string, size_t> garmentByName;
    std::set<std::string> seenSimMeshes;
    for (size_t gi = 0; gi < doc.at("garments").size(); ++gi) {
        const auto& g = doc.at("garments")[gi];
        const std::string gCtx = jsonCtx + " garment[" + std::to_string(gi) + "]";
        require(g.is_object(), gCtx + ": Expected garment object");
        GarmentSpec spec{};
        require(g.contains("sim_mesh") && g.at("sim_mesh").is_string(), gCtx + ": Missing sim_mesh");
        spec.simMesh = g.at("sim_mesh").get<std::string>();
        require(spec.simMesh.starts_with("sim."), gCtx + ": sim_mesh must start with 'sim.': " + spec.simMesh);
        require(seenSimMeshes.insert(spec.simMesh).second, gCtx + ": Duplicate sim_mesh: " + spec.simMesh);
        spec.name = g.value("name", spec.simMesh);
        require(!spec.name.empty(), gCtx + ": Garment name cannot be empty");
        require(garmentByName.emplace(spec.name, garments.size()).second,
                gCtx + ": Duplicate garment name: " + spec.name);

        require(g.contains("render_glb") && g.at("render_glb").is_string(), gCtx + ": Missing render_glb");
        spec.renderGlb = g.at("render_glb").get<std::string>();
        require(g.contains("render_meshes") && g.at("render_meshes").is_array() && !g.at("render_meshes").empty(),
                gCtx + ": Missing non-empty render_meshes");
        for (const auto& rm : g.at("render_meshes")) {
            require(rm.is_string() && !rm.get<std::string>().empty(), gCtx + ": render_meshes entries must be strings");
            spec.renderMeshes.push_back(rm.get<std::string>());
        }

        spec.layer = g.value("layer", 0u);
        require(spec.layer <= 15u, gCtx + ": layer out of range [0, 15]");
        spec.areaDensity = g.value("area_density_kg_m2", 0.24f);
        require(isFinite(spec.areaDensity) && spec.areaDensity > 0.f, gCtx + ": area_density_kg_m2 must be > 0");
        spec.particleMass = g.value("particle_mass", 0.f);
        require(isFinite(spec.particleMass) && spec.particleMass >= 0.f, gCtx + ": particle_mass must be >= 0");
        spec.thickness = g.value("thickness", 0.0020f);
        require(isFinite(spec.thickness) && spec.thickness > 0.f && spec.thickness <= 0.05f,
                gCtx + ": thickness out of range (0, 0.05]");
        spec.warpStiffness = g.value("warp_stiffness", 600.f);
        spec.weftStiffness = g.value("weft_stiffness", 600.f);
        spec.shearStiffness = g.value("shear_stiffness", 180.f);
        require(isFinite(spec.warpStiffness) && spec.warpStiffness > 0.f &&
                isFinite(spec.weftStiffness) && spec.weftStiffness > 0.f &&
                isFinite(spec.shearStiffness) && spec.shearStiffness > 0.f,
                gCtx + ": Membrane stiffnesses must be finite > 0");
        spec.bendRigidity = g.value("bend_rigidity", 7.0e-5f);
        spec.creaseRigidity = g.value("crease_rigidity", 4.0e-4f);
        require(isFinite(spec.bendRigidity) && spec.bendRigidity > 0.f &&
                isFinite(spec.creaseRigidity) && spec.creaseRigidity > 0.f,
                gCtx + ": Bending rigidities must be finite > 0");
        spec.unilateralCreases = g.value("unilateral_creases", true);
        spec.maxBindDistance = g.value("max_bind_distance", 0.05f);
        require(isFinite(spec.maxBindDistance) && spec.maxBindDistance > 0.f, gCtx + ": max_bind_distance must be > 0");
        spec.hemDistance = g.value("hem_distance", 0.01f);
        require(isFinite(spec.hemDistance) && spec.hemDistance >= 0.f, gCtx + ": hem_distance must be >= 0");
        spec.defaultMaxDistance = g.value("default_max_distance", 0.05f);
        require(isFinite(spec.defaultMaxDistance) && spec.defaultMaxDistance >= 0.f,
                gCtx + ": default_max_distance must be >= 0");

        GarmentRuntime rt{};
        rt.spec = std::move(spec);
        garments.push_back(std::move(rt));
    }

    std::vector<LayerContactSpec> contactSpecs;
    if (doc.contains("layer_contacts")) {
        require(doc.at("layer_contacts").is_array(), jsonCtx + ": layer_contacts must be an array");
        for (size_t ci = 0; ci < doc.at("layer_contacts").size(); ++ci) {
            const auto& lc = doc.at("layer_contacts")[ci];
            const std::string lCtx = jsonCtx + " layer_contacts[" + std::to_string(ci) + "]";
            require(lc.is_object(), lCtx + ": Expected object");
            LayerContactSpec ls{};
            ls.outerGarment = lc.at("outer_garment").get<std::string>();
            ls.innerGarment = lc.at("inner_garment").get<std::string>();
            require(garmentByName.contains(ls.outerGarment), lCtx + ": Unknown outer_garment '" + ls.outerGarment + "'");
            require(garmentByName.contains(ls.innerGarment), lCtx + ": Unknown inner_garment '" + ls.innerGarment + "'");
            ls.clearance = lc.value("clearance", 0.004f);
            ls.maxDistance = lc.value("max_distance", 0.05f);
            require(isFinite(ls.clearance) && ls.clearance >= 0.f, lCtx + ": clearance must be >= 0");
            require(isFinite(ls.maxDistance) && ls.maxDistance > 0.f, lCtx + ": max_distance must be > 0");
            contactSpecs.push_back(std::move(ls));
        }
    } else {
        for (size_t i = 0; i < garments.size(); ++i) {
            for (size_t j = 0; j < garments.size(); ++j) {
                if (garments[i].spec.layer > garments[j].spec.layer) {
                    contactSpecs.push_back({garments[i].spec.name, garments[j].spec.name, 0.004f, 0.05f});
                }
            }
        }
    }

    // 1. Parse simulation GLB and verify exact skeleton match.
    const auto simBytes = readBinaryFile(simGlbPath);
    const auto simDoc = parseGlb(simBytes);
    const auto* simScene = simDoc->scene ? simDoc->scene : simDoc->scenes;
    require(simScene != nullptr, simCtx + ": Missing glTF scene");
    require(simDoc->skins_count == 1, simCtx + ": Expected one skeleton skin");
    const BindPose simBind = bindPose(*simDoc);
    try {
        match(skeleton, simBind.skeleton);
    } catch (const std::exception& e) {
        throw std::runtime_error(simCtx + ": Skeleton does not match character: " + e.what());
    }

    // Index all mesh nodes in sim_glb by node name and mesh name.
    std::map<std::string, const cgltf_node*> simNodeByName;
    auto collectSimNodes = [&](auto& self, const cgltf_node& node) -> void {
        if (node.mesh) {
            if (node.name && node.name[0]) simNodeByName[node.name] = &node;
            if (node.mesh->name && node.mesh->name[0]) simNodeByName.try_emplace(node.mesh->name, &node);
        }
        for (const auto* child : std::span(node.children, node.children_count)) self(self, *child);
    };
    for (const auto* root : std::span(simScene->nodes, simScene->nodes_count)) collectSimNodes(collectSimNodes, *root);

    ClothAsset out{};
    out.skeletonKey = skeletonCompatibilityKey(skeleton);

    std::vector<ClothTriangle> rawTriangles;
    std::vector<ClothHinge> rawHinges;

    // 2. Import each sim.<garment>: weld by _CLOTH_ID, compute Dm^-1, validate manifold & crease chains, build hinges.
    for (auto& gRt : garments) {
        const auto& spec = gRt.spec;
        const std::string gCtx = simCtx + " (" + spec.simMesh + ")";
        auto nodeIt = simNodeByName.find(spec.simMesh);
        require(nodeIt != simNodeByName.end(), gCtx + ": Missing simulation mesh node '" + spec.simMesh + "'");
        const cgltf_node& node = *nodeIt->second;
        require(node.skin != nullptr, gCtx + ": Simulation mesh is missing its skin");

        struct WeldedInput {
            glm::vec3 pos{};
            bool pinned{};
            float maxDist{};
            float backstopDist{};
            float backstopRad{};
            float thickness{};
            uint32_t layer{};
            Influences skin{};
        };
        std::map<uint32_t, WeldedInput> weldedById;

        struct RawCornerTri {
            uint32_t clothIds[3]{};
            glm::vec2 uvs[3]{};
            float oppCrease[3]{};
        };
        std::vector<RawCornerTri> cornerTris;

        for (const auto& prim : std::span(node.mesh->primitives, node.mesh->primitives_count)) {
            require(prim.type == cgltf_primitive_type_triangles, gCtx + ": Simulation mesh must use triangles only");
            const auto* posAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_position, 0);
            const auto* uvAcc = cgltf_find_accessor(&prim, cgltf_attribute_type_texcoord, 0);
            const auto* idAcc = findCustomAccessor(prim, "_CLOTH_ID");
            const auto* oppCreaseAcc = findCustomAccessor(prim, "_CLOTH_OPPOSITE_CREASE");
            const auto* pinAcc = findCustomAccessor(prim, "_CLOTH_PIN");
            const auto* maxDistAcc = findCustomAccessor(prim, "_CLOTH_MAX_DIST");
            const auto* backstopAcc = findCustomAccessor(prim, "_CLOTH_BACKSTOP");
            const auto* layerAcc = findCustomAccessor(prim, "_CLOTH_LAYER");
            const auto* thickAcc = findCustomAccessor(prim, "_CLOTH_THICKNESS");

            require(posAcc && posAcc->type == cgltf_type_vec3 && posAcc->count > 0,
                    gCtx + ": Missing vertex POSITION accessor");
            require(uvAcc && uvAcc->type == cgltf_type_vec2 && uvAcc->count == posAcc->count,
                    gCtx + ": Missing TEXCOORD_0 grain coordinates");
            require(idAcc && idAcc->type == cgltf_type_scalar && idAcc->count == posAcc->count,
                    gCtx + ": Missing scalar _CLOTH_ID attribute");
            if (oppCreaseAcc) {
                require(oppCreaseAcc->type == cgltf_type_scalar && oppCreaseAcc->count == posAcc->count,
                        gCtx + ": _CLOTH_OPPOSITE_CREASE must be SCALAR");
            }
            if (pinAcc) {
                require(pinAcc->type == cgltf_type_scalar && pinAcc->count == posAcc->count,
                        gCtx + ": _CLOTH_PIN must be SCALAR");
            }
            if (maxDistAcc) {
                require(maxDistAcc->type == cgltf_type_scalar && maxDistAcc->count == posAcc->count,
                        gCtx + ": _CLOTH_MAX_DIST must be SCALAR");
            }
            if (backstopAcc) {
                require(backstopAcc->type == cgltf_type_vec2 && backstopAcc->count == posAcc->count,
                        gCtx + ": _CLOTH_BACKSTOP must be VEC2");
            }
            if (layerAcc) {
                require(layerAcc->type == cgltf_type_scalar && layerAcc->count == posAcc->count,
                        gCtx + ": _CLOTH_LAYER must be SCALAR");
            }
            if (thickAcc) {
                require(thickAcc->type == cgltf_type_scalar && thickAcc->count == posAcc->count,
                        gCtx + ": _CLOTH_THICKNESS must be SCALAR");
            }

            std::vector<Influences> primSkin;
            readPrimitiveInfluences(prim, posAcc->count, simBind.indices, primSkin, gCtx);

            std::vector<uint32_t> localIds(posAcc->count);
            std::vector<glm::vec2> localUvs(posAcc->count);
            std::vector<float> localOppCrease(posAcc->count, 0.f);

            for (size_t i = 0; i < posAcc->count; ++i) {
                const std::string vCtx = gCtx + " vertex " + std::to_string(i);
                const glm::vec3 p = glm::vec3(read(*posAcc, i));
                require(isFinite(p), vCtx + ": Non-finite position");
                const glm::vec2 uv = glm::vec2(read(*uvAcc, i));
                require(isFinite(uv), vCtx + ": Non-finite TEXCOORD_0");
                const uint32_t cid = readExactUint(*idAcc, i, 16777215u, vCtx + " _CLOTH_ID");
                localIds[i] = cid;
                localUvs[i] = uv;

                if (oppCreaseAcc) {
                    const float oc = read(*oppCreaseAcc, i).x;
                    require(isFinite(oc) && oc >= 0.f && oc <= 1.f, vCtx + ": _CLOTH_OPPOSITE_CREASE out of [0, 1]");
                    localOppCrease[i] = oc;
                }

                float pinVal = 0.f;
                if (pinAcc) {
                    pinVal = read(*pinAcc, i).x;
                    require(isFinite(pinVal) && pinVal >= 0.f && pinVal <= 1.f, vCtx + ": _CLOTH_PIN out of [0, 1]");
                }
                const bool pinned = pinVal >= 0.5f;

                float maxDist = pinned ? 0.f : spec.defaultMaxDistance;
                if (maxDistAcc) {
                    maxDist = read(*maxDistAcc, i).x;
                    require(isFinite(maxDist) && maxDist >= 0.f, vCtx + ": _CLOTH_MAX_DIST must be >= 0");
                    if (pinned) maxDist = 0.f;
                }

                float bsD = 0.f, bsR = 0.f;
                if (backstopAcc) {
                    const glm::vec2 bs = glm::vec2(read(*backstopAcc, i));
                    require(isFinite(bs) && bs.y >= 0.f, vCtx + ": _CLOTH_BACKSTOP invalid");
                    bsD = bs.x;
                    bsR = bs.y;
                }

                uint32_t layer = spec.layer;
                if (layerAcc) {
                    layer = readExactUint(*layerAcc, i, 15u, vCtx + " _CLOTH_LAYER");
                }

                float thick = spec.thickness;
                if (thickAcc) {
                    thick = read(*thickAcc, i).x;
                    require(isFinite(thick) && thick > 0.f && thick <= 0.05f, vCtx + ": _CLOTH_THICKNESS out of (0, 0.05]");
                }

                auto [it, inserted] = weldedById.emplace(cid, WeldedInput{
                    p, pinned, maxDist, bsD, bsR, thick, layer, primSkin[i]
                });
                if (!inserted) {
                    const double weldDist = glm::length(glm::dvec3(p) - glm::dvec3(it->second.pos));
                    require(weldDist <= kWeldPosTolerance,
                            vCtx + ": Split vertices with _CLOTH_ID " + std::to_string(cid) +
                            " disagree in position by " + std::to_string(weldDist) + " m");
                    require(it->second.pinned == pinned,
                            vCtx + ": Split vertices with _CLOTH_ID " + std::to_string(cid) + " disagree in _CLOTH_PIN");
                    require(it->second.layer == layer,
                            vCtx + ": Split vertices with _CLOTH_ID " + std::to_string(cid) + " disagree in _CLOTH_LAYER");
                }
            }

            std::vector<uint32_t> primIdx;
            readPrimitiveIndices(prim, posAcc->count, 0, primIdx, gCtx);
            for (size_t t = 0; t < primIdx.size(); t += 3) {
                RawCornerTri ct{};
                for (int k = 0; k < 3; ++k) {
                    const uint32_t lv = primIdx[t + size_t(k)];
                    ct.clothIds[k] = localIds[lv];
                    ct.uvs[k] = localUvs[lv];
                    ct.oppCrease[k] = localOppCrease[lv];
                }
                cornerTris.push_back(ct);
            }
        }

        require(!weldedById.empty() && !cornerTris.empty(), gCtx + ": Simulation mesh has no triangles");

        // Assign deterministic global particle indices in sorted _CLOTH_ID order.
        gRt.firstParticle = static_cast<uint32_t>(out.particles.size());
        gRt.particleCount = static_cast<uint32_t>(weldedById.size());
        std::map<uint32_t, uint32_t> clothIdToGlobal;
        std::vector<uint32_t> globalToClothId(gRt.particleCount);
        std::vector<glm::dvec3> normalAccum(gRt.particleCount, glm::dvec3(0.0));
        std::vector<double> massAccum(gRt.particleCount, 0.0);
        std::vector<bool> pinnedFlags(gRt.particleCount, false);

        for (const auto& [cid, wi] : weldedById) {
            const uint32_t localIdx = static_cast<uint32_t>(clothIdToGlobal.size());
            const uint32_t globalIdx = gRt.firstParticle + localIdx;
            clothIdToGlobal.emplace(cid, globalIdx);
            globalToClothId[localIdx] = cid;
            pinnedFlags[localIdx] = wi.pinned;

            ClothParticle cp{};
            cp.restPosition = wi.pos;
            cp.invMass = wi.pinned ? 0.f : 1.f; // finalized below from Voronoi triangle area
            cp.restNormal = {0.f, 1.f, 0.f};
            cp.maxDistance = wi.pinned ? 0.f : wi.maxDist;
            cp.backstopDistance = wi.backstopDist;
            cp.backstopRadius = wi.backstopRad;
            cp.thickness = wi.thickness;
            cp.layer = wi.layer;
            cp.skinWeights = wi.skin.weights;
            cp.skinJoints = wi.skin.joints;
            out.particles.push_back(cp);
        }

        // Build triangles, Dm^-1 from orthonormal in-plane grain basis, and manifold half-edge table.
        struct HalfEdge {
            uint32_t from{};
            uint32_t to{};
            uint32_t opp{};
            uint32_t rawTriIndex{};
            uint32_t localEdge{}; // 0=(i0,i1), 1=(i1,i2), 2=(i2,i0)
            double triArea{};
            float oppCrease{};
        };
        std::map<std::pair<uint32_t, uint32_t>, std::vector<HalfEdge>> edgeMap;

        for (size_t ti = 0; ti < cornerTris.size(); ++ti) {
            const auto& ct = cornerTris[ti];
            const std::string tCtx = gCtx + " triangle " + std::to_string(ti);
            const uint32_t p0 = clothIdToGlobal.at(ct.clothIds[0]);
            const uint32_t p1 = clothIdToGlobal.at(ct.clothIds[1]);
            const uint32_t p2 = clothIdToGlobal.at(ct.clothIds[2]);
            require(p0 != p1 && p1 != p2 && p2 != p0,
                    tCtx + ": Degenerate zero-area triangle with repeated _CLOTH_ID");

            const glm::dvec3 x0(out.particles[p0].restPosition);
            const glm::dvec3 x1(out.particles[p1].restPosition);
            const glm::dvec3 x2(out.particles[p2].restPosition);
            const glm::dvec3 e1 = x1 - x0;
            const glm::dvec3 e2 = x2 - x0;
            const glm::dvec3 e3 = x2 - x1;
            const double l1 = glm::length(e1), l2 = glm::length(e2), l3 = glm::length(e3);
            require(l1 >= kMinEdgeLen && l2 >= kMinEdgeLen && l3 >= kMinEdgeLen,
                    tCtx + ": Zero-length triangle edge");
            const glm::dvec3 crossN = glm::cross(e1, e2);
            const double crossLen = glm::length(crossN);
            const double area = 0.5 * crossLen;
            require(std::isfinite(area) && area >= kMinTriArea,
                    tCtx + ": Zero-area triangle (" + std::to_string(area) + " m^2)");
            const glm::dvec3 N = crossN / crossLen;

            // Compute orthonormal in-plane grain basis [gU, gV] from TEXCOORD_0.
            const double du1 = static_cast<double>(ct.uvs[1].x) - static_cast<double>(ct.uvs[0].x);
            const double dv1 = static_cast<double>(ct.uvs[1].y) - static_cast<double>(ct.uvs[0].y);
            const double du2 = static_cast<double>(ct.uvs[2].x) - static_cast<double>(ct.uvs[0].x);
            const double dv2 = static_cast<double>(ct.uvs[2].y) - static_cast<double>(ct.uvs[0].y);
            const double detUv = du1 * dv2 - du2 * dv1;
            require(std::isfinite(detUv) && std::abs(detUv) >= kMinUvDet,
                    tCtx + ": Texture coordinates give no grain direction (UV determinant " +
                    std::to_string(detUv) + ")");

            const glm::dvec3 dPdu = (e1 * dv2 - e2 * dv1) / detUv;
            const glm::dvec3 dPdv = (-e1 * du2 + e2 * du1) / detUv;
            const double dPduLen = glm::length(dPdu);
            require(std::isfinite(dPduLen) && dPduLen > 1e-8,
                    tCtx + ": Texture coordinates give degenerate warp direction");
            const glm::dvec3 gU = dPdu / dPduLen;
            glm::dvec3 gV = glm::cross(N, gU);
            if (glm::dot(gV, dPdv) < 0.0) gV = -gV;

            // Express rest edges in orthonormal grain basis: Dm = [gU, gV]^T * [e1, e2].
            const double m00 = glm::dot(e1, gU);
            const double m10 = glm::dot(e1, gV);
            const double m01 = glm::dot(e2, gU);
            const double m11 = glm::dot(e2, gV);
            const double detM = m00 * m11 - m01 * m10;
            require(std::isfinite(detM) && std::abs(detM) >= kMinTriArea,
                    tCtx + ": Singular rest material matrix Dm");
            const double invDetM = 1.0 / detM;

            ClothTriangle tri{};
            tri.indices[0] = p0;
            tri.indices[1] = p1;
            tri.indices[2] = p2;
            tri.dmInvCol0 = {static_cast<float>(m11 * invDetM), static_cast<float>(-m10 * invDetM)};
            tri.dmInvCol1 = {static_cast<float>(-m01 * invDetM), static_cast<float>(m00 * invDetM)};
            tri.restArea = static_cast<float>(area);
            tri.warpCompliance = static_cast<float>(1.0 / (area * static_cast<double>(spec.warpStiffness)));
            tri.weftCompliance = static_cast<float>(1.0 / (area * static_cast<double>(spec.weftStiffness)));
            tri.shearCompliance = static_cast<float>(1.0 / (area * static_cast<double>(spec.shearStiffness)));

            const uint32_t rawTriIdx = static_cast<uint32_t>(rawTriangles.size());
            rawTriangles.push_back(tri);
            gRt.rawTriIndices.push_back(rawTriIdx);

            // Accumulate area-weighted smooth normals and barycentric mass.
            const double vertMass = (area / 3.0) * static_cast<double>(spec.areaDensity);
            for (uint32_t p : {p0, p1, p2}) {
                const uint32_t li = p - gRt.firstParticle;
                normalAccum[li] += crossN;
                massAccum[li] += vertMass;
            }

            // Corner 2 is opposite edge (p0,p1); corner 0 is opposite (p1,p2); corner 1 is opposite (p2,p0).
            const std::array<HalfEdge, 3> hes{{
                {p0, p1, p2, rawTriIdx, 0u, area, ct.oppCrease[2]},
                {p1, p2, p0, rawTriIdx, 1u, area, ct.oppCrease[0]},
                {p2, p0, p1, rawTriIdx, 2u, area, ct.oppCrease[1]},
            }};
            for (const auto& he : hes) {
                const auto key = std::make_pair(std::min(he.from, he.to), std::max(he.from, he.to));
                edgeMap[key].push_back(he);
            }
        }

        // Finalize particle rest normals and inverse masses.
        for (uint32_t li = 0; li < gRt.particleCount; ++li) {
            const uint32_t gi = gRt.firstParticle + li;
            const double nl = glm::length(normalAccum[li]);
            require(std::isfinite(nl) && nl > 1e-10,
                    gCtx + ": Vertex _CLOTH_ID " + std::to_string(globalToClothId[li]) + " has zero-area neighborhood");
            out.particles[gi].restNormal = glm::vec3(normalAccum[li] / nl);
            if (pinnedFlags[li]) {
                out.particles[gi].invMass = 0.f;
            } else {
                const double m = spec.particleMass > 0.f ? static_cast<double>(spec.particleMass) : massAccum[li];
                require(std::isfinite(m) && m > 1e-10,
                        gCtx + ": Vertex _CLOTH_ID " + std::to_string(globalToClothId[li]) + " has zero mass");
                out.particles[gi].invMass = static_cast<float>(1.0 / m);
            }
        }

        // Validate manifold connectivity, recover pressed creases, build dihedral hinges and boundary edges.
        std::map<uint32_t, std::vector<uint32_t>> creaseAdj;

        for (const auto& [edgeKey, adj] : edgeMap) {
            const uint32_t cidU = globalToClothId[edgeKey.first - gRt.firstParticle];
            const uint32_t cidV = globalToClothId[edgeKey.second - gRt.firstParticle];
            const std::string eCtx = gCtx + " edge (_CLOTH_ID " + std::to_string(cidU) + ", " +
                                     std::to_string(cidV) + ")";
            require(adj.size() <= 2,
                    eCtx + ": Non-manifold edge shared by " + std::to_string(adj.size()) + " triangles");

            if (adj.size() == 1) {
                require(adj[0].oppCrease < 0.5f,
                        eCtx + ": Pressed crease marked on a boundary edge is not a valid interior crease chain");
                const auto& tri = rawTriangles[adj[0].rawTriIndex];
                const glm::dvec3 x0(out.particles[tri.indices[0]].restPosition);
                const glm::dvec3 x1(out.particles[tri.indices[1]].restPosition);
                const glm::dvec3 x2(out.particles[tri.indices[2]].restPosition);
                const glm::dvec3 eA(out.particles[adj[0].from].restPosition);
                const glm::dvec3 eB(out.particles[adj[0].to].restPosition);
                const glm::dvec3 T = glm::normalize(eB - eA);
                const glm::dvec3 N = glm::normalize(glm::cross(x1 - x0, x2 - x0));
                const glm::dvec3 outDir = glm::cross(T, N); // opposite of Bi = cross(N, T)
                gRt.boundaryEdges.push_back({adj[0].rawTriIndex, UINT32_MAX, adj[0].localEdge, eA, eB, N, outDir});
                continue;
            }

            // Interior edge shared by two triangles: require opposite half-edge directions.
            require(adj[0].from == adj[1].to && adj[0].to == adj[1].from,
                    eCtx + ": Inconsistent triangle winding across shared interior edge");
            const bool c0 = adj[0].oppCrease >= 0.5f;
            const bool c1 = adj[1].oppCrease >= 0.5f;
            require(c0 == c1,
                    eCtx + ": Inconsistent _CLOTH_OPPOSITE_CREASE between adjacent triangles (not a valid crease chain)");
            const bool pressed = c0;

            // Canonicalize face 0 = (a, b, c) where a < b, face 1 = (b, a, d).
            const HalfEdge& h0 = (adj[0].from < adj[0].to) ? adj[0] : adj[1];
            const HalfEdge& h1 = (adj[0].from < adj[0].to) ? adj[1] : adj[0];
            const uint32_t a = h0.from;
            const uint32_t b = h0.to;
            const uint32_t c = h0.opp;
            const uint32_t d = h1.opp;

            const glm::dvec3 pa(out.particles[a].restPosition);
            const glm::dvec3 pb(out.particles[b].restPosition);
            const glm::dvec3 pc(out.particles[c].restPosition);
            const glm::dvec3 pd(out.particles[d].restPosition);
            const glm::dvec3 e = pb - pa;
            const double el = glm::length(e);
            require(el >= kMinEdgeLen, eCtx + ": Zero-length hinge edge");
            const glm::dvec3 t = e / el;
            const glm::dvec3 nc = glm::normalize(glm::cross(e, pc - pa));
            const glm::dvec3 nd = glm::normalize(glm::cross(pd - pa, e));
            const double phi0 = std::atan2(glm::dot(t, glm::cross(nc, nd)),
                                           std::clamp(glm::dot(nc, nd), -1.0, 1.0));
            require(std::isfinite(phi0), eCtx + ": Non-finite rest dihedral angle");

            const double kBend = pressed ? static_cast<double>(spec.creaseRigidity)
                                         : static_cast<double>(spec.bendRigidity);
            const double rigidity = kBend * 3.0 * el * el / std::max(1e-7, h0.triArea + h1.triArea);
            const double comp = 1.0 / std::max(1e-8, rigidity);

            ClothHinge hng{};
            hng.a = a;
            hng.b = b;
            hng.c = c;
            hng.d = d;
            hng.restAngle = static_cast<float>(phi0);
            hng.compliance = static_cast<float>(comp);
            hng.flags = pressed ? (clothPressedCrease | (spec.unilateralCreases ? clothUnilateralFold : 0u)) : 0u;
            rawHinges.push_back(hng);

            if (pressed) {
                creaseAdj[a].push_back(b);
                creaseAdj[b].push_back(a);
            }
        }

        // Validate that every connected component of pressed creases is a simple chain/cycle (>= 2 edges, degree <= 2).
        for (const auto& [v, nbrs] : creaseAdj) {
            const uint32_t cid = globalToClothId[v - gRt.firstParticle];
            require(nbrs.size() <= 2,
                    gCtx + ": Crease branches at _CLOTH_ID " + std::to_string(cid) +
                    " (degree " + std::to_string(nbrs.size()) + "): crease is not a chain");
        }
        std::set<uint32_t> visited;
        for (const auto& [startV, startNbrs] : creaseAdj) {
            (void)startNbrs;
            if (!visited.insert(startV).second) continue;
            std::queue<uint32_t> q;
            q.push(startV);
            size_t degreeSum = 0;
            uint32_t minVert = startV;
            while (!q.empty()) {
                const uint32_t u = q.front();
                q.pop();
                minVert = std::min(minVert, u);
                const auto& nbrs = creaseAdj.at(u);
                degreeSum += nbrs.size();
                for (uint32_t w : nbrs) {
                    if (visited.insert(w).second) q.push(w);
                }
            }
            const size_t compEdges = degreeSum / 2u;
            require(compEdges >= 2u,
                    gCtx + ": Isolated single-edge crease at _CLOTH_ID " +
                    std::to_string(globalToClothId[minVert - gRt.firstParticle]) + ": crease is not a chain");
        }
    }

    // 3. Vertex-disjoint graph coloring of triangles and hinges.
    out.triangles = std::move(rawTriangles);
    std::vector<uint32_t> triOldToNew;
    out.triangleColorOffsets = greedyColor(
        out.triangles, static_cast<uint32_t>(out.particles.size()),
        [](const ClothTriangle& t) { return std::array<uint32_t, 3>{t.indices[0], t.indices[1], t.indices[2]}; },
        &triOldToNew);

    out.hinges = std::move(rawHinges);
    out.hingeColorOffsets = greedyColor(
        out.hinges, static_cast<uint32_t>(out.particles.size()),
        [](const ClothHinge& h) { return std::array<uint32_t, 4>{h.a, h.b, h.c, h.d}; });

    // Remap each garment's triangle indices and boundary edges to final colored triangle indices, and build BVHs.
    for (auto& gRt : garments) {
        gRt.finalTriIndices.reserve(gRt.rawTriIndices.size());
        std::vector<TriBvh::Item> items;
        items.reserve(gRt.rawTriIndices.size());
        for (uint32_t oldIdx : gRt.rawTriIndices) {
            const uint32_t newIdx = triOldToNew[oldIdx];
            gRt.finalTriIndices.push_back(newIdx);
            const auto& tri = out.triangles[newIdx];
            TriBvh::Item it{};
            it.triIndex = newIdx;
            it.a = glm::dvec3(out.particles[tri.indices[0]].restPosition);
            it.b = glm::dvec3(out.particles[tri.indices[1]].restPosition);
            it.c = glm::dvec3(out.particles[tri.indices[2]].restPosition);
            it.centroid = (it.a + it.b + it.c) / 3.0;
            it.box.expand(it.a);
            it.box.expand(it.b);
            it.box.expand(it.c);
            items.push_back(it);
        }
        gRt.triBvh.build(std::move(items));
        for (auto& be : gRt.boundaryEdges) {
            be.finalTriIndex = triOldToNew[be.rawTriIndex];
        }
    }

    // 4. Extract render mesh slices and bind every render vertex (paired outer/lining + rolled hem edges).
    std::map<std::string, const CharacterPartInfo*> partByFilename;
    for (const auto& p : parts) partByFilename.emplace(p.filename, &p);

    std::map<std::string, std::vector<RenderSlice>> renderSlicesByGlb;
    std::set<std::pair<uint32_t, uint32_t>> claimedRenderVerts; // (meshIndex, renderVertex)

    struct RawRangeBindings {
        ClothSubmeshRange range;
        std::vector<ClothRenderBinding> bindings;
    };
    std::vector<RawRangeBindings> allRanges;

    for (const auto& gRt : garments) {
        const auto& spec = gRt.spec;
        const std::string rCtx = spec.renderGlb + " (" + spec.name + ")";
        auto partIt = partByFilename.find(spec.renderGlb);
        require(partIt != partByFilename.end(),
                jsonCtx + ": render_glb '" + spec.renderGlb + "' for garment '" + spec.name +
                "' is not a cooked character part");

        auto slicesIt = renderSlicesByGlb.find(spec.renderGlb);
        if (slicesIt == renderSlicesByGlb.end()) {
            slicesIt = renderSlicesByGlb.emplace(
                spec.renderGlb, extractRenderSlices(partIt->second->path, *partIt->second, skeleton)).first;
        }
        const auto& fileSlices = slicesIt->second;

        // Collect matching render slices in deterministic file order.
        std::vector<const RenderSlice*> matched;
        for (const std::string& wanted : spec.renderMeshes) {
            bool foundAny = false;
            for (const auto& sl : fileSlices) {
                if (sl.nodeName == wanted || sl.meshName == wanted) {
                    if (std::ranges::find(matched, &sl) == matched.end()) matched.push_back(&sl);
                    foundAny = true;
                }
            }
            require(foundAny, rCtx + ": Render mesh '" + wanted + "' not found in " + spec.renderGlb);
        }

        // Flatten garment render vertices while tracking their (meshIndex, renderVertex).
        struct RenderVertInfo {
            uint32_t meshIndex{};
            uint32_t renderVertex{};
            glm::dvec3 pos{};
            glm::dvec3 normal{};
            ClosestTriHit triHit{};
            bool isHem{};
            uint32_t hemEdgeIndex{};
            double hemU{};
            glm::dvec3 hemPoint{};
            bool isOuter{};
            ClothRenderBinding binding{};
        };
        std::vector<RenderVertInfo> rVerts;
        for (const RenderSlice* sl : matched) {
            for (uint32_t k = 0; k < sl->vertexCount; ++k) {
                const uint32_t rv = sl->firstVertex + k;
                require(claimedRenderVerts.insert({sl->meshIndex, rv}).second,
                        rCtx + ": Render vertex " + std::to_string(rv) + " claimed by multiple garments");
                RenderVertInfo rvi{};
                rvi.meshIndex = sl->meshIndex;
                rvi.renderVertex = rv;
                rvi.pos = glm::dvec3(sl->positions[k]);
                rvi.normal = glm::dvec3(sl->normals[k]);
                rVerts.push_back(rvi);
            }
        }

        const double maxBindDistSq = static_cast<double>(spec.maxBindDistance) * static_cast<double>(spec.maxBindDistance);
        const double hemDistLimit = static_cast<double>(spec.hemDistance);

        // Step A: Find driving triangle / rolled-hem boundary edge for every render vertex.
        for (size_t vi = 0; vi < rVerts.size(); ++vi) {
            auto& rv = rVerts[vi];
            rv.triHit = gRt.triBvh.closest(rv.pos, maxBindDistSq);
            require(rv.triHit.triIndex != UINT32_MAX,
                    rCtx + ": Render vertex " + std::to_string(rv.renderVertex) +
                    " cannot be driven by any simulation triangle (exceeds max_bind_distance " +
                    std::to_string(spec.maxBindDistance) + " m)");

            const double triDist = std::sqrt(rv.triHit.distSq);
            const auto& tri = out.triangles[rv.triHit.triIndex];
            const glm::dvec3 x0(out.particles[tri.indices[0]].restPosition);
            const glm::dvec3 x1(out.particles[tri.indices[1]].restPosition);
            const glm::dvec3 x2(out.particles[tri.indices[2]].restPosition);
            const glm::dvec3 triN = glm::normalize(glm::cross(x1 - x0, x2 - x0));

            // Check closest boundary edge for rolled-hem classification.
            if (!gRt.boundaryEdges.empty() && hemDistLimit > 0.0) {
                uint32_t bestEdge = UINT32_MAX;
                double bestEdgeDistSq = hemDistLimit * hemDistLimit;
                double bestEdgeU = 0.0;
                glm::dvec3 bestEdgePt(0.0);
                for (uint32_t ei = 0; ei < gRt.boundaryEdges.size(); ++ei) {
                    const auto& be = gRt.boundaryEdges[ei];
                    const glm::dvec3 ab = be.b - be.a;
                    const double ab2 = glm::dot(ab, ab);
                    const double u = ab2 > 1e-14 ? std::clamp(glm::dot(rv.pos - be.a, ab) / ab2, 0.0, 1.0) : 0.0;
                    const glm::dvec3 pt = be.a + ab * u;
                    const glm::dvec3 d = rv.pos - pt;
                    const double d2 = glm::dot(d, d);
                    if (d2 < bestEdgeDistSq) {
                        bestEdgeDistSq = d2;
                        bestEdge = ei;
                        bestEdgeU = u;
                        bestEdgePt = pt;
                    }
                }
                if (bestEdge != UINT32_MAX) {
                    const double edgeDist = std::sqrt(bestEdgeDistSq);
                    const auto& be = gRt.boundaryEdges[bestEdge];
                    const double nAlign = std::abs(glm::dot(rv.normal, be.triNormal));
                    const double outProj = glm::dot(rv.pos - bestEdgePt, be.outwardInPlane);
                    if (edgeDist <= triDist + 1e-4 &&
                        (nAlign < 0.35 || outProj > 0.25 * static_cast<double>(spec.thickness))) {
                        rv.isHem = true;
                        rv.hemEdgeIndex = bestEdge;
                        rv.hemU = bestEdgeU;
                        rv.hemPoint = bestEdgePt;
                    }
                }
            }

            if (rv.isHem) {
                const auto& be = gRt.boundaryEdges[rv.hemEdgeIndex];
                const auto& hTri = out.triangles[be.finalTriIndex];
                const glm::dvec3 hx0(out.particles[hTri.indices[0]].restPosition);
                const glm::dvec3 hx1(out.particles[hTri.indices[1]].restPosition);
                const glm::dvec3 hx2(out.particles[hTri.indices[2]].restPosition);
                const glm::dmat3 Q0 = hemEdgeFrame(hx0, hx1, hx2, be.localEdge);
                const glm::dvec3 midLocal = glm::transpose(Q0) * (rv.pos - rv.hemPoint);

                ClothRenderBinding rb{};
                rb.simIndex = be.finalTriIndex;
                rb.flags = clothBindHemEdge | (be.localEdge << clothHemEdgeShift);
                rb.bary = {static_cast<float>(rv.hemU), 0.f};
                rb.restMidOffset = glm::vec3(midLocal);
                rb.thicknessSign = 0.f;
                rb.restHalfThickness = {0.f, 0.f, 0.f};
                rb.renderVertex = rv.renderVertex;
                rv.binding = rb;
            } else {
                const double signedH = glm::dot(rv.pos - rv.triHit.point, triN);
                rv.isOuter = (std::abs(signedH) > 1e-5) ? (signedH >= 0.0) : (glm::dot(rv.normal, triN) >= 0.0);
            }
        }

        // Step B: Group surface vertices by unique 3D position (to keep UV-seam splits together) and pair outer <-> lining.
        struct PosGroup {
            glm::dvec3 pos{};
            glm::dvec3 foot{};
            uint32_t triIndex{};
            std::vector<size_t> members;
            bool paired{};
        };
        auto quantKey = [](const glm::dvec3& p) {
            return std::tuple<int64_t, int64_t, int64_t>{
                static_cast<int64_t>(std::llround(p.x * 1e5)),
                static_cast<int64_t>(std::llround(p.y * 1e5)),
                static_cast<int64_t>(std::llround(p.z * 1e5)),
            };
        };
        std::map<std::tuple<int64_t, int64_t, int64_t>, size_t> outerMap, liningMap;
        std::vector<PosGroup> outerGroups, liningGroups;
        for (size_t vi = 0; vi < rVerts.size(); ++vi) {
            if (rVerts[vi].isHem) continue;
            auto& gMap = rVerts[vi].isOuter ? outerMap : liningMap;
            auto& gVec = rVerts[vi].isOuter ? outerGroups : liningGroups;
            const auto key = quantKey(rVerts[vi].pos);
            auto [it, added] = gMap.emplace(key, gVec.size());
            if (added) {
                gVec.push_back({rVerts[vi].pos, rVerts[vi].triHit.point, rVerts[vi].triHit.triIndex, {vi}, false});
            } else {
                gVec[it->second].members.push_back(vi);
            }
        }

        // Build spatial grid on lining foot points for O(1) opposite-side pairing.
        const double pairTol = std::max(static_cast<double>(spec.thickness) * 3.0, 0.005);
        const double pairTolSq = pairTol * pairTol;
        const double cellSize = pairTol;
        auto cellKey = [cellSize](const glm::dvec3& p) {
            return std::tuple<int64_t, int64_t, int64_t>{
                static_cast<int64_t>(std::floor(p.x / cellSize)),
                static_cast<int64_t>(std::floor(p.y / cellSize)),
                static_cast<int64_t>(std::floor(p.z / cellSize)),
            };
        };
        std::map<std::tuple<int64_t, int64_t, int64_t>, std::vector<size_t>> liningGrid;
        for (size_t li = 0; li < liningGroups.size(); ++li) {
            liningGrid[cellKey(liningGroups[li].foot)].push_back(li);
        }

        struct CandidatePair {
            double footDistSq;
            size_t outerIdx;
            size_t liningIdx;
        };
        std::vector<CandidatePair> pairCands;
        for (size_t oi = 0; oi < outerGroups.size(); ++oi) {
            const auto& og = outerGroups[oi];
            const auto& tri = out.triangles[og.triIndex];
            const glm::dvec3 x0(out.particles[tri.indices[0]].restPosition);
            const glm::dvec3 x1(out.particles[tri.indices[1]].restPosition);
            const glm::dvec3 x2(out.particles[tri.indices[2]].restPosition);
            const glm::dvec3 triN = glm::normalize(glm::cross(x1 - x0, x2 - x0));
            const auto [cx, cy, cz] = cellKey(og.foot);
            for (int64_t dx = -1; dx <= 1; ++dx) {
                for (int64_t dy = -1; dy <= 1; ++dy) {
                    for (int64_t dz = -1; dz <= 1; ++dz) {
                        auto it = liningGrid.find({cx + dx, cy + dy, cz + dz});
                        if (it == liningGrid.end()) continue;
                        for (size_t li : it->second) {
                            const auto& lg = liningGroups[li];
                            const glm::dvec3 df = og.foot - lg.foot;
                            const double d2 = glm::dot(df, df);
                            if (d2 > pairTolSq) continue;
                            if (glm::dot(og.pos - lg.pos, triN) <= 0.0) continue;
                            pairCands.push_back({d2, oi, li});
                        }
                    }
                }
            }
        }
        std::ranges::sort(pairCands, [](const CandidatePair& a, const CandidatePair& b) {
            if (a.footDistSq != b.footDistSq) return a.footDistSq < b.footDistSq;
            if (a.outerIdx != b.outerIdx) return a.outerIdx < b.outerIdx;
            return a.liningIdx < b.liningIdx;
        });

        for (const auto& cp : pairCands) {
            auto& og = outerGroups[cp.outerIdx];
            auto& lg = liningGroups[cp.liningIdx];
            if (og.paired || lg.paired) continue;
            og.paired = true;
            lg.paired = true;

            const glm::dvec3 m0 = 0.5 * (og.pos + lg.pos);
            const glm::dvec3 d0 = 0.5 * (og.pos - lg.pos);
            const ClosestTriHit hit = gRt.triBvh.closest(m0, maxBindDistSq);
            const uint32_t sharedTri = hit.triIndex != UINT32_MAX ? hit.triIndex : og.triIndex;
            const auto& tri = out.triangles[sharedTri];
            const glm::dvec3 x0(out.particles[tri.indices[0]].restPosition);
            const glm::dvec3 x1(out.particles[tri.indices[1]].restPosition);
            const glm::dvec3 x2(out.particles[tri.indices[2]].restPosition);

            glm::dvec2 bary;
            glm::dvec3 B0;
            double unusedDistSq;
            closestPointOnTriangle(m0, x0, x1, x2, bary, B0, unusedDistSq);
            const glm::dmat3 Q0 = triangleFrame(x0, x1, x2);
            const glm::dmat3 Q0T = glm::transpose(Q0);
            const glm::vec3 midLocal = glm::vec3(Q0T * (m0 - B0));
            const glm::vec3 halfLocal = glm::vec3(Q0T * d0);

            for (size_t vi : og.members) {
                ClothRenderBinding rb{};
                rb.simIndex = sharedTri;
                rb.flags = clothBindTriangle;
                rb.bary = {static_cast<float>(bary.x), static_cast<float>(bary.y)};
                rb.restMidOffset = midLocal;
                rb.thicknessSign = 1.f;
                rb.restHalfThickness = halfLocal;
                rb.renderVertex = rVerts[vi].renderVertex;
                rVerts[vi].binding = rb;
            }
            for (size_t vi : lg.members) {
                ClothRenderBinding rb{};
                rb.simIndex = sharedTri;
                rb.flags = clothBindTriangle;
                rb.bary = {static_cast<float>(bary.x), static_cast<float>(bary.y)};
                rb.restMidOffset = midLocal;
                rb.thicknessSign = -1.f;
                rb.restHalfThickness = halfLocal;
                rb.renderVertex = rVerts[vi].renderVertex;
                rVerts[vi].binding = rb;
            }
        }

        // Bind any remaining unpaired surface vertices with exact rest reconstruction.
        auto bindUnpaired = [&](const std::vector<PosGroup>& groups, float sgn) {
            for (const auto& grp : groups) {
                if (grp.paired) continue;
                for (size_t vi : grp.members) {
                    auto& rv = rVerts[vi];
                    const auto& tri = out.triangles[rv.triHit.triIndex];
                    const glm::dvec3 x0(out.particles[tri.indices[0]].restPosition);
                    const glm::dvec3 x1(out.particles[tri.indices[1]].restPosition);
                    const glm::dvec3 x2(out.particles[tri.indices[2]].restPosition);
                    const glm::dmat3 Q0 = triangleFrame(x0, x1, x2);
                    const glm::dvec3 local = glm::transpose(Q0) * (rv.pos - rv.triHit.point);

                    ClothRenderBinding rb{};
                    rb.simIndex = rv.triHit.triIndex;
                    rb.flags = clothBindTriangle;
                    rb.bary = {static_cast<float>(rv.triHit.bary.x), static_cast<float>(rv.triHit.bary.y)};
                    rb.restMidOffset = {static_cast<float>(local.x), static_cast<float>(local.y), 0.f};
                    rb.thicknessSign = sgn;
                    rb.restHalfThickness = {0.f, 0.f, static_cast<float>(static_cast<double>(sgn) * local.z)};
                    rb.renderVertex = rv.renderVertex;
                    rv.binding = rb;
                }
            }
        };
        bindUnpaired(outerGroups, 1.f);
        bindUnpaired(liningGroups, -1.f);

        // Emit submesh ranges (one per contiguous slice on each meshIndex).
        size_t cursor = 0;
        for (const RenderSlice* sl : matched) {
            RawRangeBindings rb{};
            rb.range = {sl->meshIndex, sl->firstVertex, sl->vertexCount, spec.layer};
            rb.bindings.reserve(sl->vertexCount);
            for (uint32_t k = 0; k < sl->vertexCount; ++k) rb.bindings.push_back(rVerts[cursor++].binding);
            allRanges.push_back(std::move(rb));
        }
    }

    // Sort ranges deterministically by (meshIndex, firstRenderVertex) and merge adjacent contiguous slices of same layer.
    std::ranges::sort(allRanges, [](const RawRangeBindings& a, const RawRangeBindings& b) {
        if (a.range.meshIndex != b.range.meshIndex) return a.range.meshIndex < b.range.meshIndex;
        return a.range.firstRenderVertex < b.range.firstRenderVertex;
    });
    for (auto& item : allRanges) {
        if (!out.renderRanges.empty()) {
            auto& prev = out.renderRanges.back();
            if (prev.meshIndex == item.range.meshIndex && prev.layer == item.range.layer &&
                prev.firstRenderVertex + prev.renderVertexCount == item.range.firstRenderVertex) {
                prev.renderVertexCount += item.range.renderVertexCount;
                out.renderBindings.insert(out.renderBindings.end(), item.bindings.begin(), item.bindings.end());
                continue;
            }
        }
        out.renderRanges.push_back(item.range);
        out.renderBindings.insert(out.renderBindings.end(), item.bindings.begin(), item.bindings.end());
    }

    // 5. Compute one-way inter-layer proxy contacts (outer free particles -> closest inner layer triangle).
    struct BestContact {
        double distSq = std::numeric_limits<double>::max();
        ClothProxyContact contact{};
    };
    std::map<std::pair<uint32_t, uint32_t>, BestContact> bestContacts; // (particleIndex, targetLayer)

    for (const auto& cs : contactSpecs) {
        const auto& outerG = garments[garmentByName.at(cs.outerGarment)];
        const auto& innerG = garments[garmentByName.at(cs.innerGarment)];
        require(outerG.spec.layer > innerG.spec.layer,
                jsonCtx + ": layer_contacts outer_garment '" + cs.outerGarment + "' (layer " +
                std::to_string(outerG.spec.layer) + ") must have higher layer than inner_garment '" +
                cs.innerGarment + "' (layer " + std::to_string(innerG.spec.layer) + ")");

        const double maxD2 = static_cast<double>(cs.maxDistance) * static_cast<double>(cs.maxDistance);
        for (uint32_t li = 0; li < outerG.particleCount; ++li) {
            const uint32_t pIdx = outerG.firstParticle + li;
            const auto& pt = out.particles[pIdx];
            if (pt.invMass <= 0.f) continue;
            if (pt.layer <= innerG.spec.layer) continue;

            const ClosestTriHit hit = innerG.triBvh.closest(glm::dvec3(pt.restPosition), maxD2);
            if (hit.triIndex == UINT32_MAX) continue;

            const auto key = std::make_pair(pIdx, innerG.spec.layer);
            auto& slot = bestContacts[key];
            if (hit.distSq < slot.distSq ||
                (hit.distSq == slot.distSq && hit.triIndex < slot.contact.targetTriangle)) {
                slot.distSq = hit.distSq;
                slot.contact = ClothProxyContact{};
                slot.contact.particleIndex = pIdx;
                slot.contact.targetTriangle = hit.triIndex;
                slot.contact.targetLayer = innerG.spec.layer;
                slot.contact.clearance = cs.clearance;
                slot.contact.restBary = {static_cast<float>(hit.bary.x), static_cast<float>(hit.bary.y)};
            }
        }
    }

    out.proxyContacts.reserve(bestContacts.size());
    for (const auto& [key, entry] : bestContacts) {
        (void)key;
        out.proxyContacts.push_back(entry.contact);
    }
    std::ranges::sort(out.proxyContacts, [](const ClothProxyContact& a, const ClothProxyContact& b) {
        if (a.targetLayer != b.targetLayer) return a.targetLayer < b.targetLayer;
        if (a.particleIndex != b.particleIndex) return a.particleIndex < b.particleIndex;
        return a.targetTriangle < b.targetTriangle;
    });

    // 6. Cloth colliders (bind-pose metres).
    for (const auto& c : allColliders) {
        if (c.layers & colliderCloth) out.colliders.push_back(c);
    }

    verifyCookedCloth(out, jsonCtx);
    return out;
}
} // namespace cook
