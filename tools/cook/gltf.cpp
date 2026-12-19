#include "cook.hpp"
#include <tatara/controls.h>
#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <string_view>
#define CGLTF_IMPLEMENTATION
#include "rig.hpp"

namespace cook {
namespace {
using namespace std::string_view_literals;

// Map exported material names to generic engine surface kinds (ADR 0020).
void classifyMaterial(std::string_view name, bool masked, bool doubleSided, Material& m) {
    if (name.starts_with("m.skin-")) {
        const bool fine = name == "m.skin-head";
        m.flags = fine ? SurfaceKind::skinFine : SurfaceKind::skin;
        m.reflectance = fine ? 0.03612116f : 0.03096099f;
        m.scatterWeight = fine ? 0.127f : 0.245f;
        m.scatterScale = fine ? 1.04f : 1.50f;
        m.metallic = 0.f;
        m.transmission = 0.f;
    } else if (name.starts_with("m.eye-")) {
        if (name == "m.eye-cornea") {
            m.flags = SurfaceKind::eyeCornea | MaterialFlag::clearLayer;
            m.reflectance = 1.43f;
            m.roughness = 0.031f;
            m.scatterScale = 1.376f;
            m.aux = 0.010f;
            m.doubleSided = 1u;
        } else if (name == "m.eye-wet") {
            m.flags = SurfaceKind::eyeMeniscus | MaterialFlag::clearLayer;
            m.reflectance = 1.24f;
            m.roughness = 0.031f;
            m.scatterScale = 1.334f;
            m.aux = 0.f;
            m.doubleSided = 1u;
        } else {
            m.flags = SurfaceKind::eyeGlobe;
            m.reflectance = 0.0192f;
            m.scatterWeight = 0.072f;
            m.scatterScale = 0.56f;
            m.aux = 0.39f;
            m.metallic = 0.f;
        }
    } else if (name.starts_with("m.hair-")) {
        if (!masked) {
            m.flags = SurfaceKind::cloth;
            m.reflectance = 0.0192f;
            m.scatterWeight = 0.65f;
            m.scatterScale = 0.58f;
            m.aux = 0.006f;
        } else if (name == "m.hair-brow") {
            m.flags = SurfaceKind::hairShort;
            m.reflectance = 0.04652f;
            m.scatterWeight = 0.18f;
            m.scatterScale = 2.5f;
            m.aux = 0.002f;
            m.metallic = 0.f;
        } else {
            m.flags = SurfaceKind::hair | MaterialFlag::stochasticAlpha;
            m.reflectance = 0.04652f;
            m.scatterWeight = 0.50f;
            m.scatterScale = 3.5f;
            m.aux = 0.018f;
            m.metallic = 0.f;
        }
    } else if (name.starts_with("m.cloth-") || (doubleSided && !masked && name.ends_with("-cotton"))) {
        if (doubleSided) {
            m.flags = SurfaceKind::clothThin | MaterialFlag::windCloth;
            m.reflectance = 0.0192f;
            m.transmission = 0.22f;
            m.scatterWeight = 0.72f;
            m.scatterScale = 0.55f;
            m.aux = 0.f;
        } else {
            m.flags = SurfaceKind::cloth;
            m.reflectance = 0.0192f;
            m.scatterWeight = 0.65f;
            m.scatterScale = 0.58f;
            m.aux = 0.006f;
        }
    }
}

// Compute per-vertex root-to-tip hair flow angle in each vertex's tangent
// basis (U, B) from the alpha structure tensor and _WIND / density gradient,
// and pack it into bits 24..31 of Vertex::tint (unused by RGB tinting).
void encodeHairFlow(Mesh& mesh, size_t firstVertex, size_t vertexCount, size_t firstIndex,
                    const AlphaImage& alpha) {
    if (!vertexCount || mesh.indices.size() <= firstIndex) return;
    std::vector<size_t> parent(vertexCount);
    std::iota(parent.begin(), parent.end(), 0);
    auto find = [&](size_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    for (size_t i = firstIndex; i < mesh.indices.size(); i += 3) {
        const size_t a = mesh.indices[i] - firstVertex;
        const size_t b = mesh.indices[i + 1] - firstVertex;
        const size_t c = mesh.indices[i + 2] - firstVertex;
        const size_t ra = find(a), rb = find(b), rc = find(c);
        parent[rb] = ra;
        parent[rc] = ra;
    }

    struct CompStats {
        glm::vec2 uvMin{1e9f}, uvMax{-1e9f};
        double windDotV = 0.0;
        double windWeight = 0.0;
        glm::vec2 uvFlow{0.f, 1.f};
    };
    std::map<size_t, CompStats> comps;
    for (size_t v = 0; v < vertexCount; ++v) {
        auto& st = comps[find(v)];
        const auto uv = mesh.vertices[firstVertex + v].uv;
        st.uvMin = glm::min(st.uvMin, uv);
        st.uvMax = glm::max(st.uvMax, uv);
    }
    // Check _WIND.x correlation with +V per component and across the whole primitive.
    double primWindDotV = 0.0, primWindWeight = 0.0;
    for (size_t i = firstIndex; i < mesh.indices.size(); i += 3) {
        const auto& v0 = mesh.vertices[mesh.indices[i]];
        const auto& v1 = mesh.vertices[mesh.indices[i + 1]];
        const auto& v2 = mesh.vertices[mesh.indices[i + 2]];
        const float dw1 = v1.wind.x - v0.wind.x, dw2 = v2.wind.x - v0.wind.x;
        const float du1 = v1.uv.x - v0.uv.x, dv1 = v1.uv.y - v0.uv.y;
        const float du2 = v2.uv.x - v0.uv.x, dv2 = v2.uv.y - v0.uv.y;
        const float det = du1 * dv2 - du2 * dv1;
        if (std::abs(det) < 1e-10f) continue;
        // d(wind.x) / dv in UV space:
        const float dwDv = (-du2 * dw1 + du1 * dw2) / det;
        if (std::abs(dw1) + std::abs(dw2) > 1e-4f) {
            const double w = static_cast<double>(std::abs(det));
            auto& st = comps[find(mesh.indices[i] - firstVertex)];
            st.windDotV += static_cast<double>(dwDv) * w;
            st.windWeight += w;
            primWindDotV += static_cast<double>(dwDv) * w;
            primWindWeight += w;
        }
    }

    const int W = static_cast<int>(alpha.width);
    const int H = static_cast<int>(alpha.height);
    for (auto& [root, st] : comps) {
        const int u0 = std::clamp(static_cast<int>(std::floor(st.uvMin.x * static_cast<float>(W - 1))), 0, W - 2);
        const int u1 = std::clamp(static_cast<int>(std::ceil(st.uvMax.x * static_cast<float>(W - 1))), u0 + 1, W - 1);
        const int v0 = std::clamp(static_cast<int>(std::floor(st.uvMin.y * static_cast<float>(H - 1))), 0, H - 2);
        const int v1 = std::clamp(static_cast<int>(std::ceil(st.uvMax.y * static_cast<float>(H - 1))), v0 + 1, H - 1);
        double gx = 0.0, gy = 0.0, topA = 0.0, botA = 0.0;
        const int vm = (v0 + v1) / 2;
        for (int y = v0; y < v1; ++y) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(W);
            const size_t nextRow = static_cast<size_t>(y + 1) * static_cast<size_t>(W);
            for (int x = u0; x < u1; ++x) {
                const int a00 = alpha.alpha[row + static_cast<size_t>(x)];
                const int a10 = alpha.alpha[row + static_cast<size_t>(x + 1)];
                const int a01 = alpha.alpha[nextRow + static_cast<size_t>(x)];
                gx += std::abs(a10 - a00);
                gy += std::abs(a01 - a00);
                if (y < vm) topA += a00;
                else botA += a00;
            }
        }
        if (gx >= gy) {
            // Strands run along V; orient root -> tip via _WIND.x gradient (component or
            // primitive consensus for pinned root cards), falling back to denser-root alpha.
            float signV = 1.f;
            if (st.windWeight > 0.0 && std::abs(st.windDotV) > 1e-8)
                signV = st.windDotV >= 0.0 ? 1.f : -1.f;
            else if (primWindWeight > 0.0 && std::abs(primWindDotV) > 1e-8)
                signV = primWindDotV >= 0.0 ? 1.f : -1.f;
            else
                signV = topA >= botA ? 1.f : -1.f;
            st.uvFlow = {0.f, signV};
        } else {
            // Strands run along U (e.g. brows).
            st.uvFlow = {1.f, 0.f};
        }
    }

    std::vector<glm::vec2> flowUB(vertexCount, glm::vec2(0.f));
    for (size_t i = firstIndex; i < mesh.indices.size(); i += 3) {
        const size_t i0 = mesh.indices[i] - firstVertex;
        const size_t i1 = mesh.indices[i + 1] - firstVertex;
        const size_t i2 = mesh.indices[i + 2] - firstVertex;
        const auto& v0 = mesh.vertices[firstVertex + i0];
        const auto& v1 = mesh.vertices[firstVertex + i1];
        const auto& v2 = mesh.vertices[firstVertex + i2];
        const glm::vec3 e1 = v1.position - v0.position, e2 = v2.position - v0.position;
        const float du1 = v1.uv.x - v0.uv.x, dv1 = v1.uv.y - v0.uv.y;
        const float du2 = v2.uv.x - v0.uv.x, dv2 = v2.uv.y - v0.uv.y;
        const float det = du1 * dv2 - du2 * dv1;
        if (std::abs(det) < 1e-10f) continue;
        const glm::vec3 dPdu = (dv2 * e1 - dv1 * e2) / det;
        const glm::vec3 dPdv = (-du2 * e1 + du1 * e2) / det;
        const auto uvFlow = comps.at(find(i0)).uvFlow;
        const glm::vec3 dir = uvFlow.x * dPdu + uvFlow.y * dPdv;
        const float len = glm::length(dir);
        if (len < 1e-9f) continue;
        const glm::vec3 unitDir = dir / len;
        for (size_t vi : {i0, i1, i2}) {
            const auto& v = mesh.vertices[firstVertex + vi];
            const glm::vec3 N = glm::normalize(v.normal);
            glm::vec3 U = glm::vec3(v.tangent) - N * glm::dot(N, glm::vec3(v.tangent));
            const float uLen = glm::length(U);
            if (uLen < 1e-6f) continue;
            U /= uLen;
            const glm::vec3 B = glm::cross(N, U) * (v.tangent.w < 0.f ? -1.f : 1.f);
            flowUB[vi] += glm::vec2(glm::dot(unitDir, U), glm::dot(unitDir, B));
        }
    }

    constexpr float twoPi = 2.f * std::numbers::pi_v<float>;
    for (size_t v = 0; v < vertexCount; ++v) {
        glm::vec2 f = flowUB[v];
        if (glm::dot(f, f) < 1e-10f) f = {0.f, -1.f};
        float angle = std::atan2(f.y, f.x);
        if (angle < 0.f) angle += twoPi;
        const uint32_t code = static_cast<uint32_t>(std::lround(angle * (256.f / twoPi))) & 255u;
        auto& tint = mesh.vertices[firstVertex + v].tint;
        tint = (tint & 0x00ffffffu) | (code << 24);
    }
}

// A primitive can include many triangles of quite different sizes. Its
// centre and power must not depend on how densely it was tessellated.
Emitter measure(const Mesh& mesh, size_t first, uint32_t material, glm::vec3 mean) {
    auto point = [&](size_t i) { return glm::dvec3(mesh.vertices[mesh.indices[i]].position); };
    double area = 0;
    glm::dvec3 moment(0);
    for (size_t i = first; i < mesh.indices.size(); i += 3) {
        auto a = point(i), b = point(i+1), c = point(i+2);
        double triangle = .5 * glm::length(glm::cross(b-a, c-a));
        area += triangle;
        moment += (a + b + c) * (triangle / 3.);
    }
    require(area > 0 && std::isfinite(static_cast<float>(area)), "Invalid emissive surface area");
    auto center = moment / area;
    require(std::isfinite(glm::dot(center, center)), "Invalid emissive surface center");
    double radius = 0;
    for (size_t i = first; i < mesh.indices.size(); ++i)
        radius = std::max(radius, glm::distance(point(i), center));
    require(radius > 0 && std::isfinite(static_cast<float>(radius)), "Invalid emissive surface radius");
    return {glm::vec3(center), static_cast<float>(radius), mean, static_cast<float>(area), material};
}

glm::vec4 readRaw(const cgltf_accessor& data, size_t i) {
    glm::vec4 value{};
    require(cgltf_accessor_read_float(&data, i, glm::value_ptr(value), 4), "Invalid attribute or key");
    return value;
}

bool finiteVec(glm::vec2 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(glm::dot(v, v)); }
bool finiteVec(glm::vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(glm::dot(v, v)); }
bool finiteVec(glm::vec4 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w); }

glm::vec3 perpendicular(glm::vec3 n) {
    glm::vec3 ref = std::abs(n.y) < .99f ? glm::vec3(0, 1, 0) : glm::vec3(0, 0, 1);
    return glm::normalize(glm::cross(ref, n));
}

struct Importer {
    Cache& cache;
    Model model;
    std::map<const cgltf_material*, uint32_t> rows;

    std::vector<glm::vec3> emissionMeans;
    std::map<uint32_t, AlphaImage> hairAlphas;

    uint32_t texture(const cgltf_texture_view& view, const char* role, TextureFormat format,
                     glm::vec3* mean = nullptr, MipPolicy mipPolicy = MipPolicy::standard, float alphaRef = .5f) {
        auto image = view.texture ? view.texture->image : nullptr;
        if (!image || !image->buffer_view)
            throw std::runtime_error(std::string("Missing embedded ") + role + " texture");
        require(image->mime_type && image->mime_type == "image/png"sv, "Textures must be embedded PNGs");
        require(view.texcoord == 0 && !view.has_transform, "Textures must use the asset's single UV set");
        const auto* bytes = cgltf_buffer_view_data(image->buffer_view);
        require(bytes != nullptr, "Missing texture data");
        auto ref = cache.texture({bytes, image->buffer_view->size}, format, mean, mipPolicy, alphaRef);
        auto it = std::ranges::find(model.textures, ref.key, &TextureRef::key);
        auto index = static_cast<uint32_t>(it - model.textures.begin());
        if (it == model.textures.end()) model.textures.push_back(ref);
        return index;
    }

    uint32_t material(const cgltf_material& source) {
        auto [it, added] = rows.emplace(&source, static_cast<uint32_t>(rows.size()));
        if (!added) return it->second;
        require(source.alpha_mode != cgltf_alpha_mode_blend, "Alpha blending is unsupported, use MASK");
        const bool masked = source.alpha_mode == cgltf_alpha_mode_mask;
        if (masked)
            require(source.double_sided && source.alpha_cutoff == .5f, "MASK must be double-sided with cutoff 0.5");
        require(source.has_pbr_metallic_roughness, "Missing metallic-roughness material textures");
        const auto& pbr = source.pbr_metallic_roughness;
        auto& m = model.materials.emplace_back();
        const std::string_view matName = source.name ? std::string_view(source.name) : std::string_view{};
        model.names.emplace_back(matName);
        m.color = glm::make_vec3(pbr.base_color_factor);
        m.opacity = pbr.base_color_factor[3];
        m.roughness = pbr.roughness_factor;
        m.metallic = pbr.metallic_factor;
        m.normalScale = source.normal_texture.scale;
        m.doubleSided = source.double_sided ? 1u : 0u;
        classifyMaterial(matName, masked, source.double_sided != 0, m);
        const uint32_t kind = m.flags & MaterialFlag::kindMask;
        MipPolicy policy = MipPolicy::standard;
        if (kind == SurfaceKind::hair) policy = MipPolicy::hairCoverage;
        else if (masked) policy = MipPolicy::maskCoverage;
        const float alphaRef = m.opacity > 0.f ? 0.5f / m.opacity : 0.5f;
        m.albedoMap = texture(pbr.base_color_texture, "base colour", TextureFormat::bc7Srgb, nullptr, policy, alphaRef);
        if (kind == SurfaceKind::hair || kind == SurfaceKind::hairShort) {
            const auto* bv = pbr.base_color_texture.texture->image->buffer_view;
            const auto* bytes = cgltf_buffer_view_data(bv);
            hairAlphas.emplace(it->second, decodeAlpha({bytes, bv->size}));
        }
        m.normalMap = texture(source.normal_texture, "normal", TextureFormat::bc5);
        m.surfaceMap = texture(pbr.metallic_roughness_texture, "packed ORM", TextureFormat::bc7);
        if (auto occlusion = source.occlusion_texture.texture) {
            require(occlusion->image == pbr.metallic_roughness_texture.texture->image,
                    "Occlusion, roughness and metalness must be packed together");
            m.occlusionStrength = source.occlusion_texture.scale;
        }
        m.emissiveColor = glm::make_vec3(source.emissive_factor);
        if (source.has_emissive_strength) m.emissiveColor *= source.emissive_strength.emissive_strength;
        require(glm::all(glm::greaterThanEqual(m.emissiveColor, glm::vec3(0))) &&
                std::isfinite(glm::length(m.emissiveColor)), "Invalid emissive colour or strength");
        auto& mean = emissionMeans.emplace_back(1.f);
        if (source.emissive_texture.texture)
            m.emissiveMap = texture(source.emissive_texture, "emissive", TextureFormat::bc7Srgb, &mean);
        return it->second;
    }

    std::vector<uint32_t> palette;
    std::map<std::string, size_t> repairedTangents;
    HairCardFilter hairFilter = HairCardFilter::all;
    std::string_view hairPrefix{};

    void influences(const cgltf_primitive& prim, size_t count, Mesh& mesh) const {
        struct Set { const cgltf_accessor* weights; const cgltf_accessor* joints; };
        std::vector<Set> sets;
        for (auto& attr : std::span(prim.attributes, prim.attributes_count))
            if (attr.type == cgltf_attribute_type_weights) {
                auto joints = cgltf_find_accessor(&prim, cgltf_attribute_type_joints, attr.index);
                require(attr.data->type == cgltf_type_vec4 && (!joints || joints->type == cgltf_type_vec4),
                        "Expected four joint indices and weights per set");
                sets.push_back({attr.data, joints});
            }
        if (sets.empty()) {
            require(palette.empty(), "Missing skin weights");
            return;
        }
        for (size_t i = 0; i < count; ++i) {
            Influences skin;
            int slots = 0;
            float sum = 0;
            for (auto [weights, joints] : sets) {
                auto w = read(*weights, i);
                auto ids = joints ? read(*joints, i) : glm::vec4(0);
                for (int k = 0; k < 4; ++k) {
                    if (w[k] == 0) continue;
                    if (slots >= 4) throw std::runtime_error("More than four weights on vertex " + std::to_string(i));
                    require(w[k] > 0, "Negative joint weight");
                    if (joints) {
                        require(ids[k] >= 0 && ids[k] < static_cast<float>(palette.size()) &&
                                std::floor(ids[k]) == ids[k], "Joint index outside skeleton");
                        skin.joints |= palette[static_cast<size_t>(ids[k])] << (8 * slots);
                    }
                    skin.weights[slots++] = w[k];
                    sum += w[k];
                }
            }
            require(std::abs(sum - 1) <= .001f, "Vertex weights must be normalized");
            skin.weights /= sum;
            mesh.influences.push_back(skin);
        }
        for (auto set : sets) require(set.joints, "Missing joint indices");
    }

    static void indices(const cgltf_primitive& prim, size_t count, size_t first, std::vector<uint32_t>& dst) {
        const size_t n = prim.indices ? prim.indices->count : count;
        require(n && n % 3 == 0 && first + count <= UINT32_MAX, "Expected triangle geometry");
        require(!prim.indices || !prim.indices->is_sparse, "Sparse indices are unsupported");
        for (size_t i = 0; i < n; ++i) {
            size_t index = prim.indices ? cgltf_accessor_read_index(prim.indices, i) : i;
            if (index >= count) throw std::runtime_error("Triangle index out of bounds");
            dst.push_back(static_cast<uint32_t>(first + index));
        }
    }

    void primitive(const cgltf_primitive& prim, glm::mat4 transform, CollisionMesh* hull, const std::string& meshName) {
        require(prim.type == cgltf_primitive_type_triangles, "Only triangles are supported");
        auto pos = cgltf_find_accessor(&prim, cgltf_attribute_type_position, 0);
        require(pos && pos->type == cgltf_type_vec3, "Missing vertex positions");
        auto position = [&](size_t i) { return glm::vec3(transform * glm::vec4(glm::vec3(readRaw(*pos, i)), 1)); };
        if (hull) {
            indices(prim, pos->count, hull->vertices.size(), hull->indices);
            require(hull->indices.size() <= 64 * 3, hull->name + " exceeds 64 collision triangles");
            size_t badPositions = 0;
            for (size_t i = 0; i < pos->count; ++i) {
                auto p = position(i);
                if (!finiteVec(p)) ++badPositions;
                hull->vertices.push_back(p);
            }
            require(!badPositions, meshName + ": " + std::to_string(badPositions) + " non-finite vertex positions");
            return;
        }
        auto normal = cgltf_find_accessor(&prim, cgltf_attribute_type_normal, 0);
        auto tangent = cgltf_find_accessor(&prim, cgltf_attribute_type_tangent, 0);
        auto uv = cgltf_find_accessor(&prim, cgltf_attribute_type_texcoord, 0);
        auto tint = cgltf_find_accessor(&prim, cgltf_attribute_type_color, 0);
        require(!tint || tint->type == cgltf_type_vec3 || tint->type == cgltf_type_vec4, "COLOR_0 must be RGB or RGBA");
        const cgltf_accessor* wind = nullptr;
        for (const auto& attr : std::span(prim.attributes, prim.attributes_count))
            if (attr.name && attr.name == "_WIND"sv) wind = attr.data;
        require(!wind || wind->type == cgltf_type_vec2, "_WIND must have two components");
        require(normal && normal->type == cgltf_type_vec3 && tangent && tangent->type == cgltf_type_vec4,
                "Missing normals or tangents");
        require(uv && uv->type == cgltf_type_vec2 && !cgltf_find_accessor(&prim, cgltf_attribute_type_texcoord, 1),
                "Expected one UV set");
        require(prim.material != nullptr, "Missing material and textures");
        auto row = material(*prim.material);
        auto& mat = model.materials[row];
        if (wind && palette.empty() && (mat.flags & MaterialFlag::windCloth) == 0)
            mat.flags |= MaterialFlag::windTree;
        const MeshStream stream = materialMeshStream(model.names[row], prim.material->alpha_mode == cgltf_alpha_mode_mask);
        require(((mat.flags & MaterialFlag::clearLayer) != 0) == (stream == MeshStream::clear),
                "Internal clear-layer classification mismatch for " + model.names[row]);
        auto& mesh = stream == MeshStream::clear ? model.clear :
                     (stream == MeshStream::masked ? model.masked : model.solid);
        influences(prim, pos->count, mesh);
        const auto firstIndex = mesh.indices.size();
        const auto firstVertex = mesh.vertices.size();
        indices(prim, pos->count, firstVertex, mesh.indices);
        const glm::mat3 basis(transform);
        float determinant = glm::determinant(basis);
        require(std::isfinite(determinant) && std::abs(determinant) > 1e-12f, "Singular node transform");
        auto normals = glm::transpose(glm::inverse(basis));
        size_t badPositions = 0, badNormals = 0, badUvs = 0, badColors = 0, badWind = 0, repaired = 0;
        std::vector<uint8_t> repair(pos->count, 0);
        for (size_t i = 0; i < pos->count; ++i) {
            auto& v = mesh.vertices.emplace_back();
            v.position = position(i);
            if (!finiteVec(v.position)) ++badPositions;
            v.material = row;
            auto rn = glm::vec3(readRaw(*normal, i));
            auto wn = normals * rn;
            float nlen = glm::length(wn);
            if (finiteVec(rn) && finiteVec(wn) && std::isfinite(nlen) && nlen > 1e-6f) {
                v.normal = wn / nlen;
            } else {
                ++badNormals;
                v.normal = {0, 1, 0};
            }
            auto t = readRaw(*tangent, i);
            bool ok = finiteVec(t) && std::abs(t.w) > 1e-4f;
            if (ok) {
                glm::vec3 tw = basis * glm::vec3(t);
                float len = glm::length(tw);
                if (finiteVec(tw) && std::isfinite(len) && len > 1e-4f) {
                    glm::vec3 tu = tw / len;
                    glm::vec3 ortho = tu - v.normal * glm::dot(v.normal, tu);
                    float orthoLen = glm::length(ortho);
                    if (std::isfinite(orthoLen) && orthoLen > 1e-3f) {
                        float sign = t.w < 0 ? -1.f : 1.f;
                        v.tangent = {ortho / orthoLen, determinant < 0 ? -sign : sign};
                    } else ok = false;
                } else ok = false;
            }
            if (!ok) {
                repair[i] = 1;
                ++repaired;
            }
            v.uv = glm::vec2(readRaw(*uv, i));
            if (!finiteVec(v.uv)) ++badUvs;
            if (tint) {
                auto c = glm::vec3(readRaw(*tint, i));
                if (!finiteVec(c)) ++badColors;
                else v.tint = glm::packUnorm4x8(glm::vec4(c, 1));
            }
            if (wind) {
                auto w = glm::vec2(readRaw(*wind, i));
                if (!finiteVec(w)) ++badWind;
                else v.wind = w;
            }
        }
        require(!badPositions, meshName + ": " + std::to_string(badPositions) + " non-finite vertex positions");
        require(!badNormals, meshName + ": " + std::to_string(badNormals) + " invalid or zero-length vertex normals");
        require(!badUvs, meshName + ": " + std::to_string(badUvs) + " non-finite UVs");
        require(!badColors, meshName + ": " + std::to_string(badColors) + " non-finite vertex colors");
        require(!badWind, meshName + ": " + std::to_string(badWind) + " non-finite _WIND values");
        if (repaired) {
            std::vector<glm::dvec3> accumT(pos->count, glm::dvec3(0)), accumB(pos->count, glm::dvec3(0));
            for (size_t k = firstIndex; k < mesh.indices.size(); k += 3) {
                size_t idx[3] = {mesh.indices[k] - firstVertex, mesh.indices[k+1] - firstVertex, mesh.indices[k+2] - firstVertex};
                if (!repair[idx[0]] && !repair[idx[1]] && !repair[idx[2]]) continue;
                const auto& v0 = mesh.vertices[firstVertex + idx[0]];
                const auto& v1 = mesh.vertices[firstVertex + idx[1]];
                const auto& v2 = mesh.vertices[firstVertex + idx[2]];
                glm::dvec3 e1 = glm::dvec3(v1.position) - glm::dvec3(v0.position);
                glm::dvec3 e2 = glm::dvec3(v2.position) - glm::dvec3(v0.position);
                glm::dvec2 d1 = glm::dvec2(v1.uv) - glm::dvec2(v0.uv);
                glm::dvec2 d2 = glm::dvec2(v2.uv) - glm::dvec2(v0.uv);
                double det = d1.x * d2.y - d1.y * d2.x;
                if (!std::isfinite(det) || std::abs(det) <= 1e-12) continue;
                glm::dvec3 T = (e1 * d2.y - e2 * d1.y) / det;
                glm::dvec3 B = (e2 * d1.x - e1 * d2.x) / det;
                double lenT = glm::length(T), lenB = glm::length(B);
                double area = glm::length(glm::cross(e1, e2));
                if (!std::isfinite(lenT) || lenT <= 1e-9 || !std::isfinite(area) || area <= 1e-12) continue;
                glm::dvec3 uT = T / lenT;
                glm::dvec3 uB = (std::isfinite(lenB) && lenB > 1e-9) ? (B / lenB) : glm::dvec3(0);
                for (size_t j : idx) {
                    if (!repair[j]) continue;
                    accumT[j] += uT * area;
                    accumB[j] += uB * area;
                }
            }
            for (size_t i = 0; i < pos->count; ++i) {
                if (!repair[i]) continue;
                auto& v = mesh.vertices[firstVertex + i];
                glm::dvec3 n(v.normal);
                glm::dvec3 ortho = accumT[i] - n * glm::dot(n, accumT[i]);
                double len = glm::length(ortho);
                if (std::isfinite(len) && len > 1e-9) {
                    glm::dvec3 T = ortho / len;
                    // glTF / Blender green-up normal maps: bitangent = -dP/dv = cross(N, T) * w.
                    double w = glm::dot(glm::cross(n, T), -accumB[i]) < 0 ? -1.0 : 1.0;
                    v.tangent = {glm::vec3(T), static_cast<float>(w)};
                } else {
                    v.tangent = {perpendicular(v.normal), 1.f};
                }
            }
            repairedTangents[meshName] += repaired;
        }
        const uint32_t kind = mat.flags & MaterialFlag::kindMask;
        if (kind == SurfaceKind::hair || kind == SurfaceKind::hairShort)
            encodeHairFlow(mesh, firstVertex, pos->count, firstIndex, hairAlphas.at(row));
        if (mat.emissiveColor != glm::vec3(0))
            mesh.emitters.push_back(measure(mesh, firstIndex, row, emissionMeans[row]));
    }

    void node(const cgltf_node& source) {
        if (source.mesh) {
            glm::mat4 transform;
            cgltf_node_transform_world(&source, glm::value_ptr(transform));
            std::string name = source.name ? source.name : "";
            if (!name.starts_with("col.") && source.mesh->name) name = source.mesh->name;
            CollisionMesh* hull = nullptr;
            if (name.starts_with("col.")) {
                if (hairFilter == HairCardFilter::onlyCards) {
                    for (auto child : std::span(source.children, source.children_count)) node(*child);
                    return;
                }
                hull = &model.hulls.emplace_back();
                hull->name = name;
            }
            if (!hull && !palette.empty()) {
                require(source.skin, "Drawable mesh is missing its skin");
                // glTF skinned vertex positions are in bind space. The node
                // transform must not be applied a second time.
                transform = glm::mat4(1);
            }
            const std::string& meshName = name.empty() ? std::string("mesh") : name;
            if (!hull && hairFilter != HairCardFilter::all && source.mesh->primitives_count > 0) {
                std::string firstCard, firstOther;
                for (const auto& prim : std::span(source.mesh->primitives, source.mesh->primitives_count)) {
                    const std::string_view mn = (prim.material && prim.material->name)
                        ? std::string_view(prim.material->name) : std::string_view{};
                    if (isHairCardMaterial(mn, hairPrefix)) {
                        if (firstCard.empty()) firstCard = std::string(mn);
                    } else {
                        if (firstOther.empty()) firstOther = mn.empty() ? std::string("<unnamed>") : std::string(mn);
                    }
                }
                require(firstCard.empty() || firstOther.empty(),
                        "glTF mesh '" + meshName + "' mixes hair-card material '" + firstCard +
                        "' with non-hair-card material '" + firstOther +
                        "' (split hair cards into their own glTF mesh)");
                const bool isCardsMesh = !firstCard.empty();
                if ((hairFilter == HairCardFilter::excludeCards && isCardsMesh) ||
                    (hairFilter == HairCardFilter::onlyCards && !isCardsMesh)) {
                    for (auto child : std::span(source.children, source.children_count)) node(*child);
                    return;
                }
            }
            for (const auto& prim : std::span(source.mesh->primitives, source.mesh->primitives_count))
                primitive(prim, transform, hull, meshName);
        }
        for (auto child : std::span(source.children, source.children_count)) node(*child);
    }
};
} // namespace

glm::vec4 read(const cgltf_accessor& data, size_t i) {
    glm::vec4 value{};
    if (!cgltf_accessor_read_float(&data, i, glm::value_ptr(value), 4) ||
        !std::isfinite(glm::dot(value, value))) throw std::runtime_error("Invalid attribute or key");
    return value;
}

Document parseGlb(Bytes glb) {
    cgltf_options options{};
    options.type = cgltf_file_type_glb;
    cgltf_data* raw{};
    require(cgltf_parse(&options, glb.data(), glb.size(), &raw) == cgltf_result_success,
            "Invalid glTF 2.0 binary");
    Document data(raw, cgltf_free);
    require(data->buffers_count == 1 && !data->buffers[0].uri && data->bin,
            "Geometry and textures must be embedded in the GLB");
    require(cgltf_load_buffers(&options, data.get(), nullptr) == cgltf_result_success &&
            cgltf_validate(data.get()) == cgltf_result_success, "Invalid glTF buffers or geometry");
    return data;
}

HairCardMeshCounts Cache::inspectHairCardMeshes(Bytes glb, std::string_view hairPrefix) const {
    auto data = parseGlb(glb);
    auto scene = data->scene ? data->scene : data->scenes;
    require(scene != nullptr, "Missing glTF scene");
    HairCardMeshCounts counts{};
    auto visit = [&](auto& self, const cgltf_node& source) -> void {
        if (source.mesh && source.mesh->primitives_count > 0) {
            std::string name = source.name ? source.name : "";
            if (!name.starts_with("col.") && source.mesh->name) name = source.mesh->name;
            if (!name.starts_with("col.")) {
                const std::string& meshName = name.empty() ? std::string("mesh") : name;
                std::string firstCard, firstOther;
                for (const auto& prim : std::span(source.mesh->primitives, source.mesh->primitives_count)) {
                    const std::string_view mn = (prim.material && prim.material->name)
                        ? std::string_view(prim.material->name) : std::string_view{};
                    if (isHairCardMaterial(mn, hairPrefix)) {
                        if (firstCard.empty()) firstCard = std::string(mn);
                    } else {
                        if (firstOther.empty()) firstOther = mn.empty() ? std::string("<unnamed>") : std::string(mn);
                    }
                }
                require(firstCard.empty() || firstOther.empty(),
                        "glTF mesh '" + meshName + "' mixes hair-card material '" + firstCard +
                        "' with non-hair-card material '" + firstOther +
                        "' (split hair cards into their own glTF mesh)");
                if (!firstCard.empty()) ++counts.cardsMeshes;
                else ++counts.otherMeshes;
            }
        }
        for (auto child : std::span(source.children, source.children_count)) self(self, *child);
    };
    for (auto root : std::span(scene->nodes, scene->nodes_count)) visit(visit, *root);
    return counts;
}

Model Cache::importModel(Bytes glb, std::string_view label, HairCardFilter filter, std::string_view hairPrefix) {
    auto data = parseGlb(glb);
    auto scene = data->scene ? data->scene : data->scenes;
    require(scene != nullptr, "Missing glTF scene");
    Importer importer{*this, {}, {}, {}, {}, {}, {}, filter, hairPrefix};
    if (data->skins_count) {
        auto bind = bindPose(*data);
        importer.model.skeleton = std::move(bind.skeleton);
        importer.palette = std::move(bind.indices);
    }
    for (auto root : std::span(scene->nodes, scene->nodes_count)) importer.node(*root);
    // Guarantee corneal domes draw before tear-meniscus overlays regardless of export order.
    if (!importer.model.clear.indices.empty()) {
        std::vector<uint32_t> cornea, rest;
        const auto& clear = importer.model.clear;
        for (size_t i = 0; i < clear.indices.size(); i += 3) {
            const uint32_t mat = clear.vertices[clear.indices[i]].material;
            const uint32_t kind = importer.model.materials[mat].flags & MaterialFlag::kindMask;
            auto& dst = kind == SurfaceKind::eyeCornea ? cornea : rest;
            dst.push_back(clear.indices[i]);
            dst.push_back(clear.indices[i + 1]);
            dst.push_back(clear.indices[i + 2]);
        }
        cornea.insert(cornea.end(), rest.begin(), rest.end());
        importer.model.clear.indices = std::move(cornea);
    }
    require(importer.model.triangles() > 0, "Asset has no drawable triangles");
    if (!importer.repairedTangents.empty()) {
        size_t total = 0;
        for (const auto& [name, count] : importer.repairedTangents) total += count;
        std::string line = (label.empty() ? std::string("model") : std::string(label)) +
            ": repaired " + std::to_string(total) + (total == 1 ? " tangent (" : " tangents (");
        bool firstEntry = true;
        for (const auto& [name, count] : importer.repairedTangents) {
            if (!firstEntry) line += ", ";
            firstEntry = false;
            line += name + ": " + std::to_string(count);
        }
        line += ")\n";
        std::lock_guard lock(logLock);
        std::cout << line;
    }
    return std::move(importer.model);
}
} // namespace cook
