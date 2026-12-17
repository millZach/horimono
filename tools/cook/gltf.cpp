#include "cook.hpp"
#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <string_view>
#define CGLTF_IMPLEMENTATION
#include "rig.hpp"

namespace cook {
namespace {
using namespace std::string_view_literals;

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
    double radius = 0;
    for (size_t i = first; i < mesh.indices.size(); ++i)
        radius = std::max(radius, glm::distance(point(i), center));
    return {glm::vec3(center), static_cast<float>(radius), mean, static_cast<float>(area), material};
}

struct Importer {
    Cache& cache;
    Model model;
    std::map<const cgltf_material*, uint32_t> rows;

    std::vector<glm::vec3> emissionMeans;

    uint32_t texture(const cgltf_texture_view& view, const char* role, TextureFormat format, glm::vec3* mean = nullptr) {
        auto image = view.texture ? view.texture->image : nullptr;
        if (!image || !image->buffer_view)
            throw std::runtime_error(std::string("Missing embedded ") + role + " texture");
        require(image->mime_type && image->mime_type == "image/png"sv, "Textures must be embedded PNGs");
        require(view.texcoord == 0 && !view.has_transform, "Textures must use the asset's single UV set");
        const auto* bytes = cgltf_buffer_view_data(image->buffer_view);
        require(bytes != nullptr, "Missing texture data");
        auto ref = cache.texture({bytes, image->buffer_view->size}, format, mean);
        auto it = std::ranges::find(model.textures, ref.key, &TextureRef::key);
        auto index = static_cast<uint32_t>(it - model.textures.begin());
        if (it == model.textures.end()) model.textures.push_back(ref);
        return index;
    }

    uint32_t material(const cgltf_material& source) {
        auto [it, added] = rows.emplace(&source, static_cast<uint32_t>(rows.size()));
        if (!added) return it->second;
        require(source.alpha_mode != cgltf_alpha_mode_blend, "Alpha blending is unsupported, use MASK");
        if (source.alpha_mode == cgltf_alpha_mode_mask)
            require(source.double_sided && source.alpha_cutoff == .5f, "MASK must be double-sided with cutoff 0.5");
        require(source.has_pbr_metallic_roughness, "Missing metallic-roughness material textures");
        const auto& pbr = source.pbr_metallic_roughness;
        auto& m = model.materials.emplace_back();
        model.names.emplace_back(source.name ? source.name : "");
        m.color = glm::make_vec3(pbr.base_color_factor);
        m.opacity = pbr.base_color_factor[3];
        m.roughness = pbr.roughness_factor;
        m.metallic = pbr.metallic_factor;
        m.normalScale = source.normal_texture.scale;
        m.doubleSided = source.double_sided ? 1u : 0u;
        m.albedoMap = texture(pbr.base_color_texture, "base colour", TextureFormat::bc7Srgb);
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

    void primitive(const cgltf_primitive& prim, glm::mat4 transform, CollisionMesh* hull) {
        require(prim.type == cgltf_primitive_type_triangles, "Only triangles are supported");
        auto pos = cgltf_find_accessor(&prim, cgltf_attribute_type_position, 0);
        require(pos && pos->type == cgltf_type_vec3, "Missing vertex positions");
        auto position = [&](size_t i) { return glm::vec3(transform * glm::vec4(glm::vec3(read(*pos, i)), 1)); };
        if (hull) {
            indices(prim, pos->count, hull->vertices.size(), hull->indices);
            require(hull->indices.size() <= 64 * 3, hull->name + " exceeds 64 collision triangles");
            for (size_t i = 0; i < pos->count; ++i) hull->vertices.push_back(position(i));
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
        auto& mesh = prim.material->alpha_mode == cgltf_alpha_mode_mask ? model.masked : model.solid;
        influences(prim, pos->count, mesh);
        const auto first = mesh.indices.size();
        indices(prim, pos->count, mesh.vertices.size(), mesh.indices);
        const glm::mat3 basis(transform);
        float determinant = glm::determinant(basis);
        require(std::abs(determinant) > 1e-12f, "Singular node transform");
        auto normals = glm::transpose(glm::inverse(basis));
        for (size_t i = 0; i < pos->count; ++i) {
            auto& v = mesh.vertices.emplace_back();
            v.position = position(i);
            v.material = row;
            v.normal = glm::normalize(normals * glm::vec3(read(*normal, i)));
            auto t = read(*tangent, i);
            v.tangent = {glm::normalize(basis * glm::vec3(t)), determinant < 0 ? -t.w : t.w};
            v.uv = glm::vec2(read(*uv, i));
            if (tint) v.tint = glm::packUnorm4x8(glm::vec4(glm::vec3(read(*tint, i)), 1));
            if (wind) v.wind = glm::vec2(read(*wind, i));
        }
        if (model.materials[row].emissiveColor != glm::vec3(0))
            mesh.emitters.push_back(measure(mesh, first, row, emissionMeans[row]));
    }

    void node(const cgltf_node& source) {
        if (source.mesh) {
            glm::mat4 transform;
            cgltf_node_transform_world(&source, glm::value_ptr(transform));
            std::string name = source.name ? source.name : "";
            if (!name.starts_with("col.") && source.mesh->name) name = source.mesh->name;
            CollisionMesh* hull = nullptr;
            if (name.starts_with("col.")) {
                hull = &model.hulls.emplace_back();
                hull->name = name;
            }
            if (!hull && !palette.empty()) {
                require(source.skin, "Drawable mesh is missing its skin");
                // glTF skinned vertex positions are in bind space. The node
                // transform must not be applied a second time.
                transform = glm::mat4(1);
            }
            for (const auto& prim : std::span(source.mesh->primitives, source.mesh->primitives_count))
                primitive(prim, transform, hull);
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

Model Cache::importModel(Bytes glb) {
    auto data = parseGlb(glb);
    auto scene = data->scene ? data->scene : data->scenes;
    require(scene != nullptr, "Missing glTF scene");
    Importer importer{*this, {}, {}, {}, {}};
    if (data->skins_count) {
        auto bind = bindPose(*data);
        importer.model.skeleton = std::move(bind.skeleton);
        importer.palette = std::move(bind.indices);
    }
    for (auto root : std::span(scene->nodes, scene->nodes_count)) importer.node(*root);
    require(importer.model.triangles() > 0, "Asset has no drawable triangles");
    return std::move(importer.model);
}
} // namespace cook
