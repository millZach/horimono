#include "rig.hpp"
#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <cmath>
#include <map>
#include <set>

namespace cook {
namespace {
const cgltf_node* rootNode(const cgltf_data& data) {
    const cgltf_node* root = nullptr;
    for (auto& node : std::span(data.nodes, data.nodes_count)) {
        if (node.name && std::string_view(node.name) == "root") {
            require(!root, "Duplicate root joint");
            root = &node;
        }
    }
    require(root, "Missing root joint");
    return root;
}

Transform localTransform(const cgltf_node* node) {
    glm::mat4 m;
    cgltf_node_transform_local(node, glm::value_ptr(m));
    Transform result;
    result.translation = m[3];
    require(std::isfinite(glm::dot(result.translation, result.translation)), "Non-finite joint translation");
    for (int i = 0; i < 3; ++i) {
        result.scale[i] = glm::length(m[i]);
        require(result.scale[i] > 1e-6f && std::isfinite(result.scale[i]), "Singular joint transform");
        m[i] /= result.scale[i];
    }
    auto q = glm::quat_cast(m);
    float qlen = glm::length(q);
    require(qlen > 1e-4f && std::isfinite(qlen), "Singular joint transform");
    result.rotation = q / qlen;
    return result;
}

glm::quat rotation(glm::vec4 v) {
    float d = glm::dot(v, v);
    require(d > .0001f && std::isfinite(d), "Invalid rotation key");
    return glm::normalize(glm::quat(v.w, v.x, v.y, v.z));
}

struct Channel {
    size_t joint{};
    cgltf_animation_path_type path{};
    cgltf_interpolation_type interpolation{};
    std::vector<float> times;
    std::vector<glm::vec4> values;

    glm::vec4 at(float time) const {
        const bool cubic = interpolation == cgltf_interpolation_type_cubic_spline;
        if (time <= times.front()) return values[cubic ? 1 : 0];
        if (time >= times.back()) return values[values.size() - (cubic ? 2 : 1)];
        auto i = static_cast<size_t>(std::upper_bound(times.begin(), times.end(), time) - times.begin()) - 1;
        if (interpolation == cgltf_interpolation_type_step) return values[i];
        float h = times[i+1] - times[i], t = (time - times[i]) / h;
        if (cubic) {
            // glTF stores (in tangent, key, out tangent) in units per second.
            float s = 1 - t;
            return values[3*i+1] * ((1+2*t)*s*s) + values[3*i+2] * (h*t*s*s)
                 + values[3*i+4] * ((1+2*s)*t*t) - values[3*i+3] * (h*t*t*s);
        }
        if (path == cgltf_animation_path_type_rotation) {
            auto q = glm::slerp(rotation(values[i]), rotation(values[i+1]), t);
            return {q.x, q.y, q.z, q.w};
        }
        return glm::mix(values[i], values[i+1], t);
    }
};
} // namespace

BindPose bindPose(const cgltf_data& data) {
    require(data.skins_count == 1, "Expected one skeleton");
    const auto& skin = data.skins[0];
    require(skin.joints_count <= maxJoints, "Skeleton exceeds 128 joints");
    auto inverse = skin.inverse_bind_matrices;
    require(!inverse || (inverse->type == cgltf_type_mat4 && inverse->count == skin.joints_count),
            "Expected one inverse bind matrix per joint");
    BindPose result;
    result.indices.resize(skin.joints_count);
    std::map<const cgltf_node*, size_t> members;
    std::set<std::string> names;
    for (size_t i = 0; i < skin.joints_count; ++i) {
        auto node = skin.joints[i];
        require(node->name && names.insert(node->name).second, "Expected unique joint names");
        members[node] = i;
    }
    const auto* root = rootNode(data);
    require(members.contains(root), "Missing root joint in skin");
    // Canonical sibling order makes independently exported clothing and
    // bodies share the palette even if their skin arrays were permuted.
    auto visit = [&](auto& self, const cgltf_node* node, uint32_t parent) -> void {
        const auto index = static_cast<uint32_t>(result.skeleton.size());
        size_t source = members.at(node);
        result.indices[source] = index;
        Joint joint{node->name, parent, localTransform(node)};
        if (inverse) {
            require(cgltf_accessor_read_float(inverse, source, glm::value_ptr(joint.inverseBind), 16),
                    "Invalid inverse bind matrix");
            for (int c = 0; c < 4; ++c)
                require(std::isfinite(glm::dot(joint.inverseBind[c], joint.inverseBind[c])),
                        "Invalid inverse bind matrix");
        }
        result.skeleton.push_back(joint);
        std::vector<const cgltf_node*> children;
        for (auto child : std::span(node->children, node->children_count))
            if (members.contains(child)) children.push_back(child);
        std::ranges::sort(children, {}, [](auto n) { return std::string_view(n->name); });
        for (auto child : children) self(self, child, index);
    };
    visit(visit, root, UINT32_MAX);
    require(result.skeleton.size() == skin.joints_count, "All joints must descend from root");
    return result;
}

void match(const Skeleton& skeleton, const Skeleton& other) {
    require(skeleton.size() == other.size(), "Joint count does not match skeleton");
    for (size_t i = 0; i < skeleton.size(); ++i) {
        const auto& a = skeleton[i];
        const auto& b = other[i];
        require(a.name == b.name && a.parent == b.parent, "Joint does not match skeleton: " + b.name);
        for (int c = 0; c < 4; ++c)
            require(glm::distance(a.inverseBind[c], b.inverseBind[c]) < .001f,
                    "Inverse bind does not match skeleton: " + b.name);
    }
}

Clip importClip(Bytes glb, const Skeleton& skeleton) {
    auto data = parseGlb(glb);
    require(!data->meshes_count && data->animations_count == 1, "Expected one animation and no mesh");
    const auto* root = rootNode(*data);
    // Blender can omit the skin block on a mesh-free armature. The
    // complete named joint tree is still required, even for sparse keys.
    if (data->skins_count) match(skeleton, bindPose(*data).skeleton);
    std::map<const cgltf_node*, size_t> joints;
    std::set<uint32_t> assigned;
    auto visit = [&](auto& self, const cgltf_node* node, uint32_t parent) -> void {
        std::string name = node->name ? node->name : "";
        auto it = std::ranges::find(skeleton, name, &Joint::name);
        require(it != skeleton.end() && it->parent == parent, "Clip joint does not match skeleton: " + name);
        auto i = static_cast<uint32_t>(it - skeleton.begin());
        require(assigned.insert(i).second, "Duplicate clip joint: " + name);
        joints.emplace(node, i);
        for (auto child : std::span(node->children, node->children_count)) self(self, child, i);
    };
    visit(visit, root, UINT32_MAX);
    require(joints.size() == skeleton.size(), "Clip joint count does not match skeleton");

    const auto& animation = data->animations[0];
    std::vector<Channel> channels;
    float first = INFINITY, last = 0;
    for (const auto& track : std::span(animation.channels, animation.channels_count)) {
        require(joints.contains(track.target_node), "Clip channel does not match skeleton");
        auto& channel = channels.emplace_back();
        channel.joint = joints.at(track.target_node);
        channel.path = track.target_path;
        const auto& sampler = *track.sampler;
        channel.interpolation = sampler.interpolation;
        bool quaternion = channel.path == cgltf_animation_path_type_rotation;
        require((quaternion || channel.path == cgltf_animation_path_type_translation ||
                 channel.path == cgltf_animation_path_type_scale) && sampler.input->type == cgltf_type_scalar &&
                sampler.output->type == (quaternion ? cgltf_type_vec4 : cgltf_type_vec3), "Invalid joint track");
        for (size_t i = 0; i < sampler.input->count; ++i) {
            float t = read(*sampler.input, i).x;
            require(t >= 0 && (!i || t > channel.times.back()), "Expected increasing key times");
            channel.times.push_back(t);
        }
        require(!channel.times.empty(), "Empty joint track");
        for (size_t i = 0; i < sampler.output->count; ++i) channel.values.push_back(read(*sampler.output, i));
        first = std::min(first, channel.times.front());
        last = std::max(last, channel.times.back());
    }

    require(last > first, "Clip has no duration");
    Clip clip;
    auto count = static_cast<size_t>(std::lround((last - first) * samplesPerSecond));
    require(count > 0, "Clip shorter than one sample");
    LocalPose pose;
    for (const auto& joint : skeleton) pose.push_back(joint.rest);
    Transform origin;
    for (size_t i = 0; i <= count; ++i) {
        float seconds = i == count ? last : first + static_cast<float>(i) / samplesPerSecond;
        for (const auto& channel : channels) {
            auto& joint = pose[channel.joint];
            auto v = channel.at(seconds);
            if (channel.path == cgltf_animation_path_type_translation) joint.translation = v;
            else if (channel.path == cgltf_animation_path_type_rotation) joint.rotation = rotation(v);
            else joint.scale = v;
        }
        if (!i) origin = pose.front();
        auto& current = pose.front();
        clip.trajectory.push_back({current.translation - origin.translation,
                                   glm::normalize(current.rotation * glm::conjugate(origin.rotation))});
        current = skeleton.front().rest;
        clip.poses.insert(clip.poses.end(), pose.begin(), pose.end());
    }
    return clip;
}
} // namespace cook
