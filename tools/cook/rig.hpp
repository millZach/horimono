#pragma once
#include "cook.hpp"
#include <cgltf.h>
#include <memory>

namespace cook {
using Document = std::unique_ptr<cgltf_data, decltype(&cgltf_free)>;
Document parseGlb(Bytes glb);
glm::vec4 read(const cgltf_accessor& data, size_t i);

struct BindPose {
    Skeleton skeleton;
    std::vector<uint32_t> indices; // glTF skin order to parent-first palette
};
BindPose bindPose(const cgltf_data& data);
void match(const Skeleton& skeleton, const Skeleton& other);
Clip importClip(Bytes glb, const Skeleton& skeleton);
} // namespace cook
