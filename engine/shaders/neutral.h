// Copyright 2024 The Khronos Group, Inc. Apache-2.0.
// Adapted from PBR_Neutral/pbrNeutral.glsl for HLSL and C++.
// Both input and output are linear Rec. 709. The input must be non-negative.
#ifdef __cplusplus
#include <glm/glm.hpp>
namespace tatara {
using float3 = glm::vec3;
using glm::min;
using glm::max;
#endif

inline float3 pbrNeutral(float3 rgb) {
    const float shoulder = .8f - .04f;
    const float minimum = min(rgb.x, min(rgb.y, rgb.z));
    rgb -= minimum < .08f ? minimum - 6.25f * minimum * minimum : .04f;
    const float peak = max(rgb.x, max(rgb.y, rgb.z));
    if (peak <= shoulder) return rgb;
    const float width = 1.f - shoulder;
    const float mapped = 1.f - width * width / (peak + width - shoulder);
    const float saturation = 1.f / (1.f + .15f * (peak - mapped));
    return rgb * (saturation * mapped / peak) + mapped * (1.f - saturation);
}

#ifdef __cplusplus
} // namespace tatara
#endif
