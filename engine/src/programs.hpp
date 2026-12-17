#pragma once
#include "world.hpp"
#include <array>
#include <string_view>

namespace tatara {
// Matches the explicit Vulkan bindings in the HLSL declarations.
enum class Binding : uint32_t {
    frame, vertices, indices, objects, materials, textures, sampler,
    depth, albedo, normal, motion, hdrWrite, hdr,
    scene, shadowWrite, shadow, ambientWrite, ambient, reflectionWrite, reflection,
    history, resolvedWrite, resolved, font, optics, bloomWrite, bloom, picture,
    reflectionMotionWrite, reflectionMotion, sky, count
};

class Programs {
public:
    explicit Programs(Gpu& gpu) : gpu_(gpu) {}
    ~Programs();
    Programs(const Programs&) = delete;
    Programs& operator=(const Programs&) = delete;

    void create();
    void buffer(Binding slot, const Buffer& buffer);
    void image(Binding slot, ImageView image);
    void sampler(Binding slot, VkSampler sampler);
    void acceleration(VkAccelerationStructureKHR handle);
    VkPipeline compute(const char* name);
    VkPipeline graphics(const char* vs, const char* ps, std::span<const VkFormat> colors,
                        VkFormat depth = VK_FORMAT_UNDEFINED, bool overlay = false);
    void bind(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline) const;

    VkPipelineLayout layout{};
    VkDescriptorSet set{};

private:
    VkWriteDescriptorSet write(Binding slot) const;
    Gpu& gpu_;
    VkDescriptorSetLayout bindings{};
    VkDescriptorPool pool{};
    std::vector<VkPipeline> pipelines;
};
} // namespace tatara
