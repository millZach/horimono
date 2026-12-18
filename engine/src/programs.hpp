#pragma once
#include "world.hpp"
#include <array>
#include <string_view>

namespace tatara {
// Matches the explicit Vulkan bindings in the HLSL declarations.
enum class Binding : uint32_t {
    frame, vertices, indices, objects, materials, textures, sampler,
    depth, albedo, normal, motion, hdrWrite, hdr,
    scene, shadowWrite, shadow, bounceWrite, indirect, reflectionWrite, reflection,
    history, resolvedWrite, resolved, font, optics, bloomWrite, bloom, picture,
    mirrorWrite, mirror, sky, emission, bindPose, palette, previousPositions,
    previousIndirect, bounce, indirectWrite, air,
    skinLut, skinDWrite, skinD, skinXWrite, skinX, skinSharpWrite, skinSharp,
    opticsTrans, opticsGlint, windRest, windPlacements,
    shadowRawWrite, shadowRaw, shadowGuideWrite, shadowGuide,
    previousShadowGuide, previousShadowHistory, shadowHistoryWrite, shadowHistory,
    shadowState, shadowDirty,
    hairParams, hairDomFront, hairDomBins, hairProxyVertices, hairProxyIndices, count
};

class Programs {
public:
    explicit Programs(Gpu& gpu) : gpu_(gpu) {}
    ~Programs();
    Programs(const Programs&) = delete;
    Programs& operator=(const Programs&) = delete;

    void create(const World& world);
    void buffer(Binding slot, const Buffer& buffer);
    void image(Binding slot, ImageView image, uint32_t element = 0);
    void sampler(Binding slot, VkSampler sampler);
    void acceleration(VkAccelerationStructureKHR handle);
    VkPipeline compute(const char* name, bool hairVariant = false);
    VkPipeline graphics(const char* vs, const char* ps, std::span<const VkFormat> colors,
                        VkFormat depth = VK_FORMAT_UNDEFINED, bool overlay = false,
                        bool depthWrite = true, bool premultiplied = false, bool hairPs = false);
    void bind(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline) const;
    VkDescriptorSetLayout setLayout() const { return bindings; }

    VkPipelineLayout layout{};
    VkDescriptorSet set{};

private:
    VkWriteDescriptorSet write(Binding slot) const;
    Gpu& gpu_;
    bool cooked{};
    VkDescriptorSetLayout bindings{};
    VkDescriptorPool pool{};
    std::vector<VkPipeline> pipelines;
};
} // namespace tatara
