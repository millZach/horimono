#include "programs.hpp"
#include <tatara/application.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <imgui.h>

namespace tatara {
namespace {
constexpr VkDescriptorType uniform = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
constexpr VkDescriptorType bufferType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
constexpr VkDescriptorType sample = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
constexpr VkDescriptorType storage = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
constexpr std::array types{uniform, bufferType, bufferType, bufferType, bufferType, sample, VK_DESCRIPTOR_TYPE_SAMPLER,
                           sample, sample, sample, sample, storage, sample,
                           VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, storage, sample, storage, sample,
                           storage, sample, sample, storage, sample, sample, sample, storage, sample, sample,
                           storage, sample, uniform, sample, bufferType, bufferType, bufferType, sample, sample, storage,
                           bufferType, bufferType, storage, sample, storage, sample, storage, sample,
                           sample, sample, bufferType, bufferType,
                           storage, sample, storage, sample, sample, sample, storage, sample, uniform, bufferType,
                           bufferType, bufferType,
                           uniform, bufferType, bufferType, bufferType, bufferType};
static_assert(types.size() == static_cast<size_t>(Binding::count));

struct Module {
    VkDevice device;
    VkPipelineShaderStageCreateInfo stage = vkInfo<VkPipelineShaderStageCreateInfo>(
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);

    Module(Gpu& gpu, VkShaderStageFlagBits kind, const char* entry, bool cooked, bool hair = false)
        : device(gpu.device) {
        auto dir = executableDirectory() / "shaders";
        if (cooked) dir /= "cooked";
        if (hair) dir /= "hair";
        auto path = dir / (std::string(entry) + ".spv");
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        auto length = static_cast<std::streamoff>(file.tellg());
        if (length <= 0 || length % 4 != 0) throw std::runtime_error("Missing or invalid " + path.string());
        std::vector<uint32_t> code(static_cast<size_t>(length) / 4);
        file.seekg(0);
        if (!file.read(reinterpret_cast<char*>(code.data()), length))
            throw std::runtime_error("Cannot read " + path.string());
        auto info = vkInfo<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        info.pCode = code.data();
        info.codeSize = static_cast<size_t>(length);
        stage.stage = kind;
        stage.pName = entry;
        VK_CHECK(vkCreateShaderModule(device, &info, nullptr, &stage.module));
    }
    ~Module() { vkDestroyShaderModule(device, stage.module, nullptr); }
};
} // namespace

Programs::~Programs() {
    for (auto pipeline : pipelines) vkDestroyPipeline(gpu_.device, pipeline, nullptr);
    vkDestroyPipelineLayout(gpu_.device, layout, nullptr);
    vkDestroyDescriptorPool(gpu_.device, pool, nullptr);
    vkDestroyDescriptorSetLayout(gpu_.device, bindings, nullptr);
}

void Programs::create(const World& world) {
    cooked = world.compressedBytes != 0;
    std::map<VkDescriptorType, uint32_t> counts;
    std::vector<VkDescriptorSetLayoutBinding> slots;
    for (uint32_t i = 0; i < types.size(); ++i) {
        const uint32_t count = i == static_cast<uint32_t>(Binding::textures)
                             ? static_cast<uint32_t>(world.textures.size()) : 1;
        slots.push_back({i, types[i], count, VK_SHADER_STAGE_ALL, nullptr});
        counts[types[i]] += count;
    }
    const auto& limits = gpu_.properties.limits;
    if (counts[sample] > std::min(limits.maxPerStageDescriptorSampledImages, limits.maxDescriptorSetSampledImages))
        throw std::runtime_error("Scene exceeds the GPU sampled image descriptor limit");
    auto setInfo = vkInfo<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    setInfo.bindingCount = static_cast<uint32_t>(slots.size());
    setInfo.pBindings = slots.data();
    VK_CHECK(vkCreateDescriptorSetLayout(gpu_.device, &setInfo, nullptr, &bindings));
    std::vector<VkDescriptorPoolSize> sizes;
    for (auto [type, count] : counts) sizes.push_back({type, count});
    auto poolInfo = vkInfo<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = static_cast<uint32_t>(sizes.size());
    poolInfo.pPoolSizes = sizes.data();
    VK_CHECK(vkCreateDescriptorPool(gpu_.device, &poolInfo, nullptr, &pool));
    auto allocate = vkInfo<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    allocate.descriptorPool = pool;
    allocate.pSetLayouts = &bindings;
    allocate.descriptorSetCount = 1;
    VK_CHECK(vkAllocateDescriptorSets(gpu_.device, &allocate, &set));

    VkPushConstantRange push{VK_SHADER_STAGE_ALL, 0, 16};
    auto info = vkInfo<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    info.setLayoutCount = 1;
    info.pSetLayouts = &bindings;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &push;
    VK_CHECK(vkCreatePipelineLayout(gpu_.device, &info, nullptr, &layout));
}

VkWriteDescriptorSet Programs::write(Binding slot) const {
    auto descriptor = vkInfo<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
    descriptor.dstSet = set;
    descriptor.dstBinding = static_cast<uint32_t>(slot);
    descriptor.descriptorCount = 1;
    descriptor.descriptorType = types[descriptor.dstBinding];
    return descriptor;
}

void Programs::buffer(Binding slot, const Buffer& buffer) {
    VkDescriptorBufferInfo info{buffer.handle, 0, buffer.bytes};
    auto descriptor = write(slot);
    descriptor.pBufferInfo = &info;
    vkUpdateDescriptorSets(gpu_.device, 1, &descriptor, 0, nullptr);
}

void Programs::image(Binding slot, ImageView image, uint32_t element) {
    auto descriptor = write(slot);
    descriptor.dstArrayElement = element;
    VkImageLayout imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    if (descriptor.descriptorType == storage) imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    else if (aspect(image.format) == VK_IMAGE_ASPECT_DEPTH_BIT) imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    VkDescriptorImageInfo info{{}, image.view, imageLayout};
    descriptor.pImageInfo = &info;
    vkUpdateDescriptorSets(gpu_.device, 1, &descriptor, 0, nullptr);
}

void Programs::sampler(Binding slot, VkSampler sampler) {
    VkDescriptorImageInfo info{sampler, {}, VK_IMAGE_LAYOUT_UNDEFINED};
    auto descriptor = write(slot);
    descriptor.pImageInfo = &info;
    vkUpdateDescriptorSets(gpu_.device, 1, &descriptor, 0, nullptr);
}

void Programs::acceleration(VkAccelerationStructureKHR handle) {
    auto descriptor = write(Binding::scene);
    auto info = vkInfo<VkWriteDescriptorSetAccelerationStructureKHR>(
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR);
    info.accelerationStructureCount = 1;
    info.pAccelerationStructures = &handle;
    descriptor.pNext = &info;
    vkUpdateDescriptorSets(gpu_.device, 1, &descriptor, 0, nullptr);
}

VkPipeline Programs::compute(const char* name, bool hairVariant) {
    Module module(gpu_, VK_SHADER_STAGE_COMPUTE_BIT, name, cooked, hairVariant);
    auto info = vkInfo<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
    info.stage = module.stage;
    info.layout = layout;
    VkPipeline pipeline{};
    VK_CHECK(vkCreateComputePipelines(gpu_.device, {}, 1, &info, nullptr, &pipeline));
    pipelines.push_back(pipeline);
    return pipeline;
}

VkPipeline Programs::graphics(const char* vs, const char* ps, std::span<const VkFormat> colors,
                              VkFormat depth, bool overlay, bool depthWrite, bool premultiplied, bool hairPs) {
    Module vertex(gpu_, VK_SHADER_STAGE_VERTEX_BIT, vs, cooked),
           pixel(gpu_, VK_SHADER_STAGE_FRAGMENT_BIT, ps, cooked, hairPs);
    VkPipelineShaderStageCreateInfo stages[]{vertex.stage, pixel.stage};
    auto input = vkInfo<VkPipelineVertexInputStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO);
    VkVertexInputBindingDescription binding{0, sizeof(ImDrawVert), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attributes[] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ImDrawVert, pos)},
        {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(ImDrawVert, uv)},
        {2, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(ImDrawVert, col)}
    };
    if (overlay) {
        input.vertexBindingDescriptionCount = 1;
        input.pVertexBindingDescriptions = &binding;
        input.vertexAttributeDescriptionCount = 3;
        input.pVertexAttributeDescriptions = attributes;
    }
    auto assembly = vkInfo<VkPipelineInputAssemblyStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO);
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    auto viewport = vkInfo<VkPipelineViewportStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO);
    viewport.viewportCount = viewport.scissorCount = 1;
    auto raster = vkInfo<VkPipelineRasterizationStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO);
    raster.lineWidth = 1;
    auto sampling = vkInfo<VkPipelineMultisampleStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO);
    sampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    auto depthTest = vkInfo<VkPipelineDepthStencilStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO);
    depthTest.depthTestEnable = depth != VK_FORMAT_UNDEFINED;
    depthTest.depthWriteEnable = depth != VK_FORMAT_UNDEFINED && depthWrite;
    depthTest.depthCompareOp = VK_COMPARE_OP_GREATER;
    std::vector<VkPipelineColorBlendAttachmentState> attachments(colors.size());
    for (auto& a : attachments) {
        a.colorWriteMask = 0xf;
        if (overlay) {
            a.blendEnable = true;
            a.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
            a.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            a.dstColorBlendFactor = a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        } else if (premultiplied) {
            a.blendEnable = true;
            a.srcColorBlendFactor = a.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            a.dstColorBlendFactor = a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        }
    }
    auto blend = vkInfo<VkPipelineColorBlendStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO);
    blend.attachmentCount = static_cast<uint32_t>(attachments.size());
    blend.pAttachments = attachments.data();
    VkDynamicState dynamicStates[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    auto dynamic = vkInfo<VkPipelineDynamicStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO);
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamicStates;
    auto rendering = vkInfo<VkPipelineRenderingCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO);
    rendering.colorAttachmentCount = static_cast<uint32_t>(colors.size());
    rendering.pColorAttachmentFormats = colors.data();
    rendering.depthAttachmentFormat = depth;
    auto info = vkInfo<VkGraphicsPipelineCreateInfo>(VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO);
    info.pNext = &rendering;
    info.layout = layout;
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &sampling;
    info.pDepthStencilState = &depthTest;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    VkPipeline pipeline{};
    VK_CHECK(vkCreateGraphicsPipelines(gpu_.device, {}, 1, &info, nullptr, &pipeline));
    pipelines.push_back(pipeline);
    return pipeline;
}

void Programs::bind(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipeline) const {
    vkCmdBindPipeline(cmd, point, pipeline);
    vkCmdBindDescriptorSets(cmd, point, layout, 0, 1, &set, 0, nullptr);
}
} // namespace tatara
