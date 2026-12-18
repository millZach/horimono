#pragma once
#include "buffer.hpp"
#include "cooked.hpp"
#include "gpu.hpp"
#include <tatara/application.hpp>
#include <tatara/camera.hpp>
#include <tatara/sim.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <nlohmann/json.hpp>
#include <stb_image_write.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace bench {
using namespace tatara;
namespace fs = std::filesystem;

struct Stats {
    double mean{}, median{}, p95{}, p99{}, worst{};
};

inline Stats summarize(std::vector<double> samples) {
    if (samples.empty()) return {};
    std::sort(samples.begin(), samples.end());
    double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    auto pct = [&](double p) {
        size_t idx = std::min(samples.size() - 1, static_cast<size_t>(std::ceil(p * static_cast<double>(samples.size()))) - 1);
        return samples[idx];
    };
    return {sum / static_cast<double>(samples.size()), pct(0.50), pct(0.95), pct(0.99), samples.back()};
}

inline void printRow(const std::string& label, const Stats& s, const std::string& extra = "") {
    std::cout << std::left << std::setw(42) << label << std::right << std::fixed << std::setprecision(3)
              << " mean=" << std::setw(7) << s.mean
              << " p50=" << std::setw(7) << s.median
              << " p95=" << std::setw(7) << s.p95
              << " p99=" << std::setw(7) << s.p99
              << " max=" << std::setw(7) << s.worst << " ms";
    if (!extra.empty()) std::cout << "  [" << extra << "]";
    std::cout << '\n';
}

inline nlohmann::json statsJson(const Stats& s) {
    return {{"mean_ms", s.mean}, {"median_ms", s.median}, {"p95_ms", s.p95}, {"p99_ms", s.p99}, {"max_ms", s.worst}};
}

// Standalone RAII 2D image supporting 1x or 4x MSAA without modifying engine/src/image.cpp.
struct BenchImage {
    Gpu* gpu{};
    VkImage image{};
    VkImageView view{};
    VmaAllocation allocation{};
    VkFormat format{};
    VkExtent2D extent{};
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;

    BenchImage() = default;
    ~BenchImage() { reset(); }
    BenchImage(const BenchImage&) = delete;
    BenchImage& operator=(const BenchImage&) = delete;

    void reset() {
        if (gpu) {
            if (view) vkDestroyImageView(gpu->device, view, nullptr);
            if (image) vmaDestroyImage(gpu->allocator, image, allocation);
        }
        view = {};
        image = {};
        allocation = {};
        gpu = nullptr;
    }

    void create(Gpu& g, VkExtent2D size, VkFormat fmt, VkImageUsageFlags usage,
                VkSampleCountFlagBits sampleCount = VK_SAMPLE_COUNT_1_BIT) {
        reset();
        gpu = &g;
        format = fmt;
        extent = size;
        samples = sampleCount;
        auto info = vkInfo<VkImageCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
        info.imageType = VK_IMAGE_TYPE_2D;
        info.extent = {size.width, size.height, 1};
        info.format = fmt;
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.samples = sampleCount;
        info.usage = usage;
        VmaAllocationCreateInfo mem{};
        mem.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VK_CHECK(vmaCreateImage(g.allocator, &info, &mem, &image, &allocation, nullptr));

        auto viewInfo = vkInfo<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
        viewInfo.image = image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = fmt;
        viewInfo.subresourceRange = {
            static_cast<VkImageAspectFlags>(fmt == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT),
            0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(g.device, &viewInfo, nullptr, &view));
    }
};

inline void imageBarrier(VkCommandBuffer cmd, const BenchImage& img,
                         VkImageLayout oldLayout, VkImageLayout newLayout,
                         VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                         VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    auto b = vkInfo<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.oldLayout = oldLayout;
    b.newLayout = newLayout;
    b.srcStageMask = srcStage;
    b.srcAccessMask = srcAccess;
    b.dstStageMask = dstStage;
    b.dstAccessMask = dstAccess;
    b.subresourceRange = {
        static_cast<VkImageAspectFlags>(img.format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT),
        0, 1, 0, 1};
    auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

inline void computeBarrier(VkCommandBuffer cmd,
                           VkPipelineStageFlags2 srcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VkAccessFlags2 srcAccess = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VkPipelineStageFlags2 dstStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VkAccessFlags2 dstAccess = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT) {
    auto b = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
    b.srcStageMask = srcStage;
    b.srcAccessMask = srcAccess;
    b.dstStageMask = dstStage;
    b.dstAccessMask = dstAccess;
    auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

struct ShaderMod {
    VkDevice device{};
    VkShaderModule mod{};
    VkPipelineShaderStageCreateInfo stage{};

    ShaderMod(Gpu& gpu, VkShaderStageFlagBits kind, const char* entry) : device(gpu.device) {
        auto path = executableDirectory() / "shaders" / "sim_bench" / (std::string(entry) + ".spv");
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        auto len = static_cast<std::streamoff>(f.tellg());
        if (len <= 0 || len % 4 != 0) throw std::runtime_error("Missing bench shader: " + path.string());
        std::vector<uint32_t> words(static_cast<size_t>(len) / 4);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(words.data()), len);
        auto info = vkInfo<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        info.codeSize = static_cast<size_t>(len);
        info.pCode = words.data();
        VK_CHECK(vkCreateShaderModule(device, &info, nullptr, &mod));
        stage = vkInfo<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
        stage.stage = kind;
        stage.module = mod;
        stage.pName = entry;
    }
    ~ShaderMod() {
        if (mod) vkDestroyShaderModule(device, mod, nullptr);
    }
    ShaderMod(const ShaderMod&) = delete;
    ShaderMod& operator=(const ShaderMod&) = delete;
};

struct DescriptorPack {
    Gpu& gpu;
    VkDescriptorSetLayout layout{};
    VkDescriptorPool pool{};
    VkDescriptorSet set{};
    VkPipelineLayout pipeLayout{};
    std::vector<VkDescriptorType> types;
    std::vector<VkPipeline> pipelines;

    explicit DescriptorPack(Gpu& g) : gpu(g) {}
    ~DescriptorPack() {
        for (auto p : pipelines) vkDestroyPipeline(gpu.device, p, nullptr);
        if (pipeLayout) vkDestroyPipelineLayout(gpu.device, pipeLayout, nullptr);
        if (pool) vkDestroyDescriptorPool(gpu.device, pool, nullptr);
        if (layout) vkDestroyDescriptorSetLayout(gpu.device, layout, nullptr);
    }
    DescriptorPack(const DescriptorPack&) = delete;
    DescriptorPack& operator=(const DescriptorPack&) = delete;

    void init(std::span<const VkDescriptorType> slotTypes) {
        types.assign(slotTypes.begin(), slotTypes.end());
        std::vector<VkDescriptorSetLayoutBinding> bindings;
        std::map<VkDescriptorType, uint32_t> counts;
        for (uint32_t i = 0; i < types.size(); ++i) {
            bindings.push_back({i, types[i], 1, VK_SHADER_STAGE_ALL, nullptr});
            counts[types[i]]++;
        }
        auto lInfo = vkInfo<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        lInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        lInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(gpu.device, &lInfo, nullptr, &layout));

        std::vector<VkDescriptorPoolSize> sizes;
        for (auto [t, c] : counts) sizes.push_back({t, c});
        auto pInfo = vkInfo<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        pInfo.maxSets = 1;
        pInfo.poolSizeCount = static_cast<uint32_t>(sizes.size());
        pInfo.pPoolSizes = sizes.data();
        VK_CHECK(vkCreateDescriptorPool(gpu.device, &pInfo, nullptr, &pool));

        auto aInfo = vkInfo<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        aInfo.descriptorPool = pool;
        aInfo.descriptorSetCount = 1;
        aInfo.pSetLayouts = &layout;
        VK_CHECK(vkAllocateDescriptorSets(gpu.device, &aInfo, &set));

        auto plInfo = vkInfo<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        plInfo.setLayoutCount = 1;
        plInfo.pSetLayouts = &layout;
        VK_CHECK(vkCreatePipelineLayout(gpu.device, &plInfo, nullptr, &pipeLayout));
    }

    void bindBuffer(uint32_t slot, const Buffer& buf) const {
        VkDescriptorBufferInfo bi{buf.handle, 0, buf.bytes};
        auto w = vkInfo<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        w.dstSet = set;
        w.dstBinding = slot;
        w.descriptorCount = 1;
        w.descriptorType = types[slot];
        w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(gpu.device, 1, &w, 0, nullptr);
    }

    void bindImage(uint32_t slot, VkImageView view, VkImageLayout imgLayout) const {
        VkDescriptorImageInfo ii{{}, view, imgLayout};
        auto w = vkInfo<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        w.dstSet = set;
        w.dstBinding = slot;
        w.descriptorCount = 1;
        w.descriptorType = types[slot];
        w.pImageInfo = &ii;
        vkUpdateDescriptorSets(gpu.device, 1, &w, 0, nullptr);
    }

    void bindAccel(uint32_t slot, VkAccelerationStructureKHR as) const {
        auto ai = vkInfo<VkWriteDescriptorSetAccelerationStructureKHR>(
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR);
        ai.accelerationStructureCount = 1;
        ai.pAccelerationStructures = &as;
        auto w = vkInfo<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        w.pNext = &ai;
        w.dstSet = set;
        w.dstBinding = slot;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        vkUpdateDescriptorSets(gpu.device, 1, &w, 0, nullptr);
    }

    VkPipeline compute(const char* entry) {
        ShaderMod mod(gpu, VK_SHADER_STAGE_COMPUTE_BIT, entry);
        auto ci = vkInfo<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        ci.stage = mod.stage;
        ci.layout = pipeLayout;
        VkPipeline p{};
        VK_CHECK(vkCreateComputePipelines(gpu.device, {}, 1, &ci, nullptr, &p));
        pipelines.push_back(p);
        return p;
    }

    VkPipeline graphics(const char* vs, const char* ps, VkFormat colorFmt, VkFormat depthFmt,
                        VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT, bool writeDepth = true,
                        bool additiveBlend = false) {
        ShaderMod vmod(gpu, VK_SHADER_STAGE_VERTEX_BIT, vs);
        std::unique_ptr<ShaderMod> pmod;
        VkPipelineShaderStageCreateInfo stages[2]{vmod.stage, {}};
        uint32_t stageCount = 1;
        if (ps) {
            pmod = std::make_unique<ShaderMod>(gpu, VK_SHADER_STAGE_FRAGMENT_BIT, ps);
            stages[1] = pmod->stage;
            stageCount = 2;
        }
        auto vi = vkInfo<VkPipelineVertexInputStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO);
        auto ia = vkInfo<VkPipelineInputAssemblyStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO);
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        auto vp = vkInfo<VkPipelineViewportStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO);
        vp.viewportCount = vp.scissorCount = 1;
        auto rs = vkInfo<VkPipelineRasterizationStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO);
        rs.lineWidth = 1.f;
        rs.cullMode = VK_CULL_MODE_NONE;
        auto ms = vkInfo<VkPipelineMultisampleStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO);
        ms.rasterizationSamples = samples;
        auto ds = vkInfo<VkPipelineDepthStencilStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO);
        ds.depthTestEnable = depthFmt != VK_FORMAT_UNDEFINED;
        ds.depthWriteEnable = writeDepth && depthFmt != VK_FORMAT_UNDEFINED;
        ds.depthCompareOp = VK_COMPARE_OP_GREATER;
        VkPipelineColorBlendAttachmentState att{};
        att.colorWriteMask = 0xf;
        if (additiveBlend) {
            att.blendEnable = VK_TRUE;
            att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            att.colorBlendOp = VK_BLEND_OP_ADD;
            att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            att.alphaBlendOp = VK_BLEND_OP_ADD;
        }
        auto cb = vkInfo<VkPipelineColorBlendStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO);
        cb.attachmentCount = colorFmt != VK_FORMAT_UNDEFINED ? 1u : 0u;
        cb.pAttachments = &att;
        VkDynamicState dynStates[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        auto dyn = vkInfo<VkPipelineDynamicStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO);
        dyn.dynamicStateCount = 2;
        dyn.pDynamicStates = dynStates;
        auto ren = vkInfo<VkPipelineRenderingCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO);
        ren.colorAttachmentCount = colorFmt != VK_FORMAT_UNDEFINED ? 1u : 0u;
        ren.pColorAttachmentFormats = colorFmt != VK_FORMAT_UNDEFINED ? &colorFmt : nullptr;
        ren.depthAttachmentFormat = depthFmt;

        auto gi = vkInfo<VkGraphicsPipelineCreateInfo>(VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO);
        gi.pNext = &ren;
        gi.stageCount = stageCount;
        gi.pStages = stages;
        gi.pVertexInputState = &vi;
        gi.pInputAssemblyState = &ia;
        gi.pViewportState = &vp;
        gi.pRasterizationState = &rs;
        gi.pMultisampleState = &ms;
        gi.pDepthStencilState = &ds;
        gi.pColorBlendState = &cb;
        gi.pDynamicState = &dyn;
        gi.layout = pipeLayout;
        VkPipeline p{};
        VK_CHECK(vkCreateGraphicsPipelines(gpu.device, {}, 1, &gi, nullptr, &p));
        pipelines.push_back(p);
        return p;
    }
};

// Command buffer + fence wrapper with a finite GPU wait timeout (never blocks forever).
struct BenchCmd {
    Gpu& gpu;
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};

    explicit BenchCmd(Gpu& g) : gpu(g) {
        auto pi = vkInfo<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        pi.queueFamilyIndex = gpu.family;
        VK_CHECK(vkCreateCommandPool(gpu.device, &pi, nullptr, &pool));
        auto ai = vkInfo<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        ai.commandPool = pool;
        ai.commandBufferCount = 1;
        VK_CHECK(vkAllocateCommandBuffers(gpu.device, &ai, &cmd));
        auto fi = vkInfo<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        VK_CHECK(vkCreateFence(gpu.device, &fi, nullptr, &fence));
    }
    ~BenchCmd() {
        if (fence) vkDestroyFence(gpu.device, fence, nullptr);
        if (pool) vkDestroyCommandPool(gpu.device, pool, nullptr);
    }
    BenchCmd(const BenchCmd&) = delete;
    BenchCmd& operator=(const BenchCmd&) = delete;

    VkCommandBuffer begin() const {
        VK_CHECK(vkResetCommandPool(gpu.device, pool, 0));
        auto bi = vkInfo<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        return cmd;
    }

    void finish(const std::string& caseName, uint64_t timeoutMs = 15000) const {
        gpu.peakLocalBytes = std::max(gpu.peakLocalBytes, gpu.localMemory());
        VK_CHECK(vkEndCommandBuffer(cmd));
        auto sub = vkInfo<VkSubmitInfo2>(VK_STRUCTURE_TYPE_SUBMIT_INFO_2);
        auto cbi = vkInfo<VkCommandBufferSubmitInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO);
        cbi.commandBuffer = cmd;
        sub.commandBufferInfoCount = 1;
        sub.pCommandBufferInfos = &cbi;
        VK_CHECK(vkResetFences(gpu.device, 1, &fence));
        VK_CHECK(vkQueueSubmit2(gpu.queue, 1, &sub, fence));
        VkResult r = vkWaitForFences(gpu.device, 1, &fence, VK_TRUE, timeoutMs * 1'000'000ULL);
        if (r == VK_TIMEOUT) {
            throw std::runtime_error("GPU fence timed out after " + std::to_string(timeoutMs) +
                                     " ms in case: " + caseName);
        }
        VK_CHECK(r);
    }
};

struct TimerPool {
    Gpu& gpu;
    VkQueryPool pool{};
    uint32_t capacity{};
    uint64_t writtenMask{};

    TimerPool(Gpu& g, uint32_t count) : gpu(g), capacity(count) {
        if (count == 0 || count > 64) throw std::runtime_error("TimerPool capacity must be in 1..64");
        auto qi = vkInfo<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = count;
        VK_CHECK(vkCreateQueryPool(gpu.device, &qi, nullptr, &pool));
    }
    ~TimerPool() {
        if (pool) vkDestroyQueryPool(gpu.device, pool, nullptr);
    }
    void reset(VkCommandBuffer cmd) {
        vkCmdResetQueryPool(cmd, pool, 0, capacity);
        writtenMask = 0;
    }
    void mark(VkCommandBuffer cmd, uint32_t idx) {
        if (idx >= capacity) throw std::runtime_error("TimerPool::mark index out of bounds");
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, idx);
        writtenMask |= (1ULL << idx);
    }
    // Read exactly [0, count) written timestamps with a bounded poll timeout (never waits on unwritten slots).
    std::vector<uint64_t> read(uint32_t count, const std::string& caseName, uint64_t timeoutMs = 5000) const {
        if (count == 0 || count > capacity)
            throw std::runtime_error("TimerPool::read invalid count in case: " + caseName);
        for (uint32_t i = 0; i < count; ++i) {
            if ((writtenMask & (1ULL << i)) == 0) {
                throw std::runtime_error("TimerPool::read requested unwritten slot " + std::to_string(i) +
                                         " in case: " + caseName);
            }
        }
        std::vector<uint64_t> t(count, 0);
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        while (true) {
            VkResult r = vkGetQueryPoolResults(gpu.device, pool, 0, count, t.size() * sizeof(uint64_t), t.data(),
                                               sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
            if (r == VK_SUCCESS) return t;
            if (r != VK_NOT_READY) VK_CHECK(r);
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("Timestamp query pool timed out after " + std::to_string(timeoutMs) +
                                         " ms in case: " + caseName);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    double elapsedMs(uint32_t startIdx, uint32_t endIdx, const std::string& caseName) const {
        uint32_t count = std::max(startIdx, endIdx) + 1;
        auto t = read(count, caseName);
        return deltaMs(t, startIdx, endIdx);
    }
    double deltaMs(const std::vector<uint64_t>& t, uint32_t a, uint32_t b) const {
        return static_cast<double>((t[b] - t[a]) & gpu.timestampMask) *
               static_cast<double>(gpu.properties.limits.timestampPeriod) * 1e-6;
    }
};

inline void savePng(const fs::path& path, uint32_t w, uint32_t h, const uint8_t* rgba) {
    fs::create_directories(path.parent_path());
    if (!stbi_write_png(path.string().c_str(), static_cast<int>(w), static_cast<int>(h), 4, rgba,
                        static_cast<int>(w * 4)))
        throw std::runtime_error("Failed writing PNG: " + path.string());
}

struct BenchOptions {
    fs::path fixturesDir = "build/sim-fixtures";
    fs::path outDir = "review/sim-bench";
    fs::path groomPath;
    fs::path rigPath;
    uint32_t warmup = 40;
    uint32_t frames = 200;
    uint32_t restTicks = 600;
    float nudgeMm = 0.0f;
    bool restOnly = false;
    std::string only = "all"; // all, strand, draw, rt, cloth, strip-hair, check-groom
};

nlohmann::json runStrandSolveBench(Gpu& gpu, const BenchOptions& opt);
nlohmann::json runStrandDrawBench(Gpu& gpu, const BenchOptions& opt);
nlohmann::json runHairRtBench(Gpu& gpu, const BenchOptions& opt);
nlohmann::json runClothSolveBench(Gpu& gpu, const BenchOptions& opt);
nlohmann::json runHairStripSuite(Gpu& gpu, const BenchOptions& opt);
nlohmann::json runRealGroomCheckSuite(Gpu& gpu, const BenchOptions& opt);
} // namespace bench
