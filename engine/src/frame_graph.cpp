#include "frame_graph.hpp"
#include <nlohmann/json.hpp>
#include <chrono>
#include <fstream>

namespace tatara {
namespace {
struct State {
    const char* name;
    VkImageLayout layout;
    VkImageUsageFlags usage;
    VkPipelineStageFlags2 stage;
    VkAccessFlags2 access;
};
State state(Access use) {
    using enum Access;
    switch (use) {
    case undefined: return {"undefined", VK_IMAGE_LAYOUT_UNDEFINED, 0, 0, 0};
    case sample: return {"shader_read", VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
    case storage: return {"general", VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_USAGE_STORAGE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
    case color: return {"color_attachment", VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT};
    case depth: return {"depth_attachment", VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
    case depthRead: return {"depth_read", VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
    case copyFrom: return {"transfer_src", VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT};
    case copyTo: return {"transfer_dst", VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
    case present: return {"present", VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, 0, 0, 0};
    case buffer: return {"buffer", VK_IMAGE_LAYOUT_UNDEFINED, 0,
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT};
    case bufferWrite: return {"buffer_write", VK_IMAGE_LAYOUT_UNDEFINED, 0,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
    case build: return {"build", VK_IMAGE_LAYOUT_UNDEFINED, 0, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR};
    case query: return {"query", VK_IMAGE_LAYOUT_UNDEFINED, 0,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR};
    case readback: return {"readback", VK_IMAGE_LAYOUT_UNDEFINED, 0, VK_PIPELINE_STAGE_2_COPY_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT};
    case hostRead: return {"host_read", VK_IMAGE_LAYOUT_UNDEFINED, 0, VK_PIPELINE_STAGE_2_HOST_BIT,
        VK_ACCESS_2_HOST_READ_BIT};
    }
    throw std::logic_error("Unknown resource access");
}
} // namespace

VkImageLayout accessLayout(Access use) {
    return state(use).layout;
}

FrameGraph::~FrameGraph() {
    vkDestroyQueryPool(gpu_.device, timestamps, nullptr);
}

void FrameGraph::transient(std::string name, VkFormat format, uint32_t divisor, VkExtent2D fixed,
                           VkImageUsageFlags extraUsage) {
    if (!divisor || !formats.emplace(name, ImageSpec{format, divisor, fixed, extraUsage, fixed.width != 0}).second)
        throw std::logic_error("Invalid transient: " + name);
}
void FrameGraph::input(std::string name, Access initial) {
    graph.input(std::move(name), initial);
}
void FrameGraph::bind(const std::string& name, ImageView value, Access initial) {
    images.insert_or_assign(name, value);
    initialStates.insert_or_assign(name, initial);
}
void FrameGraph::setInitialAccess(const std::string& name, Access initial) {
    initialStates.insert_or_assign(name, initial);
}
Access FrameGraph::finalAccess(const std::string& name) const {
    auto it = initialStates.find(name);
    Access result = it != initialStates.end() ? it->second : Access::undefined;
    for (const auto& step : plan.steps) {
        for (const auto& use : graph.pass(step.pass).uses)
            if (use.resource == name) result = use.access;
    }
    return result;
}
ImageView FrameGraph::image(const std::string& name) const {
    auto it = images.find(name);
    if (it == images.end()) throw std::logic_error("Image has no binding: " + name);
    return it->second;
}
std::vector<TransientInfo> FrameGraph::transients() const {
    std::vector<TransientInfo> out;
    for (const auto& [name, spec] : formats) {
        auto it = images.find(name);
        if (it == images.end()) continue;
        out.push_back({name, it->second, spec.extent, spec.divisor, spec.fixed});
    }
    return out;
}
void FrameGraph::add(std::string name, std::vector<Use> uses, std::function<void(VkCommandBuffer)> recordPass) {
    graph.add(std::move(name), std::move(uses));
    callbacks.push_back(std::move(recordPass));
}

void FrameGraph::compile(const std::string& outputPass, VkExtent2D size, VkImageUsageFlags extraTransientUsage) {
    if (timestamps) throw std::logic_error("Frame graph already compiled");
    extent = size;
    plan = graph.compile(outputPass);
    std::map<std::string, VkImageUsageFlags> flags;
    for (const auto& step : plan.steps) {
        const Pass& pass = graph.pass(step.pass);
        timings.push_back({pass.name});
        for (const auto& use : pass.uses) {
            if (formats.contains(use.resource)) flags[use.resource] |= state(use.access).usage;
        }
    }
    for (const auto& [name, usage] : flags) {
        auto resource = std::make_unique<Image>(gpu_);
        auto& spec = formats.at(name);
        if (!spec.extent.width) spec.extent = {(size.width + spec.divisor - 1) / spec.divisor,
                                               (size.height + spec.divisor - 1) / spec.divisor};
        const VkImageUsageFlags extra = spec.extraUsage | (spec.fixed ? 0u : extraTransientUsage);
        resource->create(spec.extent, spec.format, usage | extra);
        bind(name, *resource);
        owned.push_back(std::move(resource));
    }
    // The allocation lives for this compiled graph's lifetime. A new extent
    // creates a new graph. There is no per-frame image allocation.
    ticks.resize(plan.steps.size() * 2);
    auto info = vkInfo<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
    info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    info.queryCount = static_cast<uint32_t>(ticks.size());
    VK_CHECK(vkCreateQueryPool(gpu_.device, &info, nullptr, &timestamps));
}

void FrameGraph::transition(VkCommandBuffer cmd, const Step& step) {
    barriers.clear();
    auto memory = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
    for (const auto& change : step.transitions) {
        auto before = change.before;
        if (before == Access::undefined && initialStates.contains(change.resource))
            before = initialStates.at(change.resource);
        if (before == change.after) continue;
        auto src = state(before);
        auto dst = state(change.after);
        if (dst.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            if (src.access) {
                memory.srcStageMask |= src.stage;
                memory.srcAccessMask |= src.access;
                memory.dstStageMask |= dst.stage;
                memory.dstAccessMask |= dst.access;
            }
            continue;
        }
        const auto target = image(change.resource);
        auto barrier = vkInfo<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.srcStageMask = src.stage;
        barrier.srcAccessMask = src.access;
        barrier.dstStageMask = dst.stage;
        barrier.dstAccessMask = dst.access;
        barrier.oldLayout = src.layout;
        barrier.newLayout = dst.layout;
        barrier.image = target.image;
        barrier.subresourceRange = {aspect(target.format), 0, 1, 0, 1};
        barriers.push_back(barrier);
    }
    if (barriers.empty() && !memory.srcAccessMask) return;
    auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dep.imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size());
    dep.pImageMemoryBarriers = barriers.data();
    dep.memoryBarrierCount = memory.srcAccessMask ? 1u : 0u;
    dep.pMemoryBarriers = &memory;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void FrameGraph::record(VkCommandBuffer cmd) {
    using Clock = std::chrono::steady_clock;
    vkCmdResetQueryPool(cmd, timestamps, 0, static_cast<uint32_t>(ticks.size()));
    uint32_t query = 0;
    for (size_t i = 0; i < plan.steps.size(); ++i) {
        const auto& step = plan.steps[i];
        auto start = Clock::now();
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestamps, query++);
        transition(cmd, step);
        if (callbacks[step.pass]) callbacks[step.pass](cmd);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, timestamps, query++);
        timings[i].cpuMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
}

void FrameGraph::collect() {
    VK_CHECK(vkGetQueryPoolResults(gpu_.device, timestamps, 0, static_cast<uint32_t>(ticks.size()),
        ticks.size() * sizeof(uint64_t), ticks.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    const double scale = gpu_.properties.limits.timestampPeriod * 1e-6;
    // Narrow queue counters can wrap while a frame is in flight.
    auto elapsed = [&](uint64_t start, uint64_t end) {
        return static_cast<double>((end - start) & gpu_.timestampMask) * scale;
    };
    gpuMs = elapsed(ticks.front(), ticks.back());
    for (size_t i = 0; i < timings.size(); ++i)
        timings[i].gpuMs = elapsed(ticks[2 * i], ticks[2 * i + 1]);
}

void FrameGraph::dump(const std::filesystem::path& path) const {
    using nlohmann::json;
    json output{{"width", extent.width}, {"height", extent.height}, {"dropped", plan.dropped}};
    for (const auto& [name, spec] : formats)
        if (images.contains(name)) output["transients"][name] = {
            {"format", static_cast<int>(spec.format)}, {"divisor", spec.divisor},
            {"width", spec.extent.width}, {"height", spec.extent.height}};
    for (const auto& step : plan.steps) {
        auto& pass = graph.pass(step.pass);
        json row{{"name", pass.name}, {"reads", json::array()}, {"writes", json::array()}, {"transitions", json::array()}};
        for (const auto& use : pass.uses) {
            row[writes(use.access) ? "writes" : "reads"].push_back(
                {{"resource", use.resource}, {"access", state(use.access).name}});
        }
        for (const auto& change : step.transitions)
            row["transitions"].push_back({{"resource", change.resource}, {"from", state(change.before).name},
                                          {"to", state(change.after).name}});
        output["passes"].push_back(std::move(row));
    }
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path);
    file << output.dump(2) << '\n';
    file.close();
}
} // namespace tatara
