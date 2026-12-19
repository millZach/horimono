#pragma once
#include "image.hpp"
#include <tatara/render_graph.hpp>
#include <filesystem>
#include <functional>
#include <memory>

namespace tatara {
struct PassTime {
    std::string name;
    double cpuMs{}, gpuMs{};
};

struct TransientInfo {
    std::string name;
    ImageView view;
    VkExtent2D extent{};
    uint32_t divisor = 1;
    bool fixed = false;
};

VkImageLayout accessLayout(Access use);

class FrameGraph {
public:
    explicit FrameGraph(Gpu& gpu) : gpu_(gpu) {}
    ~FrameGraph();
    FrameGraph(const FrameGraph&) = delete;
    FrameGraph& operator=(const FrameGraph&) = delete;

    void transient(std::string name, VkFormat format, uint32_t divisor = 1, VkExtent2D fixed = {},
                   VkImageUsageFlags extraUsage = 0);
    void input(std::string name, Access state);
    void bind(const std::string& name, ImageView image, Access initial = Access::undefined);
    void setInitialAccess(const std::string& name, Access initial);
    Access finalAccess(const std::string& name) const;
    ImageView image(const std::string& name) const;
    std::vector<TransientInfo> transients() const;
    void add(std::string name, std::vector<Use> uses, std::function<void(VkCommandBuffer)> record);
    void compile(const std::string& outputPass, VkExtent2D size, VkImageUsageFlags extraTransientUsage = 0);
    void record(VkCommandBuffer cmd);
    void collect();
    VkExtent2D size() const { return extent; }
    void dump(const std::filesystem::path& path) const;

    std::vector<PassTime> timings;
    double gpuMs{};
private:
    void transition(VkCommandBuffer cmd, const Step& step);
    Gpu& gpu_;
    VkExtent2D extent{};
    RenderGraph graph;
    Plan plan;
    std::vector<std::function<void(VkCommandBuffer)>> callbacks;
    struct ImageSpec {
        VkFormat format;
        uint32_t divisor;
        VkExtent2D extent;
        VkImageUsageFlags extraUsage;
        bool fixed;
    };
    std::map<std::string, ImageSpec> formats;
    std::map<std::string, ImageView> images;
    std::map<std::string, Access> initialStates;
    std::vector<std::unique_ptr<Image>> owned;
    std::vector<VkImageMemoryBarrier2> barriers;
    VkQueryPool timestamps{};
    std::vector<uint64_t> ticks;
};
} // namespace tatara
