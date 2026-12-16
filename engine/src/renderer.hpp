#pragma once
#include "acceleration.hpp"
#include "timings.hpp"
#include "programs.hpp"
#include <tatara/application.hpp>

namespace tatara {
class Renderer {
public:
    Renderer(Gpu& gpu, const Scene& scene, const Options& options);
    void draw(const Camera& camera, float seconds, Swapchain* target, bool readPixels);
    void save(const std::string& path);

    Settings settings;
    FrameTime timing;
private:
    void resize(VkExtent2D size, VkFormat format, bool windowed);
    void parameters(const Camera& camera);
    void surfaces(VkCommandBuffer cmd);
    void display(VkCommandBuffer cmd);
    void readback(VkCommandBuffer cmd);
    void dispatch(VkCommandBuffer cmd, VkPipeline pipeline);
    Gpu& gpu_;
    const Scene& scene_;
    const Options& options_;
    World world;
    Acceleration acceleration;
    Programs programs;
    VkPipeline surfacePass{}, shadowPass{}, ambientPass{}, reflectionPass{}, lightPass{}, temporalPass{}, displayPass{};
    VkFormat displayFormat{};
    Buffer frame, pixels;
    std::unique_ptr<FrameGraph> graph;
    std::array<std::unique_ptr<Image>, 2> history;
    Settings previousSettings{};
    glm::mat4 previousVP{1};
    uint32_t frameNumber{};
    bool copying = false;
};
} // namespace tatara
