#pragma once
#include "programs.hpp"
#include "timings.hpp"

struct ImGuiContext;
union SDL_Event;

namespace tatara {
// The inspector has one font atlas and no other UI textures. It draws into
// the display attachment after tone mapping, never into temporal history.
class Overlay {
public:
    Overlay(Gpu& gpu, Programs& programs);
    ~Overlay();
    Overlay(const Overlay&) = delete;
    Overlay& operator=(const Overlay&) = delete;
    void configure(VkFormat format);
    void event(SDL_Window* window, const SDL_Event& event);
    void update(VkExtent2D size, VkExtent2D renderSize, float dt, const FrameTime& timing,
                const World& world, Settings& settings, RenderScale& scale);
    void draw(VkCommandBuffer cmd);
    bool visible{};

private:
    Gpu& gpu_;
    Programs& programs_;
    void fitHeight(uint32_t height);
    float uiScale{};
    std::unique_ptr<Image> font;
    ImGuiContext* context{};
    VkPipeline pipeline{};
    std::unique_ptr<Buffer> vertices, indices;
    FrameTime stats, sum;
    double elapsed{};
    int frames{};
};
} // namespace tatara
