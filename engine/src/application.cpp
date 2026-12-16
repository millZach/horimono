#include <tatara/application.hpp>
#include "gpu.hpp"
#include <SDL3/SDL.h>
#include <iostream>
#include <memory>

namespace tatara {
namespace {
void require(bool success) {
    if (!success) throw std::runtime_error(SDL_GetError());
}

void fullscreen(SDL_Window* window, bool enabled) {
    require(SDL_SetWindowFullscreen(window, enabled));
    std::cout << (enabled ? "Entering fullscreen" : "Returning to window") << std::endl;
}

// Drive the window through SDL, allowing actual presentations between requests.
class WindowTest {
    enum class Step { start, resize, enter, leave, suspend, resume, close };
    Step step = Step::start;
    Uint64 deadline = SDL_GetTicks() + 20000;
    Uint64 restoreAt = 0;
    VkExtent2D initial{};
    int frames = 0;
    bool hidden = false;

public:
    void tick(SDL_Window* window) {
        const auto now = SDL_GetTicks();
        if (now > deadline) throw std::runtime_error("Window self-test timed out at step " +
                                                     std::to_string(static_cast<int>(step)));
        if (step != Step::suspend || now < restoreAt) return;
        if (hidden) require(SDL_ShowWindow(window));
        require(SDL_RestoreWindow(window));
        require(SDL_RaiseWindow(window));
        std::cout << "Restore requested" << std::endl;
        step = Step::resume;
    }

    void presented(SDL_Window* window, Swapchain& target) {
        const auto extent = target.extent;
        if (++frames < 4) return;
        auto flags = SDL_GetWindowFlags(window);
        switch (step) {
        case Step::start:
            initial = extent;
            require(SDL_SetWindowResizable(window, true));
            require(SDL_SetWindowSize(window, 960, 540));
            step = Step::resize;
            break;
        case Step::resize:
            if (initial.width == extent.width && initial.height == extent.height) return;
            fullscreen(window, true);
            step = Step::enter;
            break;
        case Step::enter:
            if (!(flags & SDL_WINDOW_FULLSCREEN)) return;
            fullscreen(window, false);
            step = Step::leave;
            break;
        case Step::leave:
            if (flags & SDL_WINDOW_FULLSCREEN) return;
            target.suspend();
            require(SDL_MinimizeWindow(window));
            SDL_SyncWindow(window);
            // Some tiling compositors have no minimised state. Exercise the
            // same suspended drawable and force a real unmap/remap there.
            if (!(SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED)) {
                require(SDL_HideWindow(window));
                hidden = true;
                std::cout << "Compositor declined minimize, window hidden" << std::endl;
            } else std::cout << "Minimized" << std::endl;
            restoreAt = SDL_GetTicks() + 200;
            step = Step::suspend;
            break;
        case Step::suspend:
            throw std::runtime_error("Presented to a suspended window");
        case Step::resume: {
            if (flags & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN)) return;
            std::cout << "Restored and presented" << std::endl;
            SDL_Event e{};
            e.type = SDL_EVENT_WINDOW_CLOSE_REQUESTED;
            e.window.windowID = SDL_GetWindowID(window);
            require(SDL_PushEvent(&e));
            step = Step::close;
            break;
        }
        case Step::close: return;
        }
        frames = 0;
    }
    void verify() const {
        if (step != Step::close) throw std::runtime_error("Window closed before test finished");
    }
};

void draw(Gpu& gpu, Swapchain& target) {
    auto cmd = gpu.begin();
    auto change = vkInfo<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
    change.srcQueueFamilyIndex = change.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    change.image = target.image();
    change.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    change.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
    change.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    change.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &change;
    vkCmdPipelineBarrier2(cmd, &dep);
    VkClearColorValue color{{0.04f, 0.12f, 0.2f, 1.f}};
    vkCmdClearColorImage(cmd, target.image(), change.newLayout, &color, 1, &change.subresourceRange);
    change.srcStageMask = change.dstStageMask;
    change.srcAccessMask = change.dstAccessMask;
    change.dstStageMask = 0;
    change.dstAccessMask = 0;
    change.oldLayout = change.newLayout;
    change.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    vkCmdPipelineBarrier2(cmd, &dep);
    gpu.finish(target.acquired, target.rendered());
}

void desktop(const Options& options, Validation& validation) {
    require(SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD));
    SDL_WindowFlags flags = SDL_WINDOW_VULKAN | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    if (!options.testWindow) flags |= SDL_WINDOW_RESIZABLE;
    std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> owner(
        SDL_CreateWindow(options.title.c_str(), 1280, 720, flags), SDL_DestroyWindow);
    auto window = owner.get();
    require(window != nullptr);
    Gpu gpu;
    gpu.open(window, options.validate || options.testWindow, validation);
    Swapchain target(gpu);
    WindowTest test;
    bool running = true;
    while (running) {
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_EVENT_QUIT || e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) running = false;
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat) {
                if (e.key.key == SDLK_ESCAPE) running = false;
                if (e.key.key == SDLK_F11) fullscreen(window, !(SDL_GetWindowFlags(window) & SDL_WINDOW_FULLSCREEN));
            }
            if (e.type == SDL_EVENT_WINDOW_RESTORED || e.type == SDL_EVENT_WINDOW_SHOWN) target.invalidate();
        }
        if (!running) break;
        if (options.testWindow) test.tick(window);
        int w{}, h{};
        require(SDL_GetWindowSizeInPixels(window, &w, &h));
        if ((SDL_GetWindowFlags(window) & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN)) ||
            w <= 0 || h <= 0 || !target.resize(static_cast<uint32_t>(w), static_cast<uint32_t>(h))) {
            SDL_WaitEventTimeout(nullptr, 16);
            continue;
        }
        if (!target.acquire()) continue;
        draw(gpu, target);
        target.present();
        validation.check();
        if (options.testWindow) test.presented(window, target);
    }
    if (options.testWindow) test.verify();
}
} // namespace

void run(const Options& options) {
    Validation validation;
    struct Shutdown {
        ~Shutdown() { SDL_Quit(); }
    } shutdown;
    desktop(options, validation);
    validation.check();
    if (options.testWindow) std::cout << "Window self-test passed" << std::endl;
}
} // namespace tatara
