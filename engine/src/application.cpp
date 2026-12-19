#include <tatara/application.hpp>
#include "renderer.hpp"
#include "flight.hpp"
#include <SDL3/SDL.h>
#include <chrono>
#include <cstdio>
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

void capture(const Options& options, Scene& scene, Validation& validation) {
    Gpu gpu;
    gpu.open(nullptr, options.validate, validation);
    Renderer renderer(gpu, scene, options);
    Navigation navigation{scene.camera(0)};
    std::vector<FrameTime> samples;
    if (!options.timings.empty()) samples.reserve(options.frames);
    const bool saveSequence = !options.captureSequence.empty();
    if (saveSequence) std::filesystem::create_directories(options.captureSequence);
    const float fixedDt = 1.f / options.stepHz;
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    for (uint32_t i = 0; i < options.warmup + options.frames; ++i) {
        const float seconds = (static_cast<float>(i) - static_cast<float>(options.warmup)) * fixedDt;
        const uint32_t activeFrame = i >= options.warmup ? (i - options.warmup) : 0u;
        if (i >= options.warmup) {
            for (const auto& sw : options.scaleSwitches)
                if (sw.frame == activeFrame) renderer.setScaleMode(sw.automatic, sw.fixed);
            for (const auto& sw : options.viewSwitches)
                if (sw.frame == activeFrame) renderer.settings.view = sw.view;
        }
        auto input = options.script && i >= options.warmup ? options.script(activeFrame) : Input{};
        if (input.timeChange != 0)
            renderer.settings.hours = std::fmod(renderer.settings.hours + input.timeChange + 24.f, 24.f);
        auto camera = navigation.advance(scene, input, fixedDt, seconds, false, renderer.settings.hours);
        const auto prepared = Clock::now();
        const bool isLast = i + 1 == options.warmup + options.frames;
        const bool wantReadback = (saveSequence && i >= options.warmup) || (!options.capture.empty() && isLast);
        renderer.draw(camera, nullptr, wantReadback, fixedDt);
        validation.check();
        if (saveSequence && i >= options.warmup) {
            char name[32];
            std::snprintf(name, sizeof(name), "f-%04u.png", i - options.warmup + 1);
            renderer.save((std::filesystem::path(options.captureSequence) / name).string(), !isLast);
        }
        if (!options.timings.empty() && i >= options.warmup) {
            samples.push_back(renderer.timing);
            samples.back().cpuMs += std::chrono::duration<double, std::milli>(prepared - start).count();
            const auto end = Clock::now();
            samples.back().frameMs = std::chrono::duration<double, std::milli>(end - start).count();
            start = end;
        } else if (i + 1 == options.warmup) start = Clock::now();
    }
    if (!samples.empty()) {
        auto finalPos = scene.subjectPosition ? std::optional(scene.subjectPosition()) : std::nullopt;
        saveTimings(options, gpu, samples, finalPos);
    }
    if (!options.capture.empty()) renderer.save(options.capture);
    if (renderer.timing.eyeAdapt) {
        std::cout << "Eye adapt: mean_log2=" << renderer.timing.eyeMeanLog2
                  << " target_stops=" << renderer.timing.eyeTargetStops
                  << " adapted_stops=" << renderer.timing.eyeAdaptedStops
                  << " (base=" << scene.exposureStops << ")\n";
    }
    std::cout << "Captured " << options.frames << " frames at " << options.width << 'x' << options.height
              << " -> " << (saveSequence ? options.captureSequence : options.capture) << '\n';
}

void desktop(const Options& options, Scene& scene, Validation& validation) {
    require(SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD));
    SDL_WindowFlags flags = SDL_WINDOW_VULKAN | SDL_WINDOW_HIGH_PIXEL_DENSITY;
    if (!options.testWindow) flags |= SDL_WINDOW_RESIZABLE;
    std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> owner(
        SDL_CreateWindow(options.title.c_str(), 1280, 720, flags), SDL_DestroyWindow);
    auto window = owner.get();
    require(window != nullptr);
    Gpu gpu;
    gpu.open(window, options.validate, validation);
    Swapchain target(gpu);
    Renderer renderer(gpu, scene, options);
    Flight flight;
    Navigation navigation{scene.camera(0)};
    require(SDL_SetWindowRelativeMouseMode(window, !options.script));
    auto start = SDL_GetTicksNS();
    auto last = start;
    WindowTest test;
    uint32_t scriptedFrame = 0;
    VkExtent2D lastExtent{};
    bool running = true;
    while (running) {
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            renderer.overlay().event(window, e);
            flight.event(e, !renderer.overlay().visible);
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
        if ((options.script || options.testWindow) &&
            (target.extent.width != lastExtent.width || target.extent.height != lastExtent.height)) {
            lastExtent = target.extent;
            std::cout << "Swapchain extent " << lastExtent.width << 'x' << lastExtent.height << std::endl;
        }
        auto now = SDL_GetTicksNS();
        float dt = static_cast<float>(now - last) * 1e-9f;
        last = now;
        float seconds = static_cast<float>(now - start) * 1e-9f;
        Input input;
        if (options.script) {
            dt = 1.f / 60;
            seconds = static_cast<float>(scriptedFrame) / 60.f;
            input = options.script(scriptedFrame);
            if (input.timeChange != 0)
                renderer.settings.hours = std::fmod(renderer.settings.hours + input.timeChange + 24.f, 24.f);
        } else {
            input = flight.read(renderer.settings.hours, dt);
        }
        auto camera = navigation.advance(scene, input, dt, seconds, !options.script, renderer.settings.hours);
        renderer.draw(camera, &target, false, dt);
        target.present();
        validation.check();
        if (options.testWindow) test.presented(window, target);
        if (options.script || options.maxWindowFrames) {
            ++scriptedFrame;
            if (scriptedFrame == 1 || scriptedFrame % 20 == 0 ||
                (options.maxWindowFrames && scriptedFrame == options.maxWindowFrames))
                std::cout << "Window frame " << scriptedFrame << std::endl;
            if (options.maxWindowFrames && scriptedFrame >= options.maxWindowFrames) running = false;
        }
    }
    if (options.testWindow) test.verify();
    if (options.maxWindowFrames && scriptedFrame >= options.maxWindowFrames)
        std::cout << "Presented " << scriptedFrame << " frames in window" << std::endl;
}
} // namespace

std::filesystem::path executableDirectory() {
    const auto* base = SDL_GetBasePath();
    if (!base) throw std::runtime_error("Cannot locate executable directory");
    auto path = std::filesystem::path(reinterpret_cast<const char8_t*>(base));
    return path.has_filename() ? path : path.parent_path();
}

void run(const Options& options, Scene scene) {
    Validation validation;
    struct Shutdown {
        ~Shutdown() { SDL_Quit(); }
    } shutdown;
    if (options.capture.empty() && options.captureSequence.empty()) desktop(options, scene, validation);
    else capture(options, scene, validation);
    validation.check();
    if (options.testWindow) std::cout << "Window self-test passed" << std::endl;
}
} // namespace tatara
