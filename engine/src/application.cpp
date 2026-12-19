#include <tatara/application.hpp>
#include <tatara/sim.hpp>
#include "hair_sim.hpp"
#include "renderer.hpp"
#include "flight.hpp"
#include <SDL3/SDL.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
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

// Generic strand-hair controller driven from Scene::strandHair when enabled.
// Created only when a scene requests strand hair; scenes without it pay zero work.
class SceneHairController {
    struct ZeroWind final : WindField {
        WindSample sample(glm::vec3, float) const override { return {}; }
    };

public:
    SceneHairController(Gpu& gpu, Renderer& renderer, const Scene& scene)
        : renderer_(renderer), binding_(*scene.strandHair) {
        GroomAsset groom = loadGroom(binding_.groomPath);
        if (binding_.skeletonKey != 0u && groom.skeletonKey != binding_.skeletonKey) {
            throw std::runtime_error("Cooked groom skeleton key does not match character rig: " +
                                     binding_.groomPath.string());
        }
        if (binding_.bindMatrices.empty() || groom.rootJoint >= binding_.bindMatrices.size()) {
            throw std::runtime_error("Cooked groom rootJoint exceeds character skeleton size");
        }
        if (binding_.firstObject >= scene.objects.size() ||
            binding_.firstJoint + binding_.bindMatrices.size() > scene.joints.size()) {
            throw std::runtime_error("StrandHairAttachment range exceeds scene arrays");
        }
        rootJoint_ = groom.rootJoint;
        glm::vec3 lo(std::numeric_limits<float>::infinity());
        glm::vec3 hi(-std::numeric_limits<float>::infinity());
        auto grow = [&](glm::vec3 p) {
            if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
                lo = glm::min(lo, p);
                hi = glm::max(hi, p);
            }
        };
        for (const auto& p : groom.strandPoints) grow(p.restPosition);
        for (const auto& p : groom.guidePoints) grow(p.restPosition);
        for (const auto& v : groom.proxyOpaque.vertices) grow(v.position);
        for (const auto& v : groom.proxyMasked.vertices) grow(v.position);
        if (!std::isfinite(lo.x)) {
            lo = {-0.26f, -0.34f, -0.26f};
            hi = {0.26f, 0.24f, 0.26f};
        }
        const uint32_t fallbackObject =
            (groom.fallbackMeshIndex != UINT32_MAX && groom.fallbackMeshIndex < binding_.objectCount)
            ? static_cast<uint32_t>(binding_.firstObject + groom.fallbackMeshIndex)
            : UINT32_MAX;
        modelJoints_.resize(binding_.bindMatrices.size(), glm::mat4(1.f));
        sim_ = std::make_unique<HairSimGpu>(gpu, groom);
        renderer_.attachHair(sim_.get(), lo, hi, fallbackObject);
    }

    ~SceneHairController() {
        renderer_.detachHair();
    }

    void update(const Scene& scene, const Camera& camera, float dt, float seconds, bool fixedCapture) {
        const size_t jointCount = binding_.bindMatrices.size();
        const glm::mat4 root = scene.objects[binding_.firstObject].transform;
        auto skin = std::span<const glm::mat4>(scene.joints).subspan(binding_.firstJoint, jointCount);
        for (size_t j = 0; j < jointCount; ++j)
            modelJoints_[j] = skin[j] * binding_.bindMatrices[j];

        const glm::vec3 headPos = glm::vec3((root * modelJoints_[rootJoint_])[3]);
        const float dist = glm::length(camera.eye - headPos);
        const float tanHalf = std::tan(0.5f * glm::radians(std::clamp(camera.verticalFov, 1.f, 170.f)));
        const float refTanHalf = std::tan(0.5f * glm::radians(45.f));
        const float effDist = dist * (tanHalf / refTanHalf);

        // ADR 0014 scaling ladder (FOV-normalized effective distance; zero look tuning).
        HairFrameConfig cfg{};
        cfg.domStride = 8u;
        if (effDist <= 1.5f) {
            cfg.activeStrandCount = 35000u;
            cfg.domSize = 512u;
            cfg.visible = true;
        } else if (effDist <= 8.0f) {
            cfg.activeStrandCount = 20000u;
            cfg.domSize = 256u;
            cfg.visible = true;
        } else if (effDist <= 12.0f) {
            cfg.activeStrandCount = 10000u;
            cfg.domSize = 0u;
            cfg.visible = true;
        } else {
            cfg.activeStrandCount = 0u;
            cfg.domSize = 0u;
            cfg.visible = false;
        }

        if (cfg.visible) {
            const SimPose pose{root, skin, modelJoints_, 0u, seconds};
            if (!wasVisible_) {
                cfg.resetHistory = true;
                renderer_.setHairConfig(cfg);
                driver_.requestReset();
            }
            if (fixedCapture) {
                driver_.stepTick(pose, wind_, *sim_);
                cfg.displayAlpha = 1.f;
            } else {
                const auto step = driver_.advance(dt, pose, wind_, *sim_);
                cfg.displayAlpha = step.alpha;
                if (step.resetOccurred) cfg.resetHistory = true;
            }
        }
        wasVisible_ = cfg.visible;
        renderer_.setHairConfig(cfg);
    }

private:
    Renderer& renderer_;
    StrandHairAttachment binding_;
    uint32_t rootJoint_{};
    std::vector<glm::mat4> modelJoints_;
    std::unique_ptr<HairSimGpu> sim_;
    FixedStepDriver driver_;
    ZeroWind wind_;
    bool wasVisible_ = false;
};

void capture(const Options& options, Scene& scene, Validation& validation) {
    Gpu gpu;
    gpu.open(nullptr, options.validate, validation);
    Renderer renderer(gpu, scene, options);
    std::unique_ptr<SceneHairController> hair;
    if (scene.strandHair) hair = std::make_unique<SceneHairController>(gpu, renderer, scene);
    Navigation navigation{scene.camera(0)};
    std::vector<FrameTime> samples;
    if (!options.timings.empty()) samples.reserve(options.frames);
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    for (uint32_t i = 0; i < options.warmup + options.frames; ++i) {
        const float seconds = (static_cast<float>(i) - static_cast<float>(options.warmup)) / 60.f;
        auto input = options.script && i >= options.warmup ? options.script(i - options.warmup) : Input{};
        if (input.timeChange != 0)
            renderer.settings.hours = std::fmod(renderer.settings.hours + input.timeChange + 24.f, 24.f);
        auto camera = navigation.advance(scene, input, 1.f / 60, seconds, false, renderer.settings.hours);
        if (hair) hair->update(scene, camera, 1.f / 60, seconds, true);
        const auto prepared = Clock::now();
        renderer.draw(camera, nullptr, i + 1 == options.warmup + options.frames);
        validation.check();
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
    renderer.save(options.capture);
    std::cout << "Captured " << options.frames << " frames at " << options.width << 'x' << options.height
              << " -> " << options.capture << '\n';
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
    std::unique_ptr<SceneHairController> hair;
    if (scene.strandHair) hair = std::make_unique<SceneHairController>(gpu, renderer, scene);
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
        if (hair) hair->update(scene, camera, dt, seconds, false);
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
    if (options.capture.empty()) desktop(options, scene, validation);
    else capture(options, scene, validation);
    validation.check();
    if (options.testWindow) std::cout << "Window self-test passed" << std::endl;
}
} // namespace tatara
