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
        uint32_t fallbackObject = UINT32_MAX;
        if (groom.fallbackMeshIndex != UINT32_MAX) {
            if (groom.fallbackMeshIndex >= binding_.objectCount) {
                throw std::runtime_error("Cooked groom fallbackMeshIndex (" +
                                         std::to_string(groom.fallbackMeshIndex) +
                                         ") exceeds rig object count (" +
                                         std::to_string(binding_.objectCount) + "): " +
                                         binding_.groomPath.string());
            }
            fallbackObject = static_cast<uint32_t>(binding_.firstObject + groom.fallbackMeshIndex);
        } else {
            std::cout << "Cooked groom has no fallback hair-card mesh; leaving rig meshes visible\n";
        }
        modelJoints_.resize(binding_.bindMatrices.size(), glm::mat4(1.f));
        tickModelJoints_.resize(binding_.bindMatrices.size(), glm::mat4(1.f));
        sim_ = std::make_unique<HairSimGpu>(gpu, groom);
        renderer_.attachHair(sim_.get(), lo, hi, fallbackObject);
    }

    ~SceneHairController() {
        renderer_.detachHair();
    }

    void update(const Scene& scene, const Camera& camera, float /*dt*/, float seconds, bool /*fixedCapture*/) {
        const size_t jointCount = binding_.bindMatrices.size();
        const glm::mat4 root = scene.objects[binding_.firstObject].transform;
        auto skin = std::span<const glm::mat4>(scene.joints).subspan(binding_.firstJoint, jointCount);
        for (size_t j = 0; j < jointCount; ++j)
            modelJoints_[j] = skin[j] * binding_.bindMatrices[j];

        const glm::vec3 headPos = glm::vec3((root * modelJoints_[rootJoint_])[3]);
        const float dist = glm::length(camera.eye - headPos);
        const auto decision = resolveHairDistanceTier(dist, camera.verticalFov, tier_, hasTier_);
        tier_ = decision.tier;
        hasTier_ = true;

        HairFrameConfig cfg{};
        cfg.activeStrandCount = decision.activeStrandCount;
        cfg.domSize = decision.domSize;
        cfg.domStride = decision.domStride;
        cfg.visible = decision.visible;

        if (scene.simSteps.active) {
            cfg.displayAlpha = scene.simSteps.displayAlpha;
            const bool becomingVisible = cfg.visible && !wasVisible_;
            if (becomingVisible) {
                cfg.resetHistory = true;
                renderer_.setHairConfig(cfg);
            } else if (!cfg.visible && wasVisible_) {
                renderer_.setHairConfig(cfg);
            }
            for (const auto& tick : scene.simSteps.ticks) {
                if (tick.skinJoints.size() != jointCount) {
                    throw std::runtime_error("SimulationTickPose joint count does not match strand-hair rig");
                }
                for (size_t j = 0; j < jointCount; ++j)
                    tickModelJoints_[j] = tick.skinJoints[j] * binding_.bindMatrices[j];
                const SimPose tickPose{tick.root, tick.skinJoints, tickModelJoints_, 0u, seconds};
                if (driver_.stepTick(tickPose, wind_, *sim_) && cfg.visible) cfg.resetHistory = true;
            }
            if (cfg.visible && sim_->waitingForResetPose()) {
                // Returned to visible on a zero-tick frame with no pose cached while hidden:
                // reset immediately to the current display pose so strands do not skip a frame.
                const SimPose displayPose{root, skin, modelJoints_, 0u, seconds};
                driver_.requestReset();
                if (driver_.stepTick(displayPose, wind_, *sim_)) cfg.resetHistory = true;
            }
        } else if (cfg.visible) {
            const SimPose pose{root, skin, modelJoints_, 0u, seconds};
            if (!wasVisible_) {
                cfg.resetHistory = true;
                renderer_.setHairConfig(cfg);
                driver_.requestReset();
            }
            if (driver_.stepTick(pose, wind_, *sim_)) cfg.resetHistory = true;
            cfg.displayAlpha = 1.f;
        }
        wasVisible_ = cfg.visible;
        lastResetHistory_ = cfg.resetHistory;
        renderer_.setHairConfig(cfg);
    }

    glm::mat4 drawnHeadTransform() const { return sim_->headTransform(); }
    glm::mat4 bodyHeadTransform(const Scene& scene) const {
        const glm::mat4 root = scene.objects[binding_.firstObject].transform;
        const glm::mat4 skin = scene.joints[binding_.firstJoint + rootJoint_];
        return root * (skin * binding_.bindMatrices[rootJoint_]);
    }
    bool lastResetHistory() const { return lastResetHistory_; }

private:
    Renderer& renderer_;
    StrandHairAttachment binding_;
    uint32_t rootJoint_{};
    std::vector<glm::mat4> modelJoints_;
    std::vector<glm::mat4> tickModelJoints_;
    std::unique_ptr<HairSimGpu> sim_;
    FixedStepDriver driver_;
    ZeroWind wind_;
    HairDistanceTier tier_ = HairDistanceTier::cards;
    bool hasTier_ = false;
    bool wasVisible_ = false;
    bool lastResetHistory_ = false;
};

glm::quat extractRotationMatrix(const glm::mat4& m) {
    glm::vec3 c0 = glm::vec3(m[0]);
    glm::vec3 c1 = glm::vec3(m[1]);
    float l0 = glm::length(c0);
    c0 = l0 > 1e-6f ? c0 / l0 : glm::vec3(1.f, 0.f, 0.f);
    c1 = c1 - c0 * glm::dot(c0, c1);
    float l1 = glm::length(c1);
    c1 = l1 > 1e-6f ? c1 / l1 : glm::vec3(0.f, 1.f, 0.f);
    glm::vec3 c2 = glm::cross(c0, c1);
    return glm::normalize(glm::quat_cast(glm::mat3(c0, c1, c2)));
}

void testHairSync(const Options& options, Scene& scene, Validation& validation) {
    if (!scene.strandHair) {
        throw std::runtime_error("hair-sync selftest requires a scene with strandHair attached (--strand-hair)");
    }
    const float hz = options.testHairSyncHz > 0.f ? options.testHairSyncHz : 90.f;
    const float baseDt = 1.f / hz;
    Options runOpt = options;
    runOpt.width = options.width ? options.width : 960u;
    runOpt.height = options.height ? options.height : 540u;

    Gpu gpu;
    gpu.open(nullptr, runOpt.validate, validation);
    Renderer renderer(gpu, scene, runOpt);
    SceneHairController hair(gpu, renderer, scene);
    Navigation navigation{scene.camera(0)};

    double walkMaxMm = 0.0, walkSumMm = 0.0;
    double turnMaxMm = 0.0, turnMaxDeg = 0.0, turnSumDeg = 0.0;
    double hitchMaxMm = 0.0, hitchMaxDeg = 0.0;
    uint32_t walkFrames = 0u, turnFrames = 0u, hitchFrames = 0u, hitchResets = 0u;
    bool hitchInjected = false;
    uint32_t walkSaved = 0u, turnSaved = 0u;
    float nextWalkCapture = 1.00f, nextTurnCapture = 1.98f;
    float seconds = 0.f;
    const float endSeconds = 3.55f;

    while (seconds < endSeconds) {
        float dt = baseDt;
        bool isHitchFrame = false;
        if (!hitchInjected && seconds >= 2.95f) {
            dt = 0.50f;
            hitchInjected = true;
            isHitchFrame = true;
        }
        seconds += dt;

        Input input{};
        input.secondary = true;
        if (seconds < 0.45f) {
            input.look = {-2.2f * dt, 0.f};
        } else if (seconds < 1.95f) {
            input.move = {0.f, 1.f};
            input.digital = true;
        } else if (seconds < 2.30f) {
            input.move = {1.f, 0.f};
            input.digital = true;
        } else if (seconds < 2.65f) {
            input.move = {-1.f, 0.f};
            input.digital = true;
        } else if (seconds < 2.95f) {
            input.move = {0.f, -1.f};
            input.digital = true;
        } else {
            input.move = {0.f, 1.f};
            input.digital = true;
        }

        const bool wantWalkSave = !runOpt.capture.empty() && walkSaved < 8u && seconds >= nextWalkCapture && seconds < 1.90f;
        const bool wantTurnSave = !runOpt.capture.empty() && turnSaved < 8u && seconds >= nextTurnCapture && seconds < 2.92f;
        const bool wantSave = wantWalkSave || wantTurnSave;

        auto camera = navigation.advance(scene, input, dt, seconds, false, renderer.settings.hours);
        hair.update(scene, camera, dt, seconds, false);
        renderer.draw(camera, nullptr, wantSave, dt);
        validation.check();

        const glm::mat4 hairHead = hair.drawnHeadTransform();
        const glm::mat4 bodyHead = hair.bodyHeadTransform(scene);
        const double posErrMm = static_cast<double>(glm::length(glm::vec3(hairHead[3]) - glm::vec3(bodyHead[3]))) * 1000.0;
        const glm::quat qHair = extractRotationMatrix(hairHead);
        const glm::quat qBody = extractRotationMatrix(bodyHead);
        const double dotQ = std::clamp(std::abs(static_cast<double>(glm::dot(qHair, qBody))), 0.0, 1.0);
        const double rotErrDeg = glm::degrees(2.0 * std::acos(dotQ));

        if (seconds >= 0.80f && seconds < 1.95f) {
            walkMaxMm = std::max(walkMaxMm, posErrMm);
            walkSumMm += posErrMm;
            ++walkFrames;
        } else if (seconds >= 1.95f && seconds < 2.95f) {
            turnMaxMm = std::max(turnMaxMm, posErrMm);
            turnMaxDeg = std::max(turnMaxDeg, rotErrDeg);
            turnSumDeg += rotErrDeg;
            ++turnFrames;
        } else if (hitchInjected) {
            hitchMaxMm = std::max(hitchMaxMm, posErrMm);
            hitchMaxDeg = std::max(hitchMaxDeg, rotErrDeg);
            if (hair.lastResetHistory()) ++hitchResets;
            ++hitchFrames;
        }
        if (isHitchFrame && hair.lastResetHistory()) {
            // Already counted in the hitchInjected branch above.
        }

        if (wantWalkSave) {
            renderer.save(runOpt.capture + "_walk_" + std::to_string(walkSaved) + ".png");
            ++walkSaved;
            nextWalkCapture += 0.10f;
        } else if (wantTurnSave) {
            renderer.save(runOpt.capture + "_turn_" + std::to_string(turnSaved) + ".png");
            ++turnSaved;
            nextTurnCapture += 0.10f;
        }
    }

    const double walkMeanMm = walkFrames ? walkSumMm / double(walkFrames) : 0.0;
    const double turnMeanDeg = turnFrames ? turnSumDeg / double(turnFrames) : 0.0;
    std::cout << "Hair sync (" << hz << " Hz, window path): "
              << "walk(n=" << walkFrames << ", mean=" << walkMeanMm << " mm, max=" << walkMaxMm << " mm), "
              << "turn(n=" << turnFrames << ", maxPos=" << turnMaxMm << " mm, meanRot=" << turnMeanDeg
              << " deg, maxRot=" << turnMaxDeg << " deg), "
              << "hitch0.5s(n=" << hitchFrames << ", maxPos=" << hitchMaxMm << " mm, maxRot=" << hitchMaxDeg
              << " deg, resets=" << hitchResets << ")\n";

    if (walkFrames < 10u || turnFrames < 10u || hitchFrames < 2u ||
        walkMaxMm > 2.5 || turnMaxMm > 3.5 || turnMaxDeg > 1.5 || hitchMaxMm > 3.0 || hitchResets > 0u) {
        throw std::runtime_error("Hair sync selftest failed at " + std::to_string(hz) + " Hz: walkMaxMm=" +
                                 std::to_string(walkMaxMm) + ", turnMaxDeg=" + std::to_string(turnMaxDeg) +
                                 ", hitchResets=" + std::to_string(hitchResets));
    }
}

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
    if (options.testHairSync) testHairSync(options, scene, validation);
    else if (options.capture.empty()) desktop(options, scene, validation);
    else capture(options, scene, validation);
    validation.check();
    if (options.testWindow) std::cout << "Window self-test passed" << std::endl;
}
} // namespace tatara
