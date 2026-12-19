#include <tatara/application.hpp>
#include <tatara/sim.hpp>
#include "hair_sim.hpp"
#include "renderer.hpp"
#include "flight.hpp"
#include <SDL3/SDL.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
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
        if (groom.fallbackMeshIndex != UINT32_MAX) {
            if (groom.fallbackMeshIndex >= binding_.objectCount) {
                throw std::runtime_error("Cooked groom fallbackMeshIndex (" +
                                         std::to_string(groom.fallbackMeshIndex) +
                                         ") exceeds rig object count (" +
                                         std::to_string(binding_.objectCount) + "): " +
                                         binding_.groomPath.string());
            }
            fallbackObject_ = static_cast<uint32_t>(binding_.firstObject + groom.fallbackMeshIndex);
        } else {
            std::cout << "Cooked groom has no fallback hair-card mesh; leaving rig meshes visible\n";
        }
        if (!groom.strands.empty() && !groom.strandPoints.empty()) {
            const uint32_t searchLimit = std::min<uint32_t>(static_cast<uint32_t>(groom.strands.size()), 10000u);
            float bestOffset = std::numeric_limits<float>::infinity();
            for (uint32_t s = 0u; s < searchLimit; ++s) {
                const auto& rs = groom.strands[s];
                if (rs.pointCount == 0u || rs.firstPoint >= groom.strandPoints.size()) continue;
                const glm::vec3 rPos = groom.strandPoints[rs.firstPoint].restPosition;
                glm::vec3 gRoot{0.f};
                float wSum = 0.f;
                for (int j = 0; j < 3; ++j) {
                    if (rs.weights[j] > 0.f && rs.guides[j] < groom.guides.size()) {
                        const uint32_t gp = groom.guides[rs.guides[j]].firstPoint;
                        if (gp < groom.guidePoints.size()) {
                            gRoot += rs.weights[j] * groom.guidePoints[gp].restPosition;
                            wSum += rs.weights[j];
                        }
                    }
                }
                const float off = wSum > 1e-6f ? glm::length(rPos - gRoot / wSum) : 0.f;
                if (off < bestOffset) {
                    bestOffset = off;
                    probePointIdx_ = rs.firstPoint;
                    probeRootRestLocal_ = rPos;
                    hasProbeStrand_ = true;
                }
            }
        }
        modelJoints_.resize(binding_.bindMatrices.size(), glm::mat4(1.f));
        tickModelJoints_.resize(binding_.bindMatrices.size(), glm::mat4(1.f));
        sim_ = std::make_unique<HairSimGpu>(gpu, groom);
        renderer_.attachHair(sim_.get(), lo, hi, fallbackObject_);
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
                const SimPose tickPose{tick.root, tick.skinJoints, tickModelJoints_, 0u, tick.seconds};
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
            const auto clk = stepUnclockedHair(driver_, dt, fixedCapture, pose, wind_, *sim_);
            if (clk.resetOccurred) cfg.resetHistory = true;
            cfg.displayAlpha = clk.displayAlpha;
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
    bool visible() const { return wasVisible_; }
    uint32_t fallbackObjectIndex() const { return fallbackObject_; }
    bool lastResetHistory() const { return lastResetHistory_; }
    bool hasProbeStrand() const { return hasProbeStrand_; }

    // Compare the GPU-expanded world position of one always-active strand root with the scalp point
    // it is bound to on the drawn body. Requires renderer.draw() to have completed on the GPU.
    bool readProbeStrandRootErrorMm(Gpu& gpu, Buffer& staging, const Scene& scene, double& outErrMm) const {
        if (!hasProbeStrand_ || !wasVisible_ || sim_->renderPointCount() <= probePointIdx_) return false;
        VkCommandBuffer cmd = gpu.begin();
        VkBufferCopy cp{VkDeviceSize(probePointIdx_) * sizeof(glm::vec4), 0, sizeof(glm::vec4)};
        vkCmdCopyBuffer(cmd, sim_->renderPositions().handle, staging.handle, 1, &cp);
        auto mb = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &dep);
        gpu.finish();

        glm::vec4 gpuPt{};
        std::memcpy(&gpuPt, staging.read(), sizeof(gpuPt));
        if (!std::isfinite(gpuPt.x) || !std::isfinite(gpuPt.y) || !std::isfinite(gpuPt.z)) {
            outErrMm = std::numeric_limits<double>::infinity();
            return true;
        }
        const glm::vec3 strandWorld = glm::vec3(sim_->headTransform() * glm::vec4(glm::vec3(gpuPt), 1.f));
        const glm::vec3 scalpWorld = glm::vec3(bodyHeadTransform(scene) * glm::vec4(probeRootRestLocal_, 1.f));
        outErrMm = static_cast<double>(glm::length(strandWorld - scalpWorld)) * 1000.0;
        return true;
    }

private:
    Renderer& renderer_;
    StrandHairAttachment binding_;
    uint32_t rootJoint_{};
    uint32_t fallbackObject_ = UINT32_MAX;
    uint32_t probePointIdx_{};
    glm::vec3 probeRootRestLocal_{};
    bool hasProbeStrand_ = false;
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
    const auto& plan = options.hairSyncPlan;
    if (!plan.inputAt || plan.endSeconds <= 0.f) {
        throw std::runtime_error("hair-sync selftest requires Options::hairSyncPlan from the caller");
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

    Buffer probeStaging;
    if (hair.hasProbeStrand()) {
        probeStaging.create(gpu, sizeof(glm::vec4), VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
    }

    auto inWindow = [](float t, const HairSyncWindow& w) {
        return w.endSeconds > w.startSeconds && t >= w.startSeconds && t < w.endSeconds;
    };

    double walkMaxMm = 0.0, walkSumMm = 0.0, walkRootMaxMm = 0.0;
    double turnMaxMm = 0.0, turnRootMaxMm = 0.0, turnMaxDeg = 0.0, turnSumDeg = 0.0;
    double hitchMaxMm = 0.0, hitchRootMaxMm = 0.0, hitchMaxDeg = 0.0;
    double postWalkMaxMm = 0.0, postWalkRootMaxMm = 0.0;
    uint32_t walkFrames = 0u, turnFrames = 0u, hitchFrames = 0u, hitchResets = 0u;
    uint32_t distanceFrames = 0u, distanceResets = 0u, postWalkFrames = 0u;
    uint32_t neitherFrames = 0u, bothFrames = 0u;
    bool sawStrandsInDistance = false, sawCardsReturn = false, sawStrandsReturn = false;
    bool hitchInjected = false;
    uint32_t walkSaved = 0u, turnSaved = 0u;
    float nextWalkCapture = plan.walkCaptureStart;
    float nextTurnCapture = plan.turnCaptureStart;
    float seconds = 0.f;
    uint32_t frameIndex = 0u;
    const uint32_t fallbackObj = hair.fallbackObjectIndex();
    const bool hasDistancePhase = plan.distance.endSeconds > plan.distance.startSeconds;
    const bool hasPostWalkPhase = plan.postReturnWalk.endSeconds > plan.postReturnWalk.startSeconds;

    while (seconds < plan.endSeconds) {
        float dt = baseDt;
        if (!hitchInjected && plan.hitchAtSeconds >= 0.f && seconds >= plan.hitchAtSeconds) {
            dt = plan.hitchDt;
            hitchInjected = true;
        }
        const float frameTime = seconds;
        seconds += dt;

        const Input input = plan.inputAt(frameTime, dt, frameIndex);

        const bool wantWalkSave = !runOpt.capture.empty() && plan.walkCaptureEnd > plan.walkCaptureStart &&
                                  walkSaved < plan.maxCapturesPerPhase &&
                                  seconds >= nextWalkCapture && seconds < plan.walkCaptureEnd;
        const bool wantTurnSave = !runOpt.capture.empty() && plan.turnCaptureEnd > plan.turnCaptureStart &&
                                  turnSaved < plan.maxCapturesPerPhase &&
                                  seconds >= nextTurnCapture && seconds < plan.turnCaptureEnd;
        const bool wantSave = wantWalkSave || wantTurnSave;

        auto camera = navigation.advance(scene, input, dt, seconds, false, renderer.settings.hours);
        hair.update(scene, camera, dt, seconds, false);
        renderer.draw(camera, nullptr, wantSave, dt);
        validation.check();

        const bool strandsVisible = hair.visible();
        if (fallbackObj != UINT32_MAX) {
            const bool cardsVisible = !scene.objects.at(fallbackObj).hidden;
            if (!strandsVisible && !cardsVisible) ++neitherFrames;
            if (strandsVisible && cardsVisible) ++bothFrames;
        }

        double posErrMm = 0.0, rotErrDeg = 0.0, rootErrMm = 0.0;
        if (strandsVisible) {
            const glm::mat4 hairHead = hair.drawnHeadTransform();
            const glm::mat4 bodyHead = hair.bodyHeadTransform(scene);
            posErrMm = static_cast<double>(glm::length(glm::vec3(hairHead[3]) - glm::vec3(bodyHead[3]))) * 1000.0;
            const glm::quat qHair = extractRotationMatrix(hairHead);
            const glm::quat qBody = extractRotationMatrix(bodyHead);
            const double dotQ = std::clamp(std::abs(static_cast<double>(glm::dot(qHair, qBody))), 0.0, 1.0);
            rotErrDeg = glm::degrees(2.0 * std::acos(dotQ));
            if (hair.hasProbeStrand()) {
                hair.readProbeStrandRootErrorMm(gpu, probeStaging, scene, rootErrMm);
            }
        }

        if (inWindow(frameTime, plan.walk)) {
            walkMaxMm = std::max(walkMaxMm, posErrMm);
            walkRootMaxMm = std::max(walkRootMaxMm, rootErrMm);
            walkSumMm += posErrMm;
            ++walkFrames;
        } else if (inWindow(frameTime, plan.turn)) {
            turnMaxMm = std::max(turnMaxMm, posErrMm);
            turnRootMaxMm = std::max(turnRootMaxMm, rootErrMm);
            turnMaxDeg = std::max(turnMaxDeg, rotErrDeg);
            turnSumDeg += rotErrDeg;
            ++turnFrames;
        } else if (inWindow(frameTime, plan.hitch) && hitchInjected) {
            hitchMaxMm = std::max(hitchMaxMm, posErrMm);
            hitchRootMaxMm = std::max(hitchRootMaxMm, rootErrMm);
            hitchMaxDeg = std::max(hitchMaxDeg, rotErrDeg);
            if (hair.lastResetHistory()) ++hitchResets;
            ++hitchFrames;
        } else if (inWindow(frameTime, plan.distance)) {
            if (strandsVisible) {
                sawStrandsInDistance = true;
                if (sawCardsReturn) sawStrandsReturn = true;
            } else if (sawStrandsInDistance) {
                sawCardsReturn = true;
            }
            if (hair.lastResetHistory()) ++distanceResets;
            ++distanceFrames;
        } else if (inWindow(frameTime, plan.postReturnWalk)) {
            postWalkMaxMm = std::max(postWalkMaxMm, posErrMm);
            postWalkRootMaxMm = std::max(postWalkRootMaxMm, rootErrMm);
            ++postWalkFrames;
        }

        if (wantWalkSave) {
            renderer.save(runOpt.capture + "_walk_" + std::to_string(walkSaved) + ".png");
            ++walkSaved;
            nextWalkCapture += plan.captureInterval;
        } else if (wantTurnSave) {
            renderer.save(runOpt.capture + "_turn_" + std::to_string(turnSaved) + ".png");
            ++turnSaved;
            nextTurnCapture += plan.captureInterval;
        }
        ++frameIndex;
    }

    const double walkMeanMm = walkFrames ? walkSumMm / double(walkFrames) : 0.0;
    const double turnMeanDeg = turnFrames ? turnSumDeg / double(turnFrames) : 0.0;
    std::cout << "Hair sync (" << hz << " Hz, window-like frame times, no window): "
              << "walk(n=" << walkFrames << ", mean=" << walkMeanMm << " mm, max=" << walkMaxMm
              << " mm, rootMax=" << walkRootMaxMm << " mm), "
              << "turn(n=" << turnFrames << ", maxPos=" << turnMaxMm << " mm, rootMax=" << turnRootMaxMm
              << " mm, meanRot=" << turnMeanDeg << " deg, maxRot=" << turnMaxDeg << " deg), "
              << "hitch(n=" << hitchFrames << ", maxPos=" << hitchMaxMm << " mm, rootMax=" << hitchRootMaxMm
              << " mm, maxRot=" << hitchMaxDeg << " deg, resets=" << hitchResets << "), "
              << "distance(n=" << distanceFrames << ", cardsReturn=" << sawCardsReturn
              << ", strandsReturn=" << sawStrandsReturn << ", resets=" << distanceResets
              << ", neither=" << neitherFrames << ", both=" << bothFrames << "), "
              << "postWalk(n=" << postWalkFrames << ", maxPos=" << postWalkMaxMm
              << " mm, rootMax=" << postWalkRootMaxMm << " mm)\n";

    const bool failed =
        walkFrames < 10u || turnFrames < 10u || hitchFrames < 2u ||
        walkMaxMm > 0.5 || walkRootMaxMm > 0.5 ||
        turnMaxMm > 1.0 || turnRootMaxMm > 1.0 || turnMaxDeg > 1.5 ||
        hitchMaxMm > 1.0 || hitchRootMaxMm > 1.0 || hitchMaxDeg > 1.5 || hitchResets > 0u ||
        neitherFrames > 0u || bothFrames > 0u ||
        (hasDistancePhase && (distanceFrames < 10u || !sawCardsReturn || !sawStrandsReturn || distanceResets != 1u)) ||
        (hasPostWalkPhase && (postWalkFrames < 5u || postWalkMaxMm > 0.5 || postWalkRootMaxMm > 0.5));
    if (failed) {
        throw std::runtime_error(
            "Hair sync selftest failed at " + std::to_string(hz) + " Hz: "
            "walkMaxMm=" + std::to_string(walkMaxMm) +
            ", walkRootMaxMm=" + std::to_string(walkRootMaxMm) +
            ", turnMaxMm=" + std::to_string(turnMaxMm) +
            ", turnRootMaxMm=" + std::to_string(turnRootMaxMm) +
            ", turnMaxDeg=" + std::to_string(turnMaxDeg) +
            ", hitchMaxMm=" + std::to_string(hitchMaxMm) +
            ", hitchRootMaxMm=" + std::to_string(hitchRootMaxMm) +
            ", hitchMaxDeg=" + std::to_string(hitchMaxDeg) +
            ", hitchResets=" + std::to_string(hitchResets) +
            ", cardsReturn=" + std::to_string(sawCardsReturn) +
            ", strandsReturn=" + std::to_string(sawStrandsReturn) +
            ", distanceResets=" + std::to_string(distanceResets) +
            ", neitherFrames=" + std::to_string(neitherFrames) +
            ", bothFrames=" + std::to_string(bothFrames) +
            ", postWalkMaxMm=" + std::to_string(postWalkMaxMm) +
            ", postWalkRootMaxMm=" + std::to_string(postWalkRootMaxMm));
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
