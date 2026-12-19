#include <tatara/application.hpp>
#include <tatara/sim.hpp>
#include "hair_sim.hpp"
#include "renderer.hpp"
#include "flight.hpp"
#include <SDL3/SDL.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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

        const SimPose displayPose{root, skin, modelJoints_, 0u, seconds};
        if (scene.simSteps.active) {
            cfg.displayAlpha = scene.simSteps.displayAlpha;
            const bool becomingVisible = cfg.visible && !wasVisible_;
            if (becomingVisible) {
                cfg.resetHistory = true;
                renderer_.setHairConfig(cfg);
            } else if (!cfg.visible && wasVisible_) {
                renderer_.setHairConfig(cfg);
            }
            const auto clk = stepClockedHair(driver_, scene.simSteps, binding_.bindMatrices,
                                             displayPose, cfg.visible, sim_->waitingForResetPose(),
                                             wind_, *sim_, tickModelJoints_);
            if (clk.resetOccurred) cfg.resetHistory = true;
            cfg.displayAlpha = clk.displayAlpha;
        } else if (cfg.visible) {
            if (!wasVisible_) {
                cfg.resetHistory = true;
                renderer_.setHairConfig(cfg);
                driver_.requestReset();
            }
            const auto clk = stepUnclockedHair(driver_, dt, fixedCapture, displayPose, wind_, *sim_);
            if (clk.resetOccurred) cfg.resetHistory = true;
            cfg.displayAlpha = clk.displayAlpha;
        }
        wasVisible_ = cfg.visible;
        lastResetHistory_ = cfg.resetHistory;
        renderer_.setHairConfig(cfg);
    }

    glm::mat4 drawnHeadTransform() const { return sim_->headTransform(); }
    glm::mat4 previousDrawnHeadTransform() const { return sim_->previousHeadTransform(); }
    glm::mat4 bodyHeadTransform(const Scene& scene) const {
        const glm::mat4 root = scene.objects[binding_.firstObject].transform;
        const glm::mat4 skin = scene.joints[binding_.firstJoint + rootJoint_];
        return root * (skin * binding_.bindMatrices[rootJoint_]);
    }
    bool visible() const { return wasVisible_; }
    uint32_t fallbackObjectIndex() const { return fallbackObject_; }
    bool lastResetHistory() const { return lastResetHistory_; }
    bool hasProbeStrand() const { return hasProbeStrand_; }

    // Read back one always-active strand root from the GPU render-position buffer to confirm the buffer
    // holds a sane value for the drawn frame. Requires renderer.draw() to have completed on the GPU.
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

void testHairSync(const Options& options, Scene& scene, const SyncCheckPlan& plan, Validation& validation) {
    if (!scene.strandHair) {
        throw std::runtime_error("hair-sync selftest requires a scene with strandHair attached (--strand-hair)");
    }
    if (!plan.inputAt || plan.endSeconds <= 0.f || plan.windows.empty()) {
        throw std::runtime_error("hair-sync selftest requires a SyncCheckPlan with inputAt, endSeconds, and windows");
    }
    const float hz = plan.hz > 0.f ? plan.hz : 90.f;
    const float baseDt = 1.f / hz;
    Options runOpt = options;
    runOpt.width = options.width ? options.width : 960u;
    runOpt.height = options.height ? options.height : 540u;

    Gpu gpu;
    gpu.open(nullptr, runOpt.validate, validation);
    Renderer renderer(gpu, scene, runOpt);
    SceneHairController hair(gpu, renderer, scene);
    Navigation navigation{scene.camera(0)};

    const uint32_t fallbackObj = hair.fallbackObjectIndex();
    if (fallbackObj == UINT32_MAX) {
        std::cout << "Hair sync note: groom has no fallback mesh; skipping fallback/strand exclusivity check\n";
        if (plan.requireFallbackCheck) {
            throw std::runtime_error("Hair sync selftest requires a groom with a fallback mesh");
        }
    }
    Buffer probeStaging;
    if (hair.hasProbeStrand()) {
        probeStaging.create(gpu, sizeof(glm::vec4), VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
    } else {
        std::cout << "Hair sync note: groom has no render strands; skipping GPU root buffer probe\n";
        if (plan.requireRootProbe) {
            throw std::runtime_error("Hair sync selftest requires a groom with render strands for root buffer probe");
        }
    }

    struct WindowStats {
        uint32_t visibleFrames{};
        uint32_t hiddenFrames{};
        uint32_t resets{};
        uint32_t nonFiniteFrames{};
        double maxPosMm{};
        double sumPosMm{};
        double maxPrevPosMm{};
        double maxRootProbeMm{};
        double maxRotDeg{};
        double sumRotDeg{};
        bool sawVisible{};
        bool sawHiddenAfterVisible{};
        bool sawVisibleAfterHidden{};
        bool hasMotionStart{};
        glm::vec3 startPos{};
        glm::vec3 endPos{};
        glm::quat lastRot{1.f, 0.f, 0.f, 0.f};
        double accumTurnDeg{};
    };
    std::vector<WindowStats> stats(plan.windows.size());
    std::vector<uint32_t> capSaved(plan.captures.size(), 0u);
    std::vector<float> capNext(plan.captures.size(), 0.f);
    for (size_t i = 0; i < plan.captures.size(); ++i) capNext[i] = plan.captures[i].startSeconds;

    uint32_t neitherFrames = 0u, bothFrames = 0u, visDisagreeFrames = 0u, probeFailFrames = 0u, nonFiniteFrames = 0u;
    bool hitchInjected = false;
    bool prevFrameHadStrands = false;
    glm::mat4 prevBodyHead{1.f};
    float seconds = 0.f;
    uint32_t frameIndex = 0u;

    auto isFiniteMat4 = [](const glm::mat4& m) {
        for (int c = 0; c < 4; ++c)
            for (int r = 0; r < 4; ++r)
                if (!std::isfinite(m[c][r])) return false;
        return true;
    };

    while (seconds < plan.endSeconds) {
        float dt = baseDt;
        if (!hitchInjected && plan.hitchAtSeconds >= 0.f && seconds >= plan.hitchAtSeconds) {
            dt = plan.hitchDt;
            hitchInjected = true;
        }
        const float frameTime = seconds;
        seconds += dt;

        const Input input = plan.inputAt(frameTime, dt, frameIndex);

        size_t saveCaptureIdx = plan.captures.size();
        if (!runOpt.capture.empty()) {
            for (size_t ci = 0; ci < plan.captures.size(); ++ci) {
                const auto& c = plan.captures[ci];
                if (c.endSeconds > c.startSeconds && capSaved[ci] < c.maxFrames &&
                    seconds >= capNext[ci] && seconds < c.endSeconds) {
                    saveCaptureIdx = ci;
                    break;
                }
            }
        }
        const bool wantSave = saveCaptureIdx < plan.captures.size();

        auto camera = navigation.advance(scene, input, dt, seconds, false, renderer.settings.hours);
        hair.update(scene, camera, dt, seconds, false);
        renderer.draw(camera, nullptr, wantSave, dt);
        validation.check();

        bool rendererDrewHair = false;
        for (const auto& p : renderer.timing.passes) {
            if (p.name == "Hair TAA") {
                rendererDrewHair = true;
                break;
            }
        }
        const bool controllerVisible = hair.visible();
        if (controllerVisible != rendererDrewHair) ++visDisagreeFrames;
        const bool strandsVisible = controllerVisible && rendererDrewHair;
        if (fallbackObj != UINT32_MAX) {
            const bool fallbackVisible = !scene.objects.at(fallbackObj).hidden;
            if (!strandsVisible && !fallbackVisible) ++neitherFrames;
            if (strandsVisible && fallbackVisible) ++bothFrames;
        }

        const glm::mat4 bodyHead = hair.bodyHeadTransform(scene);
        const glm::vec3 bodyPos = glm::vec3(bodyHead[3]);
        const glm::quat bodyRot = extractRotationMatrix(bodyHead);

        double posErrMm = 0.0, prevPosErrMm = 0.0, rotErrDeg = 0.0, rootErrMm = 0.0;
        bool frameNonFinite = !isFiniteMat4(bodyHead);
        const bool checkPrevHead = strandsVisible && prevFrameHadStrands && !hair.lastResetHistory();
        if (strandsVisible) {
            const glm::mat4 hairHead = hair.drawnHeadTransform();
            if (!isFiniteMat4(hairHead)) frameNonFinite = true;
            posErrMm = static_cast<double>(glm::length(glm::vec3(hairHead[3]) - bodyPos)) * 1000.0;
            const glm::quat qHair = extractRotationMatrix(hairHead);
            const double rawDot = static_cast<double>(glm::dot(qHair, bodyRot));
            if (!std::isfinite(posErrMm) || !std::isfinite(rawDot)) frameNonFinite = true;
            const double dotQ = std::clamp(std::abs(rawDot), 0.0, 1.0);
            rotErrDeg = glm::degrees(2.0 * std::acos(dotQ));
            if (!std::isfinite(rotErrDeg)) frameNonFinite = true;
            if (checkPrevHead) {
                const glm::mat4 hairPrevHead = hair.previousDrawnHeadTransform();
                if (!isFiniteMat4(hairPrevHead)) frameNonFinite = true;
                prevPosErrMm = static_cast<double>(glm::length(glm::vec3(hairPrevHead[3]) - glm::vec3(prevBodyHead[3]))) * 1000.0;
                if (!std::isfinite(prevPosErrMm)) frameNonFinite = true;
            }
            if (hair.hasProbeStrand()) {
                if (!hair.readProbeStrandRootErrorMm(gpu, probeStaging, scene, rootErrMm)) {
                    ++probeFailFrames;
                    frameNonFinite = true;
                } else if (!std::isfinite(rootErrMm)) {
                    frameNonFinite = true;
                }
            }
        }
        if (frameNonFinite) ++nonFiniteFrames;

        for (size_t wi = 0; wi < plan.windows.size(); ++wi) {
            const auto& w = plan.windows[wi];
            if (!(w.endSeconds > w.startSeconds && frameTime >= w.startSeconds && frameTime < w.endSeconds)) continue;
            auto& st = stats[wi];
            if (!st.hasMotionStart) {
                st.startPos = st.endPos = bodyPos;
                st.lastRot = bodyRot;
                st.hasMotionStart = true;
            } else {
                st.endPos = bodyPos;
                const double stepDot = std::clamp(std::abs(static_cast<double>(glm::dot(st.lastRot, bodyRot))), 0.0, 1.0);
                st.accumTurnDeg += glm::degrees(2.0 * std::acos(stepDot));
                st.lastRot = bodyRot;
            }
            if (hair.lastResetHistory()) ++st.resets;
            if (frameNonFinite) ++st.nonFiniteFrames;
            if (strandsVisible) {
                ++st.visibleFrames;
                if (std::isfinite(posErrMm)) {
                    st.maxPosMm = std::max(st.maxPosMm, posErrMm);
                    st.sumPosMm += posErrMm;
                }
                if (checkPrevHead && std::isfinite(prevPosErrMm)) st.maxPrevPosMm = std::max(st.maxPrevPosMm, prevPosErrMm);
                if (std::isfinite(rootErrMm)) st.maxRootProbeMm = std::max(st.maxRootProbeMm, rootErrMm);
                if (std::isfinite(rotErrDeg)) {
                    st.maxRotDeg = std::max(st.maxRotDeg, rotErrDeg);
                    st.sumRotDeg += rotErrDeg;
                }
                st.sawVisible = true;
                if (st.sawHiddenAfterVisible) st.sawVisibleAfterHidden = true;
            } else {
                ++st.hiddenFrames;
                if (st.sawVisible) st.sawHiddenAfterVisible = true;
            }
        }

        prevFrameHadStrands = strandsVisible;
        prevBodyHead = bodyHead;

        if (wantSave) {
            const auto& c = plan.captures[saveCaptureIdx];
            renderer.save(runOpt.capture + c.suffix + std::to_string(capSaved[saveCaptureIdx]) + ".png");
            ++capSaved[saveCaptureIdx];
            capNext[saveCaptureIdx] += c.intervalSeconds;
        }
        ++frameIndex;
    }

    std::cout << "Hair sync (" << hz << " Hz, window-like frame times, no window):";
    std::string failure;
    auto addFail = [&](const std::string& msg) {
        if (!failure.empty()) failure += "; ";
        failure += msg;
    };
    if (neitherFrames > 0u || bothFrames > 0u) {
        addFail("exclusivity(neither=" + std::to_string(neitherFrames) + ", both=" + std::to_string(bothFrames) + ")");
    }
    if (visDisagreeFrames > 0u) {
        addFail("visibilityDisagree=" + std::to_string(visDisagreeFrames));
    }
    if (probeFailFrames > 0u) {
        addFail("probeReadFail=" + std::to_string(probeFailFrames));
    }
    if (nonFiniteFrames > 0u) {
        addFail("nonFiniteFrames=" + std::to_string(nonFiniteFrames));
    }
    for (size_t wi = 0; wi < plan.windows.size(); ++wi) {
        const auto& w = plan.windows[wi];
        const auto& st = stats[wi];
        const double meanPos = st.visibleFrames ? st.sumPosMm / double(st.visibleFrames) : 0.0;
        const double travelM = st.hasMotionStart ? static_cast<double>(glm::length(st.endPos - st.startPos)) : 0.0;
        std::cout << " " << w.name << "(vis=" << st.visibleFrames << ", hid=" << st.hiddenFrames
                  << ", meanPos=" << meanPos << " mm, maxPos=" << st.maxPosMm << " mm, prevMax=" << st.maxPrevPosMm
                  << " mm, rootMax=" << st.maxRootProbeMm << " mm, maxRot=" << st.maxRotDeg << " deg, resets="
                  << st.resets << ", travel=" << travelM << " m, turn=" << st.accumTurnDeg << " deg";
        if (w.requireHiddenAndReturn) {
            std::cout << ", hiddenReturn=" << st.sawHiddenAfterVisible << ", visReturn=" << st.sawVisibleAfterHidden;
        }
        if (st.nonFiniteFrames > 0u) {
            std::cout << ", nonFinite=" << st.nonFiniteFrames;
        }
        std::cout << ")";

        const bool winFail =
            st.nonFiniteFrames > 0u ||
            st.visibleFrames < w.minVisibleFrames ||
            (w.requireAllVisible && st.hiddenFrames > 0u) ||
            (w.requireHiddenAndReturn && (!st.sawHiddenAfterVisible || !st.sawVisibleAfterHidden)) ||
            (w.expectedResets >= 0 && static_cast<int>(st.resets) != w.expectedResets) ||
            (w.maxPosMm > 0.0 && st.maxPosMm > w.maxPosMm) ||
            (w.maxPrevPosMm > 0.0 && st.maxPrevPosMm > w.maxPrevPosMm) ||
            (w.maxRootProbeMm > 0.0 && st.maxRootProbeMm > w.maxRootProbeMm) ||
            (w.maxRotDeg > 0.0 && st.maxRotDeg > w.maxRotDeg) ||
            (w.minTravelMeters > 0.0 && travelM < w.minTravelMeters) ||
            (w.minTurnDegrees > 0.0 && st.accumTurnDeg < w.minTurnDegrees);
        if (winFail) {
            addFail(w.name + "(vis=" + std::to_string(st.visibleFrames) +
                    ", hid=" + std::to_string(st.hiddenFrames) +
                    ", nonFinite=" + std::to_string(st.nonFiniteFrames) +
                    ", maxPosMm=" + std::to_string(st.maxPosMm) +
                    ", maxPrevPosMm=" + std::to_string(st.maxPrevPosMm) +
                    ", maxRootProbeMm=" + std::to_string(st.maxRootProbeMm) +
                    ", maxRotDeg=" + std::to_string(st.maxRotDeg) +
                    ", resets=" + std::to_string(st.resets) +
                    ", travelM=" + std::to_string(travelM) +
                    ", turnDeg=" + std::to_string(st.accumTurnDeg) +
                    ", hidRet=" + std::to_string(st.sawHiddenAfterVisible) +
                    ", visRet=" + std::to_string(st.sawVisibleAfterHidden) + ")");
        }
    }
    std::cout << " [exclusivity: neither=" << neitherFrames << ", both=" << bothFrames
              << ", disagree=" << visDisagreeFrames << ", probeFail=" << probeFailFrames
              << ", nonFinite=" << nonFiniteFrames << "]\n";

    if (!failure.empty()) {
        throw std::runtime_error("Hair sync selftest failed at " + std::to_string(hz) + " Hz: " + failure);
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
        if (hair) hair->update(scene, camera, fixedDt, seconds, true);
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
    if (auto* hr = renderer.hairRenderer()) {
        const auto ext = hr->allocatedCropExtent();
        std::cout << "Hair targets: allocs=" << hr->targetAllocationCount()
                  << " extent=" << ext.x << 'x' << ext.y
                  << " vram_mib=" << std::fixed << std::setprecision(2)
                  << (static_cast<double>(hr->targetVramBytes()) / (1024.0 * 1024.0)) << '\n';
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
    if (options.capture.empty() && options.captureSequence.empty()) desktop(options, scene, validation);
    else capture(options, scene, validation);
    validation.check();
    if (options.testWindow) std::cout << "Window self-test passed" << std::endl;
}

void runHairSyncCheck(const Options& options, Scene scene, const SyncCheckPlan& plan) {
    Validation validation;
    struct Shutdown {
        ~Shutdown() { SDL_Quit(); }
    } shutdown;
    testHairSync(options, scene, plan, validation);
    validation.check();
}
} // namespace tatara
