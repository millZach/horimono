#pragma once
#include <tatara/sim.hpp>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

struct VkCommandBuffer_T;
using VkCommandBuffer = VkCommandBuffer_T*;

namespace tatara {
class Buffer;
class Gpu;

// Tunable parameters for the ADR 0014 hybrid XPBD + DFTL strand hair solver.
// Defaults match docs/adr/0014-simulated-strand-hair.md.
struct HairSimConfig {
    uint32_t substeps = 4;        // Substeps per 60 Hz tick (4 -> h = 1/240 s)
    float dampingZeta = 0.30f;    // Exponential damping ratio zeta
    float dragRate = 2.8f;        // Aerodynamic drag rate (s^-1) at airDensity = 1.225 kg/m^3
    float dftlDamping = 0.8f;     // DFTL velocity history factor s_d
    float accelCap = 90.f;        // Relative acceleration cap A (m/s^2)
    float velCap = 1.0f;          // Relative speed cap V (m/s)
    float contactMargin = 0.001f; // Capsule contact clearance margin (metres)
    float volumeEta = 0.90f;      // Sparse clump volume threshold fraction eta
    float volumeFreqHz = 6.0f;    // Sparse clump volume repulsion frequency (Hz)
    bool enableVolume = true;
};

// Deterministic CPU reference implementation of the ADR 0014 strand hair solver.
// Implements SimSolver for FixedStepDriver (runs in CI without a GPU).
class HairSimCpu final : public SimSolver {
public:
    explicit HairSimCpu(const GroomAsset& asset, HairSimConfig config = {});

    void reset(const SimPose& pose) override;
    void step(float dt, const SimPose& start, const SimPose& end, const WindField& wind) override;

    // Expand render strands and deform ray-query proxy vertices for a displayed frame
    // using displayAlpha in [0, 1] between the last two simulation ticks.
    void expand(float displayAlpha, uint32_t activeStrandCount = UINT32_MAX);
    void deformProxy(float displayAlpha);

    const GroomAsset& asset() const { return asset_; }
    const HairSimConfig& config() const { return config_; }
    void setConfig(HairSimConfig config) { config_ = config; }

    // Head-local simulation and display outputs (matching GPU buffer layouts).
    std::span<const glm::vec4> guidePositions() const { return currPos_; }         // xyz = head-local pos, w = invMass
    std::span<const glm::vec4> previousGuidePositions() const { return prevPos_; } // xyz = previous tick head-local pos
    std::span<const glm::vec4> guideVelocities() const { return vel_; }            // xyz = head-local vel
    std::span<const glm::vec4> guideFrames() const { return currFrames_; }         // Bishop frame quat (x, y, z, w)
    std::span<const glm::vec4> renderPositions() const { return renderPos_[renderSlot_]; }
    std::span<const glm::vec4> previousRenderPositions() const { return renderPos_[1u - renderSlot_]; }
    std::span<const Vertex> proxyVertices() const { return proxyVerts_; }
    std::span<const uint32_t> proxyIndices() const { return proxyIndices_; }
    uint32_t proxyOpaqueIndexCount() const { return proxyOpaqueIndexCount_; }
    uint32_t proxyMaskedIndexCount() const { return proxyMaskedIndexCount_; }
    std::span<const WorldCapsule> worldColliders() const { return worldCapsules_; }
    std::span<const uint32_t> guideFaults() const { return guideFaults_; }

    glm::mat4 headTransform() const { return displayHead_; }
    glm::mat4 previousHeadTransform() const { return prevDisplayHead_; }
    uint32_t totalFaultsDetected() const { return totalFaults_; }

    // Test helper: inject an invalid guide position to verify ADR 0013 bad-position recovery.
    void poisonGuidePoint(uint32_t pointIndex, glm::vec3 badPosition);

private:
    GroomAsset asset_;
    HairSimConfig config_;
    std::vector<float> guideTravelBound_; // Per-guide maximum physical displacement from rest (metres)
    std::vector<glm::vec4> pinnedEdgeTanL_;  // Precomputed rest tangent + LDL^T L_i (doubly-pinned guides)
    std::vector<glm::vec4> pinnedEdgeBInvD_; // Precomputed strain budget B_i, 1/D_i, avg omega
    std::vector<glm::vec4> prevPos_;
    std::vector<glm::vec4> currPos_;
    std::vector<glm::vec4> vel_;
    std::vector<glm::vec4> prevFrames_;
    std::vector<glm::vec4> currFrames_;
    std::vector<uint32_t> guideFaults_;
    std::vector<glm::vec4> renderPos_[2];
    uint32_t renderSlot_ = 0;
    std::vector<Vertex> proxyRestVerts_;
    std::vector<Vertex> proxyVerts_;
    std::vector<uint32_t> proxyIndices_;
    uint32_t proxyOpaqueIndexCount_ = 0;
    uint32_t proxyMaskedIndexCount_ = 0;
    std::vector<WorldCapsule> worldCapsules_;

    glm::mat4 prevTickHead_{1.f};
    glm::mat4 currTickHead_{1.f};
    glm::mat4 prevDisplayHead_{1.f};
    glm::mat4 displayHead_{1.f};
    bool initialized_ = false;
    bool resetRenderHistory_ = true;
    uint32_t prevActiveStrandCount_ = 0;
    uint32_t totalFaults_ = 0;
};

// Production GPU compute hair solver (strandSolveCS + strandExpandCS + proxyDeformCS).
// Implements SimSolver: reset()/step() prepare tick data on CPU; the caller records
// GPU compute work onto the frame command buffer via recordSolve() and recordDisplay().
class HairSimGpu final : public SimSolver {
public:
    HairSimGpu(Gpu& gpu, const GroomAsset& asset, HairSimConfig config = {});
    ~HairSimGpu() override;
    HairSimGpu(const HairSimGpu&) = delete;
    HairSimGpu& operator=(const HairSimGpu&) = delete;

    // SimSolver entry points (driven by FixedStepDriver::stepTick() or advance()).
    void reset(const SimPose& pose) override;
    void step(float dt, const SimPose& start, const SimPose& end, const WindField& wind) override;

    // Record any queued reset and/or 60 Hz guide simulation ticks (strandSolveCS) onto cmd.
    // Call once per frame after FixedStepDriver updates, before recordDisplay().
    void recordSolve(VkCommandBuffer cmd);

    // Record follower expansion (strandExpandCS) and ray-query proxy deform (proxyDeformCS)
    // onto cmd for the displayed frame using displayAlpha in [0, 1].
    // Must be called once every displayed frame (including zero-tick frames) before hair draw and BLAS refit.
    void recordDisplay(VkCommandBuffer cmd, float displayAlpha, uint32_t activeStrandCount = UINT32_MAX);

    // Separate display passes (e.g. for independent GPU timestamping of expand vs proxy deform).
    void recordExpand(VkCommandBuffer cmd, float displayAlpha, uint32_t activeStrandCount = UINT32_MAX);
    void recordProxyDeform(VkCommandBuffer cmd, float displayAlpha);

    // Output buffers read by the hair renderer and ray-query BLAS refit after recordDisplay().
    const Buffer& guidePositions() const;          // float4[guidePointCount]: xyz = head-local pos, w = invMass
    const Buffer& previousGuidePositions() const;  // float4[guidePointCount]: previous tick head-local pos
    const Buffer& guideVelocities() const;         // float4[guidePointCount]: xyz = head-local vel
    const Buffer& guideFrames() const;             // float4[guidePointCount]: Bishop frame quat (x, y, z, w)
    const Buffer& renderStrands() const;           // GroomRenderStrand[strandCount] (64 B each)
    const Buffer& renderPositions() const;         // float4[renderPointCount]: xyz = head-local pos, w = physical radius (m)
    const Buffer& previousRenderPositions() const; // float4[renderPointCount]: previous displayed frame (head-local)
    const Buffer& proxyVertices() const;           // Vertex[proxyVertexCount] (64 B each, BLAS-refit ready, head-local)
    const Buffer& proxyIndices() const;            // uint32[proxyOpaqueIndexCount + proxyMaskedIndexCount] (BLAS-refit ready)
    const Buffer& guideFaults() const;             // uint32[guideCount]: per-guide fault flag cleared on next solve tick

    uint32_t guideCount() const;
    uint32_t guidePointCount() const;
    uint32_t strandCount() const;
    uint32_t renderPointCount() const;
    uint32_t pointsPerStrand() const;
    uint32_t proxyVertexCount() const;
    uint32_t proxyOpaqueVertexCount() const;
    uint32_t proxyMaskedVertexCount() const;
    uint32_t proxyOpaqueIndexCount() const;
    uint32_t proxyMaskedIndexCount() const;

    glm::mat4 headTransform() const;
    glm::mat4 previousHeadTransform() const;
    // Head transform that the upcoming recordExpand/recordDisplay call will produce for displayAlpha.
    glm::mat4 nextHeadTransform(float displayAlpha) const;

    const HairSimConfig& config() const;
    void setConfig(HairSimConfig config);

    // Suspend/resume solver bookkeeping while strand hair is hidden (ADR 0014 LOD reactivation):
    // while suspended, step() drops queued ticks and retains only the latest pose; on resume,
    // the solver resets cleanly to the latest pose (or next step's pose) with zero stale motion.
    void setSuspended(bool suspended);
    bool waitingForResetPose() const;
    size_t pendingTickCount() const;
    uint32_t lastSubmittedSolveTicks() const;

    // Test helper: overwrite one guide point on the GPU with an invalid position to verify ADR 0013 recovery.
    void recordPoisonGuidePoint(VkCommandBuffer cmd, uint32_t pointIndex, glm::vec3 badPosition);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Advance a hair solver when no outer character clock (Scene::simSteps) drives the rig:
// fixed captures run exactly one tick per frame (alpha = 1) for deterministic outputs;
// live windows advance by dt through FixedStepDriver::advance so simulated time tracks wall time at any FPS.
struct HairClockResult {
    float displayAlpha = 1.f;
    bool resetOccurred = false;
};
// Advance a hair solver from a character's outer fixed-step tick stream (Scene::simSteps):
// converts each tick's skinning palette back to rig-local modelJoints via bindMatrices,
// steps FixedStepDriver::stepTick() once per tick, and returns displayAlpha + reset flag.
HairClockResult stepClockedHair(FixedStepDriver& driver, const SimulationStepStream& stream,
                                std::span<const glm::mat4> bindMatrices,
                                const SimPose& displayPose, bool visible, bool waitingForResetPose,
                                const WindField& wind, SimSolver& solver,
                                std::vector<glm::mat4>& tickModelJoints);
HairClockResult stepUnclockedHair(FixedStepDriver& driver, float dt, bool fixedCapture,
                                  const SimPose& pose, const WindField& wind, SimSolver& solver);
} // namespace tatara
