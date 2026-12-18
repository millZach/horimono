#pragma once
#include "buffer.hpp"
#include "gpu.hpp"
#include <tatara/scene.hpp>
#include <tatara/sim.hpp>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace tatara {

// Tuning and LOD controls for the prefactored global PD + one-sided extension-limited cloth solver (ADR 0015).
struct ClothSimConfig {
    uint32_t substeps = 4;               // 4 close/follow, 3 mid-LOD, 2 far-LOD
    uint32_t extensionLimitSweeps = 2;   // One-sided extension-only colored sweeps per substep
    float extensionLimit = 0.015f;       // One-sided warp/weft extension limit (+1.5% under +2% ceiling)
    float minAreaRatio = 0.55f;          // Material-frame area ratio floor (guards against >50% area loss / turnover)
    float gravity = 9.81f;               // Downward gravitational acceleration (m/s^2, along -Y)
    float damping = 1.6f;                // Active exponential velocity damping (1/s)
    float quietDamping = 6.0f;           // Stationary settling damping (1/s, ramps after 0.10 s quiet inputs)
    float strainDamping = 0.05f;         // Dimensionless XPBD Rayleigh damping on extension limiter
    float hingeDamping = 0.08f;          // Dimensionless XPBD Rayleigh damping on dihedral hinges
    float windDragNormal = 0.35f;        // Normal aerodynamic pressure coefficient C_n (calibrated for pleated cylinders)
    float windDragTangent = 0.05f;       // Tangential skin-friction drag coefficient C_t
    float arealDensity = 0.26f;          // Nominal fabric areal density (kg/m^2) for wind drag
    float maxSpeed = 12.0f;              // Per-particle velocity cap (m/s)
    float collisionMargin = 0.0005f;     // Extra body capsule clearance beyond particle.thickness (m)
    float clothFriction = 0.20f;         // Tangential friction on one-way inter-layer proxy contacts
    bool enableGlobalMembrane = true;    // Prefactored 3-level BFS-separator block-elimination global PD membrane solve
    bool sweptCollision = true;          // Swept tapered-capsule conservative advancement; false = discrete
    bool preStrainCollide = true;        // Run swept collision before global membrane so fast limbs move cloth smoothly
    bool enableLayering = true;          // One-way ClothProxyContact inside-out separation (L0 -> L1 -> L2)
};

// Exact constraint evaluations exposed for unit testing (finite-difference & rigid-invariance checks).
struct ClothStrainEval {
    float warpC{};
    float weftC{};
    float shearC{};
    glm::vec3 warpGrad[3]{};
    glm::vec3 weftGrad[3]{};
    glm::vec3 shearGrad[3]{};
};

struct ClothHingeEval {
    bool valid{};
    float phi{};
    float C{};
    glm::vec3 grad[4]{}; // a, b, c, d
};

ClothStrainEval evaluateClothStrain(const ClothTriangle& tri, glm::vec3 p0, glm::vec3 p1, glm::vec3 p2);
ClothHingeEval evaluateClothHinge(const ClothHinge& hinge, glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d);
glm::mat3 clothTriangleFrame(glm::vec3 x0, glm::vec3 x1, glm::vec3 x2);
glm::mat3 clothHemEdgeFrame(glm::vec3 x0, glm::vec3 x1, glm::vec3 x2, uint32_t localEdge);

// Maps one ClothAsset::renderRanges[i] slice into the caller's render vertex and previous-position buffers.
// For binding vertex localV in [range.firstRenderVertex, range.firstRenderVertex + range.renderVertexCount):
//   vertices index          = vertexOffset  + (localV - range.firstRenderVertex)
//   previousPositions index = prevPosOffset + (localV - range.firstRenderVertex)
// In Tatara's World (engine/src/world.cpp), for mesh range `part`:
//   vertexOffset  = part.firstVertex + range.firstRenderVertex
//   prevPosOffset = (part.firstVertex - part.staticBefore) + range.firstRenderVertex
struct ClothRangeTarget {
    uint32_t vertexOffset{};
    uint32_t prevPosOffset{};
};

// CPU render-transfer destination (object-local space, matching World::vertices & World::previousPositions).
struct ClothCpuTransferTarget {
    std::span<Vertex> vertices;
    std::span<glm::vec4> previousPositions;
    std::span<const ClothRangeTarget> ranges; // Empty = identity (renderVertex indexes both buffers directly)
    glm::mat4 displayRoot{1.f};               // Object-to-world transform for this displayed frame
    float alpha = 1.f;                        // Interpolation fraction in [0, 1] between prevTick and currTick
    bool historyValid = true;                 // False on first frame or teleport (sets previousPositions = current)
};

// GPU render-transfer destination (external device buffers owned by World or a standalone harness).
struct ClothGpuTransferTarget {
    VkBuffer vertices{};
    VkDeviceSize verticesBytes{};
    VkBuffer previousPositions{};
    VkDeviceSize previousPositionsBytes{};
    std::span<const ClothRangeTarget> ranges; // Empty = identity
    glm::mat4 displayRoot{1.f};
    float alpha = 1.f;
    bool historyValid = true;
};

// Optional GPU timestamp query slots for per-stage profiling (zero overhead when pool == VK_NULL_HANDLE).
// Stage mode (dispatchLabels == nullptr): requires at least `2 + substeps * 9 + 3` queries (41 for 4 substeps).
// Per-dispatch mode (dispatchLabels != nullptr): writes 1 start timestamp + 1 after every dispatch/fill.
struct ClothGpuTimers {
    VkQueryPool pool{};
    uint32_t firstQuery{};
    uint64_t* writtenMask{}; // Optional bitmask updated for each vkCmdWriteTimestamp2 slot written (< 64)
    std::vector<std::string>* dispatchLabels{}; // Optional per-dispatch label trace
    uint32_t* nextQuery{}; // Cursor (relative to firstQuery) used when dispatchLabels != nullptr
};

struct ClothGpuPdLevelStats {
    uint32_t numBlocks{};
    uint32_t fwdRows{};
    uint32_t retainedRows{};
    uint32_t maxNb{};
    uint32_t maxNn{};
    uint64_t sumNb2{};
    uint64_t sumNbNn{};
    uint64_t qFloats{};
    uint64_t tFloats{};
};

struct ClothGpuPassIo {
    std::string name;
    uint32_t dispatches{};
    uint32_t barriers{};
    uint32_t fills{};
    uint64_t readBytes{};
    uint64_t writeBytes{};
};

struct ClothGpuProfileStats {
    uint32_t particleCount{};
    uint32_t freeCount{};
    uint32_t triangleCount{};
    uint32_t hingeCount{};
    uint32_t proxyCount{};
    uint32_t layer1Count{};
    uint32_t layer2Count{};
    uint32_t capsuleCount{};
    uint32_t bindingCount{};
    uint32_t renderTriCount{};
    uint32_t triColors{};
    uint32_t triSplitColor{};
    uint32_t triFusedGroups{};
    uint32_t hingeColors{};
    uint32_t hingeSplitColor{};
    uint32_t hingeFusedGroups{};
    size_t pdMetaBytes{};
    size_t pdCoeffBytes{};
    size_t fusedDataBytes{};
    size_t totalGpuBytes{};
    uint32_t totalDispatches{};
    uint32_t totalBarriers{};
    uint32_t totalBufferFills{};
    uint32_t totalBufferCopies{};
    uint64_t hostUploadBytes{};
    uint64_t totalReadBytes{};
    uint64_t totalWriteBytes{};
    uint64_t uniqueSubstepFootprintBytes{};
    std::vector<ClothGpuPdLevelStats> pdLevels;
    std::vector<ClothGpuPassIo> passes;
};

struct ClothFaultStats {
    uint32_t faultCount{};
    bool faultPending{};
};

// Deterministic CPU reference cloth solver (ADR 0015). Runs in CI with no GPU.
class ClothCpuSolver final : public SimSolver {
public:
    explicit ClothCpuSolver(const ClothAsset& asset,
                            std::span<const uint32_t> renderTriangles = {},
                            ClothSimConfig config = {});

    void reset(const SimPose& pose) override;
    void step(float dt, const SimPose& start, const SimPose& end, const WindField& wind) override;

    // Transfer interpolated simulation state into object-local render vertices & previousPositions.
    // Call once per displayed frame (including zero-tick frames).
    void transfer(const ClothCpuTransferTarget& target);

    void setConfig(const ClothSimConfig& config) { config_ = config; }
    const ClothSimConfig& config() const { return config_; }
    const ClothAsset& asset() const { return asset_; }

    std::span<const glm::vec3> positions() const { return posCurr_; }
    std::span<const glm::vec3> previousTickPositions() const { return posPrevTick_; }
    std::span<const glm::vec3> velocities() const { return vel_; }
    std::span<const glm::vec3> skinnedPositions() const { return skinnedEnd_; }
    std::span<const WorldCapsule> worldCapsules() const { return worldCapsules_; }
    ClothFaultStats faultStats() const { return {faultCount_, faultPending_}; }

    // Test hook: inject an invalid (NaN/Inf/runaway) position into one particle to verify the bad-position rule.
    void poisonParticle(uint32_t index, glm::vec3 badPosition);

private:
    void buildTopology(std::span<const uint32_t> renderTriangles);
    void ensureGlobalFactor(float h);
    void solveGlobalMembrane();
    void solveExtensionLimitSweep(float h);
    void solveHingeSweep(float h);
    void evaluateSkinnedPose(const SimPose& pose, std::vector<glm::vec3>& outPos,
                             std::vector<glm::vec3>* outNormal) const;
    glm::vec3 simVertexNormal(uint32_t v, std::span<const glm::vec3> pos) const;
    void solveCollideParticle(uint32_t i, float tau0, float tau1, float h);
    void solveLayerProxies(uint32_t layer);
    float particleTravelBound(uint32_t i) const;
    void sampleRegionWind(const SimPose& pose, const WindField& wind);

    ClothAsset asset_;
    ClothSimConfig config_;

    // Precomputed topology for adjacency walks, Bærentzen-Aanæs pseudonormals, and CSR render normals/tangents.
    std::vector<glm::uvec4> triNeighbors_;     // [i0-i1, i1-i2, i2-i0, layer]
    std::vector<glm::uvec2> vertTriSpan_;      // [first, count] into vertIncidentTris_
    std::vector<uint32_t> vertIncidentTris_;
    std::vector<uint32_t> bindingRangeIdx_;    // Owning ClothSubmeshRange index, or UINT32_MAX if out-of-range
    std::vector<uint32_t> renderTriangles_;
    std::vector<glm::uvec2> renderVertTriSpan_;
    std::vector<uint32_t> renderVertTris_;
    uint32_t renderVertCount_{};

    // Prefactored 3-level BFS-separator block-elimination global PD factor (FP32 packed from FP64 Cholesky, shared layout with GPU).
    std::vector<uint32_t> pdMeta_;
    std::vector<float> pdCoeff_;
    std::vector<glm::vec3> pdTriForce_; // 2 * triangleCount (e1, e2)
    std::vector<glm::vec3> pdWorkA_;
    std::vector<glm::vec3> pdWorkB_;
    std::vector<glm::vec3> pdOut_;
    float pdBuiltH_{};

    // Sorted proxy contacts & per-particle spans grouped by layer.
    std::vector<ClothProxyContact> sortedProxies_;
    std::vector<uint32_t> activeProxyTri_;
    std::vector<glm::uvec2> particleProxySpan_;
    std::vector<uint32_t> layerProxyParticles_[3]; // Layers 0, 1, 2 (layer 0 normally empty)

    // Regional wind centroids in bind space (up to 4 garment regions).
    glm::vec3 regionCentroid_[4]{};
    bool regionActive_[4]{};
    WindSample regionWind_[4]{};

    // Simulation state (world space).
    std::vector<glm::vec3> posCurr_;
    std::vector<glm::vec3> posPred_;
    std::vector<glm::vec3> posPrevTick_;
    std::vector<glm::vec3> vel_;
    std::vector<glm::vec3> skinnedStart_;
    std::vector<glm::vec3> skinnedEnd_;
    std::vector<glm::vec3> skinnedNormal_;
    std::vector<WorldCapsule> worldCapsules_;

    float quietSec_ = 0.f;
    bool initialized_ = false;
    bool faultPending_ = false;
    bool historyResetPending_ = true;
    uint32_t faultCount_ = 0;
};

// Production GPU compute cloth solver (Vulkan 1.3, engine/shaders/cloth_sim.hlsl).
// Does not modify Renderer or FrameGraph; caller records solve & transfer into its own command buffer.
class ClothGpuSolver {
public:
    ClothGpuSolver(Gpu& gpu, const ClothAsset& asset,
                   std::span<const uint32_t> renderTriangles = {},
                   ClothSimConfig config = {});
    ~ClothGpuSolver();
    ClothGpuSolver(const ClothGpuSolver&) = delete;
    ClothGpuSolver& operator=(const ClothGpuSolver&) = delete;

    void setConfig(const ClothSimConfig& config) { config_ = config; }
    const ClothSimConfig& config() const { return config_; }
    const ClothAsset& asset() const { return asset_; }

    // Upload pose & snap all GPU cloth particles to the posed rest state (zero velocity, reset motion history).
    void recordReset(VkCommandBuffer cmd, const SimPose& pose);

    // Prepare host-visible uniform/capsule/joint uploads for one fixed simulation tick.
    // Call before recordStep() on the same frame; wait for prior submission before overwriting host buffers.
    void prepareTick(float dt, const SimPose& start, const SimPose& end, const WindField& wind);

    // Record the 4x1 full colored GS XPBD simulation tick onto `cmd`.
    void recordStep(VkCommandBuffer cmd, const ClothGpuTimers* timers = nullptr);

    // Record paired-thickness + rolled-hem render transfer and smooth normal/tangent rebuild onto `cmd`.
    // Call once per displayed frame (including zero-tick frames) before rasterization and BLAS refit.
    void recordTransfer(VkCommandBuffer cmd, const ClothGpuTransferTarget& target,
                        const ClothGpuTimers* timers = nullptr);

    // Test/diagnostic helpers: read back current GPU particle positions or inject a bad particle position.
    void recordReadbackPositions(VkCommandBuffer cmd, const Buffer& dstBuffer) const;
    void recordPoisonParticle(VkCommandBuffer cmd, uint32_t index, glm::vec3 badPosition);
    void recordReadbackFaultState(VkCommandBuffer cmd, const Buffer& dstUint4Buffer) const;

    // Total device-local + upload GPU memory owned by this solver instance (bytes).
    size_t gpuMemoryBytes() const { return totalGpuBytes_; }

    // Analytical per-tick dispatch, barrier, buffer-fill, PD-level, and memory-traffic stats (zero math impact).
    ClothGpuProfileStats profileStats() const;

private:
    void buildTopologyAndUpload(std::span<const uint32_t> renderTriangles);
    void createPipelines();
    void updateTransferDescriptors(const ClothGpuTransferTarget& target);

    Gpu& gpu_;
    ClothAsset asset_;
    ClothSimConfig config_;

    // Precomputed counts & layer particle lists.
    uint32_t particleCount_{};
    uint32_t triangleCount_{};
    uint32_t hingeCount_{};
    uint32_t bindingCount_{};
    uint32_t renderTriCount_{};
    uint32_t renderVertCount_{};
    uint32_t proxyCount_{};
    uint32_t capsuleCount_{};
    uint32_t layer1Count_{};
    uint32_t layer2Count_{};
    uint32_t freeCount_{};
    uint32_t pdNumLevels_{};
    std::vector<uint32_t> pdLevelFwdGroups_; // blockCount + retainedCount (32-thread WGs) per level
    std::vector<uint32_t> pdLevelBackGroups_; // 64-row block tile WGs per level
    std::vector<ClothGpuPdLevelStats> pdLevelStats_;
    uint32_t triSplitColor_{};
    uint32_t triFusedGroupCount_{};
    uint32_t triFusedHeaderOff_{};
    uint32_t triFusedVertSum_{};
    uint32_t hingeSplitColor_{};
    uint32_t hingeFusedGroupCount_{};
    uint32_t hingeFusedHeaderOff_{};
    uint32_t hingeFusedVertSum_{};
    uint64_t totalVertIncidentTris_{};
    uint64_t freeVertIncidentTris_{};
    uint64_t totalRenderVertTris_{};
    glm::vec3 regionCentroid_[4]{};
    bool regionActive_[4]{};
    std::vector<WorldCapsule> worldCapsules_;
    float quietSec_ = 0.f;

    // Device buffers (static asset data + topology + prefactored global PD + fused color suffixes + dynamic state).
    Buffer partBuf_, triBuf_, triNbrBuf_, vertSpanBuf_, vertTriBuf_;
    Buffer hingeBuf_, bindBuf_, bindRangeBuf_;
    Buffer renderIdxBuf_, renderVertSpanBuf_, renderVertTriBuf_;
    Buffer proxyBuf_, proxyStateBuf_, proxySpanBuf_, layerListBuf_;
    Buffer posCurrBuf_, posPredBuf_, posPrevTickBuf_, velBuf_;
    Buffer skinStartBuf_, skinEndBuf_, skinNormBuf_, faultBuf_;
    Buffer pdMetaBuf_, pdCoeffBuf_, fusedDataBuf_;
    Buffer pdTriForceBuf_, pdWorkABuf_, pdWorkBBuf_, pdOutBuf_;

    // Host-visible upload buffers updated per tick / per displayed frame.
    Buffer simParamsBuf_, xferParamsBuf_;
    Buffer startJointsBuf_, endJointsBuf_, capsuleBuf_, rangeTargetBuf_;
    Buffer poisonScratchBuf_;
    Buffer dummyTargetBuf_; // Valid placeholder bound until recordTransfer() provides caller buffers

    VkBuffer boundVertices_{};
    VkDeviceSize boundVerticesBytes_{};
    VkBuffer boundPrevPos_{};
    VkDeviceSize boundPrevPosBytes_{};

    VkDescriptorSetLayout dsl_{};
    VkDescriptorPool dpool_{};
    VkDescriptorSet dsetSim_{};
    VkDescriptorSet dsetXfer_{};
    VkPipelineLayout pipeLayout_{};
    VkPipeline tickSetupPipe_{};
    VkPipeline predictPipe_{};
    VkPipeline pdTriPipe_{};
    VkPipeline pdRhsPipe_{};
    VkPipeline pdFwdPipe_{};
    VkPipeline pdBackPipe_{};
    VkPipeline strainPipe_{};
    VkPipeline strainFusedPipe_{};
    VkPipeline hingePipe_{};
    VkPipeline hingeFusedPipe_{};
    VkPipeline collidePipe_{};
    VkPipeline proxyPipe_{};
    VkPipeline integratePipe_{};
    VkPipeline transferPosPipe_{};
    VkPipeline normalTanPipe_{};

    size_t totalGpuBytes_{};
    uint32_t tickSlot_{};
    uint32_t maxRenderVert_{};
    bool resetPending_ = true;
    float lastDt_ = 1.f / 60.f;
};

} // namespace tatara
