#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <glm/glm.hpp>
#include <memory>
#include <span>

struct VkAccelerationStructureInstanceKHR;
struct VkCommandBuffer_T;
using VkCommandBuffer = VkCommandBuffer_T*;
struct VkImageView_T;
using VkImageView = VkImageView_T*;

namespace tatara {
class Gpu;
class HairSimGpu;
class Programs;

// Material and temporal tuning for simulated strand hair (calls ADR 0020 hair.hlsli).
struct HairMaterial {
    glm::vec3 baseAlbedo{0.015f, 0.012f, 0.011f}; // Linear RGB pigment matching dark m.hair-scalp
    float baseRoughness = 0.42f;                  // Linear roughness matching m.hair-scalp
    float pigmentVariation = 0.22f;               // Deterministic per-strand spread from colorSeed
    float multipleScatterGain = 0.45f;            // Forward inter-fiber scatter (Tf - T0) scale
    float forwardScatterFraction = 0.35f;         // Forward scatter fraction f in Tf = exp(-tau * (1 - f))
    float taaBlendMin = 0.08f;                    // Still-frame temporal blend weight
    float taaBlendMax = 0.35f;                    // Fast-motion temporal blend weight
};

// Per-frame caller inputs (scaling ladder outputs from the integration stage).
struct HairFrameConfig {
    uint32_t activeStrandCount = UINT32_MAX; // Active stratified strand prefix (e.g. 50000, 35000, 20000, 10000)
    uint32_t domSize = 512;                  // Deep Opacity Map size: 512 (close), 256 (follow), or 0 (off)
    uint32_t domStride = 8;                  // Whole-strand DOM stride (wisps stay at full weight 1.0)
    float displayAlpha = 1.0f;               // Display interpolation alpha passed to HairSimGpu::recordDisplay()
    bool visible = true;                     // False switches to plain shaders, skips hair passes/proxy (no pipeline rebuild), suspends solving, and resets cleanly on return
    bool resetHistory = false;               // True invalidates cropped hair TAA history for this frame
    HairMaterial material{};
};

// Shared UBO layout bound at set 0 binding TATARA_BINDING_HAIR_PARAMS (must match HairParamsData in engine/shaders/ray.hlsli).
struct HairParamsGpu {
    glm::mat4 headTransform{1.0f};
    glm::mat4 prevHeadTransform{1.0f};
    glm::mat4 currUnjitteredVP{1.0f};
    glm::mat4 lightVP{1.0f};
    glm::vec4 baseAlbedoRough{};
    glm::vec4 shadingTuning{};
    glm::vec4 domInfo{};
    glm::vec4 headCenterBound{};
    glm::uvec4 counts{};
    glm::uvec4 proxyCounts{};
    glm::uvec4 cropRect{};
    glm::uvec4 prevCropRect{};
    glm::uvec4 allocExtents{};
    glm::uvec4 prevRenderSize{};
};
static_assert(sizeof(HairParamsGpu) == 416);

// --- Pure CPU reference and policy helpers unit-tested in CI without a GPU ---
// Note: resolveHairCoverage / hairDomBinIndex / hairDomStrandOpticalDepth /
// hairDomSegmentStepOpticalDepth / hairDomTransmittance are C++ reference implementations
// of the ADR 0014 / HLSL formulas, not the compiled shaders themselves. Live GPU runs in
// sim_bench test layout validation, non-finite recovery, crop bounds, history age survival,
// and wisp indirect hits, not numeric parity against these C++ copies.

struct HairCoverageSample {
    glm::vec3 color{};
    float coverage{}; // Physical fractional coverage in [0, 1]
    float depth{};    // Reversed-Z depth (larger = closer)
    bool isWisp{};
};

struct HairCoverageResult {
    glm::vec3 premulColor{};
    float alpha{};
    float frontWeight{};
    float residualWeight{};
    float tauRest{};
};

// Coverage-weighted front-to-back resolve with attenuated bulk residual (prevents thin foreground
// wisps from hijacking total pixel opacity: ADR 0014 / C6).
HairCoverageResult resolveHairCoverage(std::span<const HairCoverageSample> frontSamples,
                                       float totalTau, const glm::vec3& bulkColor);

// Deep Opacity Map interval index (0: <2mm, 1: <8mm, 2: <32mm, 3: >=32mm).
uint32_t hairDomBinIndex(float distBehindFrontMeters);

// Unbiased Beer-Lambert optical depth per sampled strand (stride applied AFTER -ln(1 - alpha)).
float hairDomStrandOpticalDepth(float alphaOne, uint32_t stride, bool isWisp);

// Per-step optical depth matching hair_dom.hlsl's half-open midpoint arc-length stepping
// (steps = clamp(ceil(max(segPxLen, 1e-4)), 1, 32), effSegPx = max(segPxLen, diamTexels)).
float hairDomSegmentStepOpticalDepth(float diamMeters, float segPxLen, float texelSizeMeters,
                                     uint32_t stride, bool isWisp, uint32_t* outSteps = nullptr);

// Piecewise-linear transmittance through the 4 front-relative DOM bins.
float hairDomTransmittance(float distBehindFrontMeters, const std::array<float, 4>& binTau);

struct HairLodInput {
    uint32_t totalStrands{};
    uint32_t activeStrands = UINT32_MAX;
    uint32_t domSize = 512;
    uint32_t domStride = 8;
};

struct HairLodResolved {
    uint32_t activeStrands{};
    float denseWidthScale = 1.0f;
    uint32_t domSize{};
    uint32_t domStride = 8;
};

HairLodResolved resolveHairLod(const HairLodInput& in);

enum class HairDistanceTier : uint8_t { close = 0, follow = 1, far = 2, cards = 3 };

struct HairLadderDecision {
    HairDistanceTier tier = HairDistanceTier::cards;
    uint32_t activeStrandCount = 0u;
    uint32_t domSize = 0u;
    uint32_t domStride = 8u;
    bool visible = false;
};

// Pure FOV-normalized distance ladder (45 deg vertical FOV reference, 1.5/8.0/12.0 m limits, +/-5% hysteresis).
HairLadderDecision resolveHairDistanceTier(float distanceMeters, float verticalFovDegrees,
                                           HairDistanceTier previousTier = HairDistanceTier::cards,
                                           bool hasPreviousTier = false);

// Tracks proxy BLAS refit surface-area inflation (rebuilds on topology change or > 1.5x for 3 frames).
struct ProxyRebuildTracker {
    float baselineArea = 0.0f;
    uint32_t inflatedFrames = 0;
    uint32_t topologyKey = 0;
    bool built = false;

    bool shouldRebuild(float currentSurfaceArea, uint32_t currentTopologyKey);
};

// Quantize DOM ortho radius to fixed 4 cm steps with shrink hysteresis so small wind or bounds
// fluctuations do not continuously change DOM texel size and swim light-space texels.
float quantizeHairDomRadius(float rawRadius, float prevQuantizedRadius);

// Compute an 8x8-aligned conservative screen crop rect (minX, minY, width, height) for the groom.
glm::uvec4 computeHairScreenCrop(const glm::mat4& vp, const glm::mat4& headTransform,
                                 glm::vec3 localMin, glm::vec3 localMax, uint32_t width, uint32_t height);

// GPU renderer for simulated strand hair (ADR 0014 + ADR 0020):
// 1x additive R16F optical depth, 4x MSAA visibility, 4-interval DOM, 8x8 indirect tile cache,
// coverage-weighted compute resolve calling hair.hlsli, cropped premultiplied TAA, and 8k RT proxy BLAS.
//
// Lifetime: the referenced HairSimGpu must remain alive for the entire lifetime of HairRenderer
// (call Renderer::detachHair() before destroying HairSimGpu).
class HairRenderer {
public:
    static constexpr uint32_t kProxyInstanceId = 0x00ffffffu;
    static constexpr uint32_t kProxyInstanceMask = 0x02u;
    // ~2 s at 60 Hz idle delay before omitting the hair composite when the screen crop stays empty.
    static constexpr uint32_t kCropIdleDelayFrames = 120u;

    HairRenderer(Gpu& gpu, Programs& programs, HairSimGpu& sim, bool cookedShaders,
                 glm::vec3 localBoundsMin = {-0.26f, -0.34f, -0.26f},
                 glm::vec3 localBoundsMax = {0.26f, 0.24f, 0.26f},
                 bool allowMarginPoison = false);
    ~HairRenderer();
    HairRenderer(const HairRenderer&) = delete;
    HairRenderer& operator=(const HairRenderer&) = delete;

    void setConfig(const HairFrameConfig& config);
    const HairFrameConfig& config() const;
    // Release solver suspension while the solver is still guaranteed alive by contract.
    void detach();
    // Invalidate temporal hair history and active proxy flag (called by Renderer when hiding hair).
    void resetTemporalState();

    struct FrameView {
        glm::mat4 vp{1.0f};
        glm::mat4 unjitteredVP{1.0f};
        glm::mat4 previousVP{1.0f};
        glm::vec3 sunDir{0.0f, 1.0f, 0.0f};
        float sunIrradiance = 0.0f;
        uint32_t renderWidth = 0u;
        uint32_t renderHeight = 0u;
        uint32_t allocWidth = 0u;
        uint32_t allocHeight = 0u;
        uint32_t poisonMargin = 0u; // 0 = none, 1 = nan, 2 = magenta
        bool historyValid = false;
        bool shadowsEnabled = true;
        bool screenCompositeEnabled = true;
        VkImageView opaqueResolved{};
        VkImageView compositedTarget{};
        VkImageView opticsGlintSource{};
        VkImageView opticsGlintTarget{};
    };
    // Predict whether any hair screen crop is visible for the upcoming frame (reads back live bounds).
    bool predictScreenCropActive(const glm::mat4& vp, uint32_t renderWidth, uint32_t renderHeight);
    bool waitingForResetPose() const;
    void prepare(const FrameView& view);

    // Conservative world-space AABB(s) for shadow dirty boxes: includes the previous drawn world box
    // (even across a >1.5 m solver reset/teleport) and the upcoming frame's world box.
    bool worldBounds(glm::vec3& outMin, glm::vec3& outMax) const;
    bool worldShadowBoxes(std::vector<std::pair<glm::vec3, glm::vec3>>& outBoxes) const;
    bool currentWorldBox(glm::vec3& outMin, glm::vec3& outMax) const;

    // Bind read-only DOM/proxy descriptors into Programs (set 0).
    void bindSceneDescriptors(Programs& programs) const;

    // FrameGraph pass callbacks (in frame order):
    void recordDeform(VkCommandBuffer cmd);
    void recordProxyBlas(VkCommandBuffer cmd);
    std::span<const VkAccelerationStructureInstanceKHR> proxyInstances() const;
    void recordDom(VkCommandBuffer cmd);
    void recordOpticalDepth(VkCommandBuffer cmd, VkImageView opaqueDepthView);
    void recordVisibility(VkCommandBuffer cmd);
    void recordIndirectTiles(VkCommandBuffer cmd);
    void recordResolve(VkCommandBuffer cmd);
    void recordTaaAndComposite(VkCommandBuffer cmd);

    // --- Test & diagnostic hooks only (not part of production game API) ---
    // One-shot hook invoked inside recordDeform() between recordSolve() and recordDisplay()
    // (used by sim_bench to inject a poisoned guide vertex mid-frame).
    void setPreDisplayHook(std::function<void(VkCommandBuffer)> hook);
    uint32_t proxyRebuildCount() const;
    uint32_t proxyRefitCount() const;
    glm::uvec4 lastCropRect() const;
    glm::uvec2 allocatedCropExtent() const;
    uint32_t targetAllocationCount() const;
    size_t targetVramBytes() const;
    float lastDomTexelSizeMeters() const;
    float lastDomRadiusMeters() const;

    struct TargetNonFiniteCounts {
        uint32_t rawPixels{};
        uint32_t historyPixels{};
        uint32_t indirectTilePixels{};
        uint32_t rawLastColCovered{};
        uint32_t rawLastRowCovered{};
    };
    TargetNonFiniteCounts countNonFiniteTargets();
    void poisonHistoryTargets();

    struct HistoryAgeStats {
        uint32_t coveredPixels{};
        uint32_t preservedPixels{}; // Pixels with temporal age >= 2 (survived from previous frame)
        uint32_t maxAge{};
        double meanAge{};
    };
    HistoryAgeStats readHistoryAgeStats();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace tatara
