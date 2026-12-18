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
    bool visible = true;                     // False skips strand draw and proxy (e.g. during card fallback)
    bool resetHistory = false;               // True invalidates cropped hair TAA history for this frame
    HairMaterial material{};
};

// Shared UBO layout bound at set 0 binding 60 (must match HairParamsData in engine/shaders/ray.hlsli).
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
// Note: resolveHairCoverage / hairDomBinIndex / hairDomStrandOpticalDepth / hairDomTransmittance
// are C++ reference implementations of the ADR 0014 math, not the compiled HLSL shaders themselves;
// GPU readback checks in sim_bench validate the live shaders directly.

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

    HairRenderer(Gpu& gpu, Programs& programs, HairSimGpu& sim, bool cookedShaders,
                 glm::vec3 localBoundsMin = {-0.26f, -0.34f, -0.26f},
                 glm::vec3 localBoundsMax = {0.26f, 0.24f, 0.26f});
    ~HairRenderer();
    HairRenderer(const HairRenderer&) = delete;
    HairRenderer& operator=(const HairRenderer&) = delete;

    void setConfig(const HairFrameConfig& config);
    const HairFrameConfig& config() const;

    // Test-only one-shot hook invoked inside recordDeform() between HairSimGpu::recordSolve() and
    // HairSimGpu::recordDisplay() (used by sim_bench to inject a poisoned guide vertex mid-frame).
    void setPreDisplayHook(std::function<void(VkCommandBuffer)> hook);

    struct FrameView {
        glm::mat4 vp{1.0f};
        glm::mat4 unjitteredVP{1.0f};
        glm::mat4 previousVP{1.0f};
        glm::vec3 sunDir{0.0f, 1.0f, 0.0f};
        float sunIrradiance = 0.0f;
        uint32_t renderWidth = 0u;
        uint32_t renderHeight = 0u;
        bool historyValid = false;
        VkImageView opaqueResolved{};
        VkImageView compositedTarget{};
        VkImageView opticsGlintSource{};
        VkImageView opticsGlintTarget{};
    };
    void prepare(const FrameView& view);

    // Conservative world-space AABB of the active hair (for shadow dirty boxes).
    bool worldBounds(glm::vec3& outMin, glm::vec3& outMax) const;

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

    uint32_t proxyRebuildCount() const;
    uint32_t proxyRefitCount() const;
    glm::uvec4 lastCropRect() const;
    float lastDomTexelSizeMeters() const;
    float lastDomRadiusMeters() const;

    // Diagnostic/test-only helpers for proving non-finite detection and recovery before composite.
    struct TargetNonFiniteCounts {
        uint32_t rawPixels{};
        uint32_t historyPixels{};
        uint32_t indirectTilePixels{};
    };
    TargetNonFiniteCounts countNonFiniteTargets();
    void poisonHistoryTargets();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace tatara
