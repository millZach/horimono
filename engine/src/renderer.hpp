#pragma once
#include "acceleration.hpp"
#include "hair_render.hpp"
#include "lights.hpp"
#include "overlay.hpp"
#include "resolution.hpp"
#include <tatara/application.hpp>

namespace tatara {
class Renderer {
public:
    Renderer(Gpu& gpu, Scene& scene, const Options& options);
    void draw(const Camera& camera, Swapchain* target, bool readPixels, float dt = 1.f / 60);
    void setScaleMode(bool automatic, float fixed) { scale.automatic = automatic; scale.fixed = fixed; }
    Overlay& overlay() { return *inspector; }
    void save(const std::string& path, bool quiet = false);
    void copyCapturedRgba(std::vector<uint8_t>& out);
    // Test/diagnostic helper: count non-finite pixels in the last captured HDR readback buffer.
    size_t countNonFiniteHdr();
    // Test/diagnostic helper: count full top-level acceleration structure builds (excluding refits).
    uint64_t topLevelBuildCount() const { return acceleration.topBuildCount(); }
    // Attach simulated strand hair. Attach during loading: the first attach waits for GPU idle,
    // compiles hair-aware shared shader variants, and builds initial hair targets
    // (subsequent visible=false/true toggles switch the frame graph without rebuilding pipelines).
    // When fallbackObjectIndex != UINT32_MAX, that Scene::objects entry (the exclusive hair-card
    // mesh identified by GroomAsset::fallbackMeshIndex) is omitted from raster, ray scene, and
    // shadows while strand hair is visible and restored whenever strands are hidden or detached.
    void attachHair(HairSimGpu* sim, glm::vec3 localBoundsMin = {-0.26f, -0.34f, -0.26f},
                    glm::vec3 localBoundsMax = {0.26f, 0.24f, 0.26f},
                    uint32_t fallbackObjectIndex = UINT32_MAX);
    void detachHair();
    void setHairConfig(const HairFrameConfig& config);
    HairRenderer* hairRenderer() { return hair_.get(); }

    Settings settings;
    FrameTime timing;
private:
    void resize(VkExtent2D size, VkFormat format, bool windowed, bool withPicture, bool hairComposite);
    void parameters(const Camera& camera, float dt);
    void surfaces(VkCommandBuffer cmd);
    void clearEyes(VkCommandBuffer cmd);
    void composite(VkCommandBuffer cmd, VkPipeline pipeline, bool final);
    void readback(VkCommandBuffer cmd);
    void poisonHistory(ImageView resolvedImg, VkExtent2D resExt, Access resolvedAcc,
                       ImageView indirectImg, VkExtent2D indExt, Access indirectAcc,
                       ImageView shadowImg, Access shadowAcc, bool readback);
    void poisonMargins(VkExtent2D prevRender, ImageView currResolved, ImageView prevResolved, Access prevResolvedAccess,
                       ImageView currIndirect, ImageView prevIndirect, Access prevIndirectAccess,
                       ImageView currShadow, ImageView prevShadow, Access prevShadowAccess,
                       ImageView currGuide, ImageView prevGuide, Access prevGuideAccess);
    void dispatch(VkCommandBuffer cmd, VkPipeline pipeline, uint32_t divisor = 1);
    bool eyeAdaptActive() const { return options_.eyeAdapt || scene_.eyeAdaptation; }
    Gpu& gpu_;
    Scene& scene_;
    const Options& options_;
    RenderScale scale;
    Resolution resolution;
    LightPicker lights;
    VkExtent2D outputSize{}, renderSize{}, lastAllocSize_{}, prevAllocSize_{}, hdrExtent{}, indirectExtent{};
    World world;
    Acceleration acceleration;
    Programs programs;
    std::unique_ptr<Overlay> inspector;
    VkPipeline skinPass{}, windPass{}, surfacePass{}, maskedPass{}, shadowPass{}, shadowRefPass{};
    VkPipeline shadowResolvePass{}, shadowFilterPass{};
    VkPipeline indirectPass{}, reconstructPass{}, reflectionPass{};
    VkPipeline skinLightPass{}, skinBlurXPass{}, eyePass{}, shortHairPass{};
    VkPipeline lightPass{}, temporalPass{}, eyeHistogramPass{}, eyeAdaptPass{}, bloomPass{}, displayPass{};
    VkPipeline picturePass{}, scalePass{};
    VkPipeline shadowHairPass{}, shadowRefHairPass{}, indirectHairPass{}, reflectionHairPass{};
    VkPipeline skinLightHairPass{}, eyeHairPass{}, shortHairHairPass{}, lightHairPass{};
    VkFormat displayFormat{};
    Buffer frame, pixels, hdrPixels, indirectPixels, air, skinLut, shadowState, shadowDirty;
    Buffer eyeHistogram, eyeExposure, eyeExposureReadback;
    Buffer hairDummyParams, hairDummyDomFront, hairDummyDomBins;
    std::unique_ptr<HairRenderer> hair_;
    HairFrameConfig pendingHairConfig_{};
    uint32_t hairFallbackObject_ = UINT32_MAX;
    std::vector<uint8_t> previousHidden_;
    std::vector<uint32_t> hiddenToggledObjects_;
    glm::mat4 currentUnjitteredVP_{1}, currentPreviousVP_{1};
    glm::vec3 currentSunDir_{0, 1, 0};
    float currentSunIrradiance_ = 0.f;
    bool currentHistoryValid_ = false;
    glm::uvec4 clearRect{}, skinRect{};
    std::unique_ptr<FrameGraph> graph;
    std::array<std::unique_ptr<Image>, 2> history, indirectHistory, shadowHistory, shadowGuide;
    std::array<Access, 2> historyAccess{Access::undefined, Access::undefined};
    std::array<Access, 2> indirectAccess{Access::undefined, Access::undefined};
    std::array<Access, 2> shadowAccess{Access::undefined, Access::undefined};
    std::array<Access, 2> guideAccess{Access::undefined, Access::undefined};
    Settings previousSettings{};
    glm::mat4 currentVP{1}, previousVP{1};
    glm::vec3 previousEye{0};
    glm::vec3 previousForward{0, 0, -1};
    glm::vec3 previousSunDir{0, 1, 0};
    VkExtent2D previousRenderSize{};
    glm::vec2 previousJitterPx{0};
    std::vector<glm::mat4> lastDirtyJoints;
    uint32_t frameNumber{};
    uint32_t hairEmptyCropFrames_{};
    bool cameraCut_ = true;
    bool eyeSnapOwed_ = true;
    bool graphHasPicture_ = false;
    bool copying = false, windowed_ = false, graphHasHair_ = false, graphHasHairComposite_ = false;
    bool hasLastHairShadowBox_ = false;
    glm::vec3 lastHairShadowLo_{0}, lastHairShadowHi_{0};
};
} // namespace tatara
