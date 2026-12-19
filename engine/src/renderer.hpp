#pragma once
#include "acceleration.hpp"
#include "lights.hpp"
#include "overlay.hpp"
#include "resolution.hpp"
#include <tatara/application.hpp>

namespace tatara {
class Renderer {
public:
    Renderer(Gpu& gpu, Scene& scene, const Options& options);
    void draw(const Camera& camera, Swapchain* target, bool readPixels, float dt = 1.f / 60);
    Overlay& overlay() { return *inspector; }
    void save(const std::string& path, bool quiet = false);

    Settings settings;
    FrameTime timing;
private:
    void resize(VkExtent2D size, VkFormat format, bool windowed, bool withPicture);
    void parameters(const Camera& camera, float dt);
    void surfaces(VkCommandBuffer cmd);
    void clearEyes(VkCommandBuffer cmd);
    void composite(VkCommandBuffer cmd, VkPipeline pipeline, bool final);
    void readback(VkCommandBuffer cmd);
    void poisonHistory(ImageView resolvedImg, VkExtent2D resExt, ImageView indirectImg, VkExtent2D indExt,
                       ImageView shadowImg, bool readback);
    void poisonMargins(VkExtent2D active, bool allHistory);
    void dispatch(VkCommandBuffer cmd, VkPipeline pipeline, uint32_t divisor = 1);
    bool eyeAdaptActive() const { return options_.eyeAdapt || scene_.eyeAdaptation; }
    Gpu& gpu_;
    Scene& scene_;
    const Options& options_;
    RenderScale scale;
    Resolution resolution;
    LightPicker lights;
    VkExtent2D outputSize{}, renderSize{}, hdrExtent{}, indirectExtent{};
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
    VkFormat displayFormat{};
    Buffer frame, pixels, hdrPixels, indirectPixels, air, skinLut, shadowState, shadowDirty;
    Buffer eyeHistogram, eyeExposure, eyeExposureReadback;
    glm::uvec4 clearRect{}, skinRect{};
    std::unique_ptr<FrameGraph> graph;
    std::array<std::unique_ptr<Image>, 2> history, indirectHistory, shadowHistory, shadowGuide;
    Settings previousSettings{};
    glm::mat4 currentVP{1}, previousVP{1};
    glm::vec3 previousEye{0};
    glm::vec3 previousForward{0, 0, -1};
    glm::vec3 previousSunDir{0, 1, 0};
    VkExtent2D previousRenderSize{};
    glm::vec2 previousJitterPx{0};
    std::vector<glm::mat4> previousJoints;
    uint32_t frameNumber{};
    bool cameraCut_ = true;
    bool graphHasPicture_ = false;
    bool copying = false, windowed_ = false;
};
} // namespace tatara
