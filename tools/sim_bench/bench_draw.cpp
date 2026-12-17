#include "bench_vk.hpp"
#include <cmath>
#include <random>

namespace bench {
namespace {
struct DrawParams {
    glm::mat4 vp;
    glm::mat4 lightVP;
    glm::vec4 eye;        // xyz, tanHalfFov
    glm::vec4 sunDir;     // xyz, shadeMode (0=flat, 1=shaded)
    uint32_t width;
    uint32_t height;
    uint32_t strandCount;
    uint32_t pointsPerStrand;
    uint32_t cropMinX;
    uint32_t cropMinY;
    uint32_t cropW;
    uint32_t cropH;
    uint32_t domSize;
    uint32_t domStride;
    float zNearLocal;
    float zRangeLocal;
    uint32_t msaaTrueWidth;
    float denseWidthScale;
    uint32_t pad1, pad2;
};

struct OpaqueVert {
    glm::vec3 pos;
    float pad0;
    glm::vec3 normal;
    float pad1;
};

// Build a tessellated head sphere + neck/shoulder cylinder for realistic occlusion.
std::vector<OpaqueVert> makeHeadMesh() {
    std::vector<OpaqueVert> verts;
    auto addSphere = [&](glm::vec3 c, glm::vec3 r, uint32_t stacks, uint32_t slices) {
        constexpr float pi = 3.14159265f;
        auto pt = [&](uint32_t i, uint32_t j) -> OpaqueVert {
            float phi = pi * static_cast<float>(i) / static_cast<float>(stacks);
            float th = 2.f * pi * static_cast<float>(j) / static_cast<float>(slices);
            glm::vec3 n{std::sin(phi) * std::sin(th), std::cos(phi), std::sin(phi) * std::cos(th)};
            return {c + n * r, 0.f, glm::normalize(n / r), 0.f};
        };
        for (uint32_t i = 0; i < stacks; ++i) {
            for (uint32_t j = 0; j < slices; ++j) {
                auto a = pt(i, j), b = pt(i + 1, j), d = pt(i + 1, j + 1), e = pt(i, j + 1);
                verts.push_back(a); verts.push_back(b); verts.push_back(d);
                verts.push_back(a); verts.push_back(d); verts.push_back(e);
            }
        }
    };
    addSphere({0.f, 0.f, 0.f}, {0.094f, 0.110f, 0.100f}, 24, 32);           // Cranium/face
    addSphere({0.f, -0.145f, -0.010f}, {0.056f, 0.075f, 0.056f}, 12, 20);  // Neck
    addSphere({0.f, -0.255f, -0.012f}, {0.210f, 0.085f, 0.110f}, 14, 24);  // Shoulders/upper chest
    return verts;
}

// Generate head-sized hair strands (physical diameter 80 um root -> 24 um tip, crown + bangs + cheek tendrils + wisps).
std::vector<glm::vec4> makeRenderStrands(uint32_t count, uint32_t pts) {
    std::mt19937 rng(20261217u ^ (count * 131u));
    auto uni = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };
    std::vector<glm::vec4> out;
    out.reserve(size_t(count) * pts);

    constexpr float headR = 0.098f;
    const glm::vec3 tiePos{0.f, -0.090f, -0.096f};
    constexpr uint32_t clumps = 72;

    for (uint32_t s = 0; s < count; ++s) {
        // Golden-ratio Weyl stratification so EVERY nested prefix (20k, 35k, 50k, 100k) contains the full
        // styled mix: 60% crown, 18% nape brush tail, 18% brow/cheek tendrils, and 4% isolated silhouette wisps.
        float u = std::fmod(static_cast<float>(s) * 0.61803398875f + 0.137f, 1.0f);
        const bool isolatedWisp = (u >= 0.96f);
        uint32_t cId = s % clumps;
        float cPhase = static_cast<float>(cId) * 0.63f;
        float rRoot = uni(3.6e-5f, 4.4e-5f); // 72-88 um diameter
        float rTip = uni(1.0e-5f, 1.6e-5f);

        if (u < 0.60f) {
            float az = uni(-3.0f, 3.0f);
            float el = uni(0.20f, 1.38f);
            glm::vec3 root{headR * std::cos(el) * std::sin(az), headR * std::sin(el) + 0.008f,
                           headR * std::cos(el) * std::cos(az)};
            float jitter = uni(-0.004f, 0.004f);
            for (uint32_t k = 0; k < pts; ++k) {
                float t = static_cast<float>(k) / static_cast<float>(pts - 1);
                glm::vec3 lin = glm::mix(root, tiePos, t);
                glm::vec3 d = glm::normalize(lin);
                float loft = 0.010f + 0.018f * std::sin(3.14159265f * t) + 0.0045f * std::sin(9.42478f * t + cPhase);
                glm::vec3 p = d * std::max(glm::length(lin), headR + loft);
                p.x += jitter + 0.004f * std::cos(5.f * t + cPhase) * std::sin(3.14159265f * t);
                // Negative radius sign bit flags isolated hero wisps so DOM retains them at unit weight (1.0).
                float radSigned = isolatedWisp ? -glm::mix(rRoot, rTip, t) : glm::mix(rRoot, rTip, t);
                out.push_back({p, radSigned});
            }
        } else if (u < 0.78f) {
            float ang = uni(0.f, 6.2831853f);
            float rad = uni(0.002f, 0.013f);
            glm::vec3 root{tiePos.x + rad * std::cos(ang), tiePos.y + rad * std::sin(ang) * 0.6f, tiePos.z - 0.004f};
            float len = uni(0.11f, 0.16f);
            for (uint32_t k = 0; k < pts; ++k) {
                float t = static_cast<float>(k) / static_cast<float>(pts - 1);
                glm::vec3 p{root.x + rad * std::cos(ang) * (1.5f * t) + 0.006f * std::sin(5.f * t + ang),
                            root.y - len * t,
                            root.z - 0.025f * t - 0.012f * std::sin(3.14159265f * t)};
                // Negative radius sign bit flags isolated hero wisps so DOM retains them at unit weight (1.0).
                float radSigned = isolatedWisp ? -glm::mix(rRoot, rTip, t) : glm::mix(rRoot, rTip, t);
                out.push_back({p, radSigned});
            }
        } else {
            // Front brow curls, cheek tendrils, and isolated silhouette flyaways (tests single-strand continuity!).
            float side = (s & 1u) ? 1.f : -1.f;
            float az = side * (isolatedWisp ? uni(0.75f, 1.55f) : uni(0.06f, 1.20f));
            float el = isolatedWisp ? uni(0.35f, 1.15f) : uni(0.28f, 0.95f);
            glm::vec3 root{headR * std::cos(el) * std::sin(az), headR * std::sin(el) + 0.006f,
                           headR * std::cos(el) * std::cos(az)};
            float len = isolatedWisp ? uni(0.09f, 0.14f) : uni(0.11f, 0.18f);
            float flare = isolatedWisp ? 0.042f : 0.024f;
            for (uint32_t k = 0; k < pts; ++k) {
                float t = static_cast<float>(k) / static_cast<float>(pts - 1);
                glm::vec3 p{root.x + side * (flare * std::sin(3.14159265f * t) + 0.006f * std::sin(6.f * t + cPhase)),
                            root.y - len * t,
                            root.z + 0.022f * std::sin(3.14159265f * t) - 0.012f * t * t};
                if (glm::length(p) < headR + 0.007f) p = glm::normalize(p) * (headR + 0.007f);
                // Negative radius sign bit flags isolated hero wisps so DOM retains them at unit weight (1.0).
                float radSigned = isolatedWisp ? -glm::mix(rRoot, rTip, t) : glm::mix(rRoot, rTip, t);
                out.push_back({p, radSigned});
            }
        }
    }
    return out;
}

// Compute tight 8x8-aligned bounding crop of the head-sized groom in screen space.
void computeHairCrop(const glm::mat4& vp, uint32_t w, uint32_t h,
                     uint32_t& minX, uint32_t& minY, uint32_t& cropW, uint32_t& cropH,
                     float& zNear, float& zRange) {
    float x0 = static_cast<float>(w), y0 = static_cast<float>(h), x1 = 0.f, y1 = 0.f;
    float zn = 1e9f, zf = 0.f;
    for (float sx : {-0.19f, 0.19f})
        for (float sy : {-0.26f, 0.16f})
            for (float sz : {-0.18f, 0.18f}) {
                glm::vec4 c = vp * glm::vec4(sx, sy, sz, 1.f);
                if (c.w <= 0.05f) continue;
                glm::vec2 sc = (glm::vec2(c) / c.w * 0.5f + 0.5f) * glm::vec2(w, h);
                x0 = std::min(x0, sc.x); y0 = std::min(y0, sc.y);
                x1 = std::max(x1, sc.x); y1 = std::max(y1, sc.y);
                zn = std::min(zn, c.w); zf = std::max(zf, c.w);
            }
    int ix0 = std::max(0, (static_cast<int>(std::floor(x0)) - 16) & ~7);
    int iy0 = std::max(0, (static_cast<int>(std::floor(y0)) - 16) & ~7);
    int ix1 = std::min(static_cast<int>(w), (static_cast<int>(std::ceil(x1)) + 23) & ~7);
    int iy1 = std::min(static_cast<int>(h), (static_cast<int>(std::ceil(y1)) + 23) & ~7);
    minX = static_cast<uint32_t>(ix0);
    minY = static_cast<uint32_t>(iy0);
    cropW = static_cast<uint32_t>(std::max(8, ix1 - ix0));
    cropH = static_cast<uint32_t>(std::max(8, iy1 - iy0));
    zNear = std::max(0.05f, zn - 0.05f);
    zRange = std::max(0.30f, (zf - zn) + 0.10f);
}

void saveCropAndDiff(const fs::path& dir, const std::string& prefix,
                     uint32_t w, uint32_t h, const std::vector<uint8_t>& imgA,
                     const std::vector<uint8_t>& imgB, uint32_t cx, uint32_t cy, uint32_t cw, uint32_t ch) {
    savePng(dir / (prefix + "_a.png"), w, h, imgA.data());
    // 4x nearest-neighbor zoomed crop around the head/wisp region so single strands are crystal clear.
    uint32_t rw = std::min(cw, w - cx);
    uint32_t rh = std::min(ch, h - cy);
    uint32_t zoom = (rw <= 240) ? 4u : 2u;
    std::vector<uint8_t> zBuf(size_t(rw * zoom) * (rh * zoom) * 4);
    for (uint32_t y = 0; y < rh * zoom; ++y) {
        uint32_t sy = cy + y / zoom;
        for (uint32_t x = 0; x < rw * zoom; ++x) {
            uint32_t sx = cx + x / zoom;
            size_t src = (size_t(sy) * w + sx) * 4;
            size_t dst = (size_t(y) * (rw * zoom) + x) * 4;
            for (int c = 0; c < 4; ++c) zBuf[dst + c] = imgA[src + c];
        }
    }
    savePng(dir / (prefix + "_crop.png"), rw * zoom, rh * zoom, zBuf.data());

    // Amplified 8x absolute difference between frame A and frame B (small camera pan).
    std::vector<uint8_t> dBuf(size_t(rw * zoom) * (rh * zoom) * 4);
    for (uint32_t y = 0; y < rh * zoom; ++y) {
        uint32_t sy = cy + y / zoom;
        for (uint32_t x = 0; x < rw * zoom; ++x) {
            uint32_t sx = cx + x / zoom;
            size_t src = (size_t(sy) * w + sx) * 4;
            size_t dst = (size_t(y) * (rw * zoom) + x) * 4;
            for (int c = 0; c < 3; ++c) {
                int diff = std::abs(int(imgA[src + c]) - int(imgB[src + c])) * 8;
                dBuf[dst + c] = static_cast<uint8_t>(std::min(255, diff));
            }
            dBuf[dst + 3] = 255;
        }
    }
    savePng(dir / (prefix + "_diff8x.png"), rw * zoom, rh * zoom, dBuf.data());
}
} // namespace

nlohmann::json runStrandDrawBench(Gpu& gpu, const BenchOptions& opt) {
    std::cout << "\n=== 2. Strand Drawing, AA (Analytic Compute K=2 vs 4x MSAA) & DOM ===\n";
    nlohmann::json results = nlohmann::json::array();

    const uint32_t ptsPerStrand = 16u;
    const auto opaqueVerts = makeHeadMesh();
    Buffer opaqueBuf, paramBuf, domFrontBuf, domBinsBuf;
    opaqueBuf.upload(gpu, std::as_bytes(std::span(opaqueVerts)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    paramBuf.create(gpu, sizeof(DrawParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Memory::upload);
    domFrontBuf.create(gpu, 512u * 512u * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    domBinsBuf.create(gpu, 512u * 512u * 4u * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    // Pre-generate 100k strands once; upload then release host vector to keep RAM footprint small.
    Buffer strandBuf;
    {
        auto allStrands = makeRenderStrands(100000u, ptsPerStrand);
        strandBuf.upload(gpu, std::as_bytes(std::span(allStrands)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }

    // Light orthographic VP looking down from morning sun direction.
    glm::vec3 sunDir = glm::normalize(glm::vec3(0.55f, 0.52f, 0.65f));
    glm::mat4 lightView = glm::lookAt(sunDir * 0.5f, glm::vec3(0.f, -0.04f, 0.f), glm::vec3(0.f, 1.f, 0.f));
    glm::mat4 lightProj = glm::ortho(-0.25f, 0.25f, -0.25f, 0.25f, 0.05f, 0.95f);
    glm::mat4 lightVP = lightProj * lightView;

    struct ResCase { uint32_t w, h; const char* tag; };
    struct DistCase { float dist, fovDeg; const char* tag; uint32_t domSize; };

    const std::array resCases{
        ResCase{1920, 1080, "1080p"},
        ResCase{2560, 1600, "1600p"},
    };
    const std::array distCases{
        DistCase{0.7f, 37.f, "close_0.7m", 512u},
        DistCase{4.0f, 48.f, "follow_4.0m", 256u},
    };

    constexpr VkDescriptorType U = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    constexpr VkDescriptorType SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    constexpr VkDescriptorType SI = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    constexpr VkDescriptorType ST = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

    for (const auto& res : resCases) {
        BenchImage opColor, opDepth, outImg, msaaId, msaaDepth, msaaOptDepth;
        opColor.create(gpu, {res.w, res.h}, VK_FORMAT_R16G16B16A16_SFLOAT,
                       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        opDepth.create(gpu, {res.w, res.h}, VK_FORMAT_D32_SFLOAT,
                       VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        outImg.create(gpu, {res.w, res.h}, VK_FORMAT_R8G8B8A8_UNORM,
                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        msaaId.create(gpu, {res.w, res.h}, VK_FORMAT_R32_UINT,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SAMPLE_COUNT_4_BIT);
        msaaDepth.create(gpu, {res.w, res.h}, VK_FORMAT_D32_SFLOAT,
                         VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_SAMPLE_COUNT_4_BIT);
        msaaOptDepth.create(gpu, {res.w, res.h}, VK_FORMAT_R16_SFLOAT,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

        Buffer visSlot0, visSlot1, visTau, readback;
        const VkDeviceSize visBytes = VkDeviceSize(res.w) * res.h * sizeof(uint32_t);
        visSlot0.create(gpu, visBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        visSlot1.create(gpu, visBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        visTau.create(gpu, visBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        readback.create(gpu, VkDeviceSize(res.w) * res.h * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);

        DescriptorPack pack(gpu);
        pack.init(std::array{U, SB, SB, SI, SI, SB, SB, SB, ST, SB, SB, SI, SI, SI});
        pack.bindBuffer(0, paramBuf);
        pack.bindBuffer(1, strandBuf);
        pack.bindBuffer(2, opaqueBuf);
        pack.bindImage(3, opDepth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        pack.bindImage(4, opColor.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        pack.bindBuffer(5, visSlot0);
        pack.bindBuffer(6, visSlot1);
        pack.bindBuffer(7, visTau);
        pack.bindImage(8, outImg.view, VK_IMAGE_LAYOUT_GENERAL);
        pack.bindBuffer(9, domFrontBuf);
        pack.bindBuffer(10, domBinsBuf);
        pack.bindImage(11, msaaId.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        pack.bindImage(12, msaaDepth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        pack.bindImage(13, msaaOptDepth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        VkPipeline opaquePipe = pack.graphics("opaqueVS", "opaquePS", VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_D32_SFLOAT);
        VkPipeline opaqueMsaaDepthPipe = pack.graphics("opaqueVS", nullptr, VK_FORMAT_UNDEFINED, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT);
        VkPipeline msaaStrandPipe = pack.graphics("msaaStrandVS", "msaaStrandPS", VK_FORMAT_R32_UINT, VK_FORMAT_D32_SFLOAT, VK_SAMPLE_COUNT_4_BIT);
        VkPipeline msaaOptDepthPipe = pack.graphics("msaaOptDepthVS", "msaaOptDepthPS", VK_FORMAT_R16_SFLOAT, VK_FORMAT_D32_SFLOAT,
                                                    VK_SAMPLE_COUNT_1_BIT, false, true);
        VkPipeline visClearPipe = pack.compute("visClearCS");
        VkPipeline visRasterPipe = pack.compute("visRasterCS");
        VkPipeline visResolvePipe = pack.compute("visResolveCS");
        VkPipeline msaaResolvePipe = pack.compute("msaaResolveCS");
        VkPipeline domClearPipe = pack.compute("domClearCS");
        VkPipeline domFrontPipe = pack.compute("domFrontCS");
        VkPipeline domAccumPipe = pack.compute("domAccumCS");

        BenchCmd runner(gpu);
        TimerPool timers(gpu, 8);

        auto renderOpaque = [&](const Camera& cam, const DrawParams& dp) {
            (void)cam;
            paramBuf.write(&dp, sizeof(dp));
            auto cmd = runner.begin();
            imageBarrier(cmd, opColor, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         0, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            imageBarrier(cmd, opDepth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                         0, 0, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

            auto colAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
            colAtt.imageView = opColor.view;
            colAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            colAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            colAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            colAtt.clearValue.color = {{0.52f, 0.58f, 0.64f, 1.f}}; // Neutral sky-gray backdrop for clear wisp contrast
            auto depAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
            depAtt.imageView = opDepth.view;
            depAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
            depAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            depAtt.clearValue.depthStencil.depth = 0.f;

            auto ri = vkInfo<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
            ri.renderArea.extent = {res.w, res.h};
            ri.layerCount = 1;
            ri.colorAttachmentCount = 1;
            ri.pColorAttachments = &colAtt;
            ri.pDepthAttachment = &depAtt;
            vkCmdBeginRendering(cmd, &ri);
            VkViewport vp{0, 0, float(res.w), float(res.h), 0, 1};
            VkRect2D sc{{0, 0}, {res.w, res.h}};
            vkCmdSetViewport(cmd, 0, 1, &vp);
            vkCmdSetScissor(cmd, 0, 1, &sc);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, opaquePipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
            vkCmdDraw(cmd, static_cast<uint32_t>(opaqueVerts.size()), 1, 0, 0);
            vkCmdEndRendering(cmd);

            imageBarrier(cmd, opColor, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            imageBarrier(cmd, opDepth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            imageBarrier(cmd, outImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         0, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            runner.finish("strand_draw opaque prepass");
        };

        auto readOutputPng = [&]() -> std::vector<uint8_t> {
            auto cmd = runner.begin();
            imageBarrier(cmd, outImg, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            VkBufferImageCopy cp{};
            cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            cp.imageExtent = {res.w, res.h, 1};
            vkCmdCopyImageToBuffer(cmd, outImg.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.handle, 1, &cp);
            imageBarrier(cmd, outImg, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                         VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            runner.finish("strand_draw png readback");
            const auto* p = static_cast<const uint8_t*>(readback.read());
            return std::vector<uint8_t>(p, p + size_t(res.w) * res.h * 4);
        };

        for (const auto& dc : distCases) {
            Camera cam;
            cam.eye = {0.06f * dc.dist, -0.02f, dc.dist}; // Slight 3/4 portrait angle showing brow curls & silhouette
            cam.verticalFov = dc.fovDeg;
            cam.aimAt({0.f, -0.03f, 0.f});
            const float aspect = float(res.w) / float(res.h);
            const glm::mat4 vp = cam.viewProjection(aspect);

            DrawParams dp{};
            dp.vp = vp;
            dp.lightVP = lightVP;
            dp.eye = {cam.eye, std::tan(glm::radians(dc.fovDeg) * 0.5f)};
            dp.sunDir = {sunDir, 0.f};
            dp.width = res.w;
            dp.height = res.h;
            dp.pointsPerStrand = ptsPerStrand;
            dp.domSize = dc.domSize;
            dp.domStride = 1u;
            computeHairCrop(vp, res.w, res.h, dp.cropMinX, dp.cropMinY, dp.cropW, dp.cropH,
                            dp.zNearLocal, dp.zRangeLocal);

            renderOpaque(cam, dp);

            // Benchmark unbiased complete-strand DOM once per distance on 1080p for 50k strands (stride 1 and stride 8).
            if (res.w == 1920u) {
                for (uint32_t stride : {1u, 8u}) {
                    dp.strandCount = 50000u;
                    dp.domStride = stride;
                    dp.denseWidthScale = 1.0f;
                    paramBuf.write(&dp, sizeof(dp));
                    uint32_t segs = 50000u * (ptsPerStrand - 1u);
                    std::string tag = "dom_" + std::to_string(dp.domSize) + " " + dc.tag + " 50k stride=" + std::to_string(stride);
                    std::vector<double> domMs;
                    for (uint32_t f = 0; f < opt.warmup + opt.frames; ++f) {
                        auto cmd = runner.begin();
                        timers.reset(cmd);
                        timers.mark(cmd, 0);
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, domClearPipe);
                        vkCmdDispatch(cmd, (dp.domSize + 7u) / 8u, (dp.domSize + 7u) / 8u, 1);
                        computeBarrier(cmd);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, domFrontPipe);
                        vkCmdDispatch(cmd, (segs + 63u) / 64u, 1, 1);
                        computeBarrier(cmd);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, domAccumPipe);
                        vkCmdDispatch(cmd, (segs + 63u) / 64u, 1, 1);
                        timers.mark(cmd, 1);
                        runner.finish(tag);
                        if (f >= opt.warmup) domMs.push_back(timers.elapsedMs(0, 1, tag));
                    }
                    Stats ds = summarize(domMs);
                    printRow(tag, ds);
                    results.push_back({{"kind", "dom"}, {"distance", dc.tag}, {"dom_size", dp.domSize},
                                       {"strands", 50000u}, {"stride", stride}, {"total", statsJson(ds)}});
                }
            }

            // Populate DOM at production stride=8 (unbiased post-log strand sampling + unit-weight wisps) for captures & timings.
            {
                dp.strandCount = 50000u;
                dp.domStride = 8u;
                dp.denseWidthScale = 1.0f;
                paramBuf.write(&dp, sizeof(dp));
                uint32_t segs = 50000u * (ptsPerStrand - 1u);
                auto cmd = runner.begin();
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, domClearPipe);
                vkCmdDispatch(cmd, (dp.domSize + 7u) / 8u, (dp.domSize + 7u) / 8u, 1);
                computeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, domFrontPipe);
                vkCmdDispatch(cmd, (segs + 63u) / 64u, 1, 1);
                computeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, domAccumPipe);
                vkCmdDispatch(cmd, (segs + 63u) / 64u, 1, 1);
                runner.finish("dom populate stride=8");
            }

            for (uint32_t strands : {20000u, 35000u, 50000u, 100000u}) {
                dp.strandCount = strands;
                // Compensate dense strand radius at lower LOD counts (capped at 1.8x) while wisps keep 1.0x.
                dp.denseWidthScale = strands < 50000u ? std::min(1.8f, 50000.f / static_cast<float>(strands)) : 1.0f;
                const uint32_t totalSegs = strands * (ptsPerStrand - 1u);
                const bool testShaded = (strands <= 50000u);

                // (A) Analytic Compute Visibility K=2: shaded for 20k/35k/50k, flat for 50k/100k.
                std::vector<uint32_t> shadeModes = (strands == 50000u) ? std::vector<uint32_t>{0u, 1u}
                                                 : (testShaded ? std::vector<uint32_t>{1u} : std::vector<uint32_t>{0u});
                for (uint32_t shadeMode : shadeModes) {
                    dp.sunDir.w = static_cast<float>(shadeMode);
                    paramBuf.write(&dp, sizeof(dp));
                    std::string tag = std::string("analytic_k2 ") + res.tag + " " + dc.tag + " " +
                                      std::to_string(strands / 1000) + "k" + (shadeMode ? " shaded" : " flat");
                    std::vector<double> rasterMs, resolveMs, totalMs;
                    for (uint32_t f = 0; f < opt.warmup + opt.frames; ++f) {
                        auto cmd = runner.begin();
                        timers.reset(cmd);
                        timers.mark(cmd, 0);
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, visClearPipe);
                        vkCmdDispatch(cmd, (dp.cropW + 7u) / 8u, (dp.cropH + 7u) / 8u, 1);
                        computeBarrier(cmd);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, visRasterPipe);
                        vkCmdDispatch(cmd, (totalSegs + 63u) / 64u, 1, 1);
                        timers.mark(cmd, 1);
                        computeBarrier(cmd);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, visResolvePipe);
                        vkCmdDispatch(cmd, (res.w + 7u) / 8u, (res.h + 7u) / 8u, 1);
                        timers.mark(cmd, 2);
                        runner.finish(tag);
                        if (f >= opt.warmup) {
                            auto ts = timers.read(3u, tag);
                            rasterMs.push_back(timers.deltaMs(ts, 0, 1));
                            resolveMs.push_back(timers.deltaMs(ts, 1, 2));
                            totalMs.push_back(timers.deltaMs(ts, 0, 2));
                        }
                    }
                    Stats rs = summarize(rasterMs), resS = summarize(resolveMs), ts = summarize(totalMs);
                    printRow(tag, ts, "rast=" + std::to_string(rs.mean).substr(0, 5) +
                             " res=" + std::to_string(resS.mean).substr(0, 5) +
                             " crop=" + std::to_string(dp.cropW) + "x" + std::to_string(dp.cropH));
                    results.push_back({
                        {"kind", "analytic_k2"}, {"resolution", res.tag}, {"distance", dc.tag},
                        {"strands", strands}, {"shaded", shadeMode != 0},
                        {"crop", {dp.cropW, dp.cropH}},
                        {"raster", statsJson(rs)}, {"resolve", statsJson(resS)}, {"total", statsJson(ts)},
                    });

                    // Capture visual frame pair (frame A + small 0.15 deg camera pan frame B) for 1080p 50k shaded!
                    if (res.w == 1920u && strands == 50000u && shadeMode == 1u) {
                        auto imgA = readOutputPng();
                        Camera camB = cam;
                        camB.eye.x += 0.0026f * dc.dist; // ~0.15 deg horizontal pan (~0.6-1.0 px shift)
                        camB.aimAt({0.f, -0.03f, 0.f});
                        DrawParams dpB = dp;
                        dpB.vp = camB.viewProjection(aspect);
                        dpB.eye = {camB.eye, dp.eye.w};
                        renderOpaque(camB, dpB);
                        paramBuf.write(&dpB, sizeof(dpB));
                        auto cmd = runner.begin();
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, visClearPipe);
                        vkCmdDispatch(cmd, (dpB.cropW + 7u) / 8u, (dpB.cropH + 7u) / 8u, 1);
                        computeBarrier(cmd);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, visRasterPipe);
                        vkCmdDispatch(cmd, (totalSegs + 63u) / 64u, 1, 1);
                        computeBarrier(cmd);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, visResolvePipe);
                        vkCmdDispatch(cmd, (res.w + 7u) / 8u, (res.h + 7u) / 8u, 1);
                        runner.finish(tag + " frame B");
                        auto imgB = readOutputPng();
                        saveCropAndDiff(opt.outDir, std::string("analytic_") + dc.tag, res.w, res.h,
                                        imgA, imgB, dp.cropMinX, dp.cropMinY, dp.cropW, dp.cropH);
                        // Restore camera A opaque depth/color for subsequent passes.
                        renderOpaque(cam, dp);
                    }
                }

                // (B) Standalone Hardware 4x MSAA Visibility + 1x Additive Optical Depth + Resolve comparator.
                {
                    dp.sunDir.w = testShaded ? 1.f : 0.f;
                    dp.msaaTrueWidth = 0u;
                    paramBuf.write(&dp, sizeof(dp));
                    std::string tag = std::string("msaa4x_vis  ") + res.tag + " " + dc.tag + " " +
                                      std::to_string(strands / 1000) + "k" + (testShaded ? " shaded" : " flat");

                    auto recordMsaaFrame = [&](VkCommandBuffer cmd, bool doTimers, bool runOptDepth) {
                        if (doTimers) {
                            timers.reset(cmd);
                            timers.mark(cmd, 0);
                        }
                        imageBarrier(cmd, msaaId, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                     0, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
                        imageBarrier(cmd, msaaDepth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                                     0, 0, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
                        if (runOptDepth) {
                            imageBarrier(cmd, msaaOptDepth, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                         0, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
                            imageBarrier(cmd, opDepth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
                                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                                         VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT);
                        }

                        VkViewport vpObj{0, 0, float(res.w), float(res.h), 0, 1};
                        VkRect2D sc{{0, 0}, {res.w, res.h}};

                        // Pass 1a: 1x Hardware additive R16F optical-depth pass against opaque head depth.
                        if (runOptDepth) {
                            auto odAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
                            odAtt.imageView = msaaOptDepth.view;
                            odAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                            odAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                            odAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                            auto roDepth = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
                            roDepth.imageView = opDepth.view;
                            roDepth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;
                            roDepth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                            roDepth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
                            auto riOd = vkInfo<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
                            riOd.renderArea.extent = {res.w, res.h};
                            riOd.layerCount = 1;
                            riOd.colorAttachmentCount = 1;
                            riOd.pColorAttachments = &odAtt;
                            riOd.pDepthAttachment = &roDepth;
                            vkCmdBeginRendering(cmd, &riOd);
                            vkCmdSetViewport(cmd, 0, 1, &vpObj);
                            vkCmdSetScissor(cmd, 0, 1, &sc);
                            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, msaaOptDepthPipe);
                            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
                            vkCmdDraw(cmd, totalSegs * 6u, 1, 0, 0);
                            vkCmdEndRendering(cmd);

                            imageBarrier(cmd, msaaOptDepth, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                            imageBarrier(cmd, opDepth, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                        }
                        if (doTimers) timers.mark(cmd, 1);

                        auto idAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
                        idAtt.imageView = msaaId.view;
                        idAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                        idAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                        idAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                        auto dAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
                        dAtt.imageView = msaaDepth.view;
                        dAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
                        dAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                        dAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                        dAtt.clearValue.depthStencil.depth = 0.f;

                        // Pass 1b: opaque head 4x MSAA depth + strand 4x MSAA visibility IDs.
                        auto riDepth = vkInfo<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
                        riDepth.renderArea.extent = {res.w, res.h};
                        riDepth.layerCount = 1;
                        riDepth.pDepthAttachment = &dAtt;
                        vkCmdBeginRendering(cmd, &riDepth);
                        vkCmdSetViewport(cmd, 0, 1, &vpObj);
                        vkCmdSetScissor(cmd, 0, 1, &sc);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, opaqueMsaaDepthPipe);
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
                        vkCmdDraw(cmd, static_cast<uint32_t>(opaqueVerts.size()), 1, 0, 0);
                        vkCmdEndRendering(cmd);

                        imageBarrier(cmd, msaaDepth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                     VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                                     VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

                        dAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                        auto riHair = vkInfo<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
                        riHair.renderArea.extent = {res.w, res.h};
                        riHair.layerCount = 1;
                        riHair.colorAttachmentCount = 1;
                        riHair.pColorAttachments = &idAtt;
                        riHair.pDepthAttachment = &dAtt;
                        vkCmdBeginRendering(cmd, &riHair);
                        vkCmdSetViewport(cmd, 0, 1, &vpObj);
                        vkCmdSetScissor(cmd, 0, 1, &sc);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, msaaStrandPipe);
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
                        vkCmdDraw(cmd, totalSegs * 6u, 1, 0, 0);
                        vkCmdEndRendering(cmd);
                        if (doTimers) timers.mark(cmd, 2);

                        imageBarrier(cmd, msaaId, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                        imageBarrier(cmd, msaaDepth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, msaaResolvePipe);
                        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
                        vkCmdDispatch(cmd, (res.w + 7u) / 8u, (res.h + 7u) / 8u, 1);
                        if (doTimers) timers.mark(cmd, 3);
                    };

                    std::vector<double> optMs, msaaRastMs, msaaResMs, msaaTotMs;
                    for (uint32_t f = 0; f < opt.warmup + opt.frames; ++f) {
                        auto cmd = runner.begin();
                        recordMsaaFrame(cmd, true, true);
                        runner.finish(tag);
                        if (f >= opt.warmup) {
                            auto ts = timers.read(4u, tag);
                            optMs.push_back(timers.deltaMs(ts, 0, 1));
                            msaaRastMs.push_back(timers.deltaMs(ts, 1, 2));
                            msaaResMs.push_back(timers.deltaMs(ts, 2, 3));
                            msaaTotMs.push_back(timers.deltaMs(ts, 0, 3));
                        }
                    }
                    Stats odS = summarize(optMs), rs = summarize(msaaRastMs), resS = summarize(msaaResMs), ts = summarize(msaaTotMs);
                    printRow(tag, ts, "opt=" + std::to_string(odS.mean).substr(0, 5) +
                             " id=" + std::to_string(rs.mean).substr(0, 5) +
                             " res=" + std::to_string(resS.mean).substr(0, 5));
                    results.push_back({
                        {"kind", "msaa4x_vis"}, {"resolution", res.tag}, {"distance", dc.tag},
                        {"strands", strands}, {"shaded", testShaded},
                        {"opt_depth", statsJson(odS)}, {"raster", statsJson(rs)},
                        {"resolve", statsJson(resS)}, {"total", statsJson(ts)},
                    });

                    // Capture 4x MSAA comparison frame pair (standalone optDepth + MSAA IDs) on 1080p 50k.
                    if (res.w == 1920u && strands == 50000u) {
                        auto imgA = readOutputPng();
                        Camera camB = cam;
                        camB.eye.x += 0.0026f * dc.dist;
                        camB.aimAt({0.f, -0.03f, 0.f});
                        DrawParams dpB = dp;
                        dpB.vp = camB.viewProjection(aspect);
                        dpB.eye = {camB.eye, dp.eye.w};
                        renderOpaque(camB, dpB);
                        paramBuf.write(&dpB, sizeof(dpB));
                        {
                            auto cmd = runner.begin();
                            recordMsaaFrame(cmd, false, true);
                            runner.finish(tag + " frame B");
                        }
                        auto imgB = readOutputPng();
                        saveCropAndDiff(opt.outDir, std::string("msaa4x_") + dc.tag, res.w, res.h,
                                        imgA, imgB, dp.cropMinX, dp.cropMinY, dp.cropW, dp.cropH);
                        renderOpaque(cam, dp);

                        // Capture true-physical-width 4x MSAA at follow distance to visually verify dot breakup!
                        if (dc.dist > 2.0f) {
                            DrawParams dpTrue = dp;
                            dpTrue.msaaTrueWidth = 1u;
                            paramBuf.write(&dpTrue, sizeof(dpTrue));
                            {
                                auto c2 = runner.begin();
                                recordMsaaFrame(c2, false, false);
                                runner.finish(tag + " true-width");
                            }
                            auto imgTrue = readOutputPng();
                            saveCropAndDiff(opt.outDir, "msaa4x_truewidth_follow", res.w, res.h,
                                            imgTrue, imgTrue, dp.cropMinX, dp.cropMinY, dp.cropW, dp.cropH);
                        }
                    }
                }
            }
        }
    }
    return results;
}
} // namespace bench
