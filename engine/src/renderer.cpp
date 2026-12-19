#include "renderer.hpp"
#include "shadow_boxes.hpp"
#include "skin_lut.hpp"
#include <tatara/wind.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include "daylight.hpp"

namespace tatara {
namespace {
constexpr VkFormat half4 = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat rgba = VK_FORMAT_R8G8B8A8_UNORM;
constexpr VkFormat depthFormat = VK_FORMAT_D32_SFLOAT;
constexpr std::array surfaceFormats{VK_FORMAT_R8G8B8A8_SRGB, half4, half4, VK_FORMAT_R8G8_UNORM, half4};

struct FrameData {
    glm::mat4 vp, inverseVP, previousVP;
    glm::vec4 eyeHours, sun, sunTint, size, outputSize, prevSize, allocSize, jitter, skyLight, groundLight;
    glm::uvec4 controls;
    glm::vec4 lights[LightPicker::capacity], intensity[LightPicker::capacity];
    glm::uvec4 sources[LightPicker::capacity / 4];
    glm::vec4 air;
    glm::vec4 projInfo;
    glm::uvec4 clearBounds;
    glm::vec4 eyeParams0, eyeParams1;
    WindField wind;
};
static_assert(sizeof(WindField) == 64);
static_assert(sizeof(EyeExposure) == 16);

struct ShadowStateData {
    glm::vec4 previousSun;
    glm::vec4 projInfo;
    glm::vec4 prevSizeJitter;
    glm::uvec4 flags;
};

static_assert(sizeof(ShadowStateData) == 64);

void expandBox(const glm::mat4& transform, const glm::vec3& lo, const glm::vec3& hi,
               glm::vec3& outLo, glm::vec3& outHi) {
    for (int i = 0; i < 8; ++i) {
        glm::vec3 corner{i & 1 ? hi.x : lo.x, i & 2 ? hi.y : lo.y, i & 4 ? hi.z : lo.z};
        glm::vec3 world = glm::vec3(transform * glm::vec4(corner, 1.f));
        outLo = glm::min(outLo, world);
        outHi = glm::max(outHi, world);
    }
}

VkRenderingAttachmentInfo attachment(ImageView image, bool depth) {
    auto a = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
    a.imageView = image.view;
    a.imageLayout = depth ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    if (depth) a.clearValue.depthStencil.depth = 0;
    return a;
}

void beginRendering(VkCommandBuffer cmd, VkExtent2D size, std::span<const VkRenderingAttachmentInfo> colors,
                    const VkRenderingAttachmentInfo* depth = nullptr) {
    auto info = vkInfo<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
    info.renderArea.extent = size;
    info.layerCount = 1;
    info.colorAttachmentCount = static_cast<uint32_t>(colors.size());
    info.pColorAttachments = colors.data();
    info.pDepthAttachment = depth;
    vkCmdBeginRendering(cmd, &info);
    VkViewport viewport{0, 0, static_cast<float>(size.width), static_cast<float>(size.height), 0, 1};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &info.renderArea);
}
} // namespace

Renderer::Renderer(Gpu& gpu, Scene& scene, const Options& options)
    : settings(options.settings), gpu_(gpu), scene_(scene), options_(options), scale(options.renderScale),
      world(gpu), acceleration(gpu), programs(gpu) {
    world.load(scene);
    acceleration.create(world);
    frame.create(gpu, sizeof(FrameData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Memory::upload);
    programs.create(world);
    programs.buffer(Binding::frame, frame);
    programs.buffer(Binding::vertices, world.vertices);
    if (world.skinCount) {
        programs.buffer(Binding::bindPose, world.bindPose);
        programs.buffer(Binding::palette, world.palette);
        skinPass = programs.compute("skinCS");
    }
    if (world.windCount) {
        programs.buffer(Binding::windRest, world.windRest);
        programs.buffer(Binding::windPlacements, world.windPlacements);
        windPass = programs.compute("windCS");
    } else {
        programs.buffer(Binding::windRest, world.vertices);
        programs.buffer(Binding::windPlacements, world.vertices);
    }
    // The cooked shader also runs on fully rigid scenes. It skips this
    // binding for static meshes, but the descriptor must still be valid.
    programs.buffer(Binding::previousPositions,
                    (world.skinCount || world.windCount) ? world.previousPositions : world.vertices);
    programs.buffer(Binding::indices, world.indices);
    programs.buffer(Binding::materials, world.materials);
    programs.buffer(Binding::sky, world.sky);
    // Bind a valid descriptor even for scenes using only the sky model.
    const glm::vec2 clear{};
    std::span<const glm::vec2> stops = scene.air.stops;
    if (stops.empty()) stops = {&clear, 1};
    air.upload(gpu, std::as_bytes(stops), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    programs.buffer(Binding::air, air);
    if (world.hasSkin) {
        auto lut = buildSkinLut();
        skinLut.upload(gpu, std::as_bytes(std::span(lut)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        skinLightPass = programs.compute("skinLightCS");
        skinBlurXPass = programs.compute("skinBlurXCS");
    } else {
        const glm::vec4 zero{};
        skinLut.upload(gpu, std::as_bytes(std::span(&zero, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }
    programs.buffer(Binding::skinLut, skinLut);
    for (uint32_t i = 0; i < world.textures.size(); ++i)
        programs.image(Binding::textures, *world.textures[i], i);
    programs.sampler(Binding::sampler, world.sampler);
    shadowPass = programs.compute("shadowCS");
    if (options_.referenceShadowSamples) {
        shadowRefPass = programs.compute("shadowRefCS");
    } else {
        shadowState.create(gpu, sizeof(ShadowStateData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Memory::upload);
        shadowDirty.create(gpu, sizeof(ShadowCasterBoxData) * maxShadowDirtyBoxes,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::upload);
        programs.buffer(Binding::shadowState, shadowState);
        programs.buffer(Binding::shadowDirty, shadowDirty);
        shadowResolvePass = programs.compute("shadowResolveCS");
        shadowFilterPass = programs.compute("shadowFilterCS");
    }
    indirectPass = programs.compute("indirectCS");
    reconstructPass = programs.compute("reconstructCS");
    reflectionPass = programs.compute("reflectionCS");
    auto formats = std::span(surfaceFormats).first(world.compressedBytes ? 5 : 4);
    surfacePass = programs.graphics("surfaceVS", "surfacePS", formats, depthFormat);
    if (std::ranges::any_of(world.ranges, &MeshRange::masked))
        maskedPass = programs.graphics("surfaceVS", "maskedPS", formats, depthFormat);
    if (world.hasClear)
        eyePass = programs.graphics("eyeVS", "eyePS", std::array{half4, half4}, depthFormat, false, false, true);
    if (world.hasShortHair)
        shortHairPass = programs.graphics("shortHairVS", "shortHairPS", std::array{half4, half4}, depthFormat,
                                          false, false, true);
    lightPass = programs.compute("lightingCS");
    temporalPass = programs.compute("temporalCS");
    eyeHistogramPass = programs.compute("eyeHistogramCS");
    eyeAdaptPass = programs.compute("eyeAdaptCS");
    bloomPass = programs.compute("bloomCS");
    picturePass = programs.graphics("displayVS", "displayPS", std::array{rgba});
    {
        std::array<uint32_t, eyeHistogramBins> zeroHist{};
        eyeHistogram.upload(gpu, std::as_bytes(std::span(zeroHist)),
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        const EyeExposure initEye{std::exp2(scene.exposureStops), scene.exposureStops, 0.f, scene.exposureStops};
        eyeExposure.upload(gpu, std::as_bytes(std::span(&initEye, 1)),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        eyeExposureReadback.create(gpu, sizeof(EyeExposure), VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
        programs.buffer(Binding::eyeHistogram, eyeHistogram);
        programs.buffer(Binding::eyeExposure, eyeExposure);
    }
    if (gpu.surface) inspector = std::make_unique<Overlay>(gpu_, programs);
}

void Renderer::resize(VkExtent2D size, VkFormat format, bool windowed, bool withPicture) {
    if (displayFormat != format) {
        displayPass = format == rgba ? picturePass : programs.graphics("displayVS", "displayPS", std::array{format});
        scalePass = programs.graphics("displayVS", "scalePS", std::array{format});
        if (inspector) inspector->configure(format);
        displayFormat = format;
    }
    windowed_ = windowed;
    graphHasPicture_ = withPicture;
    graph = std::make_unique<FrameGraph>(gpu_);
    const bool poisonMargin = options_.poisonMargin != MarginPoison::none;
    const VkImageUsageFlags marginUsage = poisonMargin ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_DST_BIT) : 0u;
    VkImageUsageFlags historyUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | marginUsage;
    if (!windowed) historyUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (options_.poisonFrame) historyUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    for (auto& image : history) {
        image = std::make_unique<Image>(gpu_);
        image->create(size, half4, historyUsage);
    }
    for (auto& image : indirectHistory) {
        image = std::make_unique<Image>(gpu_);
        VkExtent2D half{(size.width + 1) / 2, (size.height + 1) / 2};
        image->create(half, half4, historyUsage);
    }
    if (!options_.referenceShadowSamples) {
        VkImageUsageFlags shadowUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | marginUsage;
        if (options_.poisonFrame) shadowUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        for (auto& image : shadowHistory) {
            image = std::make_unique<Image>(gpu_);
            image->create(size, half4, shadowUsage);
        }
        for (auto& image : shadowGuide) {
            image = std::make_unique<Image>(gpu_);
            image->create(size, VK_FORMAT_R32_UINT,
                          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | marginUsage);
        }
        graph->input("Previous shadow guide", Access::undefined);
        graph->input("Previous shadow history", Access::undefined);
        graph->input("Shadow state", Access::buffer);
        graph->input("Shadow dirty", Access::buffer);
    }
    graph->input("History", Access::undefined);
    graph->input("Previous indirect", Access::undefined);
    graph->input("Camera", Access::buffer);
    if (world.skinCount || world.windCount) {
        std::vector<Use> deformUses{{"Camera", Access::buffer}, {"Geometry", Access::bufferWrite}};
        if (world.skinCount) {
            graph->input("Bind pose", Access::buffer);
            graph->input("Joints", Access::buffer);
            deformUses.push_back({"Bind pose", Access::buffer});
            deformUses.push_back({"Joints", Access::buffer});
        }
        if (world.windCount) {
            graph->input("Wind rest", Access::buffer);
            graph->input("Wind placements", Access::buffer);
            deformUses.push_back({"Wind rest", Access::buffer});
            deformUses.push_back({"Wind placements", Access::buffer});
        }
        graph->add("Deform", std::move(deformUses),
            [this](auto cmd) {
                if (world.skinCount) {
                    programs.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, skinPass);
                    vkCmdPushConstants(cmd, programs.layout, VK_SHADER_STAGE_ALL, 0, sizeof(world.skinCount), &world.skinCount);
                    vkCmdDispatch(cmd, (world.skinCount + 63) / 64, 1, 1);
                }
                if (world.windCount) {
                    programs.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, windPass);
                    for (uint32_t i = 0; i < static_cast<uint32_t>(world.windDispatchCounts.size()); ++i) {
                        if (!world.windPool.slotActive[i]) continue;
                        const uint32_t n = world.windDispatchCounts[i];
                        if (!n) continue;
                        vkCmdPushConstants(cmd, programs.layout, VK_SHADER_STAGE_ALL, 0, sizeof(i), &i);
                        vkCmdDispatch(cmd, (n + 63) / 64, 1, 1);
                    }
                }
            });
    } else graph->input("Geometry", Access::buffer);
    graph->input("Objects", Access::buffer);
    graph->input("Materials", Access::buffer);
    graph->input("Sky", Access::buffer);
    graph->input("Air", Access::buffer);
    graph->input("Textures", Access::sample);
    graph->transient("Base", surfaceFormats[0]);
    graph->transient("Normal", half4);
    graph->transient("Motion", half4);
    graph->transient("Optics", surfaceFormats[3]);
    graph->transient("Depth", depthFormat);
    graph->transient("Shadow", VK_FORMAT_R32_SFLOAT);
    if (!options_.referenceShadowSamples) graph->transient("Shadow raw", VK_FORMAT_R32_UINT);
    graph->transient("Bounce", half4, 2);
    graph->transient("Reflection", half4);
    graph->transient("Mirror", VK_FORMAT_R32G32B32A32_UINT);
    graph->transient("HDR", half4, 1, {}, marginUsage);
    graph->transient("Bloom", half4, 4, {}, marginUsage);
    if (windowed) {
        graph->add("Present", {{"Display", Access::present}}, {});
    } else {
        // A capture's output stays fixed even if the scene resizes during the run.
        if (!pixels.handle)
            pixels.create(gpu_, VkDeviceSize(outputSize.width) * outputSize.height * 4,
                          VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
        if (!hdrPixels.handle) {
            hdrPixels.create(gpu_, VkDeviceSize(outputSize.width) * outputSize.height * 8,
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
            indirectPixels.create(gpu_, VkDeviceSize((outputSize.width + 1) / 2) * ((outputSize.height + 1) / 2) * 8,
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
        }
        graph->transient("Display", format, 1, outputSize);
        graph->add("Readback", {{"Display", Access::copyFrom}, {"Resolved", Access::copyFrom},
                                {"Indirect", Access::copyFrom}, {"Pixels", Access::readback}},
                   [this](auto cmd) { readback(cmd); });
        // Make copy writes available to the host before the submission
        // fence is signalled. The mapped allocation is invalidated on read.
        graph->add("Host read", {{"Pixels", Access::hostRead}}, {});
    }
    const bool adaptEye = eyeAdaptActive();
    std::vector<Use> toneUses{{"Camera", Access::buffer}, {"Resolved", Access::sample}, {"Base", Access::sample},
        {"Normal", Access::sample}, {"Motion", Access::sample}, {"Shadow", Access::sample}, {"Depth", Access::depthRead},
        {"Reflection", Access::sample}, {"Mirror", Access::sample}, {"Bloom", Access::sample}};
    if (world.hasClear) toneUses.push_back({"Optics glint", Access::sample});
    if (adaptEye) toneUses.push_back({"Eye exposure", Access::buffer});
    std::vector<Use> displayUses = toneUses;
    if (withPicture) {
        graph->transient("Picture", rgba, 1, {}, marginUsage);
        auto tmUses = toneUses;
        tmUses.push_back({"Picture", Access::color});
        graph->add("Tone map", std::move(tmUses), [this](auto cmd) {
            if (renderSize.width != outputSize.width || renderSize.height != outputSize.height)
                composite(cmd, picturePass, false);
        });
        displayUses.push_back({"Picture", Access::sample});
    }
    displayUses.push_back({"Display", Access::color});
    if (inspector) {
        graph->input("Font", Access::sample);
        graph->input("Inspector geometry", Access::buffer);
        displayUses.push_back({"Font", Access::sample});
        displayUses.push_back({"Inspector geometry", Access::buffer});
    }
    graph->add("Display", std::move(displayUses), [this, withPicture](auto cmd) {
        const bool isScaled = withPicture && (renderSize.width != outputSize.width || renderSize.height != outputSize.height);
        composite(cmd, isScaled ? scalePass : displayPass, true);
    });
    std::vector<Use> bloomUses{{"Camera", Access::buffer}, {"Resolved", Access::sample}, {"Bloom", Access::storage}};
    if (world.hasClear) bloomUses.push_back({"Optics glint", Access::sample});
    if (adaptEye) {
        bloomUses.push_back({"Eye exposure", Access::buffer});
        graph->add("Eye histogram", {{"Camera", Access::buffer}, {"Resolved", Access::sample},
            {"Depth", Access::depthRead}, {"Eye histogram", Access::bufferWrite}},
            [this](auto cmd) {
                programs.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, eyeHistogramPass);
                const uint32_t tile = 64u * eyeMeterStride;
                vkCmdDispatch(cmd, (renderSize.width + tile - 1u) / tile,
                              (renderSize.height + tile - 1u) / tile, 1u);
            });
        graph->add("Eye adapt", {{"Camera", Access::buffer}, {"Eye histogram", Access::buffer},
            {"Eye exposure", Access::bufferWrite}},
            [this](auto cmd) {
                auto waw = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
                waw.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                waw.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                waw.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                waw.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &waw;
                vkCmdPipelineBarrier2(cmd, &dep);
                programs.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, eyeAdaptPass);
                vkCmdDispatch(cmd, 1u, 1u, 1u);
                auto toCopy = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
                toCopy.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                toCopy.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                toCopy.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                toCopy.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                dep.pMemoryBarriers = &toCopy;
                vkCmdPipelineBarrier2(cmd, &dep);
                VkBufferCopy region{0, 0, sizeof(EyeExposure)};
                vkCmdCopyBuffer(cmd, eyeExposure.handle, eyeExposureReadback.handle, 1, &region);
                auto toHost = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
                toHost.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                toHost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                toHost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
                toHost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
                dep.pMemoryBarriers = &toHost;
                vkCmdPipelineBarrier2(cmd, &dep);
            });
    }
    graph->add("Bloom", std::move(bloomUses), [this](auto cmd) { dispatch(cmd, bloomPass, 4); });
    std::vector<Use> temporalUses{{"Camera", Access::buffer}, {"HDR", Access::sample}, {"Motion", Access::sample},
        {"Shadow", Access::sample}, {"Indirect", Access::sample}, {"Reflection", Access::sample},
        {"Mirror", Access::sample}, {"History", Access::sample}, {"Resolved", Access::storage}};
    if (world.hasClear) temporalUses.push_back({"Optics trans", Access::sample});
    graph->add("Temporal AA", std::move(temporalUses), [this](auto cmd) { dispatch(cmd, temporalPass); });
    // Candidate triangles in every ray pass can now read geometry, UVs and alpha.
    auto rayInputs = [](std::vector<Use> uses) {
        uses.insert(uses.end(), {{"Camera", Access::buffer}, {"Depth", Access::depthRead}, {"Normal", Access::sample},
            {"Scene", Access::query}, {"Geometry", Access::buffer}, {"Objects", Access::buffer},
            {"Materials", Access::buffer}, {"Textures", Access::sample}});
        return uses;
    };
    auto lightUses = rayInputs({{"Base", Access::sample}, {"Motion", Access::sample}, {"Shadow", Access::sample},
        {"Optics", Access::sample}, {"Indirect", Access::sample}, {"Reflection", Access::sample}, {"Mirror", Access::sample},
        {"Sky", Access::buffer}, {"Air", Access::buffer}, {"Previous indirect", Access::sample}, {"HDR", Access::storage}});
    std::vector<Use> surfaceUses{{"Camera", Access::buffer}, {"Geometry", Access::buffer}, {"Objects", Access::buffer},
        {"Materials", Access::buffer}, {"Textures", Access::sample}, {"Base", Access::color}, {"Normal", Access::color},
        {"Motion", Access::color}, {"Optics", Access::color}, {"Depth", Access::depth}};
    if (world.compressedBytes) {
        graph->transient("Emission", surfaceFormats[4]);
        surfaceUses.push_back({"Emission", Access::color});
        lightUses.push_back({"Emission", Access::sample});
    }
    if (world.hasSkin) {
        graph->input("Skin LUT", Access::buffer);
        graph->transient("Skin D", half4);
        graph->transient("Skin X", half4);
        graph->transient("Skin sharp", half4);
        auto skinLightUses = rayInputs({{"Base", Access::sample}, {"Motion", Access::sample},
            {"Shadow", Access::sample}, {"Optics", Access::sample}, {"Indirect", Access::sample},
            {"Reflection", Access::sample}, {"Mirror", Access::sample}, {"Sky", Access::buffer},
            {"Air", Access::buffer}, {"Previous indirect", Access::sample}, {"Emission", Access::sample},
            {"Skin LUT", Access::buffer}, {"Skin D", Access::storage}, {"Skin sharp", Access::storage}});
        auto dispatchSkin = [this](VkCommandBuffer cmd, VkPipeline pipeline) {
            if (skinRect.x >= skinRect.z || skinRect.y >= skinRect.w) return;
            programs.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            const uint32_t rect[4]{skinRect.x, skinRect.y, skinRect.z, skinRect.w};
            vkCmdPushConstants(cmd, programs.layout, VK_SHADER_STAGE_ALL, 0, sizeof(rect), rect);
            vkCmdDispatch(cmd, (skinRect.z - skinRect.x + 7u) / 8u, (skinRect.w - skinRect.y + 7u) / 8u, 1u);
        };
        graph->add("Skin light", std::move(skinLightUses),
            [this, dispatchSkin](auto cmd) { dispatchSkin(cmd, skinLightPass); });
        graph->add("Skin X", {{"Camera", Access::buffer}, {"Depth", Access::depthRead}, {"Base", Access::sample},
            {"Normal", Access::sample}, {"Motion", Access::sample}, {"Optics", Access::sample},
            {"Emission", Access::sample}, {"Skin LUT", Access::buffer}, {"Skin D", Access::sample},
            {"Skin X", Access::storage}},
            [this, dispatchSkin](auto cmd) { dispatchSkin(cmd, skinBlurXPass); });
        lightUses.push_back({"Skin LUT", Access::buffer});
        lightUses.push_back({"Skin D", Access::sample});
        lightUses.push_back({"Skin X", Access::sample});
        lightUses.push_back({"Skin sharp", Access::sample});
    }
    graph->add("Lighting", std::move(lightUses), [this](auto cmd) { dispatch(cmd, lightPass); });
    if (world.hasClear) {
        graph->transient("Optics trans", half4);
        graph->transient("Optics glint", half4);
        auto clearUses = rayInputs({{"HDR", Access::sample}, {"Motion", Access::sample}, {"Base", Access::sample},
            {"Optics", Access::sample}, {"Indirect", Access::sample}, {"Emission", Access::sample},
            {"Sky", Access::buffer}, {"Air", Access::buffer}, {"Previous indirect", Access::sample},
            {"Optics trans", Access::color}, {"Optics glint", Access::color}});
        graph->add("Clear eyes", std::move(clearUses), [this](auto cmd) { clearEyes(cmd); });
    }
    if (options_.referenceShadowSamples) {
        graph->add("Sun shadows", rayInputs({{"Optics", Access::sample}, {"Shadow", Access::storage}}),
            [this](auto cmd) {
                const uint32_t total = options_.referenceShadowSamples;
                constexpr uint32_t chunk = 256;
                for (uint32_t first = 0; first < total; first += chunk) {
                    if (first > 0) {
                        auto barrier = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
                        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                        barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                        barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                        auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
                        dep.memoryBarrierCount = 1;
                        dep.pMemoryBarriers = &barrier;
                        vkCmdPipelineBarrier2(cmd, &dep);
                    }
                    const uint32_t push[4]{total, options_.referenceShadowSeed, first, std::min(chunk, total - first)};
                    vkCmdPushConstants(cmd, programs.layout, VK_SHADER_STAGE_ALL, 0, sizeof(push), push);
                    dispatch(cmd, shadowRefPass);
                }
            });
    } else {
        auto shadowUses = rayInputs({{"Optics", Access::sample}, {"Motion", Access::sample},
            {"Shadow state", Access::buffer}, {"Shadow raw", Access::storage}, {"Shadow guide", Access::storage}});
        if (world.compressedBytes) shadowUses.push_back({"Base", Access::sample});
        graph->add("Sun shadows", std::move(shadowUses), [this](auto cmd) { dispatch(cmd, shadowPass); });
        graph->add("Shadow resolve", {{"Camera", Access::buffer}, {"Shadow state", Access::buffer},
            {"Shadow dirty", Access::buffer}, {"Motion", Access::sample}, {"Shadow raw", Access::sample},
            {"Shadow guide", Access::sample}, {"Previous shadow guide", Access::sample},
            {"Previous shadow history", Access::sample}, {"Shadow history", Access::storage}},
            [this](auto cmd) { dispatch(cmd, shadowResolvePass); });
        graph->add("Shadow filter", {{"Camera", Access::buffer}, {"Shadow state", Access::buffer},
            {"Shadow guide", Access::sample}, {"Shadow history", Access::sample}, {"Shadow", Access::storage}},
            [this](auto cmd) { dispatch(cmd, shadowFilterPass); });
    }
    graph->add("Indirect", rayInputs({{"Sky", Access::buffer}, {"Motion", Access::sample},
        {"Previous indirect", Access::sample}, {"Bounce", Access::storage}}),
        [this](auto cmd) { dispatch(cmd, indirectPass, 2); });
    graph->add("Reconstruct", {{"Camera", Access::buffer}, {"Depth", Access::depthRead}, {"Normal", Access::sample},
        {"Motion", Access::sample}, {"Previous indirect", Access::sample}, {"Bounce", Access::sample},
        {"Indirect", Access::storage}}, [this](auto cmd) { dispatch(cmd, reconstructPass, 2); });
    auto reflectionUses = rayInputs({{"Sky", Access::buffer}, {"Air", Access::buffer},
        {"Reflection", Access::storage}, {"Previous indirect", Access::sample}, {"Mirror", Access::storage}});
    if (world.compressedBytes) reflectionUses.push_back({"Motion", Access::sample});
    graph->add("Reflections", std::move(reflectionUses), [this](auto cmd) { dispatch(cmd, reflectionPass); });
    graph->add("Instances", {{"Objects", Access::buffer}, {"Geometry", Access::buffer}, {"Scene", Access::build}},
        [this](auto cmd) { acceleration.update(cmd, world); });
    graph->add("Surfaces", std::move(surfaceUses), [this](auto cmd) { surfaces(cmd); });
    graph->compile(windowed ? "Present" : "Host read", size);
    if (!options_.dumpGraph.empty()) graph->dump(options_.dumpGraph);
    if (withPicture) programs.image(Binding::picture, graph->image("Picture"));
    programs.image(Binding::albedo, graph->image("Base"));
    programs.image(Binding::normal, graph->image("Normal"));
    programs.image(Binding::motion, graph->image("Motion"));
    programs.image(Binding::optics, graph->image("Optics"));
    if (world.compressedBytes) programs.image(Binding::emission, graph->image("Emission"));
    programs.image(Binding::depth, graph->image("Depth"));
    programs.image(Binding::shadowWrite, graph->image("Shadow"));
    programs.image(Binding::shadow, graph->image("Shadow"));
    if (!options_.referenceShadowSamples) {
        programs.image(Binding::shadowRawWrite, graph->image("Shadow raw"));
        programs.image(Binding::shadowRaw, graph->image("Shadow raw"));
    }
    programs.image(Binding::bounceWrite, graph->image("Bounce"));
    programs.image(Binding::bounce, graph->image("Bounce"));
    programs.image(Binding::reflectionWrite, graph->image("Reflection"));
    programs.image(Binding::reflection, graph->image("Reflection"));
    programs.image(Binding::mirrorWrite, graph->image("Mirror"));
    programs.image(Binding::mirror, graph->image("Mirror"));
    programs.image(Binding::hdrWrite, graph->image("HDR"));
    programs.image(Binding::hdr, graph->image("HDR"));
    programs.image(Binding::bloomWrite, graph->image("Bloom"));
    programs.image(Binding::bloom, graph->image("Bloom"));
    if (world.hasSkin) {
        programs.image(Binding::skinDWrite, graph->image("Skin D"));
        programs.image(Binding::skinD, graph->image("Skin D"));
        programs.image(Binding::skinXWrite, graph->image("Skin X"));
        programs.image(Binding::skinX, graph->image("Skin X"));
        programs.image(Binding::skinSharpWrite, graph->image("Skin sharp"));
        programs.image(Binding::skinSharp, graph->image("Skin sharp"));
    } else {
        // Bind valid sampled images so cooked shaders never reference an unbound descriptor.
        auto dummy = graph->image("Base");
        programs.image(Binding::skinD, dummy);
        programs.image(Binding::skinX, dummy);
        programs.image(Binding::skinSharp, dummy);
    }
    if (world.hasClear) {
        programs.image(Binding::opticsTrans, graph->image("Optics trans"));
        programs.image(Binding::opticsGlint, graph->image("Optics glint"));
    } else {
        auto dummy = graph->image("Base");
        programs.image(Binding::opticsTrans, dummy);
        programs.image(Binding::opticsGlint, dummy);
    }
}

void Renderer::parameters(const Camera& camera, float dt) {
    auto size = renderSize;
    auto alloc = graph->size();
    float w = static_cast<float>(size.width), h = static_cast<float>(size.height);
    FrameData data{};
    float outW = static_cast<float>(outputSize.width), outH = static_cast<float>(outputSize.height);
    auto projection = camera.viewProjection(outW / outH);
    data.previousVP = frameNumber ? previousVP : projection;
    previousVP = projection;
    glm::mat4 shift{1};
    if (settings.filter && settings.view == View::lit) {
        // A centred rank-1 lattice. Every sixteen frames cover both
        // axes evenly without drifting when the render extent changes.
        auto sample = [this](uint32_t stride) {
            return (static_cast<float>((frameNumber * stride) % 16) + .5f) / 16.f - .5f;
        };
        data.jitter = {sample(7) / w, sample(11) / h, 0, 0};
        shift[3][0] = 2 * data.jitter.x;
        shift[3][1] = 2 * data.jitter.y;
    }
    data.vp = shift * projection;
    currentVP = data.vp;
    data.inverseVP = glm::inverse(data.vp);
    data.eyeHours = {camera.eye, settings.hours};
    const auto& env = scene_.environment;
    const auto daylight = lightingAt(env, scene_.sun, settings.hours);
    const float day = daylight.day;
    data.sun = {daylight.direction, daylight.irradiance};
    data.sunTint = {daylight.color, day};
    data.skyLight = {glm::mix(env.skyNight, env.skyDay, day), daylight.radius};
    data.groundLight = {glm::mix(env.groundNight, env.groundDay, day), daylight.reference};
    data.air = {scene_.air.color, static_cast<float>(scene_.air.stops.size())};
    const float projScale = 1.f / std::tan(.5f * glm::radians(camera.verticalFov));
    const float fy = .5f * h * projScale;
    const float fx = .5f * w * projScale / (outW / outH);
    data.projInfo = {fy, fx, .045f, scene_.wind.time};
    data.wind = makeWindField(scene_.wind.direction, scene_.wind.strength, scene_.wind.origin, scene_.wind.time);
    clearRect = {size.width, size.height, 0u, 0u};
    if (world.hasClear && settings.view == View::lit) {
        float minX = w, minY = h, maxX = 0.f, maxY = 0.f;
        for (const auto& draw : world.draws) {
            const auto& range = world.ranges[draw.meshIndex()];
            if (!range.clear && !range.shortHairIndexCount) continue;
            for (const auto& bound : range.clearBounds) {
                glm::mat4 xform = draw.transform;
                if (bound.joint != UINT32_MAX && bound.joint < scene_.joints.size())
                    xform = xform * scene_.joints[bound.joint];
                const glm::vec3 center = glm::vec3(xform * glm::vec4(bound.center, 1.f));
                const float scaleMax = std::max({glm::length(glm::vec3(xform[0])),
                                                 glm::length(glm::vec3(xform[1])),
                                                 glm::length(glm::vec3(xform[2]))});
                const float rWorld = bound.radius * scaleMax;
                const glm::vec4 clip = data.vp * glm::vec4(center, 1.f);
                if (clip.w <= -rWorld) continue;
                const float z = std::max(.05f, clip.w);
                const float cx = (.5f * clip.x / z + .5f) * w;
                const float cy = (.5f * clip.y / z + .5f) * h;
                const float rx = rWorld * fx / z + 6.f;
                const float ry = rWorld * fy / z + 6.f;
                minX = std::min(minX, cx - rx);
                minY = std::min(minY, cy - ry);
                maxX = std::max(maxX, cx + rx);
                maxY = std::max(maxY, cy + ry);
            }
        }
        const uint32_t x0 = static_cast<uint32_t>(std::clamp(std::floor(minX), 0.f, w));
        const uint32_t y0 = static_cast<uint32_t>(std::clamp(std::floor(minY), 0.f, h));
        const uint32_t x1 = static_cast<uint32_t>(std::clamp(std::ceil(maxX), 0.f, w));
        const uint32_t y1 = static_cast<uint32_t>(std::clamp(std::ceil(maxY), 0.f, h));
        if (x0 < x1 && y0 < y1) clearRect = {x0, y0, x1, y1};
    }
    data.clearBounds = clearRect;
    skinRect = {size.width, size.height, 0u, 0u};
    if (world.hasSkin && settings.view == View::lit) {
        float sMinX = w, sMinY = h, sMaxX = 0.f, sMaxY = 0.f;
        bool fullScreen = false;
        for (const auto& draw : world.draws) {
            const auto& range = world.ranges[draw.meshIndex()];
            if (!range.hasSkin || range.clear || !draw.indexCount) continue;
            glm::vec3 lo(std::numeric_limits<float>::infinity()), hi(-std::numeric_limits<float>::infinity());
            expandBox(draw.transform, range.minBounds, range.maxBounds, lo, hi);
            if (!std::isfinite(lo.x)) continue;
            const float pad = range.skinned ? 0.65f : 0.05f;
            lo -= glm::vec3(pad);
            hi += glm::vec3(pad);
            int front = 0;
            for (int ci = 0; ci < 8; ++ci) {
                const glm::vec3 pt{ci & 1 ? hi.x : lo.x, ci & 2 ? hi.y : lo.y, ci & 4 ? hi.z : lo.z};
                const glm::vec4 clip = data.vp * glm::vec4(pt, 1.f);
                if (clip.w > 0.05f) {
                    ++front;
                    const float sx = (.5f * clip.x / clip.w + .5f) * w;
                    const float sy = (.5f * clip.y / clip.w + .5f) * h;
                    sMinX = std::min(sMinX, sx - 40.f);
                    sMinY = std::min(sMinY, sy - 40.f);
                    sMaxX = std::max(sMaxX, sx + 40.f);
                    sMaxY = std::max(sMaxY, sy + 40.f);
                }
            }
            if (front > 0 && front < 8) {
                fullScreen = true;
                break;
            }
        }
        if (fullScreen) {
            skinRect = {0u, 0u, size.width, size.height};
        } else {
            const uint32_t sx0 = static_cast<uint32_t>(std::clamp(std::floor(sMinX), 0.f, w));
            const uint32_t sy0 = static_cast<uint32_t>(std::clamp(std::floor(sMinY), 0.f, h));
            const uint32_t sx1 = static_cast<uint32_t>(std::clamp(std::ceil(sMaxX), 0.f, w));
            const uint32_t sy1 = static_cast<uint32_t>(std::clamp(std::ceil(sMaxY), 0.f, h));
            if (sx0 < sx1 && sy0 < sy1) skinRect = {sx0, sy0, sx1, sy1};
        }
    }
    data.size = {w, h, 1 / w, 1 / h};
    data.outputSize = {outW, outH, 1 / outW, 1 / outH};
    const VkExtent2D prevSz = frameNumber ? previousRenderSize : size;
    const float prevW = static_cast<float>(prevSz.width), prevH = static_cast<float>(prevSz.height);
    const float allocW = static_cast<float>(alloc.width), allocH = static_cast<float>(alloc.height);
    data.prevSize = {prevW, prevH, 1 / prevW, 1 / prevH};
    data.allocSize = {allocW, allocH, 1 / allocW, 1 / allocH};
    uint32_t effects = (settings.shadows ? Effect::shadows : 0u) | (settings.indirect ? Effect::indirect : 0u) |
                       (settings.reflections ? Effect::reflections : 0u) | (settings.filter ? Effect::filter : 0u);
    // A held time key should still get antialiasing as the light changes.
    float delta = std::abs(previousSettings.hours - settings.hours);
    previousSettings.hours = settings.hours;
    const glm::vec3 forward = camera.forward();
    const float eyeJump = frameNumber ? glm::length(camera.eye - previousEye) : 0.f;
    const float cosTurn = frameNumber ? glm::clamp(glm::dot(forward, previousForward), -1.f, 1.f) : 1.f;
    // Shared camera-cut signal (ADR 0022): first frame, settings/time jump,
    // displacement > 5 m in one frame, or view turn > 120 deg in one frame
    // (preserving reprojected history across ordinary fast orbit swings).
    const bool settingsValid = frameNumber && previousSettings == settings && std::min(delta, 24 - delta) < .125f;
    cameraCut_ = !settingsValid || eyeJump > 5.f || cosTurn < -0.5f;
    const bool valid = !cameraCut_;
    data.controls = {frameNumber, effects, static_cast<uint32_t>(settings.view), valid ? 1u : 0u};
    data.jitter.z = delta > 0 ? .32f : 0.f;
    data.jitter.w = std::exp2(scene_.exposureStops);
    const float eyeAnchor = scene_.hasEyeAnchor
        ? scene_.eyeAnchorLog2
        : eyeDefaultAnchorLog2(scene_.exposureStops);
    const float eyeDt = (dt > 0.f && std::isfinite(dt)) ? std::clamp(dt, 1.f / 240.f, 0.25f) : (1.f / 60.f);
    data.eyeParams0 = {scene_.exposureStops, eyeAnchor, scene_.exposureRangeStops.x, scene_.exposureRangeStops.y};
    data.eyeParams1 = {eyeAdaptActive() ? 1.f : 0.f, eyeDt, 0.f, 0.f};
    previousSettings = settings;
    previousEye = camera.eye;
    previousForward = forward;
    size_t i = 0;
    for (const auto& light : lights.select(scene_, camera, outW / outH, day, dt)) {
        data.lights[i] = {light.position, 1.f / (light.range * light.range)};
        data.intensity[i] = {light.intensity, light.radius};
        data.sources[i / 4][i % 4] = light.instance;
        ++i;
    }
    frame.write(&data, sizeof(data));
    if (!options_.referenceShadowSamples) {
        ShadowStateData sdata{};
        const float aspect = outW / outH;
        const float sunDelta = frameNumber
            ? 2.f * std::asin(std::min(1.f, .5f * glm::length(daylight.direction - previousSunDir))) : 0.f;
        const bool sunMoved = frameNumber && (delta > 1e-6f || sunDelta > 1e-4f);
        const bool scaleChanged = frameNumber &&
            (previousRenderSize.width != size.width || previousRenderSize.height != size.height);
        ShadowDirtyList dirty;
        if (daylight.irradiance > 0.f) {
            // Project the camera frustum [0.045, 90 m] into the light basis so casters that
            // cannot cast a shadow into the visible frustum are culled conservatively.
            const glm::vec3 lightL = glm::normalize(daylight.direction);
            const glm::vec3 lightRef = std::abs(lightL.y) > 0.99f ? glm::vec3(0.f, 0.f, 1.f) : glm::vec3(0.f, 1.f, 0.f);
            const glm::vec3 lightU = glm::normalize(glm::cross(lightRef, lightL));
            const glm::vec3 lightV = glm::cross(lightL, lightU);
            const glm::mat4 invProj = glm::inverse(projection);
            const float tanSunRadius = std::tan(daylight.radius);
            float frustUMin = std::numeric_limits<float>::infinity(), frustUMax = -std::numeric_limits<float>::infinity();
            float frustVMin = std::numeric_limits<float>::infinity(), frustVMax = -std::numeric_limits<float>::infinity();
            float frustLMin = std::numeric_limits<float>::infinity();
            for (int ci = 0; ci < 8; ++ci) {
                const glm::vec4 clip{ci & 1 ? 1.f : -1.f, ci & 2 ? 1.f : -1.f, ci & 4 ? (0.045f / 90.f) : 1.f, 1.f};
                const glm::vec4 wp = invProj * clip;
                const glm::vec3 corner = glm::vec3(wp) / wp.w;
                frustUMin = std::min(frustUMin, glm::dot(corner, lightU));
                frustUMax = std::max(frustUMax, glm::dot(corner, lightU));
                frustVMin = std::min(frustVMin, glm::dot(corner, lightV));
                frustVMax = std::max(frustVMax, glm::dot(corner, lightV));
                frustLMin = std::min(frustLMin, glm::dot(corner, lightL));
            }
            const bool frustValid = std::isfinite(frustUMin) && std::isfinite(frustUMax) &&
                                    std::isfinite(frustVMin) && std::isfinite(frustVMax) && std::isfinite(frustLMin);
            auto inSunCorridor = [&](const glm::vec3& bLo, const glm::vec3& bHi) {
                if (!frustValid) return true;
                float uLo = std::numeric_limits<float>::infinity(), uHi = -std::numeric_limits<float>::infinity();
                float vLo = std::numeric_limits<float>::infinity(), vHi = -std::numeric_limits<float>::infinity();
                float lHi = -std::numeric_limits<float>::infinity();
                for (int ci = 0; ci < 8; ++ci) {
                    const glm::vec3 pt{ci & 1 ? bHi.x : bLo.x, ci & 2 ? bHi.y : bLo.y, ci & 4 ? bHi.z : bLo.z};
                    uLo = std::min(uLo, glm::dot(pt, lightU));
                    uHi = std::max(uHi, glm::dot(pt, lightU));
                    vLo = std::min(vLo, glm::dot(pt, lightV));
                    vHi = std::max(vHi, glm::dot(pt, lightV));
                    lHi = std::max(lHi, glm::dot(pt, lightL));
                }
                const float conePad = std::max(0.f, lHi - frustLMin) * tanSunRadius + 0.35f;
                return !(lHi < frustLMin - 0.1f || uHi + conePad < frustUMin || uLo - conePad > frustUMax ||
                         vHi + conePad < frustVMin || vLo - conePad > frustVMax);
            };
            // Coalesce multi-range draws (e.g. solid + masked ranges of one tree or character)
            // sharing a placement origin so every active moving/windy caster stays within budget.
            // maxPos.w encodes caster speed bound: -1 = fast (skinned/rigid), >0 = slow wind (m/frame).
            const float frameStep = (dt > 0.f && std::isfinite(dt)) ? std::clamp(dt, 1.f / 240.f, 1.f / 15.f) : (1.f / 60.f);
            auto jointsChanged = [&](const MeshRange& range) {
                if (!range.skinned || !range.jointCount) return false;
                if (previousJoints.size() != scene_.joints.size()) return true;
                const uint32_t end = std::min<uint32_t>(range.firstJoint + range.jointCount,
                                                        static_cast<uint32_t>(scene_.joints.size()));
                for (uint32_t j = range.firstJoint; j < end; ++j) {
                    const float* a = &scene_.joints[j][0][0];
                    const float* b = &previousJoints[j][0][0];
                    for (int k = 0; k < 16; ++k)
                        if (std::abs(a[k] - b[k]) > 1e-5f) return true;
                }
                return false;
            };
            for (const auto& draw : world.draws) {
                const auto& range = world.ranges[draw.meshIndex()];
                if (range.clear || !draw.indexCount) continue;
                const bool skinned = range.skinned;
                const bool moved = draw.transform != draw.previous;
                const bool skinnedMoving = skinned && (moved || jointsChanged(range));
                const bool windy = range.wind && range.windFade > 0.f && scene_.wind.strength > 0.f;
                if (!skinnedMoving && !windy && !moved) continue;
                glm::vec3 lo(std::numeric_limits<float>::infinity()), hi(-std::numeric_limits<float>::infinity());
                expandBox(draw.transform, range.minBounds, range.maxBounds, lo, hi);
                expandBox(draw.previous, range.minBounds, range.maxBounds, lo, hi);
                if (!std::isfinite(lo.x)) continue;
                if (skinnedMoving) {
                    // Conservative envelope for posed limb swing without per-joint rebuild.
                    const float pad = 0.65f;
                    lo -= glm::vec3(pad);
                    hi += glm::vec3(pad);
                } else if (windy) {
                    // Conservative envelope for vertex wind displacement on foliage crowns and cloth.
                    const float pad = 0.25f;
                    lo -= glm::vec3(pad);
                    hi += glm::vec3(pad);
                }
                if (!inSunCorridor(lo, hi)) continue;
                const bool fast = skinnedMoving || moved;
                const float boxStep = fast
                    ? -1.f
                    : std::clamp(windMaxSpeed(data.wind, range.windCloth) * range.windFade * frameStep +
                                 range.windFadeStep, 1e-5f, 0.25f);
                const glm::vec3 origin = glm::vec3(draw.transform[3]);
                const uint8_t kind = skinnedMoving ? 1u : (moved ? 3u : 2u);
                dirty.add(lo, hi, boxStep, origin, kind, skinnedMoving || (windy && !moved));
            }
        }
        dirty.sortFastFirst();
        sdata.previousSun = {frameNumber ? previousSunDir : daylight.direction, sunDelta};
        sdata.projInfo = {0.5f * w * projScale / aspect, 0.5f * h * projScale, std::tan(daylight.radius), 0.f};
        sdata.prevSizeJitter = {
            static_cast<float>(frameNumber ? previousRenderSize.width : size.width),
            static_cast<float>(frameNumber ? previousRenderSize.height : size.height),
            previousJitterPx.x, previousJitterPx.y
        };
        sdata.flags = {dirty.count, sunMoved ? 1u : 0u, scaleChanged ? 1u : 0u, 0u};
        shadowState.write(&sdata, sizeof(sdata));
        if (dirty.count) shadowDirty.write(dirty.boxes.data(), sizeof(ShadowCasterBoxData) * dirty.count);
        previousSunDir = daylight.direction;
        previousJitterPx = {data.jitter.x * w, data.jitter.y * h};
    }
    previousRenderSize = size;
    previousJoints = scene_.joints;
}

void Renderer::surfaces(VkCommandBuffer cmd) {
    std::array colors{attachment(graph->image("Base"), false), attachment(graph->image("Normal"), false),
                      attachment(graph->image("Motion"), false), attachment(graph->image("Optics"), false),
                      VkRenderingAttachmentInfo{}};
    if (world.compressedBytes) colors[4] = attachment(graph->image("Emission"), false);
    auto depth = attachment(graph->image("Depth"), true);
    beginRendering(cmd, renderSize, std::span(colors).first(world.compressedBytes ? 5 : 4), &depth);
    VkPipeline bound{};
    vkCmdBindIndexBuffer(cmd, world.indices.handle, 0, VK_INDEX_TYPE_UINT32);
    auto inViewFrustum = [&](const glm::vec3& lo, const glm::vec3& hi) {
        // Test all 8 conservative world-space AABB corners against the 5 infinite reversed-Z
        // clip planes (left, right, bottom, top, near: x>=-w, x<=w, y>=-w, y<=w, z<=w, w>0).
        // A box is culled only if every corner lies strictly outside the same plane.
        uint32_t outAll = 0x1fu;
        for (int ci = 0; ci < 8; ++ci) {
            const glm::vec4 pt{ci & 1 ? hi.x : lo.x, ci & 2 ? hi.y : lo.y, ci & 4 ? hi.z : lo.z, 1.f};
            const glm::vec4 c = currentVP * pt;
            uint32_t mask = 0u;
            if (c.x < -c.w) mask |= 1u;
            if (c.x > c.w) mask |= 2u;
            if (c.y < -c.w) mask |= 4u;
            if (c.y > c.w) mask |= 8u;
            if (c.z > c.w) mask |= 16u; // Reversed-Z near plane: z <= w inside (clip z in [0, 1] -> z <= w)
            outAll &= mask;
            if (!outAll) return true;
        }
        return false;
    };
    for (uint32_t i = 0; i < world.draws.size(); ++i) {
        auto& draw = world.draws[i];
        const auto& range = world.ranges[draw.meshIndex()];
        const uint32_t count = range.masked ? range.maskedIndexCount : draw.indexCount;
        if (range.clear || !count) continue;
        glm::vec3 lo(std::numeric_limits<float>::infinity()), hi(-std::numeric_limits<float>::infinity());
        expandBox(draw.transform, range.minBounds, range.maxBounds, lo, hi);
        if (std::isfinite(lo.x)) {
            const float pad = range.skinned ? 1.5f : (range.wind ? 0.40f : 0.05f);
            lo -= glm::vec3(pad);
            hi += glm::vec3(pad);
            if (!inViewFrustum(lo, hi)) continue;
        }
        auto pipeline = range.masked ? maskedPass : surfacePass;
        if (pipeline != bound) {
            programs.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            bound = pipeline;
        }
        vkCmdPushConstants(cmd, programs.layout, VK_SHADER_STAGE_ALL, 0, sizeof(i), &i);
        vkCmdDrawIndexed(cmd, count, 1, draw.firstIndex, 0, 0);
    }
    vkCmdEndRendering(cmd);
}

void Renderer::clearEyes(VkCommandBuffer cmd) {
    if (clearRect.x >= clearRect.z || clearRect.y >= clearRect.w) return;
    auto size = renderSize;
    std::array colors{attachment(graph->image("Optics trans"), false),
                      attachment(graph->image("Optics glint"), false)};
    auto depth = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
    depth.imageView = graph->image("Depth").view;
    depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    depth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
    auto info = vkInfo<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
    info.renderArea = {{static_cast<int32_t>(clearRect.x), static_cast<int32_t>(clearRect.y)},
                       {clearRect.z - clearRect.x, clearRect.w - clearRect.y}};
    info.layerCount = 1;
    info.colorAttachmentCount = static_cast<uint32_t>(colors.size());
    info.pColorAttachments = colors.data();
    info.pDepthAttachment = &depth;
    vkCmdBeginRendering(cmd, &info);
    VkViewport viewport{0, 0, static_cast<float>(size.width), static_cast<float>(size.height), 0, 1};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &info.renderArea);
    vkCmdBindIndexBuffer(cmd, world.indices.handle, 0, VK_INDEX_TYPE_UINT32);
    programs.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, eyePass);
    for (uint32_t i = 0; i < world.draws.size(); ++i) {
        const auto& draw = world.draws[i];
        if (!world.ranges[draw.meshIndex()].clear) continue;
        vkCmdPushConstants(cmd, programs.layout, VK_SHADER_STAGE_ALL, 0, sizeof(i), &i);
        vkCmdDrawIndexed(cmd, draw.indexCount, 1, draw.firstIndex, 0, 0);
    }
    if (world.hasShortHair) {
        programs.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shortHairPass);
        for (uint32_t i = 0; i < world.draws.size(); ++i) {
            const auto& draw = world.draws[i];
            const auto& range = world.ranges[draw.meshIndex()];
            if (!range.shortHairIndexCount) continue;
            vkCmdPushConstants(cmd, programs.layout, VK_SHADER_STAGE_ALL, 0, sizeof(i), &i);
            vkCmdDrawIndexed(cmd, range.shortHairIndexCount, 1, draw.firstIndex + range.maskedIndexCount, 0, 0);
        }
    }
    vkCmdEndRendering(cmd);
}

void Renderer::dispatch(VkCommandBuffer cmd, VkPipeline pipeline, uint32_t divisor) {
    programs.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    auto size = renderSize;
    const uint32_t tile = divisor * 8;
    vkCmdDispatch(cmd, (size.width + tile - 1) / tile, (size.height + tile - 1) / tile, 1);
}

void Renderer::composite(VkCommandBuffer cmd, VkPipeline pipeline, bool final) {
    std::array color{attachment(graph->image(final ? "Display" : "Picture"), false)};
    beginRendering(cmd, final ? outputSize : renderSize, color);
    programs.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    if (final && inspector) inspector->draw(cmd);
    vkCmdEndRendering(cmd);
}

void Renderer::readback(VkCommandBuffer cmd) {
    if (!copying) return;
    auto copyImage = [&](const char* name, const Buffer& dst, VkExtent2D extent) {
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {extent.width, extent.height, 1};
        vkCmdCopyImageToBuffer(cmd, graph->image(name).image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               dst.handle, 1, &copy);
    };
    copyImage("Display", pixels, outputSize);
    copyImage("Resolved", hdrPixels, hdrExtent);
    copyImage("Indirect", indirectPixels, indirectExtent);
}

void Renderer::poisonHistory(ImageView resolvedImg, VkExtent2D resExt, ImageView indirectImg, VkExtent2D indExt,
                             ImageView shadowImg, bool readbackPoisoned) {
    // Test-only path: overwrite the center quarter of both history images with
    // non-finite fp16 values (qNaN, +Inf, -Inf, qNaN) to verify self-healing.
    auto patchOf = [](VkExtent2D e) {
        return VkRect2D{{static_cast<int32_t>(e.width / 4), static_cast<int32_t>(e.height / 4)},
                        {std::max(1u, e.width / 2), std::max(1u, e.height / 2)}};
    };
    const VkRect2D resPatch = patchOf(resExt), indPatch = patchOf(indExt);
    const size_t pixelsNeeded = std::max(size_t(resPatch.extent.width) * resPatch.extent.height,
                                         size_t(indPatch.extent.width) * indPatch.extent.height);
    std::vector<uint16_t> bad(pixelsNeeded * 4);
    for (size_t i = 0; i < pixelsNeeded; ++i) {
        bad[i * 4 + 0] = 0x7e00u; // qNaN
        bad[i * 4 + 1] = 0x7c00u; // +Inf
        bad[i * 4 + 2] = 0xfc00u; // -Inf
        bad[i * 4 + 3] = 0x7e01u; // qNaN alpha
    }
    Buffer staging;
    staging.create(gpu_, bad.size() * sizeof(uint16_t), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
    staging.write(bad.data(), bad.size() * sizeof(uint16_t));
    const VkImageLayout restLayout = windowed_ ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    auto barrier = [](VkImage img, VkImageLayout oldL, VkImageLayout newL, VkAccessFlags2 srcA, VkAccessFlags2 dstA) {
        auto b = vkInfo<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.srcAccessMask = srcA;
        b.dstAccessMask = dstA;
        b.oldLayout = oldL;
        b.newLayout = newL;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return b;
    };
    auto submitBarriers = [](VkCommandBuffer cmd, std::span<const VkImageMemoryBarrier2> bs,
                             const VkMemoryBarrier2* mem = nullptr) {
        auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
        dep.imageMemoryBarrierCount = static_cast<uint32_t>(bs.size());
        dep.pImageMemoryBarriers = bs.data();
        dep.memoryBarrierCount = mem ? 1u : 0u;
        dep.pMemoryBarriers = mem;
        vkCmdPipelineBarrier2(cmd, &dep);
    };
    VkCommandBuffer cmd = gpu_.begin();
    std::vector<VkImageMemoryBarrier2> toDst{
        barrier(resolvedImg.image, restLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_2_TRANSFER_WRITE_BIT),
        barrier(indirectImg.image, restLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_2_TRANSFER_WRITE_BIT)};
    if (shadowImg.image)
        toDst.push_back(barrier(shadowImg.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_2_TRANSFER_WRITE_BIT));
    submitBarriers(cmd, toDst);
    auto writePatch = [&](VkImage img, VkRect2D patch) {
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageOffset = {patch.offset.x, patch.offset.y, 0};
        copy.imageExtent = {patch.extent.width, patch.extent.height, 1};
        vkCmdCopyBufferToImage(cmd, staging.handle, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    };
    writePatch(resolvedImg.image, resPatch);
    writePatch(indirectImg.image, indPatch);
    if (shadowImg.image) writePatch(shadowImg.image, resPatch);
    std::vector<VkImageMemoryBarrier2> toRest{
        barrier(resolvedImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, restLayout,
                VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT),
        barrier(indirectImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, restLayout,
                VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT)};
    if (shadowImg.image)
        toRest.push_back(barrier(shadowImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT));
    submitBarriers(cmd, toRest);
    if (readbackPoisoned) {
        auto copyBack = [&](VkImage img, const Buffer& dst, VkExtent2D ext) {
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {ext.width, ext.height, 1};
            vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.handle, 1, &copy);
        };
        copyBack(resolvedImg.image, hdrPixels, resExt);
        copyBack(indirectImg.image, indirectPixels, indExt);
        auto host = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
        host.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        host.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        host.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        host.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        submitBarriers(cmd, {}, &host);
    }
    gpu_.submit();
    gpu_.wait();
}

void Renderer::poisonMargins(VkExtent2D active, bool allHistory) {
    const VkExtent2D alloc = graph->size();
    if (active.width >= alloc.width && active.height >= alloc.height) return;
    const bool isNan = options_.poisonMargin == MarginPoison::nan;
    const size_t maxPixels = size_t(alloc.width) * alloc.height;
    std::vector<uint16_t> halfData(maxPixels * 4);
    const uint16_t h0 = isNan ? 0x7e00u : 0x5640u; // qNaN or +100.0
    const uint16_t h1 = isNan ? 0x7c00u : 0x0000u; // +Inf or 0.0
    const uint16_t h2 = isNan ? 0xfc00u : 0x5640u; // -Inf or +100.0
    const uint16_t h3 = isNan ? 0x7e01u : 0x3c00u; // qNaN or 1.0
    for (size_t i = 0; i < maxPixels; ++i) {
        halfData[i * 4 + 0] = h0;
        halfData[i * 4 + 1] = h1;
        halfData[i * 4 + 2] = h2;
        halfData[i * 4 + 3] = h3;
    }
    std::vector<uint32_t> u32Data(maxPixels, isNan ? 0xffffffffu : 0xffff00ffu);
    Buffer halfBuf, u32Buf;
    halfBuf.create(gpu_, halfData.size() * sizeof(uint16_t), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
    halfBuf.write(halfData.data(), halfData.size() * sizeof(uint16_t));
    u32Buf.create(gpu_, u32Data.size() * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
    u32Buf.write(u32Data.data(), u32Data.size() * sizeof(uint32_t));

    auto barrier = [](VkImage img, VkImageLayout oldL, VkImageLayout newL, VkAccessFlags2 srcA, VkAccessFlags2 dstA) {
        auto b = vkInfo<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        b.srcAccessMask = srcA;
        b.dstAccessMask = dstA;
        b.oldLayout = oldL;
        b.newLayout = newL;
        b.image = img;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return b;
    };
    struct Target {
        VkImage img;
        VkExtent2D act, tot;
        VkImageLayout rest;
        bool isHalf4;
    };
    const VkImageLayout histRest = windowed_ ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    const VkExtent2D allocHalf{(alloc.width + 1) / 2, (alloc.height + 1) / 2};
    const VkExtent2D actHalf{(active.width + 1) / 2, (active.height + 1) / 2};
    const VkExtent2D allocQ{(alloc.width + 3) / 4, (alloc.height + 3) / 4};
    const VkExtent2D actQ{(active.width + 3) / 4, (active.height + 3) / 4};
    std::vector<Target> targets;
    auto push = [&](VkImage img, VkExtent2D act, VkExtent2D tot, VkImageLayout rest, bool isHalf4) {
        if (act.width < tot.width || act.height < tot.height) targets.push_back({img, act, tot, rest, isHalf4});
    };
    if (allHistory) {
        for (auto& h : history) push(h->image, active, alloc, VK_IMAGE_LAYOUT_UNDEFINED, true);
        for (auto& h : indirectHistory) push(h->image, actHalf, allocHalf, VK_IMAGE_LAYOUT_UNDEFINED, true);
        if (!options_.referenceShadowSamples) {
            for (auto& h : shadowHistory) push(h->image, active, alloc, VK_IMAGE_LAYOUT_UNDEFINED, true);
            for (auto& h : shadowGuide) push(h->image, active, alloc, VK_IMAGE_LAYOUT_UNDEFINED, false);
        }
    } else {
        const uint32_t slot = (frameNumber - 1) & 1;
        push(history[slot]->image, active, alloc, histRest, true);
        push(indirectHistory[slot]->image, actHalf, allocHalf, histRest, true);
        if (!options_.referenceShadowSamples) {
            push(shadowHistory[slot]->image, active, alloc, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true);
            push(shadowGuide[slot]->image, active, alloc, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false);
        }
    }
    push(graph->image("HDR").image, active, alloc, VK_IMAGE_LAYOUT_UNDEFINED, true);
    push(graph->image("Bloom").image, actQ, allocQ, VK_IMAGE_LAYOUT_UNDEFINED, true);
    if (graphHasPicture_) push(graph->image("Picture").image, active, alloc, VK_IMAGE_LAYOUT_UNDEFINED, false);
    if (targets.empty()) return;

    VkCommandBuffer cmd = gpu_.begin();
    std::vector<VkImageMemoryBarrier2> toDst, toRest;
    for (const auto& t : targets)
        toDst.push_back(barrier(t.img, t.rest, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_2_TRANSFER_WRITE_BIT));
    auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dep.imageMemoryBarrierCount = static_cast<uint32_t>(toDst.size());
    dep.pImageMemoryBarriers = toDst.data();
    vkCmdPipelineBarrier2(cmd, &dep);
    for (const auto& t : targets) {
        VkBuffer src = t.isHalf4 ? halfBuf.handle : u32Buf.handle;
        if (t.act.width < t.tot.width) {
            VkBufferImageCopy right{};
            right.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            right.imageOffset = {static_cast<int32_t>(t.act.width), 0, 0};
            right.imageExtent = {t.tot.width - t.act.width, t.tot.height, 1};
            vkCmdCopyBufferToImage(cmd, src, t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &right);
        }
        if (t.act.height < t.tot.height) {
            VkBufferImageCopy bottom{};
            bottom.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bottom.imageOffset = {0, static_cast<int32_t>(t.act.height), 0};
            bottom.imageExtent = {t.act.width, t.tot.height - t.act.height, 1};
            vkCmdCopyBufferToImage(cmd, src, t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bottom);
        }
        if (t.rest != VK_IMAGE_LAYOUT_UNDEFINED)
            toRest.push_back(barrier(t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, t.rest,
                                     VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT));
    }
    if (!toRest.empty()) {
        dep.imageMemoryBarrierCount = static_cast<uint32_t>(toRest.size());
        dep.pImageMemoryBarriers = toRest.data();
        vkCmdPipelineBarrier2(cmd, &dep);
    }
    gpu_.submit();
    gpu_.wait();
}

void Renderer::draw(const Camera& camera, Swapchain* target, bool readPixels, float dt) {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    VkExtent2D output = target ? target->extent : VkExtent2D{options_.width, options_.height};
    auto size = resolution.select(output, scale);
    const VkExtent2D maxSize = resolution.maximum(output, scale);
    const bool wantPicture = scale.automatic || maxSize.width != output.width || maxSize.height != output.height ||
                             size.width != output.width || size.height != output.height;
    VkFormat format = target ? target->format : rgba;
    const bool displayChanged = outputSize.width != output.width || outputSize.height != output.height ||
                                format != displayFormat;
    if (!graph || displayChanged || graph->size().width != maxSize.width || graph->size().height != maxSize.height ||
        graphHasPicture_ != wantPicture) {
        if (displayChanged) frameNumber = 0;
        outputSize = output;
        resize(maxSize, format, target != nullptr, wantPicture);
    }
    renderSize = size;
    if (options_.poisonMargin != MarginPoison::none && frameNumber == 0)
        poisonMargins(renderSize, true);
    if (target) graph->bind("Display", {target->image(), target->view(), target->format});
    // A completed frame leaves its result sampled by the display pass.
    // Swap the physical images without copying or reading uninitialised data.
    auto& current = *history[frameNumber & 1];
    auto& last = *history[1 - (frameNumber & 1)];
    const Access historyState = frameNumber ? (windowed_ ? Access::sample : Access::copyFrom) : Access::undefined;
    graph->bind("History", last, historyState);
    graph->bind("Resolved", current);
    programs.image(Binding::history, last);
    programs.image(Binding::resolved, current);
    programs.image(Binding::resolvedWrite, current);
    auto& indirect = *indirectHistory[frameNumber & 1];
    auto& prior = *indirectHistory[1 - (frameNumber & 1)];
    graph->bind("Previous indirect", prior, historyState);
    graph->bind("Indirect", indirect);
    programs.image(Binding::previousIndirect, prior);
    programs.image(Binding::indirect, indirect);
    programs.image(Binding::indirectWrite, indirect);
    if (!options_.referenceShadowSamples) {
        auto& currShadow = *shadowHistory[frameNumber & 1];
        auto& prevShadow = *shadowHistory[1 - (frameNumber & 1)];
        graph->bind("Previous shadow history", prevShadow, frameNumber ? Access::sample : Access::undefined);
        graph->bind("Shadow history", currShadow);
        programs.image(Binding::previousShadowHistory, prevShadow);
        programs.image(Binding::shadowHistory, currShadow);
        programs.image(Binding::shadowHistoryWrite, currShadow);

        auto& currGuide = *shadowGuide[frameNumber & 1];
        auto& prevGuide = *shadowGuide[1 - (frameNumber & 1)];
        graph->bind("Previous shadow guide", prevGuide, frameNumber ? Access::sample : Access::undefined);
        graph->bind("Shadow guide", currGuide);
        programs.image(Binding::previousShadowGuide, prevGuide);
        programs.image(Binding::shadowGuide, currGuide);
        programs.image(Binding::shadowGuideWrite, currGuide);
    }
    // The previous submission has finished, so growing or rewriting the
    // mapped tables here cannot race a draw or a ray query.
    world.updateWind(scene_, scene_.wind.focusPoint(), dt);
    if (auto capacity = world.update(scene_)) {
        acceleration.reserve(capacity);
        programs.buffer(Binding::objects, world.instances);
        programs.acceleration(acceleration.handle());
    }
    if (inspector) inspector->update(output, size, dt, timing, world, settings, scale);
    copying = readPixels;
    if (copying) {
        hdrExtent = size;
        indirectExtent = {(size.width + 1) / 2, (size.height + 1) / 2};
        auto ensure = [&](Buffer& buffer, VkDeviceSize need) {
            if (!buffer.handle || buffer.bytes < need) {
                buffer.reset();
                buffer.create(gpu_, need, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
            }
        };
        ensure(hdrPixels, VkDeviceSize(hdrExtent.width) * hdrExtent.height * 8);
        ensure(indirectPixels, VkDeviceSize(indirectExtent.width) * indirectExtent.height * 8);
    }
    parameters(camera, dt);
    graph->record(gpu_.begin());
    if (target) gpu_.submit(target->acquired, target->rendered());
    else gpu_.submit();
    timing.cpuMs = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    gpu_.wait();
    graph->collect();
    timing.gpuMs = graph->gpuMs;
    timing.renderSize = size;
    timing.passes = graph->timings;
    if (eyeAdaptActive()) {
        EyeExposure eyeState{};
        std::memcpy(&eyeState, eyeExposureReadback.read(), sizeof(eyeState));
        timing.eyeAdapt = true;
        timing.eyeMeanLog2 = eyeState.meanLog2;
        timing.eyeTargetStops = eyeState.targetStops;
        timing.eyeAdaptedStops = eyeState.adaptedStops;
    } else {
        timing.eyeAdapt = false;
    }
    resolution.observe(timing.gpuMs);
    ++frameNumber;
    if (options_.poisonMargin != MarginPoison::none)
        poisonMargins(renderSize, false);
    if (options_.poisonFrame && frameNumber == options_.poisonFrame) {
        VkExtent2D half{(size.width + 1) / 2, (size.height + 1) / 2};
        ImageView shadowImg{};
        if (!options_.referenceShadowSamples) shadowImg = *shadowHistory[(frameNumber - 1) & 1];
        poisonHistory(current, size, indirect, half, shadowImg, copying);
    }
}
} // namespace tatara
