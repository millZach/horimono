#include "renderer.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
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
    glm::vec4 eyeHours, sun, sunTint, size, outputSize, jitter, skyLight, groundLight;
    glm::uvec4 controls;
    glm::vec4 lights[LightPicker::capacity], intensity[LightPicker::capacity];
    glm::uvec4 sources[LightPicker::capacity / 4];
    glm::vec4 air;
};

struct ShadowStateData {
    glm::vec4 previousSun;
    glm::vec4 projInfo;
    glm::vec4 prevSizeJitter;
    glm::uvec4 flags;
};

struct ShadowCasterBoxData {
    glm::vec4 minPos;
    glm::vec4 maxPos;
};

constexpr uint32_t maxShadowDirtyBoxes = 64;
static_assert(sizeof(ShadowStateData) == 64 && sizeof(ShadowCasterBoxData) == 32);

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
    // The cooked shader also runs on fully rigid scenes. It skips this
    // binding for static meshes, but the descriptor must still be valid.
    programs.buffer(Binding::previousPositions, world.skinCount ? world.previousPositions : world.vertices);
    programs.buffer(Binding::indices, world.indices);
    programs.buffer(Binding::materials, world.materials);
    programs.buffer(Binding::sky, world.sky);
    // Bind a valid descriptor even for scenes using only the sky model.
    const glm::vec2 clear{};
    std::span<const glm::vec2> stops = scene.air.stops;
    if (stops.empty()) stops = {&clear, 1};
    air.upload(gpu, std::as_bytes(stops), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    programs.buffer(Binding::air, air);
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
    lightPass = programs.compute("lightingCS");
    temporalPass = programs.compute("temporalCS");
    bloomPass = programs.compute("bloomCS");
    picturePass = programs.graphics("displayVS", "displayPS", std::array{rgba});
    if (gpu.surface) inspector = std::make_unique<Overlay>(gpu_, programs);
}

void Renderer::resize(VkExtent2D size, VkFormat format, bool windowed) {
    if (displayFormat != format) {
        displayPass = format == rgba ? picturePass : programs.graphics("displayVS", "displayPS", std::array{format});
        scalePass = programs.graphics("displayVS", "scalePS", std::array{format});
        if (inspector) inspector->configure(format);
        displayFormat = format;
    }
    windowed_ = windowed;
    graph = std::make_unique<FrameGraph>(gpu_);
    VkImageUsageFlags historyUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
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
        VkImageUsageFlags shadowUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        if (options_.poisonFrame) shadowUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        for (auto& image : shadowHistory) {
            image = std::make_unique<Image>(gpu_);
            image->create(size, half4, shadowUsage);
        }
        for (auto& image : shadowGuide) {
            image = std::make_unique<Image>(gpu_);
            image->create(size, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
        }
        graph->input("Previous shadow guide", Access::undefined);
        graph->input("Previous shadow history", Access::undefined);
        graph->input("Shadow state", Access::buffer);
        graph->input("Shadow dirty", Access::buffer);
    }
    graph->input("History", Access::undefined);
    graph->input("Previous indirect", Access::undefined);
    graph->input("Camera", Access::buffer);
    if (world.skinCount) {
        graph->input("Bind pose", Access::buffer);
        graph->input("Joints", Access::buffer);
        graph->add("Skinning", {{"Camera", Access::buffer}, {"Bind pose", Access::buffer},
                                {"Joints", Access::buffer}, {"Geometry", Access::bufferWrite}},
            [this](auto cmd) {
                programs.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, skinPass);
                vkCmdPushConstants(cmd, programs.layout, VK_SHADER_STAGE_ALL, 0, sizeof(world.skinCount), &world.skinCount);
                vkCmdDispatch(cmd, (world.skinCount + 63) / 64, 1, 1);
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
    graph->transient("HDR", half4);
    graph->transient("Bloom", half4, 4);
    if (windowed) {
        graph->add("Present", {{"Display", Access::present}}, {});
    } else {
        // A capture's output stays fixed even if the scene resizes during the run.
        if (!pixels.handle)
            pixels.create(gpu_, VkDeviceSize(outputSize.width) * outputSize.height * 4,
                          VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
        graph->transient("Display", format, 1, outputSize);
        graph->add("Readback", {{"Display", Access::copyFrom}, {"Resolved", Access::copyFrom},
                                {"Indirect", Access::copyFrom}, {"Pixels", Access::readback}},
                   [this](auto cmd) { readback(cmd); });
        // Make copy writes available to the host before the submission
        // fence is signalled. The mapped allocation is invalidated on read.
        graph->add("Host read", {{"Pixels", Access::hostRead}}, {});
    }
    const bool scaled = size.width != outputSize.width || size.height != outputSize.height;
    std::vector<Use> displayUses{{"Camera", Access::buffer}, {"Resolved", Access::sample}, {"Base", Access::sample},
        {"Normal", Access::sample}, {"Motion", Access::sample}, {"Shadow", Access::sample}, {"Depth", Access::sample},
        {"Reflection", Access::sample}, {"Mirror", Access::sample}, {"Bloom", Access::sample}};
    if (scaled) {
        graph->transient("Picture", rgba);
        displayUses.push_back({"Picture", Access::color});
        graph->add("Tone map", std::move(displayUses), [this](auto cmd) { composite(cmd, picturePass, false); });
        displayUses = {{"Camera", Access::buffer}, {"Picture", Access::sample}};
    }
    displayUses.push_back({"Display", Access::color});
    if (inspector) {
        graph->input("Font", Access::sample);
        graph->input("Inspector geometry", Access::buffer);
        displayUses.push_back({"Font", Access::sample});
        displayUses.push_back({"Inspector geometry", Access::buffer});
    }
    graph->add("Display", std::move(displayUses),
               [this, scaled](auto cmd) { composite(cmd, scaled ? scalePass : displayPass, true); });
    graph->add("Bloom", {{"Camera", Access::buffer}, {"Resolved", Access::sample}, {"Bloom", Access::storage}},
        [this](auto cmd) { dispatch(cmd, bloomPass, 4); });
    graph->add("Temporal AA", {{"Camera", Access::buffer}, {"HDR", Access::sample}, {"Motion", Access::sample},
        {"Shadow", Access::sample}, {"Indirect", Access::sample},
        {"Reflection", Access::sample}, {"Mirror", Access::sample},
        {"History", Access::sample}, {"Resolved", Access::storage}},
        [this](auto cmd) { dispatch(cmd, temporalPass); });
    // Candidate triangles in every ray pass can now read geometry, UVs and alpha.
    auto rayInputs = [](std::vector<Use> uses) {
        uses.insert(uses.end(), {{"Camera", Access::buffer}, {"Depth", Access::sample}, {"Normal", Access::sample},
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
    graph->add("Lighting", std::move(lightUses), [this](auto cmd) { dispatch(cmd, lightPass); });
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
        graph->add("Sun shadows", rayInputs({{"Optics", Access::sample}, {"Motion", Access::sample},
            {"Shadow state", Access::buffer}, {"Shadow raw", Access::storage}, {"Shadow guide", Access::storage}}),
            [this](auto cmd) { dispatch(cmd, shadowPass); });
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
    graph->add("Reconstruct", {{"Camera", Access::buffer}, {"Depth", Access::sample}, {"Normal", Access::sample},
        {"Motion", Access::sample}, {"Previous indirect", Access::sample}, {"Bounce", Access::sample},
        {"Indirect", Access::storage}}, [this](auto cmd) { dispatch(cmd, reconstructPass, 2); });
    graph->add("Reflections", rayInputs({{"Sky", Access::buffer}, {"Air", Access::buffer}, {"Reflection", Access::storage},
        {"Previous indirect", Access::sample}, {"Mirror", Access::storage}}),
        [this](auto cmd) { dispatch(cmd, reflectionPass); });
    graph->add("Instances", {{"Objects", Access::buffer}, {"Geometry", Access::buffer}, {"Scene", Access::build}},
        [this](auto cmd) { acceleration.update(cmd, world); });
    graph->add("Surfaces", std::move(surfaceUses), [this](auto cmd) { surfaces(cmd); });
    graph->compile(windowed ? "Present" : "Host read", size);
    if (!options_.dumpGraph.empty()) graph->dump(options_.dumpGraph);
    if (scaled) programs.image(Binding::picture, graph->image("Picture"));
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
}

void Renderer::parameters(const Camera& camera, float dt) {
    auto size = graph->size();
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
    data.size = {w, h, 1 / w, 1 / h};
    data.outputSize = {outW, outH, 1 / outW, 1 / outH};
    uint32_t effects = (settings.shadows ? Effect::shadows : 0u) | (settings.indirect ? Effect::indirect : 0u) |
                       (settings.reflections ? Effect::reflections : 0u) | (settings.filter ? Effect::filter : 0u);
    // A held time key should still get antialiasing as the light changes.
    float delta = std::abs(previousSettings.hours - settings.hours);
    previousSettings.hours = settings.hours;
    bool valid = frameNumber && previousSettings == settings && std::min(delta,24 - delta) < .125f;
    data.controls = {frameNumber, effects, static_cast<uint32_t>(settings.view), valid ? 1u : 0u};
    data.jitter.z = delta > 0 ? .32f : 0.f;
    data.jitter.w = std::exp2(scene_.exposureStops);
    previousSettings = settings;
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
        const float projScale = 1.f / std::tan(.5f * glm::radians(camera.verticalFov));
        const float sunDelta = frameNumber
            ? 2.f * std::asin(std::min(1.f, .5f * glm::length(daylight.direction - previousSunDir))) : 0.f;
        const bool sunMoved = frameNumber && (delta > 1e-6f || sunDelta > 1e-4f);
        const bool scaleChanged = frameNumber &&
            (previousRenderSize.width != size.width || previousRenderSize.height != size.height);
        std::array<ShadowCasterBoxData, maxShadowDirtyBoxes> boxes{};
        uint32_t boxCount = 0;
        for (const auto& draw : world.draws) {
            const bool skinned = draw.staticBefore != UINT32_MAX;
            const bool moved = draw.transform != draw.previous;
            if ((!skinned && !moved) || boxCount >= maxShadowDirtyBoxes) continue;
            const auto& range = world.ranges[draw.mesh];
            glm::vec3 lo(std::numeric_limits<float>::infinity()), hi(-std::numeric_limits<float>::infinity());
            expandBox(draw.transform, range.minBounds, range.maxBounds, lo, hi);
            expandBox(draw.previous, range.minBounds, range.maxBounds, lo, hi);
            if (!std::isfinite(lo.x)) continue;
            if (skinned) {
                // Conservative envelope for posed limb swing without per-joint rebuild.
                const float pad = 0.65f;
                lo -= glm::vec3(pad);
                hi += glm::vec3(pad);
            }
            const float radius = 0.5f * glm::length(hi - lo);
            boxes[boxCount++] = {{lo, radius}, {hi, 0.f}};
        }
        sdata.previousSun = {frameNumber ? previousSunDir : daylight.direction, sunDelta};
        sdata.projInfo = {0.5f * w * projScale / aspect, 0.5f * h * projScale, std::tan(daylight.radius), 0.f};
        sdata.prevSizeJitter = {
            static_cast<float>(frameNumber ? previousRenderSize.width : size.width),
            static_cast<float>(frameNumber ? previousRenderSize.height : size.height),
            previousJitterPx.x, previousJitterPx.y
        };
        sdata.flags = {boxCount, sunMoved ? 1u : 0u, scaleChanged ? 1u : 0u, 0u};
        shadowState.write(&sdata, sizeof(sdata));
        if (boxCount) shadowDirty.write(boxes.data(), sizeof(ShadowCasterBoxData) * boxCount);
        previousSunDir = daylight.direction;
        previousRenderSize = size;
        previousJitterPx = {data.jitter.x * w, data.jitter.y * h};
    }
}

void Renderer::surfaces(VkCommandBuffer cmd) {
    std::array colors{attachment(graph->image("Base"), false), attachment(graph->image("Normal"), false),
                      attachment(graph->image("Motion"), false), attachment(graph->image("Optics"), false),
                      VkRenderingAttachmentInfo{}};
    if (world.compressedBytes) colors[4] = attachment(graph->image("Emission"), false);
    auto depth = attachment(graph->image("Depth"), true);
    beginRendering(cmd, graph->size(), std::span(colors).first(world.compressedBytes ? 5 : 4), &depth);
    VkPipeline bound{};
    vkCmdBindIndexBuffer(cmd, world.indices.handle, 0, VK_INDEX_TYPE_UINT32);
    for (uint32_t i = 0; i < world.draws.size(); ++i) {
        auto& draw = world.draws[i];
        auto pipeline = world.ranges[draw.mesh].masked ? maskedPass : surfacePass;
        if (pipeline != bound) {
            programs.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            bound = pipeline;
        }
        vkCmdPushConstants(cmd, programs.layout, VK_SHADER_STAGE_ALL, 0, sizeof(i), &i);
        vkCmdDrawIndexed(cmd, draw.indexCount, 1, draw.firstIndex, 0, 0);
    }
    vkCmdEndRendering(cmd);
}

void Renderer::dispatch(VkCommandBuffer cmd, VkPipeline pipeline, uint32_t divisor) {
    programs.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    auto size = graph->size();
    const uint32_t tile = divisor * 8;
    vkCmdDispatch(cmd, (size.width + tile - 1) / tile, (size.height + tile - 1) / tile, 1);
}

void Renderer::composite(VkCommandBuffer cmd, VkPipeline pipeline, bool final) {
    std::array color{attachment(graph->image(final ? "Display" : "Picture"), false)};
    beginRendering(cmd, final ? outputSize : graph->size(), color);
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

void Renderer::draw(const Camera& camera, Swapchain* target, bool readPixels, float dt) {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    VkExtent2D output = target ? target->extent : VkExtent2D{options_.width, options_.height};
    auto size = resolution.select(output, scale);
    VkFormat format = target ? target->format : rgba;
    std::unique_ptr<Image> previousHistory, previousIndirect, previousShadowHistory, previousShadowGuide;
    const bool displayChanged = outputSize.width != output.width || outputSize.height != output.height ||
                                format != displayFormat;
    if (!graph || displayChanged || graph->size().width != size.width || graph->size().height != size.height) {
        // A render scale change keeps the projection and jitter sequence.
        // Keep the last result alive until the new frame has sampled it.
        if (displayChanged) frameNumber = 0;
        else if (frameNumber) {
            previousHistory = std::move(history[1 - (frameNumber & 1)]);
            previousIndirect = std::move(indirectHistory[1 - (frameNumber & 1)]);
            if (!options_.referenceShadowSamples) {
                previousShadowHistory = std::move(shadowHistory[1 - (frameNumber & 1)]);
                previousShadowGuide = std::move(shadowGuide[1 - (frameNumber & 1)]);
            }
        }
        outputSize = output;
        resize(size, format, target != nullptr);
    }
    if (target) graph->bind("Display", {target->image(), target->view(), target->format});
    // A completed frame leaves its result sampled by the display pass.
    // Swap the physical images without copying or reading uninitialised data.
    auto& current = *history[frameNumber & 1];
    auto& last = previousHistory ? *previousHistory : *history[1 - (frameNumber & 1)];
    const Access historyState = frameNumber ? (windowed_ ? Access::sample : Access::copyFrom) : Access::undefined;
    graph->bind("History", last, historyState);
    graph->bind("Resolved", current);
    programs.image(Binding::history, last);
    programs.image(Binding::resolved, current);
    programs.image(Binding::resolvedWrite, current);
    auto& indirect = *indirectHistory[frameNumber & 1];
    auto& prior = previousIndirect ? *previousIndirect : *indirectHistory[1 - (frameNumber & 1)];
    graph->bind("Previous indirect", prior, historyState);
    graph->bind("Indirect", indirect);
    programs.image(Binding::previousIndirect, prior);
    programs.image(Binding::indirect, indirect);
    programs.image(Binding::indirectWrite, indirect);
    if (!options_.referenceShadowSamples) {
        auto& currShadow = *shadowHistory[frameNumber & 1];
        auto& prevShadow = previousShadowHistory ? *previousShadowHistory : *shadowHistory[1 - (frameNumber & 1)];
        graph->bind("Previous shadow history", prevShadow, frameNumber ? Access::sample : Access::undefined);
        graph->bind("Shadow history", currShadow);
        programs.image(Binding::previousShadowHistory, prevShadow);
        programs.image(Binding::shadowHistory, currShadow);
        programs.image(Binding::shadowHistoryWrite, currShadow);

        auto& currGuide = *shadowGuide[frameNumber & 1];
        auto& prevGuide = previousShadowGuide ? *previousShadowGuide : *shadowGuide[1 - (frameNumber & 1)];
        graph->bind("Previous shadow guide", prevGuide, frameNumber ? Access::sample : Access::undefined);
        graph->bind("Shadow guide", currGuide);
        programs.image(Binding::previousShadowGuide, prevGuide);
        programs.image(Binding::shadowGuide, currGuide);
        programs.image(Binding::shadowGuideWrite, currGuide);
    }
    // The previous submission has finished, so growing or rewriting the
    // mapped tables here cannot race a draw or a ray query.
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
    resolution.observe(timing.gpuMs);
    ++frameNumber;
    if (options_.poisonFrame && frameNumber == options_.poisonFrame) {
        VkExtent2D half{(size.width + 1) / 2, (size.height + 1) / 2};
        ImageView shadowImg{};
        if (!options_.referenceShadowSamples) shadowImg = *shadowHistory[(frameNumber - 1) & 1];
        poisonHistory(current, size, indirect, half, shadowImg, copying);
    }
}
} // namespace tatara
