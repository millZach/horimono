#include "renderer.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <glm/gtc/constants.hpp>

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
    glm::vec4 lights[12], intensity[12];
};

float halton(uint32_t index, uint32_t base) {
    float value = 0, weight = 1;
    while (index) {
        weight /= static_cast<float>(base);
        value += static_cast<float>(index % base) * weight;
        index /= base;
    }
    return value;
}

VkRenderingAttachmentInfo attachment(ImageView image, bool depth) {
    auto a = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
    a.imageView = image.view;
    a.imageLayout = depth ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    if (depth) a.clearValue.depthStencil.depth = 1;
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
    if (scene.lights.size() > std::size(FrameData{}.lights))
        throw std::runtime_error("Scene exceeds the light array in the frame uniform");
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
    for (uint32_t i = 0; i < world.textures.size(); ++i)
        programs.image(Binding::textures, *world.textures[i], i);
    programs.sampler(Binding::sampler, world.sampler);
    shadowPass = programs.compute("shadowCS");
    ambientPass = programs.compute("ambientCS");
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
    graph = std::make_unique<FrameGraph>(gpu_);
    for (auto& image : history) {
        image = std::make_unique<Image>(gpu_);
        image->create(size, half4, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
    }
    graph->input("History", Access::undefined);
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
    graph->input("Textures", Access::sample);
    graph->transient("Base", surfaceFormats[0]);
    graph->transient("Normal", half4);
    graph->transient("Motion", half4);
    graph->transient("Optics", surfaceFormats[3]);
    graph->transient("Depth", depthFormat);
    graph->transient("Shadow", VK_FORMAT_R32_SFLOAT);
    graph->transient("Ambient", VK_FORMAT_R32_SFLOAT, 2);
    graph->transient("Reflection", half4);
    graph->transient("Reflection motion", VK_FORMAT_R32_UINT);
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
        graph->add("Readback", {{"Display", Access::copyFrom}, {"Pixels", Access::readback}},
                   [this](auto cmd) { readback(cmd); });
        // Make copy writes available to the host before the submission
        // fence is signalled. The mapped allocation is invalidated on read.
        graph->add("Host read", {{"Pixels", Access::hostRead}}, {});
    }
    const bool scaled = size.width != outputSize.width || size.height != outputSize.height;
    std::vector<Use> displayUses{{"Camera", Access::buffer}, {"Resolved", Access::sample}, {"Base", Access::sample},
        {"Normal", Access::sample}, {"Motion", Access::sample}, {"Shadow", Access::sample}, {"Depth", Access::sample},
        {"Reflection", Access::sample}, {"Bloom", Access::sample}};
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
        {"Reflection", Access::sample}, {"Reflection motion", Access::sample},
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
        {"Optics", Access::sample}, {"Ambient", Access::sample}, {"Reflection", Access::sample},
        {"Sky", Access::buffer}, {"HDR", Access::storage}});
    std::vector<Use> surfaceUses{{"Camera", Access::buffer}, {"Geometry", Access::buffer}, {"Objects", Access::buffer},
        {"Materials", Access::buffer}, {"Textures", Access::sample}, {"Base", Access::color}, {"Normal", Access::color},
        {"Motion", Access::color}, {"Optics", Access::color}, {"Depth", Access::depth}};
    if (world.compressedBytes) {
        graph->transient("Emission", surfaceFormats[4]);
        surfaceUses.push_back({"Emission", Access::color});
        lightUses.push_back({"Emission", Access::sample});
    }
    graph->add("Lighting", std::move(lightUses), [this](auto cmd) { dispatch(cmd, lightPass); });
    graph->add("Sun shadows", rayInputs({{"Optics", Access::sample}, {"Shadow", Access::storage}}),
        [this](auto cmd) { dispatch(cmd, shadowPass); });
    graph->add("Sky light", rayInputs({{"Ambient", Access::storage}}),
        [this](auto cmd) { dispatch(cmd, ambientPass, 2); });
    graph->add("Reflections", rayInputs({{"Sky", Access::buffer}, {"Reflection", Access::storage},
        {"Reflection motion", Access::storage}}), [this](auto cmd) { dispatch(cmd, reflectionPass); });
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
    programs.image(Binding::ambientWrite, graph->image("Ambient"));
    programs.image(Binding::ambient, graph->image("Ambient"));
    programs.image(Binding::reflectionWrite, graph->image("Reflection"));
    programs.image(Binding::reflection, graph->image("Reflection"));
    programs.image(Binding::reflectionMotionWrite, graph->image("Reflection motion"));
    programs.image(Binding::reflectionMotion, graph->image("Reflection motion"));
    programs.image(Binding::hdrWrite, graph->image("HDR"));
    programs.image(Binding::hdr, graph->image("HDR"));
    programs.image(Binding::bloomWrite, graph->image("Bloom"));
    programs.image(Binding::bloom, graph->image("Bloom"));
}

void Renderer::parameters(const Camera& camera) {
    auto size = graph->size();
    float w = static_cast<float>(size.width), h = static_cast<float>(size.height);
    FrameData data{};
    float outW = static_cast<float>(outputSize.width), outH = static_cast<float>(outputSize.height);
    auto projection = camera.viewProjection(outW / outH);
    data.previousVP = frameNumber ? previousVP : projection;
    previousVP = projection;
    glm::mat4 shift{1};
    if (settings.filter && settings.view == View::lit) {
        const uint32_t index = frameNumber % 32 + 1;
        data.jitter = {(halton(index, 2) - .5f) / w, (halton(index, 3) - .5f) / h, 0, 0};
        shift[3][0] = 2 * data.jitter.x;
        shift[3][1] = 2 * data.jitter.y;
    }
    data.vp = shift * projection;
    data.inverseVP = glm::inverse(data.vp);
    data.eyeHours = {camera.eye, settings.hours};
    const auto& env = scene_.environment;
    float angle = (settings.hours - 12) * glm::pi<float>() / 12;
    float altitude = std::cos(angle);
    float day = glm::smoothstep(env.daylight.x, env.daylight.y, altitude);
    glm::vec3 direction = glm::normalize(env.evening * std::sin(angle) + env.noon * altitude);
    // Cosine can round just below zero at the horizon. Use the hour to
    // select the active light at sunrise and sunset.
    bool night = std::abs(settings.hours - 12) > 6;
    float sun = glm::smoothstep(0.f, env.sun.fullHeight, altitude);
    float moon = glm::smoothstep(0.f, env.moon.fullHeight, -altitude);
    data.sun = {night ? -direction : direction, env.sun.irradiance * sun + env.moon.irradiance * moon};
    auto tint = glm::mix(env.horizonTint, env.sun.color, glm::smoothstep(0.f, env.tintHeight, altitude));
    data.sunTint = {glm::mix(tint, env.moon.color, moon), day};
    data.skyLight = {glm::mix(env.skyNight, env.skyDay, day), night ? env.moon.radius : env.sun.radius};
    data.groundLight = {glm::mix(env.groundNight, env.groundDay, day), 0};
    data.size = {w, h, 1 / w, 1 / h};
    data.outputSize = {outW, outH, 1 / outW, 1 / outH};
    uint32_t effects = (settings.shadows ? Effect::shadows : 0u) | (settings.ambient ? Effect::ambient : 0u) |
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
    for (const auto& light : scene_.lights) {
        float gain = glm::mix(light.gain.night, light.gain.day, day);
        if (gain <= light.minimumGain) continue;
        data.lights[i] = {light.position, 1.f / (light.range * light.range)};
        data.intensity[i] = {light.intensity * gain, light.radius};
        ++i;
    }
    frame.write(&data, sizeof(data));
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
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {outputSize.width, outputSize.height, 1};
    vkCmdCopyImageToBuffer(cmd, graph->image("Display").image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           pixels.handle, 1, &copy);
}

void Renderer::draw(const Camera& camera, Swapchain* target, bool readPixels, float dt) {
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    VkExtent2D output = target ? target->extent : VkExtent2D{options_.width, options_.height};
    auto size = resolution.select(output, scale);
    VkFormat format = target ? target->format : rgba;
    std::unique_ptr<Image> previousHistory;
    const bool displayChanged = outputSize.width != output.width || outputSize.height != output.height ||
                                format != displayFormat;
    if (!graph || displayChanged || graph->size().width != size.width || graph->size().height != size.height) {
        // A render scale change keeps the projection and jitter sequence.
        // Keep the last result alive until the new frame has sampled it.
        if (displayChanged) frameNumber = 0;
        else if (frameNumber) previousHistory = std::move(history[1 - (frameNumber & 1)]);
        outputSize = output;
        resize(size, format, target != nullptr);
    }
    if (target) graph->bind("Display", {target->image(), target->view(), target->format});
    // A completed frame leaves its result sampled by the display pass.
    // Swap the physical images without copying or reading uninitialised data.
    auto& current = *history[frameNumber & 1];
    auto& last = previousHistory ? *previousHistory : *history[1 - (frameNumber & 1)];
    graph->bind("History", last, frameNumber ? Access::sample : Access::undefined);
    graph->bind("Resolved", current);
    programs.image(Binding::history, last);
    programs.image(Binding::resolved, current);
    programs.image(Binding::resolvedWrite, current);
    // The previous submission has finished, so growing or rewriting the
    // mapped tables here cannot race a draw or a ray query.
    if (auto capacity = world.update(scene_)) {
        acceleration.reserve(capacity);
        programs.buffer(Binding::objects, world.instances);
        programs.acceleration(acceleration.handle());
    }
    if (inspector) inspector->update(output, size, dt, timing, world, settings, scale);
    copying = readPixels;
    parameters(camera);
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
}
} // namespace tatara
