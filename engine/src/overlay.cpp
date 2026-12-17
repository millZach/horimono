#include "overlay.hpp"
#include <SDL3/SDL.h>
#include <imgui.h>
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace tatara {
namespace {
constexpr ImVec4 accent{1.f, .59f, .35f, 1};
constexpr ImVec4 muted{.67f, .73f, .8f, 1};

void theme(float scale) {
    auto& style = ImGui::GetStyle();
    style = ImGuiStyle{};
    style.WindowPadding = {16, 14};
    style.WindowBorderSize = 0;
    style.WindowRounding = 8;
    style.FrameRounding = 4;
    style.FramePadding = {6, 4};
    style.ItemSpacing = {8, 7};
    style.GrabRounding = 5;
    style.ScrollbarSize = 10;
    style.ScaleAllSizes(scale);
    auto colors = style.Colors;
    colors[ImGuiCol_WindowBg] = {.045f, .075f, .103f, .96f};
    colors[ImGuiCol_PopupBg] = {.078f, .11f, .15f, 1};
    colors[ImGuiCol_Text] = {.94f, .96f, .98f, 1};
    colors[ImGuiCol_TextDisabled] = muted;
    colors[ImGuiCol_CheckMark] = colors[ImGuiCol_SliderGrab] = accent;
    colors[ImGuiCol_SliderGrabActive] = {1, .8f, .55f, 1};
    colors[ImGuiCol_FrameBg] = colors[ImGuiCol_Button] = {.17f, .22f, .27f, 1};
    colors[ImGuiCol_ButtonHovered] = colors[ImGuiCol_HeaderHovered] =
        colors[ImGuiCol_FrameBgHovered] = {.25f, .32f, .4f, 1};
    colors[ImGuiCol_FrameBgActive] = colors[ImGuiCol_ButtonActive] =
        colors[ImGuiCol_Header] = {.34f, .43f, .52f, 1};
}

void right(const char* text) {
    float space = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(text).x;
    if (space > 0) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + space);
    ImGui::TextUnformatted(text);
}

void resolutionControls(VkExtent2D size, RenderScale& scale, float unit) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Render");
    ImGui::SameLine(91 * unit);
    auto mode = [&](const char* label, bool automatic) {
        bool selected = scale.automatic == automatic;
        if (selected) ImGui::PushStyleColor(ImGuiCol_Text, accent);
        if (ImGui::Button(label)) scale.automatic = automatic;
        if (selected) ImGui::PopStyleColor();
        ImGui::SameLine();
    };
    mode("Auto", true);
    mode("Fixed", false);
    char dims[32];
    std::snprintf(dims, sizeof dims, "%ux%u", size.width, size.height);
    right(dims);
    if (!scale.automatic) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Scale");
        ImGui::SameLine(91 * unit);
        ImGui::SetNextItemWidth(-54 * unit);
        int percent = static_cast<int>(std::round(scale.fixed * 100));
        if (ImGui::SliderInt("##Scale", &percent, 50, 100, "", ImGuiSliderFlags_NoInput))
            scale.fixed = static_cast<float>(percent) / 100;
        ImGui::SameLine();
        ImGui::Text("%3d%%", percent);
    }
}

void controls(Settings& settings, float unit) {
    auto label = [](void*, int i) { return viewNames[i].label; };
    int view = static_cast<int>(settings.view);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("View");
    ImGui::SameLine(91 * unit);
    ImGui::SetNextItemWidth(-1);
    if (ImGui::Combo("##View", &view, label, nullptr, static_cast<int>(viewNames.size())))
        settings.view = static_cast<View>(view);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Time");
    ImGui::SameLine(91 * unit);
    ImGui::SetNextItemWidth(-54 * unit);
    int minutes = static_cast<int>(std::round(settings.hours * 60)) % 1440;
    if (ImGui::SliderInt("##Time", &minutes, 0, 1439, "", ImGuiSliderFlags_NoInput))
        settings.hours = static_cast<float>(minutes) / 60;
    ImGui::SameLine();
    ImGui::Text("%02d:%02d", minutes / 60, minutes % 60);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {2 * unit, 2 * unit});
    ImGui::Checkbox("Shadows", &settings.shadows);
    ImGui::SameLine(164 * unit);
    ImGui::Checkbox("Indirect", &settings.indirect);
    ImGui::Checkbox("Reflections", &settings.reflections);
    ImGui::SameLine(164 * unit);
    ImGui::Checkbox("Noise filter", &settings.filter);
    ImGui::PopStyleVar();
}

void breakdown(const FrameTime& stats) {
    if (!ImGui::BeginTable("Pass times", 3)) return;
    ImGui::TableSetupColumn("Pass", ImGuiTableColumnFlags_WidthStretch, 1.4f);
    ImGui::TableSetupColumn("CPU", ImGuiTableColumnFlags_WidthStretch, 1.f);
    ImGui::TableSetupColumn("GPU", ImGuiTableColumnFlags_WidthStretch, 1.f);
    ImGui::PushStyleColor(ImGuiCol_Text, muted);
    ImGui::TableNextColumn(); ImGui::TextUnformatted("Pass");
    ImGui::TableNextColumn(); right("CPU ms");
    ImGui::TableNextColumn(); right("GPU ms");
    ImGui::PopStyleColor();
    auto number = [](double ms) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.3f", ms);
        ImGui::TableNextColumn();
        right(buf);
    };
    auto row = [&](const char* name, double cpu, double gpu) {
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(name);
        number(cpu);
        number(gpu);
    };
    ImGui::PushStyleColor(ImGuiCol_Text, accent);
    row("Frame", stats.cpuMs, stats.gpuMs);
    ImGui::PopStyleColor();
    for (const auto& pass : stats.passes) row(pass.name.c_str(), pass.cpuMs, pass.gpuMs);
    ImGui::EndTable();
}
} // namespace

Overlay::Overlay(Gpu& gpu, Programs& programs) : gpu_(gpu), programs_(programs) {
    IMGUI_CHECKVERSION();
    std::unique_ptr<ImGuiContext, decltype(&ImGui::DestroyContext)> owner(
        ImGui::CreateContext(), ImGui::DestroyContext);
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;
    context = owner.release();
}

Overlay::~Overlay() { ImGui::DestroyContext(context); }

void Overlay::fitHeight(uint32_t height) {
    // Rasterize at an integral display size. Changing the render scale never
    // rebuilds the atlas. Keep the 1080p font legible in smaller windows.
    const float fontSize = std::max(16.f, std::round(16.f * static_cast<float>(height) / 1080.f));
    if (fontSize == 16 * uiScale) return;
    uiScale = fontSize / 16;
    auto& io = ImGui::GetIO();
    io.Fonts->Clear();
    ImFontConfig config;
    config.SizePixels = fontSize;
    io.Fonts->AddFontDefaultVector(&config);
    unsigned char* pixels{};
    int w{}, h{};
    io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
    font = std::make_unique<Image>(gpu_);
    font->uploadRgba({static_cast<uint32_t>(w), static_cast<uint32_t>(h)},
                     std::as_bytes(std::span(pixels, size_t(w) * h * 4)));
    programs_.image(Binding::font, *font);
    io.Fonts->SetTexID(1);
    theme(uiScale);
}

void Overlay::configure(VkFormat format) {
    pipeline = programs_.graphics("overlayVS", "overlayPS", std::array{format}, VK_FORMAT_UNDEFINED, true);
}

void Overlay::event(SDL_Window* window, const SDL_Event& e) {
    auto& io = ImGui::GetIO();
    if (e.type == SDL_EVENT_KEY_DOWN && e.key.key == SDLK_F1 && !e.key.repeat) {
        visible = !visible;
        if (!SDL_SetWindowRelativeMouseMode(window, !visible)) throw std::runtime_error(SDL_GetError());
        io.ClearEventsQueue();
        io.ClearInputMouse();
    }
    if (!visible) return;
    float scale = SDL_GetWindowPixelDensity(window);
    switch (e.type) {
    case SDL_EVENT_MOUSE_MOTION:
        io.AddMousePosEvent(e.motion.x * scale, e.motion.y * scale);
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
    case SDL_EVENT_MOUSE_BUTTON_UP:
        io.AddMousePosEvent(e.button.x * scale, e.button.y * scale);
        if (e.button.button == SDL_BUTTON_LEFT) io.AddMouseButtonEvent(0, e.button.down);
        break;
    case SDL_EVENT_MOUSE_WHEEL:
        io.AddMouseWheelEvent(e.wheel.x, e.wheel.y);
        break;
    case SDL_EVENT_WINDOW_FOCUS_LOST:
        io.AddFocusEvent(false);
        break;
    case SDL_EVENT_WINDOW_FOCUS_GAINED:
        io.AddFocusEvent(true);
        break;
    }
}

void Overlay::update(VkExtent2D size, VkExtent2D renderSize, float dt, const FrameTime& timing,
                     const World& world, Settings& settings, RenderScale& scale) {
    // Report a short mean so the table stays legible while moving.
    if (!timing.passes.empty()) {
        // Switching between 1:1 and scaled output changes the pass list.
        if (sum.passes.size() != timing.passes.size()) {
            elapsed = 0;
            frames = 0;
            stats = {};
        }
        if (frames == 0) sum = timing;
        else {
            sum.cpuMs += timing.cpuMs;
            sum.gpuMs += timing.gpuMs;
            for (size_t i = 0; i < sum.passes.size(); ++i) {
                sum.passes[i].cpuMs += timing.passes[i].cpuMs;
                sum.passes[i].gpuMs += timing.passes[i].gpuMs;
            }
        }
        ++frames;
        elapsed += dt;
        if (elapsed >= .25 || stats.passes.empty()) {
            stats = sum;
            stats.frameMs = elapsed * 1000 / frames;
            stats.cpuMs /= frames;
            stats.gpuMs /= frames;
            for (auto& pass : stats.passes) {
                pass.cpuMs /= frames;
                pass.gpuMs /= frames;
            }
            frames = 0;
            elapsed = 0;
        }
    }
    if (!visible) return;
    fitHeight(size.height);
    auto& io = ImGui::GetIO();
    io.DisplaySize = {static_cast<float>(size.width), static_cast<float>(size.height)};
    io.DeltaTime = std::max(.0001f, dt);
    ImGui::NewFrame();
    float margin = 16 * uiScale;
    ImGui::SetNextWindowPos({margin, margin});
    float w = std::clamp(io.DisplaySize.x - 2 * margin, 284 * uiScale, 340 * uiScale);
    ImGui::SetNextWindowSizeConstraints({w, 0}, {w, std::max(96.f, io.DisplaySize.y - 2 * margin)});
    ImGui::Begin("Tatara", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoTitleBar |
                                    ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoCollapse |
                                    ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
    char text[80];
    ImGui::TextUnformatted("Tatara");
    ImGui::SameLine();
    ImGui::TextDisabled(" /  F1");
    ImGui::SameLine();
    std::snprintf(text, sizeof text, "%.0f fps   %.2f ms", 1000 / std::max(stats.frameMs, .001), stats.frameMs);
    ImGui::PushStyleColor(ImGuiCol_Text, accent);
    right(text);
    ImGui::PopStyleColor();
    ImGui::TextDisabled("%u triangles", world.triangles);
    ImGui::SameLine();
    std::snprintf(text, sizeof text, "%u objects", world.objects);
    right(text);
    ImGui::TextDisabled("%u textures", world.textureCount);
    ImGui::SameLine();
    if (world.compressedBytes) {
        std::snprintf(text, sizeof text, "%.2f MiB BC", static_cast<double>(world.compressedBytes) / 1048576.);
        right(text);
    } else right("Generated");
    ImGui::TextDisabled("Graphics memory");
    ImGui::SameLine();
    std::snprintf(text, sizeof text, "%.0f MiB", static_cast<double>(gpu_.localMemory()) / 1048576.);
    right(text);
    ImGui::Spacing();
    ImGui::Separator();
    resolutionControls(renderSize, scale, uiScale);
    ImGui::Separator();
    controls(settings, uiScale);
    ImGui::Spacing();
    ImGui::Separator();
    breakdown(stats);
    ImGui::End();
    ImGui::Render();
}

void Overlay::draw(VkCommandBuffer cmd) {
    if (!visible) return;
    const auto* data = ImGui::GetDrawData();
    if (!data || data->TotalIdxCount == 0) return;
    auto fit = [&](std::unique_ptr<Buffer>& buffer, VkDeviceSize size, VkBufferUsageFlags flags) {
        if (buffer && buffer->bytes >= size) return;
        buffer = std::make_unique<Buffer>();
        buffer->create(gpu_, size * 2, flags, Memory::upload);
    };
    fit(vertices, data->TotalVtxCount * sizeof(ImDrawVert), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    fit(indices, data->TotalIdxCount * sizeof(ImDrawIdx), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    programs_.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    VkDeviceSize zero = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertices->handle, &zero);
    vkCmdBindIndexBuffer(cmd, indices->handle, 0, sizeof(ImDrawIdx) == 2 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
    int firstVertex = 0, firstIndex = 0;
    for (const auto* list : data->CmdLists) {
        vertices->write(list->VtxBuffer.Data, list->VtxBuffer.Size * sizeof(ImDrawVert), firstVertex * sizeof(ImDrawVert));
        indices->write(list->IdxBuffer.Data, list->IdxBuffer.Size * sizeof(ImDrawIdx), firstIndex * sizeof(ImDrawIdx));
        for (const auto& draw : list->CmdBuffer) {
            auto clip = draw.ClipRect;
            int x = static_cast<int>(std::max(clip.x, 0.f));
            int y = static_cast<int>(std::max(clip.y, 0.f));
            int width = static_cast<int>(std::min(clip.z, data->DisplaySize.x)) - x;
            int height = static_cast<int>(std::min(clip.w, data->DisplaySize.y)) - y;
            if (width <= 0 || height <= 0) continue;
            VkRect2D region{{x, y}, {static_cast<uint32_t>(width), static_cast<uint32_t>(height)}};
            vkCmdSetScissor(cmd, 0, 1, &region);
            vkCmdDrawIndexed(cmd, draw.ElemCount, 1, firstIndex + draw.IdxOffset,
                             firstVertex + static_cast<int>(draw.VtxOffset), 0);
        }
        firstVertex += list->VtxBuffer.Size;
        firstIndex += list->IdxBuffer.Size;
    }
}
} // namespace tatara
