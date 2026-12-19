#pragma once
#include <tatara/controls.h>
#include <tatara/scene.hpp>
#include <array>
#include <filesystem>
#include <string>
#include <string_view>

namespace tatara {
struct ViewName {
    std::string_view argument;
    const char* label;
};
inline constexpr auto viewNames = std::to_array<ViewName>({
    {"lit", "Lit"}, {"base", "Base colour"}, {"normals", "Normals"}, {"roughness", "Roughness"},
    {"shadow", "Shadow"}, {"indirect", "Indirect"}, {"reflection", "Reflection"}, {"motion", "Motion"}
});
static_assert(viewNames.size() == static_cast<size_t>(View::motion) + 1);

struct Settings {
    float hours = 12;
    View view = View::lit;
    bool shadows = true, indirect = true, reflections = true, filter = true;
    bool operator==(const Settings&) const = default;
};

struct RenderScale {
    bool automatic = true;
    float fixed = 1.f;
    float budgetMs = 13.3f;
};

struct HairSyncWindow {
    float startSeconds = 0.f;
    float endSeconds = 0.f;
};

// Game-supplied script and measurement windows for --selftest hair-sync (keeps button meanings out of engine/).
struct HairSyncPlan {
    float endSeconds = 0.f;
    float hitchAtSeconds = -1.f;
    float hitchDt = 0.f;
    HairSyncWindow walk{};
    HairSyncWindow turn{};
    HairSyncWindow hitch{};
    HairSyncWindow distance{};
    HairSyncWindow postReturnWalk{};
    float walkCaptureStart = -1.f;
    float walkCaptureEnd = -1.f;
    float turnCaptureStart = -1.f;
    float turnCaptureEnd = -1.f;
    float captureInterval = 0.10f;
    uint32_t maxCapturesPerPhase = 8u;
    std::function<Input(float seconds, float dt, uint32_t frameIndex)> inputAt{};
};

struct Options {
    std::string title;
    bool validate = false;
    bool testWindow = false;
    bool testHairSync = false;
    float testHairSyncHz = 0.f;
    HairSyncPlan hairSyncPlan{};
    std::string dumpGraph{}, capture{}, timings{}, camera{};
    uint32_t width = 1920, height = 1080, frames = 64, maxWindowFrames = 0, warmup = 0, poisonFrame = 0;
    uint32_t referenceShadowSamples = 0, referenceShadowSeed = 0;
    Settings settings{};
    RenderScale renderScale{};
    std::function<Input(uint32_t)> script{};
};
std::filesystem::path executableDirectory();

// The renderer takes ownership so it can release geometry as it uploads.
void run(const Options& options, Scene scene);
} // namespace tatara
