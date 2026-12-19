#pragma once
#include <tatara/controls.h>
#include <tatara/scene.hpp>
#include <array>
#include <filesystem>
#include <optional>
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

struct ScaleSwitch {
    uint32_t frame{};
    bool automatic = true;
    float fixed = 1.f;
};

struct ViewSwitch {
    uint32_t frame{};
    View view = View::lit;
};

enum class MarginPoison : uint8_t { none = 0, nan = 1, magenta = 2 };

struct Options {
    std::string title;
    bool validate = false;
    bool testWindow = false;
    std::string dumpGraph{}, capture{}, captureSequence{}, timings{}, camera{};
    uint32_t width = 1920, height = 1080, frames = 64, maxWindowFrames = 0, warmup = 0, poisonFrame = 0;
    float stepHz = 60.f;
    MarginPoison poisonMargin = MarginPoison::none;
    bool eyeAdapt = false;
    std::optional<float> exposureStops{};
    uint32_t referenceShadowSamples = 0, referenceShadowSeed = 0;
    Settings settings{};
    RenderScale renderScale{};
    std::vector<ScaleSwitch> scaleSwitches{};
    std::vector<ViewSwitch> viewSwitches{};
    std::function<Input(uint32_t)> script{};
};

// Generic measurement window and plan for headless strand-hair sync verification (caller supplies names & limits).
// Error/motion limits <= 0.0 and expectedResets < 0 mean "not checked".
struct SyncCheckWindow {
    std::string name;
    float startSeconds = 0.f;
    float endSeconds = 0.f;
    uint32_t minVisibleFrames = 1u;
    bool requireAllVisible = true;
    bool requireHiddenAndReturn = false;
    int expectedResets = -1;
    double maxPosMm = -1.0;
    double maxPrevPosMm = -1.0;
    double maxRootProbeMm = -1.0;
    double maxRotDeg = -1.0;
    double minTravelMeters = 0.0;
    double minTurnDegrees = 0.0;
};

struct SyncCheckCapture {
    std::string suffix;
    float startSeconds = 0.f;
    float endSeconds = 0.f;
    float intervalSeconds = 0.10f;
    uint32_t maxFrames = 8u;
};

struct SyncCheckPlan {
    float hz = 90.f;
    float endSeconds = 0.f;
    float hitchAtSeconds = -1.f;
    float hitchDt = 0.f;
    bool requireFallbackCheck = true;
    bool requireRootProbe = true;
    std::vector<SyncCheckWindow> windows;
    std::vector<SyncCheckCapture> captures;
    std::function<Input(float seconds, float dt, uint32_t frameIndex)> inputAt{};
};

std::filesystem::path executableDirectory();

// The renderer takes ownership so it can release geometry as it uploads.
void run(const Options& options, Scene scene);
void runHairSyncCheck(const Options& options, Scene scene, const SyncCheckPlan& plan);
} // namespace tatara
