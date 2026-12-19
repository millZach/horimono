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
std::filesystem::path executableDirectory();

// The renderer takes ownership so it can release geometry as it uploads.
void run(const Options& options, Scene scene);
} // namespace tatara
