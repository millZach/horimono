#pragma once
#include <tatara/scene.hpp>
#include <string>

namespace tatara {
enum class View : uint32_t { lit, albedo, normals, roughness, shadow, ambient, reflection, motion };
struct Settings {
    float hours = 12;
    View view = View::lit;
    bool shadows = true, ambient = true, reflections = true, filter = true;
    bool operator==(const Settings&) const = default;
};

struct RenderScale {
    bool automatic = true;
    float fixed = 1.f;
    float budgetMs = 14.f;
};

struct Options {
    std::string title;
    bool validate = false;
    bool testWindow = false;
    std::string dumpGraph{}, capture{}, timings{}, camera{};
    uint32_t width = 1920, height = 1080, frames = 64, warmup = 0;
    Settings settings{};
    RenderScale renderScale{};
};
// The renderer takes ownership so it can release geometry as it uploads.
void run(const Options& options, Scene scene);
} // namespace tatara
