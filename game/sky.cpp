#include "yard.hpp"
#include "shaders/sky_data.h"
#include <cmath>
#include <span>
#include <utility>

namespace yard {
void lightYard(tatara::Scene& scene) {
    // Store the original output once. Fading the material changes both
    // the paper seen by rays and the source measured from that paper.
    struct Schedule { size_t index; glm::vec3 day, night; };
    std::vector<Schedule> schedule;
    bool hasBand = false;
    for (size_t i = 0; i < scene.materialNames.size(); ++i) {
        const auto& name = scene.materialNames[i];
        if (name.starts_with("m.orbital-")) hasBand = true;
        auto radiance = scene.materials[i].emissiveColor;
        if (name.starts_with("m.lantern-")) schedule.push_back({i, glm::vec3(0), radiance});
        // The orbital yards switch to blue-white working lights at dusk.
        // Their narrow windows cover little solid angle from the ground.
        // Eight stops in blue give about a quarter of the moon's irradiance
        // on open ground. Keep their exported daytime appearance intact.
        if (name.starts_with("m.orbital-windows"))
            schedule.push_back({i, radiance, radiance * glm::vec3(20, 64, 256)});
    }
    if (!schedule.empty()) {
        scene.update = [tick = std::move(scene.update), lamps = std::move(schedule)](tatara::Frame frame) {
            if (tick) tick(frame);
            float level = glm::smoothstep(5.5f, 6.5f, std::abs(frame.hours - 12));
            for (const auto& lamp : lamps)
                frame.materials[lamp.index].emissiveColor = glm::mix(lamp.day, lamp.night, level);
        };
    }

    auto& env = scene.environment;
    env.noon = {-.73f, .78f, .32f};
    env.evening = {.46f, 0, -.91f};
    env.daylight = {-.106f, .31f};
    env.sun = {{1, .91f, .775f}, 4.55f, .25f, .00465f};
    env.moon = {{.48f, .69f, 1}, 1.14f, .24f, .00465f};
    env.horizonTint = {1, .29f, .072f};
    env.tintHeight = .75f;
    env.skyNight = {.115f, .179f, .328f};
    env.skyDay = {.38f, .55f, .83f};
    env.groundNight = {.071f, .078f, .106f};
    env.groundDay = {.31f, .24f, .15f};

    SkyData sky{};
    if (!hasBand) sky.orbitalBand = {glm::normalize(glm::vec3(.31f, .417f, .85f)), .013f};
    sky.zenithNight = {.004f, .012f, .054f};
    sky.zenithDay = {.028f, .175f, .57f};
    sky.horizonNight = {.105f, .193f, .345f};
    sky.horizonDay = {1.02f, 1.38f, 1.85f};
    sky.zenithDusk = {.053f, .039f, .148f};
    sky.horizonDusk = {.81f, .193f, .10f};
    sky.duskGlow = {2, .69f, .146f};
    sky.fade = 4.55f;
    sky.duskFade = 4.3f;
    sky.nightDensity = .006f;
    sky.dayDensity = .0038f;
    sky.hazeStart = 14;
    sky.hazeStrength = .69f;
    sky.starScale = 116;

    sky.cloudScaleOffset = {1.14f, 1.65f, 7.72f, 2.43f};
    sky.cloudHeight = .09f;
    sky.distortion = .28f;
    sky.coverLow = .471f;
    sky.coverHigh = .657f;
    sky.opacity = .87f;
    sky.cloudShade = {.49f, .67f, .91f};
    sky.cloudLight = {2.25f, 2.28f, 2.33f};
    sky.cloudNight = {.045f, .087f, .16f};
    sky.duskShade = {.21f, .074f, .143f};
    sky.duskLight = {2.34f, .63f, .19f};

    auto bytes = std::as_bytes(std::span(&sky, 1));
    scene.sky.assign(bytes.begin(), bytes.end());
}
} // namespace yard
