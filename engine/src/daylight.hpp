#pragma once
#include <tatara/scene.hpp>
#include <glm/gtc/constants.hpp>
#include <algorithm>
#include <cmath>

namespace tatara {
struct Lighting {
    glm::vec3 direction, color;
    float irradiance, radius, day, reference;
};

// Ease into the authored light from the adjacent quarter-day keys. At
// those keys the normal sunrise, noon, sunset and night curves are intact.
inline float referenceWeight(float hour, const Sun& sun) {
    if (sun.strength < 0 && sun.color.x < 0 && sun.angleDegrees < 0) return 0;
    const float delta = std::remainder(hour - sun.hour, 24.f);
    const float phase = std::fmod(sun.hour, 6.f);
    const float length = delta < 0 && phase > 0 ? phase : 6.f - phase;
    return 1.f - glm::smoothstep(0.f, length, std::abs(delta));
}

inline void orientOrbit(Environment& env, const Sun& sun) {
    // Orient the whole time-of-day path to pass through the authored direction.
    if (sun.direction == glm::vec3(0)) return;
    float angle = (sun.hour - 12) * glm::pi<float>() / 12;
    const auto atHour = env.evening * std::sin(angle) + env.noon * std::cos(angle);
    const auto target = glm::normalize(sun.direction);
    const float horizontal = std::hypot(target.x, target.z);
    if (sun.strength >= 0 && horizontal > .0001f && std::abs(std::cos(angle)) > .0001f) {
        // A pitched rotation of the entire orbit can put the evening sun
        // below the ground before sunset. Keep the horizon axis horizontal.
        float yaw = std::atan2(target.x, target.z) - std::atan2(atHour.x, atHour.z);
        auto turn = glm::angleAxis(yaw, glm::vec3(0, 1, 0));
        env.noon = turn * env.noon;
        env.evening = turn * env.evening;
        env.noon.y = target.y * std::hypot(atHour.x, atHour.z) / (horizontal * std::cos(angle));
    } else {
        glm::quat align(glm::normalize(atHour), target);
        env.noon = align * env.noon;
        env.evening = align * env.evening;
    }
}

inline Lighting lightingAt(Environment env, const Sun& sun, float hour) {
    orientOrbit(env, sun);
    const float angle = (hour - 12) * glm::pi<float>() / 12;
    const float altitude = std::cos(angle);
    const float day = glm::smoothstep(env.daylight.x, env.daylight.y, altitude);
    auto direction = glm::normalize(env.evening * std::sin(angle) + env.noon * altitude);
    // The cosine can round just below zero on the horizon.
    const bool night = std::abs(hour - 12) > 6;
    const float solar = glm::smoothstep(0.f, env.sun.fullHeight, altitude);
    const float moon = glm::smoothstep(0.f, env.moon.fullHeight, -altitude);
    auto tint = glm::mix(env.horizonTint, env.sun.color, glm::smoothstep(0.f, env.tintHeight, altitude));
    auto color = glm::mix(tint, env.moon.color, moon);
    float power = env.sun.irradiance * solar + env.moon.irradiance * moon;
    float radius = night ? env.moon.radius : env.sun.radius;
    const float weight = referenceWeight(hour, sun);
    if (sun.color.x >= 0) color = glm::mix(color, sun.color, weight);
    if (sun.strength >= 0) power = glm::mix(power, sun.strength, weight);
    if (sun.angleDegrees >= 0) radius = glm::mix(radius, .5f * glm::radians(sun.angleDegrees), weight);
    return {night ? -direction : direction, color, power, radius, day, weight};
}
} // namespace tatara
