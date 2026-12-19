#include "lights.hpp"
#include <algorithm>
#include <cmath>

namespace tatara {
namespace {
Light place(const Emitter& emitter, const glm::mat4& transform, const Material& material) {
    const float x = glm::length(glm::vec3(transform[0]));
    const float y = glm::length(glm::vec3(transform[1]));
    const float z = glm::length(glm::vec3(transform[2]));
    // Average the area scales of the three principal planes. A Lambertian
    // surface emits pi * area * radiance into 4*pi steradians in total.
    float area = emitter.area * ((x*y + y*z + z*x) / 3);
    auto intensity = material.emissiveColor * emitter.mean * (.25f * area);
    float peak = std::max({intensity.x, intensity.y, intensity.z});
    float range = std::sqrt(peak / .0005f);
    // A long strip or a sparse group of panels can have an enormous
    // bounding sphere. Keep the shadow endpoint close to the source.
    float radius = std::min(emitter.radius * std::max({x,y,z}), std::sqrt(area));
    return {glm::vec3(transform * glm::vec4(emitter.center, 1)), range, intensity, radius};
}
} // namespace

std::span<const LightPicker::Selected> LightPicker::select(
        const Scene& scene, const Camera& camera, float aspect, float day, float dt) {
    const auto axis = camera.forward();
    const float slope = std::tan(.5f * glm::radians(camera.verticalFov)) * std::sqrt(1 + aspect * aspect);
    const float cosine = 1.f / std::sqrt(1 + slope * slope);
    size_t count = 0;
    order.clear();
    auto add = [&](Light light, uint32_t instance = UINT32_MAX) {
        size_t id = count++;
        if (id == pool.size()) pool.emplace_back();
        auto& source = pool[id];
        source.wanted = false;
        float gain = glm::mix(light.gain.night, light.gain.day, day);
        if (gain <= light.minimumGain || light.range <= 0) {
            source.level = 0;
            return;
        }
        light.intensity *= gain;
        source.light = {light, instance};
        // Distance to the view cone, including the part behind the eye.
        // Lights just outside the picture can still reach visible surfaces.
        auto delta = light.position - camera.eye;
        float along = glm::dot(delta, axis);
        float lateral = glm::length(delta - along * axis);
        float gap = along + slope * lateral < 0 ? glm::length(delta)
                  : std::max(0.f, (lateral - along * slope) * cosine);
        float cutoff = std::max(0.f, 1 - gap * gap / (light.range * light.range));
        float power = glm::dot(light.intensity, glm::vec3(.2126f, .7152f, .0722f));
        source.score = power * cutoff * cutoff / (.16f + gap * gap + .05f * glm::dot(delta, delta));
        if (source.level > 0) source.score *= 1.1f;
        order.push_back(id);
    };
    for (const auto& light : scene.lights) add(light);
    uint32_t drawIndex = 0;
    for (uint32_t i = 0; i < scene.objects.size(); ++i) {
        const auto& object = scene.objects[i];
        if (object.hidden) {
            for (size_t e = 0; e < scene.meshes[object.mesh].emitters.size(); ++e)
                add(Light{{}, 0.f, {}, 0.f}, UINT32_MAX);
            continue;
        }
        for (const auto& emitter : scene.meshes[object.mesh].emitters)
            add(place(emitter, object.transform, scene.materials[emitter.material]), drawIndex);
        ++drawIndex;
    }
    pool.resize(count);

    // Rank indices only, so a close tie or a turn cannot shuffle the
    // sampling patterns of lights that remain active.
    size_t keep = std::min(capacity, order.size());
    if (order.size() > keep)
        std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](size_t a, size_t b) {
            return pool[a].score == pool[b].score ? a < b : pool[a].score > pool[b].score;
        });
    for (size_t i = 0; i < keep; ++i) pool[order[i]].wanted = true;

    // Retire at most two slots together. A complete change of view cannot
    // take all the lights to zero at the same instant.
    float step = started ? std::clamp(dt * 10, 0.f, .5f) : 1.f;
    started = true;
    size_t active = 0, leaving = 0;
    for (auto& source : pool) {
        if (!source.wanted && source.level > 0 && leaving < 2) {
            source.level = std::max(0.f, source.level - step);
            ++leaving;
        }
        if (source.level > 0) ++active;
    }
    for (size_t i = 0; i < keep; ++i) {
        auto& level = pool[order[i]].level;
        if (level == 0) {
            if (active == capacity) continue;
            ++active;
        }
        level = std::min(1.f, level + step);
    }
    size_t used = 0;
    for (const auto& source : pool) {
        if (source.level <= 0) continue;
        auto& light = output[used++];
        light = source.light;
        light.intensity *= source.level;
    }
    return {output.data(), used};
}
} // namespace tatara
