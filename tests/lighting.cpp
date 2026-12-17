#include <doctest/doctest.h>
#include "../engine/shaders/neutral.h"
#include "daylight.hpp"
#include "lights.hpp"

TEST_CASE("a camera turn fades light slots between two sets of visible sources") {
    tatara::Scene scene;
    tatara::Camera camera;
    tatara::LightPicker picker;
    for (float z : {-10.f, 10.f})
        for (int i = 0; i < 12; ++i)
            scene.lights.push_back({{.1f * i, 0, z}, 4, glm::vec3(1)});
    auto sample = [&] {
        auto lights = picker.select(scene, camera, 1, 0, 1.f / 60);
        REQUIRE(lights.size() <= 12);
        glm::vec2 power{};
        for (auto& light : lights) power[light.position.z > 0 ? 1 : 0] += light.intensity.r;
        return power;
    };
    auto previous = sample();
    CHECK(previous == glm::vec2(12, 0));
    camera.aimAt({0, 0, 1});
    for (int frame = 0; frame < 60; ++frame) {
        auto next = sample();
        CHECK(next.x + next.y >= 9);
        CHECK(glm::distance(previous, next) < .6f);
        previous = next;
    }
    CHECK(previous == glm::vec2(0, 12));
}

TEST_CASE("Khronos PBR Neutral in linear Rec. 709") {
    // Values evaluated in double precision from the published equations,
    // including both joins and a peak in each channel.
    auto check = [](glm::vec3 input, glm::vec3 expected) {
        CHECK(glm::distance(tatara::pbrNeutral(input), expected) < .000001f);
    };
    check({0, 0, 0}, {0, 0, 0});
    check({.02f, .04f, .07f}, {.0025f, .0225f, .0525f});
    check({.08f, .4f, .8f}, {.04f, .36f, .76f});
    check(glm::vec3(.18f), glm::vec3(.14f));
    check(glm::vec3(1), glm::vec3(.86909091f));
    check({.2f, .8f, 0}, {.19908160f, .79428571f, .00068023f});
    check({5, 1, .3f}, {.98702703f, .48826982f, .40098731f});
    check({.4f, .02f, 20}, {.74288210f, .73795454f, .99704046f});
}

TEST_CASE("authored sunlight at the reference hour leaves neighbouring time keys intact") {
    tatara::Environment env;
    env.noon = {-.73f, .78f, .32f};
    env.evening = {.46f, 0, -.91f};
    env.sun = {{1, .9f, .8f}, 4.5f, .25f, .005f};
    env.moon = {{.4f, .6f, 1}, .9f, .24f, .006f};
    tatara::Sun sun{7.5f, {-.949177f, .292372f, -.116544f}, {1, .65f, .4f}, 13.2f, .48f};
    auto sample = tatara::lightingAt(env, sun, 7.5f);
    CHECK(glm::length(sample.direction - glm::normalize(sun.direction)) < 1e-5f);
    CHECK(tatara::lightingAt(env, sun, 17.5f).direction.y > 0.f);
    CHECK(sample.color == sun.color);
    CHECK(sample.irradiance == doctest::Approx(sun.strength));
    CHECK(sample.radius == doctest::Approx(glm::radians(.24f)));
    for (float hour : {0.f, 6.f, 12.f, 17.5f, 19.f, 22.f, 24.f}) {
        auto actual = tatara::lightingAt(env, sun, hour);
        auto expected = tatara::lightingAt(env, {}, hour);
        CHECK(actual.color == expected.color);
        CHECK(actual.irradiance == expected.irradiance);
        CHECK(actual.radius == expected.radius);
    }
    sun.strength = 0;
    CHECK(tatara::lightingAt(env, sun, 7.5f).irradiance == 0);
}
