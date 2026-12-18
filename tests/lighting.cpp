#include <doctest/doctest.h>
#include "../engine/shaders/neutral.h"
#include "daylight.hpp"
#include "lights.hpp"
#include "skin_lut.hpp"
#include <tatara/wind.h>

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

TEST_CASE("tabulated Burley diffusion and dual-lobe GGX skin LUTs match numerical controls") {
    auto lut = tatara::buildSkinLut();
    REQUIRE(lut.size() == 514 + 64 * 64 + 64 + 514);
    // Zero scale gives exact identity impulse.
    CHECK(lut[0] == glm::vec4(1, 0, 0, 0));
    CHECK(lut[1] == glm::vec4(0, 0, 0, 0));
    // Interpolated row at dpx = 1.476 matches 8192-angle midpoint quadrature.
    const float x = 1.476f * 64.f;
    const size_t i0 = static_cast<size_t>(x);
    const float f = x - static_cast<float>(i0);
    const auto a = glm::mix(lut[i0 * 2], lut[(i0 + 1) * 2], f);
    const auto b = glm::mix(lut[i0 * 2 + 1], lut[(i0 + 1) * 2 + 1], f);
    CHECK(a.x == doctest::Approx(0.301050f).epsilon(0.002f));
    CHECK(a.y == doctest::Approx(0.131693f).epsilon(0.002f));
    CHECK(a.z == doctest::Approx(0.070287f).epsilon(0.002f));
    CHECK(a.w == doctest::Approx(0.059746f).epsilon(0.002f));
    CHECK(b.x == doctest::Approx(0.048475f).epsilon(0.002f));
    CHECK(b.y == doctest::Approx(0.027356f).epsilon(0.002f));
    CHECK(b.z == doctest::Approx(0.011918f).epsilon(0.002f));
    const float sum = a.x + 2.f * (a.y + a.z + a.w + b.x + b.y + b.z);
    CHECK(sum == doctest::Approx(1.f).epsilon(1e-4f));
    // Dual-lobe GGX directional albedo at r = 0.50, IOR 1.425 (F0 = 0.03071527).
    const float f0 = 0.03071527f;
    auto eval = [&](float mu) {
        const float fr = 0.50f * 63.f, fm = mu * 63.f;
        const size_t r0 = std::min<size_t>(62, static_cast<size_t>(fr));
        const size_t m0 = std::min<size_t>(62, static_cast<size_t>(fm));
        const float tr = fr - static_cast<float>(r0), tm = fm - static_cast<float>(m0);
        const auto v00 = lut[514 + r0 * 64 + m0], v01 = lut[514 + r0 * 64 + m0 + 1];
        const auto v10 = lut[514 + (r0 + 1) * 64 + m0], v11 = lut[514 + (r0 + 1) * 64 + m0 + 1];
        const auto v = glm::mix(glm::mix(v00, v01, tm), glm::mix(v10, v11, tm), tr);
        return 0.65f * (f0 * v.x + v.y) + 0.35f * (f0 * v.z + v.w);
    };
    CHECK(eval(1.0f) == doctest::Approx(0.02642f).epsilon(0.01f));
    CHECK(eval(0.5f) == doctest::Approx(0.04523f).epsilon(0.01f));
    CHECK(eval(0.2f) == doctest::Approx(0.11689f).epsilon(0.01f));
    const float fr = 0.50f * 63.f;
    const size_t r0 = static_cast<size_t>(fr);
    const auto ab = glm::mix(lut[514 + 4096 + r0], lut[514 + 4096 + r0 + 1], fr - static_cast<float>(r0));
    CHECK((f0 * ab.x + ab.y) == doctest::Approx(0.04287f).epsilon(0.01f));
    // Close-up wide Burley kernel at dpx = 4.35 px sums to 1 and has positive tail weight.
    const float wx = 4.35f * (256.f / 12.f);
    const size_t wi = static_cast<size_t>(wx);
    const float wf = wx - static_cast<float>(wi);
    const size_t wideBase = 514 + 4096 + 64;
    const auto wa = glm::mix(lut[wideBase + wi * 2], lut[wideBase + (wi + 1) * 2], wf);
    const auto wb = glm::mix(lut[wideBase + wi * 2 + 1], lut[wideBase + (wi + 1) * 2 + 1], wf);
    CHECK((wa.x + 2.f * (wa.y + wa.z + wa.w + wb.x + wb.y + wb.z)) == doctest::Approx(1.f).epsilon(1e-4f));
    CHECK(wb.z > 0.002f);
}

TEST_CASE("deterministic travelling wind field is exact, periodic and bounded") {
    const glm::vec3 dir = glm::normalize(glm::vec3(0.8f, 0.f, 0.6f));
    const glm::vec3 origin{15.5f, 0.f, -2.f};
    // Zero strength gives exact zero everywhere.
    const auto calm = tatara::makeWindField(dir, 0.f, origin, 12.34);
    CHECK(tatara::windVelocity(calm, {18.f, 4.f, 3.f}) == glm::vec3(0.f));
    CHECK(tatara::windTreeDisplacement(calm, {18.f, 4.f, 3.f}, 1.f, 0.3f, 1.f, 1.f) == glm::vec3(0.f));
    CHECK(tatara::windClothDisplacement(calm, {18.f, 4.f, 3.f}, 1.f, 0.3f, 1.f) == glm::vec3(0.f));
    // Pinned vertices stay strictly at rest.
    const auto gust = tatara::makeWindField(dir, 0.75f, origin, 7.25);
    CHECK(tatara::windTreeDisplacement(gust, {22.f, 6.f, -8.f}, 0.f, 0.4f, 1.f, 1.f) == glm::vec3(0.f));
    CHECK(tatara::windClothDisplacement(gust, {22.f, 6.f, -8.f}, 0.f, 0.4f, 1.f) == glm::vec3(0.f));
    // Advection identity: field travels at exactly 4 m/s along dir across negative and positive times.
    for (double t : {-1.0, -0.25, 0.0, 3.5, 47.8, 99.75}) {
        const double dt = 0.75;
        const auto w0 = tatara::makeWindField(dir, 0.85f, origin, t);
        const auto w1 = tatara::makeWindField(dir, 0.85f, origin, t + dt);
        const glm::vec3 p{21.3f, 5.f, -6.7f};
        const glm::vec3 advected = p + dir * static_cast<float>(4.0 * dt);
        CHECK(glm::distance(tatara::windVelocity(w0, p), tatara::windVelocity(w1, advected)) < 1e-4f);
    }
    // Exact 100 s (6,000-tick at 60 Hz) wrap continuity across negative and positive ticks.
    const auto wm = tatara::makeWindField(dir, 1.f, origin, -100.0 + 13.0 / 60.0);
    const auto w0 = tatara::makeWindField(dir, 1.f, origin, 13.0 / 60.0);
    const auto wp = tatara::makeWindField(dir, 1.f, origin, 100.0 + 13.0 / 60.0);
    const glm::vec3 probe{30.f, 8.f, 5.f};
    CHECK(glm::distance(tatara::windVelocity(wm, probe), tatara::windVelocity(w0, probe)) < 1e-5f);
    CHECK(glm::distance(tatara::windVelocity(wp, probe), tatara::windVelocity(w0, probe)) < 1e-5f);
    CHECK(glm::distance(tatara::windTreeDisplacement(wm, probe, 0.8f, 0.25f, 1.f, 1.f),
                        tatara::windTreeDisplacement(wp, probe, 0.8f, 0.25f, 1.f, 1.f)) < 1e-5f);
    CHECK(glm::distance(tatara::windClothDisplacement(wm, probe, 0.8f, 0.25f, 1.f),
                        tatara::windClothDisplacement(wp, probe, 0.8f, 0.25f, 1.f)) < 1e-5f);
    // Displacements stay strictly bounded at full strength and flutter vanishes when flutterVis == 0.
    float maxTree = 0.f, maxCloth = 0.f;
    for (int i = 0; i < 200; ++i) {
        const auto wf = tatara::makeWindField(dir, 1.f, origin, i * 0.13);
        const glm::vec3 pt = origin + glm::vec3(i * 0.37f - 25.f, 4.f, (i % 19) * 1.4f - 12.f);
        const glm::vec3 dt0 = tatara::windTreeDisplacement(wf, pt, 1.f, 0.31f, 1.f, 0.f);
        const glm::vec3 dt1 = tatara::windTreeDisplacement(wf, pt, 1.f, 0.31f, 1.f, 1.f);
        CHECK(glm::distance(dt0, dt1) <= 0.0051f);
        maxTree = std::max(maxTree, glm::length(dt1));
        maxCloth = std::max(maxCloth, glm::length(tatara::windClothDisplacement(wf, pt, 1.f, 0.31f, 1.f)));
    }
    CHECK(maxTree > 0.08f);
    CHECK(maxTree <= 0.17f);
    CHECK(maxCloth > 0.03f);
    CHECK(maxCloth <= 0.10f);
    // Analytical speed bound covers finite-difference sway velocity for both trees and cloth.
    const double stepT = 1.0 / 600.0;
    float maxTreeV = 0.f, maxClothV = 0.f;
    for (int i = 0; i < 200; ++i) {
        const auto wA = tatara::makeWindField(dir, 1.f, origin, i * 0.17);
        const auto wB = tatara::makeWindField(dir, 1.f, origin, i * 0.17 + stepT);
        const glm::vec3 pt = origin + glm::vec3(i * 0.29f - 20.f, 4.f, (i % 13) * 1.7f - 10.f);
        maxTreeV = std::max(maxTreeV, glm::distance(
            tatara::windTreeDisplacement(wA, pt, 1.f, 0.23f, 1.f, 0.f),
            tatara::windTreeDisplacement(wB, pt, 1.f, 0.23f, 1.f, 0.f)) / static_cast<float>(stepT));
        maxClothV = std::max(maxClothV, glm::distance(
            tatara::windClothDisplacement(wA, pt, 1.f, 0.23f, 1.f),
            tatara::windClothDisplacement(wB, pt, 1.f, 0.23f, 1.f)) / static_cast<float>(stepT));
    }
    const auto unitWind = tatara::makeWindField(dir, 1.f, origin, 0.0);
    CHECK(maxTreeV <= tatara::windMaxSpeed(unitWind, false) * 1.01f);
    CHECK(maxClothV <= tatara::windMaxSpeed(unitWind, true) * 1.01f);
    CHECK(tatara::windMaxSpeed(calm, false) == 0.f);
}
