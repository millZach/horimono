#include <doctest/doctest.h>
#include "../engine/shaders/neutral.h"
#include "daylight.hpp"
#include "lights.hpp"
#include "shadow_boxes.hpp"
#include "skin_lut.hpp"
#include "wind_pool.hpp"
#include <tatara/wind.h>
#include <glm/gtc/matrix_transform.hpp>
#include <limits>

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
    // Analytical speed bound covers dense finite-difference sway + flutter velocity for both trees and cloth.
    // Sampling covers (t, x, z, phi) densely enough that an underestimated tree bound like 0.11 m/s fails.
    const double stepT = 1.0 / 600.0;
    float maxTreeSwayV = 0.f, maxTreeFlutterV = 0.f, maxClothV = 0.f;
    for (int it = 0; it < 40; ++it) {
        const double t = it * 0.25;
        const auto wA = tatara::makeWindField(dir, 1.f, origin, t);
        const auto wB = tatara::makeWindField(dir, 1.f, origin, t + stepT);
        for (int ix = 0; ix < 10; ++ix) {
            for (int iz = 0; iz < 5; ++iz) {
                const glm::vec3 pt = origin + glm::vec3(ix * 4.f, 4.f, iz * 6.f);
                for (int ip = 0; ip < 8; ++ip) {
                    const float phi = ip * 0.125f;
                    maxTreeSwayV = std::max(maxTreeSwayV, glm::distance(
                        tatara::windTreeDisplacement(wA, pt, 1.f, phi, 1.f, 0.f),
                        tatara::windTreeDisplacement(wB, pt, 1.f, phi, 1.f, 0.f)) / static_cast<float>(stepT));
                    maxTreeFlutterV = std::max(maxTreeFlutterV, glm::distance(
                        tatara::windTreeDisplacement(wA, pt, 1.f, phi, 1.f, 1.f),
                        tatara::windTreeDisplacement(wB, pt, 1.f, phi, 1.f, 1.f)) / static_cast<float>(stepT));
                    maxClothV = std::max(maxClothV, glm::distance(
                        tatara::windClothDisplacement(wA, pt, 1.f, phi, 1.f),
                        tatara::windClothDisplacement(wB, pt, 1.f, phi, 1.f)) / static_cast<float>(stepT));
                }
            }
        }
    }
    const auto unitWind = tatara::makeWindField(dir, 1.f, origin, 0.0);
    CHECK(maxTreeSwayV > 0.115f);
    CHECK(maxTreeFlutterV > 0.140f);
    CHECK(maxClothV > 0.110f);
    CHECK(maxTreeSwayV <= tatara::windMaxSpeed(unitWind, false));
    CHECK(maxTreeFlutterV <= tatara::windMaxSpeed(unitWind, false));
    CHECK(maxClothV <= tatara::windMaxSpeed(unitWind, true));
    CHECK(tatara::windMaxSpeed(calm, false) == 0.f);
}

TEST_CASE("windHistoryLimit scales monotonically with penumbra width and clamps to [4, 16]") {
    const float tanRho = std::tan(glm::radians(0.24f));
    // Close contact / fast step clamps to minimum 4 frames.
    CHECK(tatara::windHistoryLimit(0.f, tanRho, 0.002f) == doctest::Approx(4.f));
    CHECK(tatara::windHistoryLimit(0.5f, tanRho, 0.010f) == doctest::Approx(4.f));
    // Wide distant foliage penumbra clamps to maximum 16 frames (one 4x4 stratified sun-disk cycle).
    CHECK(tatara::windHistoryLimit(30.f, tanRho, 0.001f) == doctest::Approx(16.f));
    // Pin exact mid-range values against 1 + 0.35 * (2 * d * tanRho) / step so factor drift fails.
    const float nearN = tatara::windHistoryLimit(4.f, tanRho, 0.002f);
    const float midN = tatara::windHistoryLimit(6.f, tanRho, 0.002f);
    const float farN = tatara::windHistoryLimit(10.f, tanRho, 0.002f);
    const float fastN = tatara::windHistoryLimit(10.f, tanRho, 0.004f);
    CHECK(nearN == doctest::Approx(6.8643f).epsilon(0.01f));
    CHECK(midN == doctest::Approx(9.7965f).epsilon(0.01f));
    CHECK(farN == doctest::Approx(15.6609f).epsilon(0.01f));
    CHECK(fastN == doctest::Approx(8.3304f).epsilon(0.01f));
    // Tiny/zero dirtyStep safely saturates at 16 without NaN or Inf.
    CHECK(tatara::windHistoryLimit(5.f, tanRho, 0.f) == doctest::Approx(16.f));
}

TEST_CASE("ShadowDirtyList coalesces ranges, sorts fast-first and prevents slow boxes from evicting fast ones") {
    tatara::ShadowDirtyList list(4);
    // Coalesce two slow ranges sharing one placement origin, keeping the larger speed bound.
    list.add({0, 0, 0}, {1, 2, 1}, 0.001f, {10, 0, 0}, 2u, true);
    list.add({0.5f, 1, 0}, {2, 3, 1}, 0.003f, {10, 0, 0}, 2u, true);
    REQUIRE(list.count == 1u);
    CHECK(list.boxes[0].minPos.x == doctest::Approx(0.f));
    CHECK(list.boxes[0].maxPos.x == doctest::Approx(2.f));
    CHECK(list.boxes[0].maxPos.w == doctest::Approx(0.003f));

    // Fill remaining 3 slots with slow boxes of varying speeds.
    list.add({0, 0, 0}, {1, 1, 1}, 0.0015f, {20, 0, 0}, 2u, true);
    list.add({0, 0, 0}, {1, 1, 1}, 0.0050f, {30, 0, 0}, 2u, true);
    list.add({0, 0, 0}, {1, 1, 1}, 0.0020f, {40, 0, 0}, 2u, true);
    REQUIRE(list.count == 4u);

    // A fast skinned caster must evict a slow wind box when full.
    list.add({-1, 0, -1}, {1, 2, 1}, -1.f, {0, 0, 0}, 1u, true);
    // A second fast rigid mover evicts another slow wind box.
    list.add({5, 0, 5}, {6, 1, 6}, -1.f, {5, 0, 5}, 3u, false);
    REQUIRE(list.count == 4u);

    list.sortFastFirst();
    CHECK(list.boxes[0].maxPos.w <= 0.f);
    CHECK(list.boxes[1].maxPos.w <= 0.f);
    CHECK(list.boxes[2].maxPos.w > 0.f);
    CHECK(list.boxes[3].maxPos.w > 0.f);
    CHECK(list.boxes[2].maxPos.w >= list.boxes[3].maxPos.w);

    // When all slots are fast, a slow wind box must never evict any fast box.
    tatara::ShadowDirtyList fastFull(2);
    fastFull.add({0, 0, 0}, {1, 1, 1}, -1.f, {0, 0, 0}, 1u, true);
    fastFull.add({2, 0, 0}, {3, 1, 1}, -1.f, {2, 0, 0}, 3u, false);
    fastFull.add({4, 0, 0}, {5, 1, 1}, 0.004f, {4, 0, 0}, 2u, true);
    REQUIRE(fastFull.count == 2u);
    CHECK(fastFull.boxes[0].maxPos.w <= 0.f);
    CHECK(fastFull.boxes[1].maxPos.w <= 0.f);
}

TEST_CASE("WindPool handles slot enter, settle-before-release, easing, 14 m/s cap, NaN recovery and long-jump snap") {
    constexpr float dt = 1.f / 60.f;
    tatara::Scene scene;
    scene.wind = {glm::normalize(glm::vec3(1.f, 0.f, 0.f)), 0.75f, {0.f, 0.f, 0.f}, 35.6f, 29.f, 36.5f};
    // Mesh 0 = static crown; Meshes 1..3 = 3 dynamic slots shared across 5 near trees + 2 far trees at x=100..103.
    scene.meshes.resize(4);
    const float xs[7] = {2.f, 5.f, 9.5f, 11.f, 14.f, 100.f, 103.f};
    tatara::WindPool pool;
    pool.maxActiveRanges = 96u;
    pool.maxActiveTris = 280000u;
    pool.templates.push_back({0u, 0u, 3u, 100u, 1.f, false});
    for (uint32_t s = 0; s < 3; ++s) {
        pool.slots.push_back({0u, 1u + s, 10u, 0u, 10u * (s + 1u), 10u * s, -1, 0.f, 0.f});
    }
    pool.slotActive.assign(3, 0u);
    pool.placementsCpu.resize(3);
    for (uint32_t i = 0; i < 7; ++i) {
        auto xf = glm::translate(glm::mat4{1}, {xs[i], 0.f, 0.f});
        scene.objects.push_back({0u, xf, xf, i});
        pool.candidates.push_back({0u, xf, glm::mat4{1}, {xs[i], 0.f, 0.f}, -1});
    }

    // 1. More near trees (5) than slots (3) inside active radius: nearest 3 bind with reset bit; 4th & 5th stay static.
    CHECK(pool.update(scene, {0.f, 0.f, 0.f}, dt));
    for (uint32_t i = 0; i < 3; ++i) {
        CHECK(pool.candidates[i].slot >= 0);
        const auto si = static_cast<size_t>(pool.candidates[i].slot);
        CHECK(pool.slotActive[si] == 1u);
        CHECK((pool.placementsCpu[si].layout.w & 0x80000000u) != 0u); // previousPositions reset on enter
        CHECK(pool.resolvedMesh(scene.objects[i]) == pool.slots[si].dynMeshIndex);
    }
    CHECK(pool.candidates[3].slot == -1);
    CHECK(pool.candidates[4].slot == -1);
    CHECK(pool.resolvedMesh(scene.objects[3]) == 0u);
    CHECK(pool.resolvedMesh(scene.objects[4]) == 0u);
    CHECK(pool.slots[static_cast<size_t>(pool.candidates[2].slot)].lastFade <
          pool.slots[static_cast<size_t>(pool.candidates[0].slot)].lastFade);
    CHECK(pool.slots[static_cast<size_t>(pool.candidates[2].slot)].lastFade > 0.f);

    // 2. Continuing frame clears the previousPositions reset bit while keeping the same slots.
    const int32_t slot0 = pool.candidates[0].slot;
    CHECK(pool.update(scene, {0.f, 0.f, 0.f}, dt));
    CHECK(pool.candidates[0].slot == slot0);
    CHECK((pool.placementsCpu[static_cast<size_t>(slot0)].layout.w & 0x80000000u) == 0u);

    // 3. Small 3.5 m F2 step through update(..., dt) eases smoothly (< 0.2 m on frame 1) without snapping.
    CHECK(pool.update(scene, {3.5f, 0.f, 0.f}, dt));
    CHECK(pool.focusCurrent.x > 0.05f);
    CHECK(pool.focusCurrent.x < 0.20f);
    for (int f = 0; f < 180; ++f) pool.update(scene, {3.5f, 0.f, 0.f}, dt);
    CHECK(glm::distance(pool.focusCurrent, glm::vec3(3.5f, 0.f, 0.f)) < 0.02f);

    // 4. Medium 8.0 m step and exact 10.0 m threshold ease at the 14 m/s cap; 10.1 m snaps immediately.
    pool.focusCurrent = {0.f, 0.f, 0.f};
    pool.update(scene, {8.0f, 0.f, 0.f}, dt);
    CHECK(pool.focusCurrent.x == doctest::Approx(14.f * dt).epsilon(1e-4f));

    pool.focusCurrent = {0.f, 0.f, 0.f};
    pool.update(scene, {10.0f, 0.f, 0.f}, dt);
    CHECK(pool.focusCurrent.x == doctest::Approx(14.f * dt).epsilon(1e-4f));

    pool.focusCurrent = {0.f, 0.f, 0.f};
    pool.update(scene, {10.1f, 0.f, 0.f}, dt);
    CHECK(pool.focusCurrent == glm::vec3(10.1f, 0.f, 0.f));

    // Explicit dt = 0 snaps intentionally even for a small step.
    pool.focusCurrent = {0.f, 0.f, 0.f};
    pool.update(scene, {3.5f, 0.f, 0.f}, 0.f); // intentional snap (dt = 0)
    CHECK(pool.focusCurrent == glm::vec3(3.5f, 0.f, 0.f));

    // A NaN target cannot poison focusCurrent permanently: the next valid target snaps focus back and restores sway.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    pool.update(scene, {qnan, 0.f, 0.f}, dt);
    CHECK(pool.update(scene, {0.f, 0.f, 0.f}, dt));
    CHECK(pool.focusCurrent == glm::vec3(0.f, 0.f, 0.f));
    for (uint32_t i = 0; i < 3; ++i) {
        REQUIRE(pool.candidates[i].slot >= 0);
        CHECK(pool.slotActive[static_cast<size_t>(pool.candidates[i].slot)] == 1u);
        CHECK(pool.placementsCpu[static_cast<size_t>(pool.candidates[i].slot)].anchorFade.w > 0.f);
    }

    // 5. Fast flight (13 m/s as in Flight::fly / fly-forward.json) trails by ~5.2 m and never trips the 10 m snap.
    pool.focusCurrent = {0.f, 0.f, 0.f};
    glm::vec3 flyTarget{0.f, 0.f, 0.f};
    float maxLag = 0.f, maxStep = 0.f;
    for (int f = 0; f < 300; ++f) {
        flyTarget.x += 13.f * dt;
        const glm::vec3 before = pool.focusCurrent;
        pool.update(scene, flyTarget, dt);
        maxLag = std::max(maxLag, glm::distance(flyTarget, pool.focusCurrent));
        maxStep = std::max(maxStep, glm::distance(pool.focusCurrent, before));
    }
    CHECK(maxLag < 6.f);
    CHECK(maxStep <= 13.5f * dt);

    // 6. Long jump (> 10 m) snaps immediately on frame 1 (fails without snap): far trees bind at x=100,
    //    then jumping 100 m back to origin reclaims leaving slots so near trees sway on the very first frame.
    pool.update(scene, {100.f, 0.f, 0.f}, dt); // snaps to 100 m; slots are free after flight, so far trees bind immediately
    CHECK(pool.focusCurrent == glm::vec3(100.f, 0.f, 0.f));
    CHECK(pool.candidates[5].slot >= 0);
    CHECK(pool.candidates[6].slot >= 0);
    // Run one more frame at 100 m (near trees remain unbound).
    pool.update(scene, {100.f, 0.f, 0.f}, dt);
    CHECK(pool.candidates[0].slot == -1);
    CHECK(pool.candidates[1].slot == -1);
    CHECK(pool.candidates[2].slot == -1);

    // Now snap 100 m back to origin in one update(..., dt): near trees 0, 1, 2 must bind immediately on frame 1!
    CHECK(pool.update(scene, {0.f, 0.f, 0.f}, dt));
    CHECK(pool.focusCurrent == glm::vec3(0.f, 0.f, 0.f));
    for (uint32_t i = 0; i < 3; ++i) {
        REQUIRE(pool.candidates[i].slot >= 0);
        const auto si = static_cast<size_t>(pool.candidates[i].slot);
        CHECK(pool.slotActive[si] == 1u);
        CHECK(pool.placementsCpu[si].anchorFade.w > 0.f);
        CHECK((pool.placementsCpu[si].layout.w & 0x80000000u) != 0u);
    }

    // 7. Moving focus to 200 m (no trees nearby) triggers a 1-frame rest settle (fade=0, still active), then releases on frame 2.
    CHECK(pool.update(scene, {200.f, 0.f, 0.f}, dt));
    for (uint32_t i = 0; i < 3; ++i) {
        REQUIRE(pool.candidates[i].slot >= 0);
        const auto si = static_cast<size_t>(pool.candidates[i].slot);
        CHECK(pool.slotActive[si] == 1u);
        CHECK(pool.placementsCpu[si].anchorFade.w == 0.f);
        CHECK(pool.slots[si].lastFade == 0.f);
    }
    pool.update(scene, {200.f, 0.f, 0.f}, dt);
    for (uint32_t i = 0; i < 3; ++i) {
        CHECK(pool.candidates[i].slot == -1);
        CHECK(pool.resolvedMesh(scene.objects[i]) == 0u);
    }
    for (uint8_t a : pool.slotActive) CHECK(a == 0u);
}

TEST_CASE("WindPool enforces maxActiveRanges and maxActiveTris budgets with smooth cutoff fade") {
    constexpr float dt = 1.f / 60.f;
    tatara::Scene scene;
    scene.wind = {glm::normalize(glm::vec3(1.f, 0.f, 0.f)), 0.75f, {0.f, 0.f, 0.f}, 35.6f, 29.f, 36.5f};
    // 5 tree slots (not template-limited) + 1 cloth slot so global range/tri budgets are the binding limit.
    scene.meshes.resize(8);
    auto makePool = [&](uint32_t maxRanges, uint32_t maxTris) {
        tatara::WindPool p;
        p.maxActiveRanges = maxRanges;
        p.maxActiveTris = maxTris;
        // Template 0: 5 tree slots, 1000 tris each (static crown mesh 0, dyn meshes 1..5).
        p.templates.push_back({0u, 0u, 5u, 1000u, 1.f, false});
        // Template 1: 1 cloth slot, 400 tris (static mesh 6, dyn mesh 7).
        p.templates.push_back({6u, 5u, 1u, 400u, 1.f, true});
        for (uint32_t s = 0; s < 5; ++s)
            p.slots.push_back({0u, 1u + s, 10u, 0u, 10u * (s + 1u), 10u * s, -1, 0.f, 0.f});
        p.slots.push_back({1u, 7u, 10u, 0u, 60u, 50u, -1, 0.f, 0.f});
        p.slotActive.assign(6, 0u);
        p.placementsCpu.resize(6);
        scene.objects.clear();
        const float treeX[5] = {4.f, 8.f, 13.5f, 15.f, 20.f};
        for (uint32_t i = 0; i < 5; ++i) {
            auto xf = glm::translate(glm::mat4{1}, {treeX[i], 0.f, 0.f});
            scene.objects.push_back({0u, xf, xf, i});
            p.candidates.push_back({0u, xf, glm::mat4{1}, {treeX[i], 0.f, 0.f}, -1});
        }
        auto cxf = glm::translate(glm::mat4{1}, {22.f, 0.f, 0.f});
        scene.objects.push_back({6u, cxf, cxf, 5u});
        p.candidates.push_back({1u, cxf, glm::mat4{1}, {22.f, 0.f, 0.f}, -1});
        return p;
    };

    // Range budget = 4 (cloth takes 1, leaving 3 trees: x=4, 8, 13.5; rCut shrinks to 4th tree x=15).
    auto byRange = makePool(4u, 280000u);
    CHECK(byRange.update(scene, {0.f, 0.f, 0.f}, dt));
    CHECK(byRange.candidates[5].slot >= 0); // cloth prioritized ahead of trees
    CHECK(byRange.candidates[0].slot >= 0);
    CHECK(byRange.candidates[1].slot >= 0);
    CHECK(byRange.candidates[2].slot >= 0);
    CHECK(byRange.candidates[3].slot == -1);
    CHECK(byRange.candidates[4].slot == -1);
    // Boundary tree at x=13.5 sits inside [0.8 * 15 = 12, 15) so its fade smoothly tapers below 1.
    CHECK(byRange.slots[static_cast<size_t>(byRange.candidates[2].slot)].lastFade < 1.f);
    CHECK(byRange.slots[static_cast<size_t>(byRange.candidates[2].slot)].lastFade > 0.f);

    // Triangle budget = 2500 (cloth takes 400, leaving 2100 -> at most 2 trees of 1000 tris: x=4, 8).
    auto byTris = makePool(96u, 2500u);
    CHECK(byTris.update(scene, {0.f, 0.f, 0.f}, dt));
    CHECK(byTris.candidates[5].slot >= 0); // cloth
    CHECK(byTris.candidates[0].slot >= 0);
    CHECK(byTris.candidates[1].slot >= 0);
    CHECK(byTris.candidates[2].slot == -1);
    CHECK(byTris.candidates[3].slot == -1);
    CHECK(byTris.candidates[4].slot == -1);
}

TEST_CASE("hidden objects pack emitter draw indices and emit no light") {
    tatara::Scene scene;
    tatara::Material plain{};
    tatara::Material lampMat{};
    lampMat.emissiveColor = {20.f, 18.f, 14.f};
    scene.materials = {plain, lampMat};

    tatara::Mesh nonEmitter;
    tatara::Mesh lampMesh;
    lampMesh.emitters.push_back({{0.f, 0.f, 0.f}, 0.25f, {1.f, 1.f, 1.f}, 1.0f, 1u});
    scene.meshes = {nonEmitter, lampMesh};

    auto placeAt = [](uint32_t mesh, glm::vec3 pos) {
        tatara::Object o{};
        o.mesh = mesh;
        o.transform = o.previous = glm::translate(glm::mat4(1.f), pos);
        return o;
    };
    // Object 0: non-emitter (toggled hidden); Object 1: lamp A (toggled hidden);
    // Object 2: lamp B placed AFTER both hidden candidates.
    scene.objects = {
        placeAt(0u, {0.f, 0.f, -3.f}),
        placeAt(1u, {-1.f, 0.f, -3.f}),
        placeAt(1u, {+1.f, 0.f, -3.f}),
    };

    tatara::Camera camera;
    camera.eye = {0.f, 0.f, 2.f};
    camera.aimAt({0.f, 0.f, -3.f});
    tatara::LightPicker picker;

    // 1. All visible: lamp A is draw 1, lamp B is draw 2.
    auto allVis = picker.select(scene, camera, 1.f, 0.f, 1.f / 60.f);
    REQUIRE(allVis.size() == 2u);
    CHECK(allVis[0].instance == 1u);
    CHECK(allVis[1].instance == 2u);
    const glm::vec3 lampBIntensity = allVis[1].intensity;

    // 2. Hide non-emitter object 0: lamp A shifts to draw 0, lamp B shifts to draw 1.
    scene.objects[0].hidden = true;
    auto cardHidden = picker.select(scene, camera, 1.f, 0.f, 1.f / 60.f);
    REQUIRE(cardHidden.size() == 2u);
    CHECK(cardHidden[0].instance == 0u);
    CHECK(cardHidden[1].instance == 1u);
    CHECK(glm::distance(cardHidden[1].intensity, lampBIntensity) < 1e-4f);

    // 3. Unhide object 0 and hide lamp A (object 1): lamp A emits zero light, and lamp B
    //    shifts to draw 1 without losing its pool level.
    scene.objects[0].hidden = false;
    scene.objects[1].hidden = true;
    auto lampHidden = picker.select(scene, camera, 1.f, 0.f, 1.f / 60.f);
    REQUIRE(lampHidden.size() == 1u);
    CHECK(lampHidden[0].position.x == doctest::Approx(1.f));
    CHECK(lampHidden[0].instance == 1u);
    CHECK(glm::distance(lampHidden[0].intensity, lampBIntensity) < 1e-4f);
}
