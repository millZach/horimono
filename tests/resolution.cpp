#include "resolution.hpp"
#include <doctest/doctest.h>
#include <cmath>

using namespace tatara;

TEST_CASE("scene resolution respects the pixel ceiling, aspect ratio and fixed overrides") {
    Resolution resolution;
    VkExtent2D panel{2560, 1600};
    auto scene = resolution.select(panel, {});
    CHECK(scene.width * scene.height <= 2'073'600);
    CHECK(scene.width >= 1820);
    CHECK(std::abs(scene.width * .625 - scene.height) < 1.);
    CHECK(resolution.select({1280,720}, {}).width == 1280);
    CHECK(resolution.select({1920,1080}, {}).height == 1080);
    auto fixed = resolution.select(panel, {false, .75f});
    CHECK(fixed.width == 1920);
    CHECK(fixed.height == 1200);
    for (int i = 0; i < 60; ++i) resolution.observe(40);
    CHECK(resolution.select(panel, {false, .75f}).width == fixed.width);
    CHECK(resolution.select({1,1}, {false, .5f}).height == 1);
}

TEST_CASE("automatic resolution settles, reaches its floor and recovers with headroom") {
    Resolution resolution;
    VkExtent2D output{1920, 1080};
    RenderScale mode{true, 1, 8};
    auto size = [&] { return resolution.select(output, mode); };
    auto run = [&](double gpuMs, int frames) {
        for (int i = 0; i < frames; ++i) {
            size();
            resolution.observe(i % 19 == 0 ? 40. : gpuMs);
        }
    };
    run(11.,16);
    auto lowered = size();
    CHECK(lowered.width < output.width);
    CHECK(lowered.width > 1152);
    run(7.6,300);
    CHECK(size().width == lowered.width);
    run(30.,64);
    CHECK(size().width == 1152);
    CHECK(size().height == 648);
    run(3.,32);
    CHECK(size().width == 1152);
    run(3.,96);
    CHECK(size().width == 1920);
    run(7.9,300);
    CHECK(size().width == 1920);
    run(30.,32);
    CHECK(resolution.select({2560,1440}, mode).width == 1920);
}

TEST_CASE("default automatic budget matches the 13.3 ms frame-time target") {
    RenderScale defaults{};
    CHECK(defaults.automatic);
    CHECK(defaults.budgetMs == doctest::Approx(13.3f));
    Resolution resolution;
    VkExtent2D output{1920, 1080};
    for (int i = 0; i < 16; ++i) {
        resolution.select(output, defaults);
        resolution.observe(13.6);
    }
    CHECK(resolution.select(output, defaults).width < output.width);
}

TEST_CASE("maximum backing extent respects cap and fixed overrides") {
    Resolution resolution;
    RenderScale autoMode{};
    auto cap1080 = resolution.maximum({1920, 1080}, autoMode);
    CHECK(cap1080.width == 1920);
    CHECK(cap1080.height == 1080);
    auto cap1600 = resolution.maximum({2560, 1600}, autoMode);
    CHECK(cap1600.width * cap1600.height <= 2'073'600);
    CHECK(cap1600.width >= 1820);
    auto fixed75 = resolution.maximum({1920, 1080}, {false, .75f});
    CHECK(fixed75.width == 1920);
    CHECK(fixed75.height == 1080);
}

TEST_CASE("select never exceeds maximum across outputs, scales, budgets and transitions") {
    const VkExtent2D outputs[] = {
        {1, 1}, {640, 360}, {960, 540}, {1280, 720}, {1366, 768},
        {1920, 1080}, {2560, 1440}, {2560, 1600}, {3840, 2160},
    };
    const float fixedScales[] = {0.5f, 0.6f, 0.75f, 0.85f, 0.99f, 1.0f};
    const float budgets[] = {0.001f, 0.5f, 8.0f, 13.3f, 16.6f, 100.0f};

    for (VkExtent2D output : outputs) {
        for (float s : fixedScales) {
            Resolution res;
            RenderScale mode{false, s, 13.3f};
            VkExtent2D lim = res.maximum(output, mode);
            for (int f = 0; f < 40; ++f) {
                VkExtent2D sel = res.select(output, mode);
                REQUIRE(sel.width >= 1);
                REQUIRE(sel.height >= 1);
                REQUIRE(sel.width <= lim.width);
                REQUIRE(sel.height <= lim.height);
                res.observe(f < 20 ? 40.0 : 2.0);
            }
        }
        for (float budget : budgets) {
            Resolution res;
            RenderScale mode{true, 1.0f, budget};
            VkExtent2D lim = res.maximum(output, mode);
            for (int f = 0; f < 220; ++f) {
                VkExtent2D sel = res.select(output, mode);
                REQUIRE(sel.width >= 1);
                REQUIRE(sel.height >= 1);
                REQUIRE(sel.width <= lim.width);
                REQUIRE(sel.height <= lim.height);
                res.observe(f < 80 ? 40.0 : 1.0);
            }
            // Also verify switching between Auto and Fixed 100% mid-stream.
            for (bool automatic : {false, true}) {
                RenderScale switched{automatic, 1.0f, budget};
                VkExtent2D sel = res.select(output, switched);
                VkExtent2D limSw = res.maximum(output, switched);
                REQUIRE(sel.width <= limSw.width);
                REQUIRE(sel.height <= limSw.height);
            }
        }
    }
}
