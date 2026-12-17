#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include <tatara/camera.hpp>

TEST_CASE("a camera target projects to the centre, with Vulkan depth") {
    tatara::Camera camera{{6, 2, 4}};
    glm::vec3 target{2, 1, -3};
    camera.aimAt(target);
    auto p = camera.viewProjection(16.f / 9.f) * glm::vec4(target, 1);
    CHECK(glm::length(glm::vec2(p) / p.w) < 1e-5f);
    CHECK(p.z > 0.f);
    CHECK(p.z < p.w);
}

TEST_CASE("reversed depth resolves centimetres beyond ten kilometres") {
    const auto vp = tatara::Camera{}.viewProjection(16.f / 9.f);
    auto depth = [&](float distance) {
        auto p = vp * glm::vec4(0, 0, -distance, 1);
        return p.z / p.w;
    };
    CHECK(depth(.045f) == doctest::Approx(1));
    CHECK(depth(10000.f) > depth(10000.01f));
    CHECK(depth(10000.01f) > depth(30000.f));
    CHECK(depth(30000.f) > 0);
}
