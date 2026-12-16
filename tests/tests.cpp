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
