#include <tatara/physics.hpp>
#include <tatara/scene.hpp>
#include <doctest/doctest.h>
#include <glm/gtc/matrix_transform.hpp>

using namespace tatara;

namespace {
// Reuse a unit cube at different scales, like a placed col. mesh.
Scene floorScene() {
    Scene scene;
    auto& cube = scene.collisionMeshes.emplace_back();
    cube.name = "col.box";
    for (float x : {-1.f, 1.f})
        for (float y : {-1.f, 1.f})
            for (float z : {-1.f, 1.f}) cube.vertices.emplace_back(x, y, z);
    scene.colliders.push_back({0, glm::scale(glm::translate(glm::mat4(1), {0, -1, 0}), {12, 1, 12})});
    return scene;
}

void walk(Character& body, glm::vec3 velocity, int steps = 60) {
    for (int i = 0; i < steps; ++i) body.step(velocity * physicsStep);
}
} // namespace

TEST_CASE("a capsule slides along a wall and a swept sphere keeps its radius clear") {
    auto scene = floorScene();
    scene.colliders.push_back({0, glm::scale(glm::translate(glm::mat4(1), {2, 2, 0}), {.1f, 2, 5})});
    PhysicsWorld world(scene);
    Character body(world, {0, 0, 0}, 1.76f, .28f);
    REQUIRE(body.grounded());
    walk(body, {4, 0, 3});
    CHECK(body.position().x == doctest::Approx(1.6).epsilon(.01));
    CHECK(body.position().z == doctest::Approx(3).epsilon(.01));
    CHECK(world.sweep({0, 1, 0}, {4, 1, 0}, .1f) == doctest::Approx(.45f).epsilon(.001));
    CHECK(world.sweep({0, 1, 0}, {-4, 1, 0}, .1f) == 1);
}

TEST_CASE("a capsule steps up 30 cm but cannot climb a high ledge") {
    for (float rise : {.3f, .31f, .35f, .4f}) {
        CAPTURE(rise);
        auto scene = floorScene();
        scene.colliders.push_back({0, glm::scale(glm::translate(glm::mat4(1), {3, rise - 1, 0}), {2, 1, 3})});
        PhysicsWorld world(scene);
        Character body(world, {0, 0, 0}, 1.76f, .28f);
        walk(body, {2, 0, 0}, 90);
        CHECK(body.grounded());
        if (rise == .3f) {
            CHECK(body.position().x > 2.8f);
            CHECK(body.position().y == doctest::Approx(.3f).epsilon(.005));
            walk(body, {-2, 0, 0}, 90);
            CHECK(std::abs(body.position().y) < .005f);
        } else {
            CHECK(body.position().x < 1);
            CHECK(std::abs(body.position().y) < .005f);
        }
    }
}

TEST_CASE("walk up and stand still on a 45 degree slope") {
    auto scene = floorScene();
    auto ramp = glm::rotate(glm::mat4(1), glm::radians(45.f), {0, 0, 1});
    scene.colliders.push_back({0, glm::scale(glm::translate(ramp, {3, -.5f, 0}), {3, .5f, 2})});
    PhysicsWorld world(scene);
    Character body(world, {-1, 0, 0}, 1.76f, .28f);
    walk(body, {3, 0, 0}, 90);
    REQUIRE(body.grounded());
    auto onSlope = body.position();
    CHECK(onSlope.y > 1);
    CHECK(onSlope.y == doctest::Approx(onSlope.x + .124f).epsilon(.01));
    walk(body, {}, 120);
    CHECK(body.grounded());
    CHECK(glm::distance(body.position(), onSlope) < .002f);
}

TEST_CASE("gravity, landing and a jump that cannot be repeated in mid-air") {
    PhysicsWorld world(floorScene());
    Character body(world, {0, 2, 0}, 1.76f, .28f);
    CHECK_FALSE(body.grounded());
    walk(body, {}, 30);
    CHECK(body.position().y == doctest::Approx(.733f).epsilon(.01));
    walk(body, {}, 30);
    CHECK(body.grounded());
    CHECK(std::abs(body.position().y) < .005f);
    body.step({}, 4);
    CHECK_FALSE(body.grounded());
    for (int i = 0; i < 20; ++i) body.step({}, 4);
    CHECK(body.position().y > .7f);
    CHECK(body.position().y < .85f);
    walk(body, {}, 40);
    CHECK(body.grounded());
    CHECK(std::abs(body.position().y) < .005f);
}
