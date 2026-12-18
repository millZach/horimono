#include <doctest/doctest.h>
#include <tatara/scene.hpp>
#include "wind_pool.hpp"
#include <glm/gtc/matrix_transform.hpp>

using namespace tatara;

TEST_CASE("a frame edit moves, removes and instances meshes while preserving motion history") {
    Scene scene;
    scene.meshes.resize(2);
    scene.materials.resize(1);
    auto start = glm::translate(glm::mat4{1}, {2, 0, 0});
    auto spawn = glm::translate(glm::mat4{1}, {5, 0, 0});
    scene.objects = {{0}, {1, start}};
    scene.update = [spawn](Frame frame) {
        auto& objects = frame.objects;
        if (frame.seconds == 0) {
            objects.erase(objects.begin());
            objects.push_back({1, spawn});
        }
        objects.front().transform[3].x += 4 * frame.dt;
        frame.materials.front().roughness = frame.seconds;
    };
    scene.advance(.25f, 0);
    REQUIRE(scene.objects.size() == 2);
    CHECK(scene.objects[0].mesh == scene.objects[1].mesh);
    CHECK(scene.objects[0].previous == start);
    CHECK(scene.objects[0].transform[3].x == 3);
    CHECK(scene.objects[1].previous == spawn);
    CHECK(scene.objects[1].transform == spawn);
    scene.advance(.25f, .25f);
    CHECK(scene.objects[0].previous[3].x == 3);
    CHECK(scene.objects[0].transform[3].x == 4);
    CHECK(scene.materials[0].roughness == .25f);
}

TEST_CASE("erasing objects ahead of wind trees never overwrites unrelated meshes or writes out of bounds") {
    Scene scene;
    scene.wind = {glm::normalize(glm::vec3(1.f, 0.f, 0.f)), 0.75f, {0.f, 0.f, 0.f}, 20.f, 15.f, 20.f};
    // Mesh 0 = prop, Mesh 1 = static tree crown, Meshes 2..3 = dynamic wind slots, Mesh 4 = trailing prop.
    scene.meshes.resize(5);
    scene.objects = {
        {0, glm::translate(glm::mat4{1}, {0, 0, 0})},          // prop ahead of trees (will be erased)
        {1, glm::translate(glm::mat4{1}, {5, 0, 0}), glm::translate(glm::mat4{1}, {5, 0, 0}), 0u},  // tree A
        {1, glm::translate(glm::mat4{1}, {10, 0, 0}), glm::translate(glm::mat4{1}, {10, 0, 0}), 1u}, // tree B
        {4, glm::translate(glm::mat4{1}, {12, 0, 0})}          // prop after trees
    };
    WindPool pool;
    pool.templates.push_back({1u, 0u, 2u, 100u, 1.f, false});
    pool.slots.push_back({0u, 2u, 10u, 0u, 10u, 0u, -1, 0.f});
    pool.slots.push_back({0u, 3u, 10u, 0u, 20u, 10u, -1, 0.f});
    pool.slotActive.assign(2, 0u);
    pool.placementsCpu.resize(2);
    pool.candidates.push_back({0u, scene.objects[1].transform, glm::mat4{1}, {5, 0, 0}, -1});
    pool.candidates.push_back({0u, scene.objects[2].transform, glm::mat4{1}, {10, 0, 0}, -1});

    // Bind both trees around origin with the real frame-step update path.
    constexpr float dt = 1.f / 60.f;
    CHECK(pool.update(scene, {0.f, 0.f, 0.f}, dt));
    CHECK(pool.resolvedMesh(scene.objects[0]) == 0u);
    CHECK(pool.resolvedMesh(scene.objects[1]) == 2u);
    CHECK(pool.resolvedMesh(scene.objects[2]) == 3u);
    CHECK(pool.resolvedMesh(scene.objects[3]) == 4u);

    // Erase the leading prop and reorder remaining objects: tree A is now index 0, prop is index 1, tree B is index 2.
    scene.objects.erase(scene.objects.begin());
    std::swap(scene.objects[1], scene.objects[2]);
    REQUIRE(scene.objects.size() == 3);
    CHECK(pool.resolvedMesh(scene.objects[0]) == 2u); // tree A follows its tag to slot 0
    CHECK(pool.resolvedMesh(scene.objects[1]) == 4u); // trailing prop unaffected
    CHECK(pool.resolvedMesh(scene.objects[2]) == 3u); // tree B follows its tag to slot 1

    // Jump focus far away (> 10 m snaps): both trees settle (frame 1) and release (frame 2) cleanly.
    CHECK(pool.update(scene, {100.f, 0.f, 0.f}, dt)); // settle frame
    CHECK(pool.resolvedMesh(scene.objects[1]) == 4u);
    pool.update(scene, {100.f, 0.f, 0.f}, dt); // release frame
    CHECK(pool.resolvedMesh(scene.objects[0]) == 1u);
    CHECK(pool.resolvedMesh(scene.objects[1]) == 4u);
    CHECK(pool.resolvedMesh(scene.objects[2]) == 1u);
    CHECK(pool.candidates[0].slot == -1);
    CHECK(pool.candidates[1].slot == -1);

    // Re-enter around tree A, then erase tree A itself: its slot releases cleanly and prop stays untouched.
    CHECK(pool.update(scene, {5.f, 0.f, 0.f}, dt));
    CHECK(pool.resolvedMesh(scene.objects[0]) == 2u);
    scene.objects.erase(scene.objects.begin());
    pool.update(scene, {5.f, 0.f, 0.f}, dt);
    CHECK(pool.resolvedMesh(scene.objects[0]) == 4u);
    CHECK(pool.candidates[0].slot == -1);
}

TEST_CASE("Frame::windFocus activates without any separate flag") {
    Scene scene;
    scene.wind.origin = {1.f, 2.f, 3.f};
    CHECK(scene.wind.focusPoint() == glm::vec3(1.f, 2.f, 3.f));
    scene.update = [](Frame frame) {
        REQUIRE(frame.windFocus != nullptr);
        *frame.windFocus = {12.f, 0.f, -4.f};
    };
    scene.advance(1.f / 60.f, 1.f / 60.f);
    CHECK(scene.wind.focusPoint() == glm::vec3(12.f, 0.f, -4.f));
}
