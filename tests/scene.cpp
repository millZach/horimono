#include <doctest/doctest.h>
#include <tatara/scene.hpp>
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
