#include <tatara/animation.hpp>
#include <doctest/doctest.h>
#include <array>
#include <stdexcept>

using namespace tatara;

namespace {
Clip loop(int frames, float height, float distance) {
    Clip clip;
    for (int i = 0; i <= frames; ++i) {
        float phase = static_cast<float>(i) / static_cast<float>(frames);
        clip.poses.emplace_back().translation.y = height * (1 - std::abs(2 * phase - 1));
        clip.trajectory.push_back({{0, 0, phase * distance}});
    }
    return clip;
}
} // namespace

TEST_CASE("sampling interpolates between 30 Hz keys and clamps one-shot clips") {
    auto clip = loop(30, 3, 2);
    LocalPose pose(1);
    sample(clip, .25f, false, pose);
    CHECK(pose[0].translation.y == doctest::Approx(1.5));
    sample(clip, 1.5f, false, pose);
    CHECK(pose[0].translation.y == 0);
    CHECK(movement(clip, .75f, 2, false).translation.z == doctest::Approx(.5));
    CHECK_THROWS_AS(sample(clip, 0, false, {}), std::invalid_argument);
}

TEST_CASE("a loop crosses its seam without rewinding the root or popping the pose") {
    auto clip = loop(30, 1, 1.5f);
    LocalPose left(1), right(1);
    sample(clip, .99f, true, left);
    sample(clip, 1.01f, true, right);
    CHECK(left[0].translation.y == doctest::Approx(right[0].translation.y));
    CHECK(movement(clip, .99f, 1.01f, true).translation.z == doctest::Approx(.03));
    CHECK(movement(clip, -.1f, 2.1f, true).translation.z == doctest::Approx(3.3));
    clip.trajectory.back().rotation = glm::angleAxis(glm::half_pi<float>(), glm::vec3(0, 1, 0));
    auto twice = movement(clip, 0, 2, true);
    CHECK(twice.translation.x == doctest::Approx(1.5));
    CHECK(twice.translation.z == doctest::Approx(1.5));
    CHECK(std::abs(twice.rotation.w) < .0001f);
}

TEST_CASE("weighted loops of different lengths sample the same phase and blend their own strides") {
    auto slow = loop(36, 1, 1.2f), fast = loop(20, 3, 2.f);
    LocalPose pose(1);
    auto delta = blend(std::array{WeightedClip{slow, 1}, WeightedClip{fast, 3}}, .25f, .5f, pose);
    CHECK(pose[0].translation.y == doctest::Approx(2.5));
    CHECK(delta.translation.z == doctest::Approx(.45));
    CHECK_THROWS_AS(blend({}, 0, 1, pose), std::invalid_argument);
}

TEST_CASE("cross-fade uses the shortest arc and the hierarchy carries the child") {
    LocalPose a(2), b(2);
    a[0].rotation = glm::angleAxis(glm::radians(170.f), glm::vec3(0, 1, 0));
    b[0].rotation = glm::angleAxis(glm::radians(-170.f), glm::vec3(0, 1, 0));
    b[0].translation.y = 4;
    b[1].translation.z = 2;
    crossFade(a, b, .5f);
    CHECK(std::abs(b[0].rotation.w) < .0001f);
    Skeleton skeleton(2);
    skeleton[1].parent = 0;
    std::array<glm::mat4, 2> result;
    modelMatrices(skeleton, b, result);
    CHECK(result[1][3].y == doctest::Approx(2));
    CHECK(result[1][3].z == doctest::Approx(-1));
    crossFade(a, b, 0);
    CHECK(b[0].translation == a[0].translation);
}
