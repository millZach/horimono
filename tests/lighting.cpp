#include <doctest/doctest.h>
#include "../engine/shaders/neutral.h"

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
