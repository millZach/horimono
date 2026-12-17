#include <tatara/render_graph.hpp>
#include <doctest/doctest.h>
#include <stdexcept>

using namespace tatara;

TEST_CASE("posed geometry feeds the surface pass and acceleration build before any ray query") {
    RenderGraph g;
    g.add("Rays", {{"scene", Access::query}, {"depth", Access::sample}, {"color", Access::storage}});
    g.add("Surfaces", {{"vertices", Access::buffer}, {"depth", Access::depth}});
    g.add("Refit", {{"vertices", Access::buffer}, {"scene", Access::build}});
    g.add("Skin", {{"vertices", Access::bufferWrite}});
    auto plan = g.compile("Rays");
    REQUIRE(plan.steps.size() == 4);
    CHECK(g.pass(plan.steps.front().pass).name == "Skin");
    CHECK(g.pass(plan.steps.back().pass).name == "Rays");
    CHECK(plan.steps[1].transitions.front().before == Access::bufferWrite);
    CHECK(plan.steps[1].transitions.front().after == Access::buffer);
}

TEST_CASE("plan the live subgraph with a shared input before either reader") {
    RenderGraph g;
    g.input("camera", Access::buffer);
    g.add("Output", {{"lit", Access::sample}, {"depth", Access::sample}, {"screen", Access::color}});
    g.add("Unused", {{"cache", Access::storage}});
    g.add("Light", {{"depth", Access::sample}, {"lit", Access::storage}});
    g.add("Geometry", {{"camera", Access::buffer}, {"depth", Access::depth}});
    auto plan = g.compile("Output");
    REQUIRE(plan.steps.size() == 3);
    CHECK(g.pass(plan.steps[0].pass).name == "Geometry");
    CHECK(g.pass(plan.steps[1].pass).name == "Light");
    CHECK(g.pass(plan.steps[2].pass).name == "Output");
    REQUIRE(plan.dropped.size() == 1);
    CHECK(plan.dropped.front() == "Unused");
    REQUIRE(plan.steps[0].transitions.size() == 1);
    CHECK(plan.steps[0].transitions[0].before == Access::undefined);
    CHECK(plan.steps[0].transitions[0].after == Access::depth);
    REQUIRE(plan.steps[1].transitions.size() == 2);
    CHECK(plan.steps[1].transitions[0].before == Access::depth);
    CHECK(plan.steps[1].transitions[0].after == Access::sample);
    // Depth is still sampled in Output. Only lit and screen change.
    REQUIRE(plan.steps[2].transitions.size() == 2);
    CHECK(plan.steps[2].transitions.front().resource == "lit");
    CHECK(plan.steps[2].transitions.front().before == Access::storage);
    CHECK(plan.steps[2].transitions.front().after == Access::sample);
}

TEST_CASE("readback makes the copy visible to the host") {
    RenderGraph g;
    g.add("Host", {{"pixels", Access::hostRead}});
    g.add("Copy", {{"pixels", Access::readback}});
    auto plan = g.compile("Host");
    REQUIRE(plan.steps.size() == 2);
    REQUIRE(plan.steps.back().transitions.size() == 1);
    CHECK(plan.steps.back().transitions[0].before == Access::readback);
    CHECK(plan.steps.back().transitions[0].after == Access::hostRead);
}

TEST_CASE("name a cycle, an unbound read or a conflicting producer") {
    RenderGraph g;
    g.add("A", {{"x", Access::storage}, {"y", Access::sample}});
    CHECK_THROWS_WITH_AS(g.compile("A"), doctest::Contains("unbound y"), std::logic_error);
    g.add("B", {{"y", Access::storage}, {"x", Access::sample}});
    CHECK_THROWS_WITH_AS(g.compile("A"), doctest::Contains("Cycle through pass A"), std::logic_error);
    g.add("C", {{"x", Access::color}});
    CHECK_THROWS_WITH_AS(g.compile("C"), doctest::Contains("Multiple writers for x"), std::logic_error);
}

TEST_CASE("read-only depth attachment shares depth with sampled readers without conflicting with its writer") {
    RenderGraph g;
    g.add("Display", {{"optics", Access::sample}, {"depth", Access::depthRead}, {"screen", Access::color}});
    g.add("Clear", {{"lit", Access::sample}, {"depth", Access::depthRead}, {"optics", Access::color}});
    g.add("Light", {{"depth", Access::depthRead}, {"lit", Access::storage}});
    g.add("Surfaces", {{"depth", Access::depth}});
    auto plan = g.compile("Display");
    REQUIRE(plan.steps.size() == 4);
    CHECK(g.pass(plan.steps[0].pass).name == "Surfaces");
    CHECK(g.pass(plan.steps[1].pass).name == "Light");
    CHECK(g.pass(plan.steps[2].pass).name == "Clear");
    CHECK(g.pass(plan.steps[3].pass).name == "Display");
    // Depth transitions once from depth to depthRead before Light, never again.
    CHECK(plan.steps[1].transitions.front().before == Access::depth);
    CHECK(plan.steps[1].transitions.front().after == Access::depthRead);
    for (size_t i = 2; i < plan.steps.size(); ++i)
        for (const auto& t : plan.steps[i].transitions)
            CHECK(t.resource != "depth");
}
