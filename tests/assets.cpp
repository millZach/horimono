#include <doctest/doctest.h>
#include <tatara/assets.hpp>
#include "cooked.hpp"
#include "lights.hpp"
#include <algorithm>
#include <fstream>
#include <limits>
#include <set>

using namespace tatara;

namespace {
struct ManifestWriter {
    std::ofstream file;
    explicit ManifestWriter(const std::filesystem::path& p) : file(p, std::ios::binary | std::ios::trunc) {}
    void bytes(const void* data, size_t n) {
        if (n) file.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
    }
    template<class T> void scalar(T& value) { bytes(&value, sizeof(T)); }
    template<class Container> void array(Container& values) {
        uint32_t count = static_cast<uint32_t>(values.size());
        scalar(count);
        bytes(values.data(), values.size() * sizeof(typename Container::value_type));
    }
    template<class T, class F> void list(std::vector<T>& values, F item) {
        uint32_t count = static_cast<uint32_t>(values.size());
        scalar(count);
        for (auto& value : values) item(value);
    }
};
} // namespace

TEST_CASE("binary scene loads shared geometry, material maps and collision without a graphics device") {
    auto scene = loadScene("fixtures/fixture.scene");
    REQUIRE(scene.meshes.size() == 4);
    REQUIRE(scene.objects.size() == 7);
    CHECK(scene.meshes[scene.objects[1].mesh].masked);
    CHECK_FALSE(scene.meshes[scene.objects[0].mesh].masked);
    const auto& card = scene.meshes[scene.objects[1].mesh];
    CHECK(card.indices.size() == 6);
    CHECK(std::ranges::any_of(card.vertices, [](const Vertex& v) { return v.wind.x > .9f; }));
    CHECK(std::ranges::any_of(card.vertices, [](const Vertex& v) { return v.position.y > 2.f; }));
    CHECK(scene.objects[3].mesh == scene.objects[6].mesh);
    CHECK(scene.objects[3].transform[3].x == doctest::Approx(-8.2f));
    CHECK(scene.objects[6].transform[1].y == doctest::Approx(.8f));
    CHECK(scene.objects[6].previous == scene.objects[6].transform);
    REQUIRE(scene.collisionMeshes.size() == 2);
    REQUIRE(scene.colliders.size() == 5);
    CHECK(scene.collisionMeshes[scene.colliders[0].mesh].name == "col.deck");
    CHECK(scene.collisionMeshes[scene.colliders[1].mesh].name == "col.beacon");
    CHECK(scene.colliders[1].mesh == scene.colliders[4].mesh);
    CHECK(scene.colliders[4].transform == scene.objects[6].transform);
    size_t triangles = 0;
    for (const auto& object : scene.objects) triangles += scene.meshes.at(object.mesh).indices.size() / 3;
    CHECK(triangles == 122);

    REQUIRE(scene.cameras.size() == 2);
    CHECK(scene.cameras[1].pose.name == "cutout");
    CHECK(scene.cameras[1].verticalFov == 44.f);
    CHECK(scene.cameras[1].pose.rotation.x < 0);
    REQUIRE(scene.markers.size() == 1);
    CHECK(scene.markers[0].name == "player-start");
    CHECK(scene.markers[0].position.z == 3);
    CHECK(scene.sun.hour == 12);
    CHECK(scene.sun.direction.y == doctest::Approx(.36f));
    CHECK(scene.exposureStops == doctest::Approx(.9f));

    REQUIRE(scene.materials.size() == 5);
    REQUIRE(scene.textures.size() == 10);
    size_t bytes = 0;
    std::set<uint32_t> sizes;
    for (auto& map : scene.textures) {
        sizes.insert(map.size);
        CHECK(map.blocks.size() == textureBytes(map.size));
        bytes += map.blocks.size();
    }
    CHECK(sizes.size() == 6);
    CHECK(bytes == 124000);
    CHECK(textureBytes(8) == 112); // 8x8, 4x4, 2x2 and 1x1.
    for (const auto& m : scene.materials) {
        CHECK(scene.textures.at(m.albedoMap).format == TextureFormat::bc7Srgb);
        CHECK(scene.textures.at(m.normalMap).format == TextureFormat::bc5);
        CHECK(scene.textures.at(m.surfaceMap).format == TextureFormat::bc7);
    }
    auto lens = std::ranges::find(scene.materialNames, "m.lens");
    REQUIRE(lens != scene.materialNames.end());
    const auto& light = scene.materials.at(static_cast<size_t>(lens - scene.materialNames.begin()));
    CHECK(light.emissiveColor.r == 3);
    CHECK(scene.textures.at(light.emissiveMap).format == TextureFormat::bc7Srgb);
    const auto& sources = scene.meshes[scene.objects[3].mesh].emitters;
    REQUIRE(sources.size() == 1);
    const auto& cap = sources.front();
    CHECK(&scene.materials.at(cap.material) == &light);
    CHECK(glm::distance(cap.center, glm::vec3(0, 1.43f, 0)) < .0001f);
    CHECK(cap.area == doctest::Approx(2 * .74 * .74 + 4 * .74 * .26));
    // Three bright columns per dark column, averaged after sRGB decoding.
    CHECK(glm::distance(cap.mean, glm::vec3(.759887f, .281500f, .014840f)) < .00001f);
    LightPicker picker;
    auto placed = picker.select(scene, {}, 1, 0, 1.f/60);
    REQUIRE(placed.size() == 4);
    CHECK(glm::distance(placed[0].position, glm::vec3(-8.2f, 1.43f*.55f, 3.15f)) < .0001f);
    CHECK(placed[0].intensity.r == doctest::Approx(cap.mean.r * 3 * cap.area * .7 / 4));
    scene.materials[cap.material].emissiveColor = {};
    CHECK(picker.select(scene, {}, 1, 0, 1.f/60).empty());
}

TEST_CASE("the loader rejects missing, stale or truncated caches") {
    CHECK_THROWS_WITH_AS(loadScene("absent.scene"), doctest::Contains("Missing cooked file"), std::runtime_error);
    namespace fs = std::filesystem;
    auto path = fs::path("truncated.scene");
    std::ofstream(path, std::ios::binary) << "obsolete";
    CHECK_THROWS_WITH_AS(loadScene(path), doctest::Contains("version"), std::runtime_error);
    fs::copy_file("fixtures/fixture.scene", path, fs::copy_options::overwrite_existing);
    fs::resize_file(path, 14);
    CHECK_THROWS_WITH_AS(loadScene(path), doctest::Contains("truncated cooked file"), std::runtime_error);
    fs::remove(path);
}

TEST_CASE("the loader rejects non-finite or overflowing exposure ranges and anchors") {
    namespace fs = std::filesystem;
    cooked::Reader reader("fixtures/fixture.scene");
    cooked::Manifest base;
    cooked::manifest(reader, base);
    reader.finish();

    const fs::path mutated = "fixtures/mutated-exposure.scene";
    auto writeAndLoad = [&](cooked::Manifest m) {
        {
            ManifestWriter out(mutated);
            cooked::manifest(out, m);
        }
        return loadScene(mutated);
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    auto expectFail = [&](auto mutate, const char* needle) {
        cooked::Manifest m = base;
        mutate(m);
        CHECK_THROWS_WITH_AS(writeAndLoad(m), doctest::Contains(needle), std::runtime_error);
    };
    expectFail([](auto& m) { m.exposureRangeStops = {500.f, 500.f}; }, "exposure_range_stops");
    expectFail([](auto& m) { m.exposureRangeStops = {-500.f, -500.f}; }, "exposure_range_stops");
    expectFail([&](auto& m) { m.exposureRangeStops = {nan, 1.f}; }, "exposure_range_stops");
    expectFail([&](auto& m) { m.exposureRangeStops = {-1.f, inf}; }, "exposure_range_stops");
    expectFail([](auto& m) { m.exposureRangeStops = {2.f, 1.f}; }, "exposure_range_stops");
    expectFail([](auto& m) { m.exposureStops = 126.f; m.exposureRangeStops = {-1.f, 4.f}; }, "exposure_range_stops");
    expectFail([&](auto& m) { m.hasEyeAnchor = true; m.eyeAnchorLog2 = nan; }, "eye_anchor_log2");
    expectFail([](auto& m) { m.hasEyeAnchor = true; m.eyeAnchorLog2 = 500.f; }, "eye_anchor_log2");
    expectFail([&](auto& m) { m.exposureStops = nan; }, "exposure_stops");
    expectFail([](auto& m) { m.exposureStops = 500.f; }, "exposure_stops");
    fs::remove(mutated);
}

TEST_CASE("a cooked rig shares its bind pose, has four-weight vertices and moves by the separate root") {
    auto scene = loadScene("fixtures/playground.scene");
    REQUIRE(scene.colliders.size() >= 15);
    auto objects = scene.objects.size();
    auto rig = loadRig(scene, "fixtures/figure.rig");
    CHECK(rig.firstObject == objects);
    REQUIRE(rig.skeleton.size() >= 20);
    REQUIRE(rig.skeleton.front().name == "root");
    REQUIRE(rig.clips.size() == 11);
    const auto& mesh = scene.meshes.at(scene.objects.at(objects).mesh);
    REQUIRE(mesh.influences.size() == mesh.vertices.size());
    CHECK(std::ranges::any_of(mesh.influences, [](auto skin) { return skin.weights.w > 0; }));
    CHECK(std::ranges::any_of(mesh.vertices, [](const auto& v) { return v.tint != 0xffffffffu; }));
    CHECK(std::ranges::all_of(mesh.vertices, [](const auto& v) { return v.wind == glm::vec2(0); }));
    LocalPose pose;
    for (const auto& joint : rig.skeleton) pose.push_back(joint.rest);
    scene.update = [&](Frame frame) { rig.pose(frame, glm::mat4(1), pose); };
    scene.advance(0, 0);
    for (const auto& matrix : scene.joints)
        for (int c = 0; c < 4; ++c) CHECK(glm::distance(matrix[c], glm::mat4(1)[c]) < .0001f);
    const auto& clip = rig.clips.at("walk");
    CHECK(clip.duration() == 1.f);
    sample(clip, .5f, true, pose);
    CHECK(glm::length(pose[0].translation) == 0);
    CHECK(movement(clip, 0, .5f, true).translation.z == doctest::Approx(.67));
    scene.advance(.5f, .5f);
    CHECK(std::ranges::any_of(scene.joints, [](const auto& m) { return glm::length(glm::vec3(m[3])) > .1f; }));

    auto trajectories = loadTrajectories("fixtures/figure.rig");
    REQUIRE(trajectories.size() == 11);
    CHECK(trajectories.at("walk").size() == clip.trajectory.size());
    CHECK(glm::length(lightDirection(scene, 7.5f)) == doctest::Approx(1.f));

    // Verify cooked rig reference cameras read back with exact values and posed joints.
    REQUIRE(rig.cameras.size() == 4);
    const auto& face = rig.cameras[0];
    CHECK(face.view.pose.name == "ref-face");
    CHECK(face.view.pose.position.x == doctest::Approx(0.f));
    CHECK(face.view.pose.position.y == doctest::Approx(1.55f));
    CHECK(face.view.pose.position.z == doctest::Approx(1.f));
    CHECK(face.view.verticalFov == doctest::Approx(24.f));
    CHECK(face.hour == doctest::Approx(15.5f));
    CHECK(face.alignLight);
    CHECK(face.lightAzimuth == doctest::Approx(glm::radians(62.f)));
    REQUIRE(face.pose.size() == rig.skeleton.size());
    auto headIt = std::ranges::find(rig.skeleton, "head", &Joint::name);
    REQUIRE(headIt != rig.skeleton.end());
    const size_t headIdx = static_cast<size_t>(headIt - rig.skeleton.begin());
    CHECK(face.pose[headIdx].rotation.y == doctest::Approx(0.0871557f));
    CHECK(face.pose[headIdx].rotation.w == doctest::Approx(0.9961947f));
    // Unposed joint inherits rest transform.
    CHECK(face.pose[0].rotation.w == doctest::Approx(rig.skeleton[0].rest.rotation.w));

    const auto& side = rig.cameras[2];
    CHECK(side.view.pose.name == "ref-side");
    CHECK(side.view.pose.position.x == doctest::Approx(4.f));
    CHECK(side.view.pose.rotation.y == doctest::Approx(0.7071068f));
    CHECK(side.lightAzimuth == doctest::Approx(glm::radians(57.f)));
}
