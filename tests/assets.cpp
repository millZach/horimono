#include <doctest/doctest.h>
#include <tatara/assets.hpp>
#include <algorithm>
#include <fstream>
#include <set>

using namespace tatara;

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
    CHECK(scene.objects[3].transform[3].x == doctest::Approx(-4.8f));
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
    CHECK(scene.cameras[1].verticalFov == 41.f);
    CHECK(scene.cameras[1].pose.rotation.x < 0);
    REQUIRE(scene.markers.size() == 1);
    CHECK(scene.markers[0].name == "player-start");
    CHECK(scene.markers[0].position.z == 3);
    CHECK(scene.sun.hour == 12);
    CHECK(scene.sun.direction.y == doctest::Approx(.52f));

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
