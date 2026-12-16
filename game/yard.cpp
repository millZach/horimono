#include "geometry.hpp"
#include <array>
#include <cmath>
#include <stdexcept>

namespace yard {
namespace {
tatara::Camera shot(vec3 position, vec3 aim, float fov = 53) {
    tatara::Camera camera{position};
    camera.aimAt(aim);
    camera.verticalFov = fov;
    return camera;
}

tatara::Camera camera(const std::string& name, float t) {
    if (name == "wide") return shot({1.6f, 2.65f, 12.4f}, {0, 2.46f, -3});
    if (name == "gate") return shot({-5.8f, 1.55f, 4.2f}, {-.45f, 3.35f, -5}, 51);
    if (name == "spheres") return shot({-4.45f, 1.83f, 6.7f}, {-5.35f, 1.28f, 1.7f}, 39);
    if (name == "basin") return shot({3.55f, 1.64f, 8.55f}, {2.12f, .42f, 3.9f}, 47);
    if (name == "blade") return shot({-1.9f, 1.36f, 8.1f}, {-2.2f, .91f, 5.7f}, 36);
    if (name == "drum") return shot({6.7f, 1.85f, 3.1f}, {4.45f, 1.55f, -.4f}, 47);
    if (name == "path") {
        float phase = t * 2.f * pi / 10;
        return shot({6.5f * std::sin(phase), 2.7f + .98f * std::cos(phase),
                     9.f + 3.4f * std::cos(phase)}, {0, 2.15f, -2.5f});
    }
    throw std::runtime_error("Unknown camera: " + name);
}

void pavingStones(Geometry& g) {
    Random random{7532};
    g.box({0,-.185f,0}, {40,.25f,40}, rock);
    for (int row = 0; row < 44; ++row) {
        float z = -19.565f + .91f * static_cast<float>(row);
        float x = -20;
        while (x < 19.98f) {
            float w = random.range(1.02f, 1.83f);
            if (20.f - x < w + .5f) w = 20 - x;
            float value = random.range(.62f, 1);
            g.color = tint(vec3(value, value * random.range(.92f, 1), value * random.range(.83f, 1.04f)));
            g.box({x + .5f*w, random.range(-.078f, -.066f), z}, {w - .014f, .14f, .896f}, paving,
                  random.range(.009f, .023f), .57f);
            x += w;
        }
    }
    g.color = tint(1);
}

void gate(Geometry& g) {
    const float z = -5;
    for (int i = 0; i < 4; ++i) {
        float y = static_cast<float>(i) * .155f;
        g.box({0, y + .076f, z - 1.65f - .18f * i}, {11.3f - .33f*i, .156f, 8.f - .36f*i}, granite, .028f);
    }
    for (float x : {-3.36f, 3.36f}) {
        auto band = [&](float a, float b, float r0, float r1, Finish m) {
            g.column({x,a,z}, {x,b,z}, r0, r1, m, 64);
        };
        g.box({x,.745f,z}, {1.28f,.25f,1.28f}, paleStone, .058f);
        band(.86f, 1.07f, .62f, .51f, granite);
        band(1.05f, 6.87f, .434f, .35f, red);
        band(1.06f, 1.71f, .48f, .46f, tile);
        band(1.07f, 1.15f, .5f, .5f, ebony);
        band(1.64f, 1.71f, .475f, .475f, gold);
        band(1.78f, 1.802f, .44f, .44f, gold);
        band(6.35f, 6.45f, .398f, .42f, gold);
        band(6.45f, 6.65f, .42f, .54f, ebony);
        g.box({x,6.65f,z}, {1.18f,.19f,1.2f}, red, .035f);
        for (int j = 0; j < 12; ++j) {
            float a = static_cast<float>(j) * pi / 6;
            g.sphere({x + .465f*std::cos(a),1.47f,z + .465f*std::sin(a)}, vec3(.036f), gold, 10, 6);
        }
    }
    g.box({0,5.38f,z}, {9.5f,.395f,.42f}, red, .033f);
    g.box({0,6.06f,z}, {.59f,1.14f,.42f}, red, .024f);
    g.box({0,6.96f,z}, {10.74f,.51f,.88f}, red, .035f);
    g.box({0,7.29f,z}, {11.16f,.2f,1.1f}, tile, .044f);
    g.box({0,6.14f,z+.31f}, {.84f,1.17f,.16f}, gold, .03f);
    g.box({0,6.14f,z+.4f}, {.73f,1.06f,.06f}, ebony, .015f);
    g.column({0,6.17f,z+.425f},{0,6.17f,z+.454f},.22f,.22f,gold,48);
}

void rack(Geometry& g) {
    g.pose = glm::rotate(glm::translate(mat4(1), {-5.35f,0,1.7f}), .31f, Y);
    g.box({0,.85f,0}, {6.52f,.22f,.79f}, ebony, .046f);
    g.box({0,.82f,.39f}, {6.3f,.025f,.018f}, gold);
    for (float x : {-2.68f, 0.f, 2.68f}) {
        g.box({x,.45f,0}, {.23f,.81f,.33f}, red, .025f);
        g.box({x,.09f,0}, {.48f,.18f,.88f}, granite, .037f);
        g.box({x,.22f,0}, {.252f,.074f,.36f}, gold, .01f);
    }
    for (int i = 0; i < 7; ++i) {
        float x = static_cast<float>(i-3) * .899f;
        g.column({x,.96f,0},{x,1.03f,0},.267f,.221f,gold,40);
        g.sphere({x,1.396f,0}, vec3(.397f), static_cast<Finish>(ball0 + i), 128, 64);
    }
    g.pose = mat4(1);
}

void basin(Geometry& g) {
    g.pose = glm::translate(mat4(1), {2.36f,0,4.23f});
    g.box({0,.19f,0}, {5.94f,.38f,5.1f}, granite, .067f);
    g.box({0,.431f,0}, {5.68f,.11f,4.91f}, tile, .024f);
    for (float sign : {-1.f, 1.f}) {
        for (int i = -2; i <= 2; ++i) {
            g.box({1.174f*i,.543f,2.325f*sign}, {1.16f,.238f,.38f}, granite, .023f);
            g.box({2.747f*sign,.543f,.85f*i}, {.38f,.238f,.84f}, granite, .023f);
        }
    }
    g.box({0,.54f,0}, {5.24f,.108f,4.36f}, water);
    g.pose = mat4(1);
}
} // namespace

tatara::Scene create(const std::string& name) {
    tatara::Scene scene;
    camera(name, 0);
    scene.camera = [name](float t) { return camera(name, t); };
    paint(scene);
    scene.meshes.resize(1);
    Geometry g(scene.meshes[0]);
    pavingStones(g);
    gate(g);
    rack(g);
    basin(g);
    return scene;
}
} // namespace yard
