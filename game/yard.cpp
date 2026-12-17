#include "geometry.hpp"
#include <algorithm>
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
    if (name == "wide") return shot({1.31f, 2.69f, 12.91f}, {.11f, 2.29f, -3}, 55);
    if (name == "gate") return shot({.38f, 1.75f, 3.31f}, {0, 3.91f, -5}, 59);
    if (name == "spheres") return shot({-4.53f, 1.98f, 7.41f}, {-5.47f, 1.30f, 1.7f}, 39);
    if (name == "basin") return shot({3.55f, 1.64f, 8.55f}, {2.12f, .42f, 3.9f}, 47);
    if (name == "blade") return shot({-1.83f, 1.13f, 8.81f}, {-2.16f, .87f, 5.72f}, 36);
    if (name == "drum") return shot({7.36f, 3.25f, 3.45f}, {4.73f, .97f, -.16f}, 51);
    if (name == "path") {
        float phase = t * 2.f * pi / 10;
        return shot({6.5f * std::sin(phase), 2.7f + .98f * std::cos(phase),
                     9.f + 3.4f * std::cos(phase)}, {0, 2.47f, -2.5f}, 56);
    }
    throw std::runtime_error("Unknown camera: " + name);
}

// Cut each flagstone from a different part of the rock. The inset, worn
// bevel and darker bed form a continuous seam even at a grazing angle.
void slab(Geometry& g, Random& random, vec3 center, float width, float length, vec3 color) {
    g.object();
    float angle = random.range(-pi,pi);
    vec3 tangent = std::cos(angle)*X + std::sin(angle)*Z;
    vec3 across = glm::cross(Y,tangent);
    vec2 offset{random.next(),random.next()};
    float repeat = random.range(.45f,.83f);
    auto emit = [&](vec3 p, vec3 n, float brightness) {
        g.color = tint(color*brightness);
        vec2 uv = offset + repeat*vec2(glm::dot(p,tangent),glm::dot(p,across));
        return g.vertex(center + p,n,tangent,1,uv,paving);
    };
    auto hub = emit({},Y,1);
    uint32_t previous{}, first{};
    for (vec3 normal : {Z,X,-Z,-X}) {
        vec3 side = glm::cross(Y,normal);
        vec3 half = vec3(width,0,length)*.5f;
        float extent = glm::length(side*half);
        for (float f : {-.985f,-.81f,-.26f,.14f,.52f,.978f}) {
            float chip = std::pow(random.next(), 7.f);
            float bevel = .009f + chip*.032f;
            vec3 bottom = normal*half + f*extent*side - normal*random.range(.001f,.006f);
            vec3 p = bottom - bevel*(normal + side*(f*.6f));
            float height = random.range(-.004f,.002f) - chip*.006f;
            auto next = emit(p + Y*height,Y,random.range(.76f,1.03f));
            emit(bottom - Y*bevel,glm::normalize(normal+.38f*Y),.56f);
            emit(bottom - Y*.08f,normal,.21f);
            if (!previous) first = next;
            else {
                g.triangle(hub,previous,next);
                g.cell(previous,3);
                g.cell(previous+1,3);
            }
            previous = next;
        }
    }
    g.triangle(hub,previous,first);
    for (uint32_t i = 0; i < 2; ++i) {
        g.triangle(previous+i,previous+i+1,first+i+1);
        g.triangle(previous+i,first+i+1,first+i);
    }
}

void pavingStones(Geometry& g) {
    Random random{7532}, leaves{394};
    g.color = tint(.24f);
    g.box({0,-.185f,0}, {40,.25f,40}, rock);
    for (int row = 0; row < 44; ++row) {
        float z = -19.565f + .91f * static_cast<float>(row);
        float x = -20;
        while (x < 19.98f) {
            float w = random.range(1.02f, 1.83f);
            if (20.f - x < w + .5f) w = 20 - x;
            float value = random.range(.56f, 1);
            float blue = value * random.range(.81f, 1.11f);
            vec3 color{value, value * random.range(.89f, 1.04f), blue};
            vec3 center{x + .5f*w, random.range(-.004f, .006f), z};
            slab(g,random,center,w-.008f,.902f,color);
            fallenLeaves(g,leaves,center,w);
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
    auto arch = [&](float reach, float level, float height, float depth, Finish m) {
        constexpr int n = 56;
        auto corner = [&](int i, bool top, float side) {
            float f = 2.f*static_cast<float>(i)/n - 1;
            float bend = .62f * std::pow(std::abs(f), 4.f);
            return vec3(f*(reach + (top ? .104f : 0)), level + bend + (top ? height : 0), z + side*depth);
        };
        // Keep the grain continuous across each bent face and give it
        // a smooth highlight all the way to the raised ends.
        for (int face = 0; face < 4; ++face) {
            auto edge = [&](int i, int k) {
                return corner(i,k == 1 || k == 2,k == 2 || k == 3 ? -1.f : 1.f);
            };
            float u = 0;
            for (int i = 0; i <= n; ++i) {
                auto a = edge(i,face), b = edge(i,face+1);
                auto before = edge(std::max(0,i-1),face);
                auto t = glm::normalize(edge(std::min(n,i+1),face) - before);
                auto normal = glm::normalize(glm::cross(t,b-a));
                u += glm::length(a-before);
                auto id = g.vertex(a,normal,t,1,{u,0},m);
                g.vertex(b,normal,t,1,{u,glm::length(b-a)},m);
                if (i) {
                    g.triangle(id-2,id,id+1);
                    g.triangle(id-2,id+1,id-1);
                }
            }
        }
        g.quad(corner(0,false,-1),corner(0,false,1),corner(0,true,1),corner(0,true,-1),m);
        g.quad(corner(n,false,1),corner(n,false,-1),corner(n,true,-1),corner(n,true,1),m);
        g.object();
    };
    arch(5.09f,6.62f,.135f,.36f,ebony);
    arch(5.20f,6.75f,.39f,.437f,red);
    arch(5.32f,7.14f,.046f,.467f,gold);
    arch(5.42f,7.184f,.213f,.602f,tile);
    arch(5.54f,7.391f,.072f,.65f,ebony);
    for (float sign : {-1.f,1.f}) {
        g.box({4.74f*sign,5.38f,z},{.091f,.414f,.438f},ebony,.014f);
        g.box({4.66f*sign,5.38f,z},{.038f,.4f,.425f},gold);
        g.box({3.91f*sign,5.692f,z},{.255f,.245f,.5f},red,.026f);
    }
    for (float side : {-1.f,1.f}) {
        const vec3 center{0,6.14f,z};
        const vec3 out = side*Z;
        g.box(center+.305f*out,{.84f,1.17f,.20f},gold,.032f);
        g.box(center+.40f*out,{.748f,1.078f,.064f},ebony,.025f);
        for (float x : {-.314f,.314f})
            for (float y : {-.469f,.469f})
                g.sphere(center+vec3(x,y,0)+.43f*out,vec3(.025f),gold,12,8);
        g.column(center+.428f*out,center+.457f*out,.306f,.30f,gold,64);
        g.column(center+.457f*out,center+.462f*out,.261f,.261f,ebony,64);
        for (int j = 0; j < 8; ++j) {
            float angle = j*pi/4;
            vec3 p = center + .464f*out + .15f*vec3(std::cos(angle),std::sin(angle),0);
            g.pose = glm::rotate(glm::translate(mat4(1),p),angle,Z);
            g.sphere({0,0,0},{.087f,.052f,.028f},gold,24,12);
            g.pose = mat4(1);
        }
        g.sphere(center+.47f*out,{.054f,.054f,.037f},gold,24,12);
    }
    auto curve = [&](float f){ return vec3(3.36f*f, 4.115f + .76f*f*f, z+.09f); };
    for (int strand = 0; strand < 3; ++strand) {
        auto p = [&](int i) {
            float f = static_cast<float>(i)/104.f;
            float a = f*2*pi*10 + strand*2*pi/3;
            return curve(f) + .032f*vec3(0,std::cos(a),std::sin(a));
        };
        for (int i = -104; i < 104; ++i) g.column(p(i),p(i+1),.041f,.041f,rope,8,false);
    }
    for (int i = -3; i <= 3; ++i) {
        auto p = curve(i*.25f);
        if (i%2 == 0) {
            g.column(p,p-.215f*Y,.063f,.036f,rope,14);
            g.column(p-.2f*Y,p-.6f*Y,.039f,.084f,rope,14);
            g.column(p-.204f*Y,p-.255f*Y,.049f,.049f,red,14);
        } else {
            for (int j = 0; j < 4; ++j) {
                auto next = p - .132f*Y + .047f*Z + (j%2 == 0 ? -.09f : .12f)*X;
                g.quad(next-.065f*X,next+.065f*X,p+.065f*X,p-.065f*X,linen);
                p = next;
            }
        }
    }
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
    lightYard(scene);
    scene.meshes.resize(3);
    Geometry g(scene.meshes[0]);
    pavingStones(g);
    gate(g);
    rack(g);
    basin(g);
    garden(g);
    ornaments(g, scene);
    Geometry distant(scene.meshes[1]);
    horizon(distant);
    const mat4 pose = glm::rotate(glm::translate(mat4(1), drumCenter), -.72f, Y);
    scene.objects = {{0}, {1}, {2, pose}};
    scene.update = [pose](tatara::Frame frame) {
        frame.objects[2].transform = glm::rotate(pose, frame.seconds * .37f, Y);
    };
    Geometry moving(scene.meshes[2]);
    drum(moving);
    return scene;
}
} // namespace yard
