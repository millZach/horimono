#pragma once
#include "yard.hpp"
#include <array>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/constants.hpp>

namespace yard {
using glm::vec2;
using glm::vec3;
using glm::vec4;
using glm::mat4;
constexpr vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float pi = glm::pi<float>();

enum Finish : uint32_t {
    paving, granite, paleStone, rock, moss, plaster, tile, red, ebony, wood,
    gold, steel, silver, water, paper, leather, rope, green, pine, maple, sand,
    ball0, ball1, ball2, ball3, ball4, ball5, ball6, hillside, bark, linen, pigment, chestnut, finishCount
};
inline constexpr vec3 lanterns[]{
    {-2.74f,.617f,-3.86f}, {2.74f,.617f,-3.86f}, {-8.98f,0,4.84f}, {6.4f,0,5.22f},
    {-3.22f,0,-11.06f}, {3.22f,0,-11.06f}, {-9.14f,0,-7.4f}, {10.61f,0,-7.12f},
    {-4.32f,0,10.13f}, {5.24f,0,10.13f}, {-6.12f,0,18.5f}, {6.12f,0,18.5f}
};
void paint(tatara::Scene& scene);

// Keep successive draws in sequence (separate statements or a braced
// initializer). Function argument evaluation order varies between compilers.
struct Random {
    uint32_t state;
    float next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<float>(state >> 8) * (1.f / 16777216.f);
    }
    float range(float low, float high) { return low + (high - low) * next(); }
};

uint32_t tint(vec3 color);
inline uint32_t tint(float gray) { return tint(vec3(gray)); }

class Geometry {
public:
    explicit Geometry(tatara::Mesh& mesh) : mesh_(mesh) {}
    mat4 pose{1};
    uint32_t color = 0xffffffffu;
    uint32_t vertex(vec3 p, vec3 n, vec3 tangent, float sign, vec2 uv, Finish material);
    void triangle(uint32_t a, uint32_t b, uint32_t c);
    void cell(uint32_t a, uint32_t stride);
    void quad(vec3 a, vec3 b, vec3 c, vec3 d, Finish material, float repeat = 1);
    void box(vec3 center, vec3 size, Finish material, float bevel = 0, float repeat = 1);
    void column(vec3 from, vec3 to, float r0, float r1, Finish material, int sides = 24, bool caps = true);
    void sphere(vec3 center, vec3 radii, Finish material, int sides = 32, int rings = 16);
    void object() { ++mesh_.objectCount; }
private:
    tatara::Mesh& mesh_;
};
void garden(Geometry& g);
void fallenLeaves(Geometry& g, Random& random, vec3 center, float width);
void planting(Geometry& g);
void outcrop(Geometry& g, Random& random, vec3 p);
void horizon(Geometry& g);
void ornaments(Geometry& g, tatara::Scene& scene);
constexpr vec3 drumCenter{4.53f,0,.224f};
void drum(Geometry& g);
} // namespace yard
