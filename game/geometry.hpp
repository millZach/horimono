#pragma once
#include "yard.hpp"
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
    ball0, ball1, ball2, ball3, ball4, ball5, ball6, hillside, bark, linen, finishCount
};
void paint(tatara::Scene& scene);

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
    void sphere(vec3 center, vec3 radii, Finish material, int sides = 32, int rings = 16, float lumps = 0);
    void object() { ++mesh_.objectCount; }
private:
    tatara::Mesh& mesh_;
};
void garden(Geometry& g);
void planting(Geometry& g);
void horizon(Geometry& g);
void ornaments(Geometry& g, tatara::Scene& scene);
void drum(Geometry& g);
} // namespace yard
