#include "geometry.hpp"
#include <glm/gtc/packing.hpp>
#include <algorithm>
#include <array>
#include <cmath>

namespace yard {
uint32_t tint(vec3 color) { return glm::packUnorm4x8(vec4(color, 1)); }

uint32_t Geometry::vertex(vec3 p, vec3 n, vec3 tangent, float sign, vec2 uv, Finish material) {
    tatara::Vertex v;
    v.position = vec3(pose * vec4(p, 1));
    v.normal = glm::mat3(pose) * n;
    v.tangent = vec4(glm::mat3(pose) * tangent, sign);
    v.uv = uv;
    v.material = material;
    v.tint = color;
    auto id = static_cast<uint32_t>(mesh_.vertices.size());
    mesh_.vertices.push_back(v);
    return id;
}

void Geometry::triangle(uint32_t a, uint32_t b, uint32_t c) {
    mesh_.indices.insert(mesh_.indices.end(), {a, b, c});
}

void Geometry::cell(uint32_t a, uint32_t stride) {
    triangle(a, a + 1, a + stride + 1);
    triangle(a, a + stride + 1, a + stride);
}

void Geometry::quad(vec3 a, vec3 b, vec3 c, vec3 d, Finish material, float repeat) {
    auto n = glm::normalize(glm::cross(b - a, d - a)), t = glm::normalize(b - a);
    float u = glm::length(b - a) * repeat, v = glm::length(d - a) * repeat;
    auto i = vertex(a, n, t, 1, {0, 0}, material);
    vertex(b, n, t, 1, {u, 0}, material);
    vertex(c, n, t, 1, {u, v}, material);
    vertex(d, n, t, 1, {0, v}, material);
    triangle(i, i + 1, i + 2);
    triangle(i, i + 2, i + 3);
}

void Geometry::box(vec3 center, vec3 size, Finish material, float bevel, float repeat) {
    object();
    auto half = size * .5f;
    float r = std::min(bevel, .95f * std::min({half.x, half.y, half.z}));
    auto face = [&](vec3 u, vec3 v) {
        vec3 n = glm::cross(u, v);
        float w = glm::length(half * u), h = glm::length(half * v);
        vec3 origin = n * half;
        if (r == 0) {
            auto p = center + origin;
            quad(p - w*u - h*v, p + w*u - h*v, p + w*u + h*v, p - w*u + h*v, material, repeat);
            return;
        }
        // Project an inset grid onto a rounded cuboid. Adjacent faces share
        // both positions and smooth edge normals, with separate UV charts.
        vec3 inner = half - r;
        uint32_t id{};
        int j = 0;
        for (float y : {-h, -h + r, h - r, h}) {
            int i = 0;
            for (float x : {-w, -w + r, w - r, w}) {
                vec3 p = origin + x*u + y*v;
                vec3 nearest = glm::clamp(p, -inner, inner);
                vec3 normal = glm::normalize(p - nearest);
                id = vertex(center + nearest + normal*r, normal, u, 1, vec2(x, y) * repeat, material);
                if (i && j) cell(id - 5, 4);
                ++i;
            }
            ++j;
        }
    };
    face(X, Y); face(-X, Y);
    face(-Z, Y); face(Z, Y);
    face(X, -Z); face(X, Z);
}

void Geometry::column(vec3 from, vec3 to, float r0, float r1, Finish material, int sides, bool caps) {
    object();
    vec3 axis = glm::normalize(to - from);
    vec3 u = glm::normalize(glm::cross(std::abs(axis.y) > .95f ? Z : Y, axis));
    vec3 v = glm::cross(axis, u);
    float height = glm::length(to - from);
    float circumference = pi * (r0 + r1);
    auto ring = [&](int i) {
        float a = 2.f * pi * static_cast<float>(i) / static_cast<float>(sides);
        return u * std::cos(a) + v * std::sin(a);
    };
    for (int i = 0; i <= sides; ++i) {
        auto out = ring(i);
        auto tangent = glm::cross(axis, out);
        auto normal = glm::normalize(out * height + axis * (r0 - r1));
        float s = static_cast<float>(i) * circumference / static_cast<float>(sides);
        auto a = vertex(from + out*r0, normal, tangent, 1, {s, 0}, material);
        vertex(to + out*r1, normal, tangent, 1, {s, height}, material);
        if (i) {
            triangle(a - 2, a, a + 1);
            triangle(a - 2, a + 1, a - 1);
        }
    }
    if (!caps) return;
    for (int end = 0; end < 2; ++end) {
        vec3 p = end ? to : from;
        float r = end ? r1 : r0;
        vec3 n = end ? axis : -axis;
        if (r == 0) continue;
        auto center = vertex(p, n, u, 1, {}, material);
        for (int i = 0; i <= sides; ++i) {
            auto offset = r * ring(end ? i : sides - i);
            auto j = vertex(p + offset, n, u, 1, {glm::dot(offset, u), glm::dot(offset, glm::cross(n, u))}, material);
            if (i) triangle(center, j - 1, j);
        }
    }
}

void Geometry::sphere(vec3 center, vec3 radii, Finish material, int sides, int rings, float lumps) {
    object();
    for (int j = 0; j <= rings; ++j) {
        float v = static_cast<float>(j) / static_cast<float>(rings);
        float elevation = (v - .5f) * pi;
        for (int i = 0; i <= sides; ++i) {
            float u = static_cast<float>(i) / static_cast<float>(sides);
            float angle = 2 * pi * u;
            vec3 radial{std::cos(angle), 0, -std::sin(angle)};
            vec3 p = std::cos(elevation) * radial + std::sin(elevation) * Y;
            float shape = 1 + lumps * (.53f * std::sin(p.x*5 + p.y*7) + .47f * std::sin(p.z*7 - p.x*4));
            auto index = vertex(center + radii * p * shape, glm::normalize(p / radii), glm::cross(Y, radial), 1,
                                {u * radii.x * 2 * pi, v * radii.y * pi}, material);
            if (i && j) {
                auto stride = static_cast<uint32_t>(sides + 1);
                if (j != 1) triangle(index - stride - 1, index - stride, index);
                if (j != rings) triangle(index - stride - 1, index, index - 1);
            }
        }
    }
}
} // namespace yard
