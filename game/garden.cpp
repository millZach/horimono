#include "geometry.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace yard {
namespace {
float hash(int i, int j) {
    uint32_t x = static_cast<uint32_t>(i) * 1274126177u + static_cast<uint32_t>(j) * 198491317u;
    x ^= x >> 16; x *= 0x21f0aaadu; x ^= x >> 15;
    return static_cast<float>(x >> 8) * (2.f / 16777216.f) - 1;
}
float noise(float x, float z) {
    int a = static_cast<int>(std::floor(x)), b = static_cast<int>(std::floor(z));
    float u = glm::smoothstep(0.f, 1.f, x - std::floor(x));
    float v = glm::smoothstep(0.f, 1.f, z - std::floor(z));
    return std::lerp(std::lerp(hash(a,b), hash(a+1,b), u), std::lerp(hash(a,b+1), hash(a+1,b+1), u), v);
}

float elevation(float x, float z) {
    float distance = std::hypot(x, z);
    float roll = noise(x*.034f, z*.034f) * 12 + noise(x*.085f, z*.085f) * 5.4f
               + noise(x*.21f, z*.21f) * 2.1f + noise(x*.54f, z*.54f) * .85f;
    float east = x + 47, north = z + 182;
    float ridge = std::atan2(north, east) * 13;
    float d = std::hypot(east, north);
    float summit = 78 - d*(.71f + .075f*std::sin(ridge) + .032f*std::cos(ridge*2)) + roll*.38f;
    float foothills = glm::smoothstep(21.f, 83.f, distance) * 12 + roll*.66f;
    float valley = glm::smoothstep(.18f, .84f, std::abs(x) / distance);
    foothills += valley * (7 + .075f * distance);
    float perimeter = std::max(std::abs(x), std::abs(z));
    return -2 + glm::smoothstep(17.f, 34.f, perimeter) * std::max({1.4f, foothills, summit});
}

void cedar(Geometry& g, Random& random, vec3 base, float h, int layers) {
    g.object();
    float width = h * random.range(.17f, .28f);
    float twist = random.next() * 6;
    if (layers > 4) g.column(base, base + h*Y, .034f*h, .008f*h, bark, 9);
    int sides = layers > 4 ? 16 : 7;
    for (int j = 0; j < layers; ++j) {
        float f = static_cast<float>(j) / static_cast<float>(layers);
        float height = layers > 4 ? .24f + f*.68f : f*.80f;
        float length = std::min(1 - height, (.24f + .13f * (1 - f)) * (layers > 4 ? .64f : 1.f));
        float r = width * (1 - .79f * f) * random.range(.85f, 1.12f);
        vec3 origin = base + Y * height * h;
        vec3 peak = origin + Y * (h * length);
        vec3 shade = glm::mix(vec3(.4f,.52f,.68f), vec3(1,.98f,.7f), f) * random.range(.65f, 1.14f);
        vec3 previous{};
        for (int i = 0; i <= sides; ++i) {
            float a = twist + 2*pi*static_cast<float>(i) / static_cast<float>(sides);
            vec3 out = {std::cos(a), 0, std::sin(a)};
            vec3 point = origin + out*r*random.range(.7f,1.15f) - Y*r*random.range(0, .53f);
            if (i) {
                g.color = tint(shade * random.range(.7f,1));
                vec3 n = glm::normalize(out + .4f*Y);
                vec3 t = glm::cross(Y, out);
                auto index = g.vertex(previous, n, t, 1, {0,0}, pine);
                g.vertex(point, n, t, 1, {1,0}, pine);
                g.vertex(peak, n, t, 1, {.5f,2}, pine);
                g.triangle(index, index+1, index+2);
            }
            previous = point;
        }
        twist += 1.2f;
    }
    g.color = tint(1);
}

void wall(Geometry& g, float length) {
    g.box({0,1.57f,0}, {length,3.14f,.53f}, plaster, .025f);
    g.box({0,.43f,0}, {length,.96f,.68f}, granite);
    g.box({0,.95f,0}, {length,.11f,.76f}, paleStone, .014f);
    g.box({0,2.95f,0}, {length,.245f,.66f}, ebony, .014f);
    g.box({0,3.13f,0}, {length+.18f,.135f,.99f}, wood, .01f);
    int bays = static_cast<int>(std::ceil(length / 3.25f));
    for (int i = 0; i <= bays; ++i) {
        float x = length*(static_cast<float>(i) / static_cast<float>(bays) - .5f);
        g.box({x,1.75f,0}, {.145f,2.5f,.625f}, ebony, .018f);
        g.box({x,2.83f,0}, {.326f,.17f,.79f}, ebony, .018f);
        g.box({x,2.965f,0}, {.52f,.16f,.905f}, wood, .016f);
    }
    g.column({-length/2-.35f,3.612f,0},{length/2+.35f,3.612f,0},.132f,.132f,tile);
    for (float sign : {-1.f, 1.f}) {
        auto original = g.pose;
        g.pose = glm::rotate(glm::translate(g.pose, {0,3.313f,sign*.46f}), sign*.451f, X);
        g.box({0,0,0}, {length+.63f,.103f,1.06f}, tile);
        int rows = static_cast<int>(length * 3.6f);
        for (int i = 0; i <= rows; ++i) {
            float x = (length+.53f)*(static_cast<float>(i) / static_cast<float>(rows) - .5f);
            g.column({x,.076f,-.56f*sign},{x,.076f,.575f*sign},.067f,.087f,tile,12);
            g.column({x,.076f,.576f*sign},{x,.076f,.61f*sign},.097f,.093f,granite,12);
            g.column({x,.076f,.61f*sign},{x,.076f,.623f*sign},.059f,.053f,tile,10);
        }
        g.pose = original;
    }
}

// Branches carry small irregular leaf sprays. Their silhouettes and gaps
// participate in both the raster pass and the ray queries.
void leaves(Geometry& g, Random& random, vec3 center, vec3 radius, Finish material, int count) {
    g.object();
    for (int i = 0; i < count; ++i) {
        vec3 v{random.range(-1,1),random.range(-1,1),random.range(-1,1)};
        if (glm::dot(v,v) > 1) continue;
        vec3 p = center + radius * v;
        float angle = random.next()*2*pi;
        vec3 outward{std::cos(angle),0,std::sin(angle)};
        float width = random.range(.056f,.149f);
        vec3 side = glm::cross(Y, outward) * width;
        vec3 edge = outward * (width*1.48f) + Y * random.range(-.12f,.045f);
        vec3 n = glm::normalize(Y + .55f * outward + .23f*v);
        vec3 t = glm::normalize(side);
        float brightness = random.range(.42f,1.03f) * (.86f + .37f*v.y);
        vec3 color = material == maple ? vec3(1.12f,random.range(.37f,1.8f),.43f) :
                                         vec3(random.range(.65f,1.25f),1,random.range(.48f,1));
        g.color = tint(brightness*color);
        auto a = g.vertex(p - side, n, t, 1, {0,.5f},material);
        g.vertex(p + edge, n, t, 1, {.5f,1},material);
        g.vertex(p + side, n, t, 1, {1,.5f},material);
        g.vertex(p - edge, n, t, 1, {.5f,0},material);
        g.triangle(a,a+1,a+2);
        g.triangle(a,a+2,a+3);
    }
    g.color = tint(1);
}

void tree(Geometry& g, Random& random, vec3 base, float scale, Finish leaf) {
    vec3 lean = base.x < 0 ? X : -X;
    auto p = base;
    for (int i = 0; i < 6; ++i) {
        vec3 q = p + scale * (Y * 1.03f + lean*random.range(-.53f,.86f) + Z * random.range(-.43f,.54f));
        float thick = (.41f - .055f * static_cast<float>(i)) * scale;
        g.column(p, q, thick, thick - .041f*scale, bark, 13);
        if (i >= 1) {
            for (int j = 0; j < 4; ++j) {
                float a = .83f * i + .5f*pi*j;
                vec3 dir{std::cos(a),0,std::sin(a)};
                float reach = scale * random.range(2.2f, 3.8f) * (1 - .075f * i);
                vec3 elbow = q + .55f*dir*reach + Y*scale*random.range(.1f,1.35f);
                g.column(q, elbow, .47f*thick, .24f*thick, bark, 9);
                for (int k = -1; k <= 1; ++k) {
                    vec3 tip = elbow + reach * (.48f*dir + .305f*static_cast<float>(k)*glm::cross(Y,dir))
                                       + Y * scale * random.range(.18f,.97f);
                    g.column(elbow, tip, .21f*thick, .014f, bark, 6);
                    leaves(g,random,tip,vec3(1.48f,.71f,1.4f)*scale,leaf,980);
                }
            }
        }
        p = q;
    }
}
} // namespace

void horizon(Geometry& g) {
    Random random{362};
    constexpr int rings = 122, sides = 512;
    g.object();
    for (int j = 0; j <= rings; ++j) {
        float t = static_cast<float>(j) / rings;
        float radius = 17 + 74*t + 265*t*t;
        for (int i = 0; i <= sides; ++i) {
            float a = static_cast<float>(i) * 2*pi / sides;
            float x = radius*std::sin(a), z = radius*std::cos(a);
            float y = elevation(x,z);
            vec3 normal = glm::normalize(vec3(elevation(x-.5f,z) - elevation(x+.5f,z),1,
                                              elevation(x,z-.5f) - elevation(x,z+.5f)));
            vec3 tangent = glm::normalize(glm::cross(normal, Z));
            auto n = noise(x*.22f,z*.22f) * .43f + .55f;
            vec3 base = glm::mix(vec3(.021f,.08f,.03f),vec3(.19f,.42f,.055f),n);
            base = glm::mix(base, vec3(.22f,.192f,.172f), glm::smoothstep(.34f,.83f,1 - normal.y));
            float snow = glm::smoothstep(41.f, 57.f, y + noise(x*.13f,z*.13f)*12 + 14*(normal.y - .45f));
            g.color = tint(glm::mix(base, vec3(1,.996f,.98f), snow));
            auto id = g.vertex({x,y,z},normal,tangent,-1,vec2(x,z)*.095f,hillside);
            if (i && j) g.cell(id - sides - 2, sides+1);
        }
    }
    g.color = tint(1);
    for (int i = 0; i < 1700; ++i) {
        float angle = random.range(-pi, pi), distance = random.range(27,112);
        float x = std::cos(angle) * distance, z = std::sin(angle)*distance;
        float y = elevation(x,z);
        if (y > 42) continue;
        auto h = random.range(2.7f, 7.3f);
        cedar(g,random,{x,y-1,z},h,4);
    }
}

void garden(Geometry& g) {
    Random random{774};
    for (float side : {-1.f, 1.f}) {
        g.pose = glm::translate(mat4(1), {side * 11.77f,0,-16});
        wall(g, 16.45f);
    }
    g.pose = glm::rotate(glm::translate(mat4(1), {-19.62f,0,1.5f}), pi*.5f, Y);
    wall(g, 35);
    g.pose = mat4(1);
    for (int i = 0; i < 12; ++i) {
        float f = static_cast<float>(i);
        g.box({0,.091f + .17f*f,-15.4f-.43f*f}, {6.74f,.227f,.49f}, granite,.018f);
    }
    for (int i = 0; i < 59; ++i) {
        float x = random.range(-24,24);
        float z = random.range(-24,-17);
        if (i > 21) {
            x = (i % 2 ? 1.f : -1.f) * random.range(19.7f,26.f);
            z = random.range(-18,21);
        }
        if (std::abs(x) < 4) continue;
        float h = random.range(4,10);
        cedar(g,random,{x,-1,z},h,9);
    }
    for (float side : {-1.f, 1.f}) {
        for (int j = 0; j < 55; ++j) {
            vec3 p{side * random.range(7.5f,16),0,random.range(-14,11)};
            float h = random.range(.22f,1.44f);
            g.color = tint(random.range(.53f,1));
            g.sphere(p, {1.32f*h,h,1.1f*h}, rock, 18, 10, .22f);
            g.sphere(p - Y*.34f, {1.92f*h,.58f*h,1.66f*h}, moss, 14, 8, .15f);
            if (j % 2 == 0) leaves(g,random,p + h*.57f*Y, vec3(1.4f,.77f,1.36f)*h, green, 392);
        }
    }
    g.color = tint(1);
    tree(g,random,{-12.1f,0,-4.6f},1.24f,green);
    tree(g,random,{10.68f,0,-2.6f},1.07f,maple);
    tree(g,random,{-10.f,0,12.2f},1.31f,maple);
    tree(g,random,{12.f,0,15.f},1.42f,green);
}
} // namespace yard
