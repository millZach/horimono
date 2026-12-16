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
    float east = x + 54, north = z + 182;
    float ridge = std::atan2(north, east) * 13;
    float d = std::hypot(east, north);
    float flutes = .095f*std::sin(ridge) + .042f*std::cos(ridge*2) + .02f*std::sin(ridge*5);
    float summit = 83 - d*(.78f + flutes) + roll*.45f + 1.7f*noise(x*.42f, z*.42f);
    float foothills = glm::smoothstep(21.f, 83.f, distance) * 12 + roll*.66f;
    float valley = glm::smoothstep(.18f, .84f, std::abs(x) / distance);
    foothills += valley * (7 + .075f * distance);
    if (z < -16) {
        // The stairs face a saddle, flanked by successively higher ridges.
        float opening = std::abs(x + 5 + 9*std::sin(z*.065f)) / distance;
        foothills += glm::smoothstep(19.f, 55.f, distance) *
                     (-6.7f + 9*glm::smoothstep(.1f,.58f,opening));
    }
    float perimeter = std::max(std::abs(x), std::abs(z));
    float ground = -2 + glm::smoothstep(17.f, 34.f, perimeter) * std::max({1.4f, foothills, summit});
    float landing = glm::smoothstep(19.f,24.3f,-z) * (1 - glm::smoothstep(26.f,39.f,-z))
                  * (1 - glm::smoothstep(3.4f,10.5f,std::abs(x)));
    return std::lerp(ground,2.065f,landing);
}

// A cedar's crown is a spiral of drooping sprays around a leaning trunk.
// The coarse distant trees use the same silhouette as the near ones.
void cedar(Geometry& g, Random& random, vec3 base, float h, bool nearTree) {
    float spread = random.range(.116f, .198f);
    float start = random.range(.14f, .36f);
    float lean = random.range(-.06f,.06f);
    vec3 axis{random.range(-.08f,.08f),1,lean};
    g.column(base, base + axis*h, .017f*h, .002f*h, bark, nearTree ? 9 : 4, false);
    float distance = glm::length(base);
    int count = nearTree ? 88 : 40;
    int fronds = nearTree ? 6 : distance < 62 ? 4 : 2;
    Random needles{random.state};
    float angle = random.next() * 2*pi;
    vec3 hue = glm::mix(vec3(.49f,.67f,.92f), vec3(.98f,1,.47f), random.next());
    hue *= random.range(.46f,.94f);
    for (int i = 0; i < count; ++i) {
        float f = static_cast<float>(i) / count;
        float level = start + f*(1 - start);
        float radius = h*spread*(1 - .91f*std::pow(f,1.36f)) * random.range(.68f,1.23f);
        angle += random.range(2.22f,2.58f);
        vec3 out{std::cos(angle),0,std::sin(angle)};
        vec3 side = glm::cross(Y, out);
        vec3 root = base + axis*(h*level);
        vec3 tip = root + out * radius - Y * radius * random.range(.1f,.68f);
        float width = random.range(.32f,.62f) * radius;
        auto spray = [&](vec3 a, vec3 b, float w) {
            vec3 center = glm::mix(a,b,.46f);
            vec3 n = glm::normalize(out*.63f + Y);
            vec3 shade = hue * (.46f + .54f*f);
            g.color = tint(shade * .45f);
            auto hub = g.vertex(center + Y*w*.12f,n,side,1,{.5f,.47f},pine);
            auto stem = g.vertex(a + Y*w*.73f,n,side,1,{.5f,0},pine);
            g.color = tint(shade * 1.2f);
            auto end = g.vertex(b,n,side,1,{.5f,1},pine);
            for (float sign : {-1.f,1.f}) {
                auto last = stem;
                for (int j=0; j<fronds; ++j) {
                    float u = (j + needles.range(.3f,.69f)) / fronds;
                    float width = std::sin(pi*(u*.8f+.09f))*needles.range(.76f,1.19f);
                    for (float lobe : {1.f,.44f}) {
                        vec3 v = glm::mix(a,b,u) + sign*side*w*width*lobe;
                        v += w*(out*.37f - Y*needles.range(.65f,1.14f))*lobe;
                        auto normal = glm::normalize(n + (sign*.46f*side - .49f*Y)*lobe);
                        g.color = tint(shade * needles.range(.58f,1.23f));
                        auto index = g.vertex(v,normal,side,1,{.5f+sign*.5f*lobe,u},pine);
                        g.triangle(hub,last,index);
                        last = index;
                    }
                }
                g.triangle(hub,last,end);
            }
        };
        spray(root, tip, width);
        if (nearTree || (distance < 46 && i%2 == 0)) {
            vec3 p = glm::mix(root, tip, .56f);
            for (float sign : {-1.f, 1.f}) {
                float offset = nearTree ? random.range(.62f,1.35f) : needles.range(.62f,1.35f);
                vec3 end = tip + width * (side*sign*offset - Y*.39f - out*.4f);
                spray(p, end, width*.51f);
            }
        }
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

// Two walls shelter the garden. The open edges overlook the cedar valley.
void railing(Geometry& g, vec3 a, vec3 b, int spans, bool corner) {
    vec3 step = (b - a) / static_cast<float>(spans);
    vec3 tangent = glm::normalize(step);
    for (int j = 0; j <= spans; ++j) {
        vec3 p = a + static_cast<float>(j)*step;
        if (!corner || j != 0) {
            g.box(p+.12f*Y,{.56f,.24f,.56f},granite,.026f);
            g.column(p+.227f*Y,p+.31f*Y,.237f,.212f,paleStone,8);
            g.column(p+.30f*Y,p+1.096f*Y,.124f,.124f,ebony,16);
            g.column(p+1.07f*Y,p+1.114f*Y,.138f,.138f,gold,16);
            g.column(p+1.11f*Y,p+1.191f*Y,.164f,.131f,tile,12);
            g.sphere(p+1.21f*Y,{.085f,.102f,.085f},tile,16,8);
        }
        if (j == spans) continue;
        auto rail = [&](float y, float radius, Finish m) {
            vec3 start = p + y*Y;
            g.column(start,start+step,radius,radius,m,16,false);
        };
        rail(.925f,.071f,red);
        rail(.413f,.044f,wood);
        g.box(p + .5f*step + Y*.107f,glm::abs(step) - .42f*glm::abs(tangent)
              + .214f*Y + .32f*glm::abs(glm::cross(Y,tangent)),granite,.023f);
    }
}

} // namespace

void horizon(Geometry& g) {
    Random random{362};
    constexpr int rings = 173, sides = 602;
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
            float n = .46f + noise(x*.22f,z*.22f)*.37f + noise(x*.8f,z*.8f)*.17f;
            vec3 base = glm::mix(vec3(.012f,.043f,.025f),vec3(.19f,.36f,.061f),n);
            auto exposed = glm::smoothstep(.17f,.65f,1 - normal.y + .14f*noise(x*.61f,z*.61f));
            base = glm::mix(base,vec3(.15f,.167f,.155f)*(.46f+.95f*n),exposed);
            float snow = glm::smoothstep(47.f, 61.f, y + noise(x*.13f,z*.13f)*11 + 24*(normal.y - .58f));
            g.color = tint(glm::mix(base, vec3(1,.996f,.98f), snow));
            auto id = g.vertex({x,y,z},normal,tangent,-1,vec2(x,z)*.095f,hillside);
            if (i && j) g.cell(id - sides - 2, sides+1);
        }
    }
    g.color = tint(1);
    for (int i = 0; i < 2380; ++i) {
        float angle = random.range(-pi, pi), distance = random.range(27,112);
        float x = std::cos(angle) * distance, z = std::sin(angle)*distance;
        float y = elevation(x,z);
        if (y > 39 || noise(x*.049f,z*.049f) < -.49f) continue;
        float h = random.range(4.f, 10.4f);
        if (z < 0 && z > -59 && std::abs(x - 3*std::cos(z*.28f)) < 6) h *= .43f;
        cedar(g,random,{x,y-1.2f,z},h,false);
    }
    for (int i = 0; i < 118; ++i) {
        float x = random.range(-31,31);
        float z = random.range(21.8f,38.f);
        if (i%2) std::swap(x,z);
        float height = elevation(x,z);
        if (std::abs(height - elevation(x+.5f,z-.5f)) < .36f)
            outcrop(g,random,{x,height-.07f,z});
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
    g.box({0,-1.28f,0},{39.97f,2.29f,39.97f},rock,.033f);
    railing(g,{-19.6f,0,19.6f},{19.6f,0,19.6f},14,false);
    railing(g,{19.6f,0,19.6f},{19.6f,0,-15.4f},13,true);
    for (int i = 0; i < 12; ++i) {
        float f = static_cast<float>(i);
        float height = .091f + .17f*f;
        float z = -15.4f-.43f*f;
        g.box({0,height,z}, {6.74f,.227f,.49f}, granite,.018f);
        if (i > 0) g.box({0,.5f*height-.1f,z}, {6.61f,height,.43f}, rock);
    }
    g.box({0,-.18f,-22.36f},{6.61f,4.2f,4.92f},rock);
    for (int i = 0; i < 4; ++i)
        g.box({0,1.961f,-20.89f-1.02f*i},{6.74f,.227f,1.014f},granite,.018f);
    for (int i = 0; i < 59; ++i) {
        float x = random.range(-24,24);
        float z = random.range(-24,-17);
        if (i > 21) {
            x = (i % 2 ? 1.f : -1.f) * random.range(19.7f,26.f);
            z = random.range(-18,21);
        }
        if (std::abs(x) < 4) continue;
        float h = random.range(4,10);
        cedar(g,random,{x,elevation(x,z)-.65f,z},h,true);
    }
    planting(g);
}
} // namespace yard
