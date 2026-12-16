#include "geometry.hpp"
#include <algorithm>
#include <cmath>

namespace yard {
namespace {
vec3 radial(float angle) { return {std::cos(angle), 0, std::sin(angle)}; }

struct Limb {
    vec3 a, bend, b;
    vec3 point(float t) const {
        return glm::mix(glm::mix(a,bend,t), glm::mix(bend,b,t), t);
    }

    void draw(Geometry& g, float start, float end, int rings, int sides) const {
        g.object();
        vec3 side = X;
        float length = glm::length(bend - a) + glm::length(b - bend);
        float circumference = (start + end) * pi;
        for (int i = 0; i <= rings; ++i) {
            float t = static_cast<float>(i) / rings;
            vec3 direction = glm::normalize(glm::mix(bend - a, b - bend, t));
            vec3 across = glm::normalize(glm::cross(direction,side));
            side = glm::cross(across,direction);
            vec3 center = point(t);
            float radius = std::lerp(start, end, t);
            for (int j = 0; j <= sides; ++j) {
                float u = static_cast<float>(j) / sides;
                float angle = 2*pi*u;
                vec3 out = std::cos(angle)*side + std::sin(angle)*across;
                auto tangent = glm::cross(direction, out);
                float warp = 1 + .084f*std::sin(3*angle+t*5) + .055f*std::cos(7*angle-t*4);
                auto index = g.vertex(center + out*radius*warp, out, tangent, 1,
                                      {u*circumference, t*length}, bark);
                if (i && j) g.cell(index-sides-2, sides+1);
            }
        }
    }
};

void leaf(Geometry& g, vec3 p, vec3 tip, vec3 side, Finish material, vec3 hue) {
    auto n = glm::normalize(glm::cross(tip,side));
    auto t = glm::normalize(side);
    vec3 fold = -.13f*glm::length(side)*n;
    auto edge = [&](float x, float y) {
        g.color = tint(hue * (.72f + .4f*y));
        return g.vertex(p + tip*y + side*x + fold*std::abs(x), glm::normalize(n + t*x*.32f),
                        t, -1, {x*.5f + .5f, y}, material);
    };
    auto root = edge(0,0);
    edge(-1,.43f);
    if (material == maple) {
        edge(-.53f,.47f);
        edge(-.76f,.85f);
        edge(-.23f,.62f);
    }
    edge(0,1);
    if (material == maple) {
        edge(.23f,.62f);
        edge(.76f,.85f);
        edge(.53f,.47f);
    }
    auto last = edge(1,.43f);
    for (auto i = root + 1; i < last; ++i) g.triangle(root,i,i+1);
}

void shoot(Geometry& g, Random& random, vec3 a, vec3 b, Finish material, vec3 hue) {
    g.color = tint(.63f);
    g.column(a,b,.006f,.002f,bark,3,false);
    float angle = random.next()*2*pi;
    for (int i = 0; i < 8; ++i) {
        angle += 2.39f;
        vec3 dir = radial(angle);
        float length = random.range(.092f,.212f);
        vec3 tip = length*(dir + Y*random.range(-.75f,.43f));
        vec3 side = glm::cross(Y,dir) * length * (material == maple ? .59f : .39f);
        vec3 shade = hue * random.range(.51f, 1.18f);
        leaf(g,glm::mix(a,b,.3f + .1f*i), tip, side, material, shade);
    }
    g.color = tint(1);
}

// Each branch ends in a spray. Keeping neighbouring leaves on the same
// shoot close in hue gives the canopy broad patches of autumn colour.
void spray(Geometry& g, Random& random, vec3 start, vec3 p, Finish material) {
    g.column(start,p,.015f,.006f,bark,5,false);
    vec3 hue = material == maple ? vec3(1, random.range(.09f,1.f), .45f) :
                                   vec3(random.range(.35f,1.f),1,random.range(.4f,1));
    hue *= random.range(.58f, 1.07f);
    float angle = random.next()*2*pi;
    for (int i = 0; i < 8; ++i) {
        vec3 out = radial(angle + i*2.39f) * random.range(.19f,.5f);
        shoot(g,random,glm::mix(start,p,random.range(.52f,1)),p+out+Y*random.range(-.18f,.31f),material,hue);
    }
}

void tree(Geometry& g, Random& random, vec3 base, float scale, Finish material) {
    auto lean = base.x < 0 ? X : -X;
    auto trunk = Limb{base, base + scale*(1.09f*Y-.29f*lean), base + scale*(2.83f*Y+.63f*lean-.16f*Z)};
    trunk.draw(g,.396f*scale,.176f*scale,15,18);
    for (int i = 0; i < 7; ++i) {
        vec3 out = radial(2.39f*i);
        Limb root{trunk.point(.29f),base + .43f*out,base + random.range(1.02f,1.87f)*out - .082f*Y};
        root.draw(g,.188f*scale,.045f,8,10);
    }
    for (int i = 0; i < 10; ++i) {
        float f = static_cast<float>(i) / 9;
        vec3 dir = radial(i*2.4f+base.z);
        vec3 side = glm::cross(Y,dir);
        vec3 a = trunk.point(.54f + .46f*f);
        float length = (1.58f - .79f*f) * random.range(.78f,1.15f);
        vec3 end = a + scale * (length*dir + Y*(1.02f + f*1.84f));
        Limb arm{a,glm::mix(a,end,.49f) + random.range(-.49f,.45f)*side - .29f*Y,end};
        arm.draw(g,scale*.15f,.056f,8,10);
        for (int j = 0; j < 4; ++j) {
            vec3 from = arm.point(.56f+.14f*j);
            vec3 reach = dir*random.range(.46f,1.17f) + (.69f*j - 1.038f)*side;
            vec3 to = end + scale*(reach + random.range(-.13f,.56f)*Y);
            Limb twig{from,glm::mix(from,to,.43f) + random.range(-.54f,.25f)*Y,to};
            twig.draw(g,.066f,.015f,6,7);
            for (int k = 0; k < 10; ++k) {
                vec3 offset = radial(k*2.4f + i) * random.range(.36f,.94f);
                vec3 p = to + scale*(offset + Y*random.range(-.29f,.53f));
                spray(g,random,twig.point(random.range(.46f,1)),p,material);
            }
        }
    }
}
} // namespace

void planting(Geometry& g) {
    Random random{15689};
    for (float side : {-1.f, 1.f}) {
        for (int j = 0; j < 53; ++j) {
            vec3 p{side * random.range(7.9f,16),-.13f,random.range(-14,11)};
            float h = random.range(.38f,1.63f);
            g.color = tint(random.range(.53f,1));
            g.sphere(p, {1.32f*h,h,1.1f*h}, rock, 24, 14, .27f);
            g.sphere(p - Y*.32f, {1.78f*h,.5f*h,1.57f*h}, moss, 18, 10, .21f);
            g.color = tint(1);
            vec3 shrub = p + Z*h*.77f;
            for (int k = 0; k < 10; ++k) {
                vec3 tip = shrub + radial(k*2.4f)*random.range(.24f,.7f) + Y*random.range(.38f,.97f);
                shoot(g,random,shrub,tip,green,{.75f,.9f,.5f});
            }
        }
    }
    tree(g,random,{-12.6f,-.05f,-4.3f},1.2f,green);
    tree(g,random,{11.74f,-.05f,-2.6f},1.1f,maple);
    tree(g,random,{-10.f,-.05f,12.2f},1.28f,maple);
    tree(g,random,{12.f,-.05f,15.f},1.42f,green);
}
} // namespace yard
