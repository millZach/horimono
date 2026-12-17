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
    vec3 hue{1};
    if (material == maple) {
        hue = {1, random.range(.09f,1.f), .45f};
    } else {
        hue.b = random.range(.4f,1);
        hue.r = random.range(.35f,1.f);
    }
    hue *= random.range(.58f, 1.07f);
    float angle = random.next()*2*pi;
    for (int i = 0; i < 8; ++i) {
        vec3 out = radial(angle + i*2.39f) * random.range(.19f,.5f);
        vec3 end = p + out + Y*random.range(-.18f,.31f);
        vec3 root = glm::mix(start,p,random.range(.52f,1));
        shoot(g,random,root,end,material,hue);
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
float border(float side, float z) {
    float rackSpace = side < 0 ? 2.26f*(1-glm::smoothstep(4.f,8.f,std::abs(z-1))) : 0;
    return 7.4f + rackSpace + .35f*std::sin(z*.71f) + .38f*std::sin(z*.35f);
}

void ground(Geometry& g, Random& random, float side) {
    g.object();
    constexpr int rows = 136, cols = 32;
    for (int j = 0; j <= rows; ++j) {
        float z = -15.7f + static_cast<float>(j)*.25f;
        float inner = border(side,z);
        for (int i = 0; i <= cols; ++i) {
            float f = static_cast<float>(i)/cols;
            float x = std::lerp(inner-.45f,18.74f,f);
            float y = (.13f + .042f*std::sin(2*x+z) + random.range(-.056f,.056f))
                      * glm::smoothstep(.0f,.074f,f) - .035f;
            if (i == cols || j == rows || j == 0) y = -.1f;
            float greenTint = random.range(.56f,1);
            g.color = tint({random.range(.44f,1),greenTint,.81f});
            auto k = g.vertex({side*x,y,z}, Y,X,-1,{.73f*x,.73f*z},moss);
            if (i && j) g.cell(k-cols-2,cols+1);
        }
    }
    g.color = tint(1);
}

void grass(Geometry& g, Random& random, vec3 p) {
    g.object();
    float height = random.range(.16f,.44f);
    vec3 hue = glm::mix(vec3(.38f,.65f,.55f),vec3(1,.89f,.23f),random.next());
    for (int k=0; k<23; ++k) {
        vec3 dir = radial(random.next()*2*pi);
        vec3 tangent = glm::cross(Y,dir);
        vec3 width = tangent*random.range(.008f,.025f);
        vec3 root = p + dir*random.range(.02f,.18f);
        float h = height*random.range(.46f,1.26f);
        vec3 mid = root + (dir*.26f + Y*.74f)*h;
        vec3 tip = root + (dir*random.range(.47f,1.24f) + Y)*h;
        auto normal = glm::normalize(Y + dir);
        g.color = tint(hue*.28f);
        auto a = g.vertex(root-width,normal,tangent,1,{0,0},green);
        g.vertex(root+width,normal,tangent,1,{1,0},green);
        g.color = tint(hue*.8f);
        g.vertex(mid-width,normal,tangent,1,{0,.5f},green);
        g.vertex(mid+width,normal,tangent,1,{1,.5f},green);
        g.color = tint(hue);
        g.vertex(tip,Y,tangent,1,{.5f,1},green);
        g.cell(a,2);
        g.triangle(a+2,a+3,a+4);
    }
    g.color = tint(1);
}

void boulder(Geometry& g, Random& random, vec3 p, float h) {
    g.object();
    vec3 scale{h*random.range(.73f,1.36f),h,h*random.range(.77f,1.25f)};
    float seed = random.next()*14;
    float shade = random.range(.48f,1.04f);
    auto shape = [&](vec3 d) {
        float layers = std::sin(9*d.y + 4*d.x + seed);
        float cut = std::cos(4*d.x - 7*d.z + seed);
        float ridge = 1 + .05f*layers + .07f*cut - .09f*std::abs(std::sin(5*d.z+seed+3*d.y));
        vec3 sq = d*d;
        return d * (ridge/std::sqrt(std::sqrt(glm::dot(sq,sq)))) * scale;
    };
    constexpr int count = 26, rings = 17;
    for (int j = 0; j <= rings; ++j) {
        float v = static_cast<float>(j) / rings;
        float a = (v-.5f)*pi;
        for (int i = 0; i <= count; ++i) {
            float u = static_cast<float>(i) / count;
            auto out = radial(-u*2*pi);
            auto d = std::cos(a)*out + std::sin(a)*Y;
            auto side = glm::cross(Y,out);
            auto up = glm::cross(d,side);
            auto tangent = glm::normalize(shape(d+.025f*side)-shape(d-.025f*side));
            auto normal = glm::normalize(glm::cross(tangent,shape(d+.025f*up)-shape(d-.025f*up)));
            float lichen = glm::smoothstep(.19f,.87f,normal.y + .31f*std::sin(seed+d.x*8+d.z*11));
            vec3 stone = glm::mix(vec3(.82f,.85f,.9f), vec3(.36f,.69f,.094f),lichen);
            g.color = tint(stone*shade*glm::smoothstep(-.42f,.48f,d.y));
            auto k = g.vertex(p+shape(d),normal,tangent,1,{4*h*u+seed,2*h*v},rock);
            if (i && j) {
                if (j>1) g.triangle(k-count-2,k-count-1,k);
                if (j<rings) g.triangle(k-count-2,k,k-1);
            }
        }
    }
    g.color = tint(1);
}

bool enoughRoom(vec3 p, float radius) {
    for (auto base : lanterns)
        if (glm::length(p-base) < radius+.77f) return false;
    return true;
}
} // namespace

// Seat small drifts on the flagstones near the two maples.
void fallenLeaves(Geometry& g, Random& random, vec3 center, float width) {
    vec2 p{center.x,center.z};
    float distance = std::min(glm::length(p - vec2(11.74f,-2.6f)),glm::length(p - vec2(-10,12.2f)));
    float density = 1 - glm::smoothstep(5.f,14.f,distance);
    if (random.next() > .61f*density || !enoughRoom(center,.24f)) return;
    int count = 1 + static_cast<int>(random.range(0,7)*density);
    for (int i = 0; i < count; ++i) {
        vec3 offset{random.range(-.36f,.36f)*width,.011f,random.range(-.31f,.31f)};
        vec3 dir = radial(random.next()*2*pi);
        float length = random.range(.083f,.152f);
        vec3 hue{random.range(.51f,1),random.range(.12f,1),.26f};
        g.object();
        leaf(g,center+offset,length*dir,glm::cross(Y,dir)*length*.57f,maple,hue);
    }
    g.color = tint(1);
}

void outcrop(Geometry& g, Random& random, vec3 p) {
    float h = random.range(.27f,1.52f);
    boulder(g,random,p - Y*.17f*h,h);
    for (int j = 0; j < 9; ++j) {
        vec3 d = radial(j*2.4f);
        vec3 foot = p + d*h*random.range(.73f,1.26f) - Y*.08f;
        grass(g,random,foot);
        if (j%4 == 0) spray(g,random,p,foot+Y*(.17f+h*.36f),green);
    }
}

void planting(Geometry& g) {
    Random random{15689};
    for (float side : {-1.f,1.f}) {
        ground(g,random,side);
        for (int i = 0; i < 72; ++i) {
            float z = random.range(-13.8f,15.8f);
            float h = random.range(.24f,1.38f);
            float inner = border(side,z);
            vec3 p{side*random.range(inner+1.52f*h,16.3f),0,z};
            if (!enoughRoom(p,1.75f*h)) continue;
            boulder(g,random,p,h);
            auto start = p - X*side*h;
            if (!enoughRoom(start,.66f)) continue;
            for (int k = 0; k < 6; ++k) {
                float height = random.range(.19f,.61f);
                vec3 tip = start + radial(k*2.4f)*random.range(.1f,.43f) + Y*height;
                spray(g,random,start,tip,green);
            }
        }
        for (int i = 0; i < 740; ++i) {
            float z = random.range(-15.42f,17.78f);
            vec3 p{side*(border(side,z) + random.range(-.05f,3.5f)),0,z};
            if (!enoughRoom(p,.29f)) continue;
            grass(g,random,p);
            if (i%6 == 0) boulder(g,random,p,random.range(.086f,.245f));
        }
    }
    random = Random{576};
    tree(g,random,{-12.6f,-.05f,-4.3f},1.2f,green);
    tree(g,random,{11.74f,-.05f,-2.6f},1.1f,maple);
    tree(g,random,{-10.f,-.05f,12.2f},1.28f,maple);
    tree(g,random,{12.f,-.05f,15.f},1.42f,green);
}
} // namespace yard
