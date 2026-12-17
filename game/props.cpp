#include "geometry.hpp"
#include <array>
#include <cmath>

namespace yard {
namespace {
void lantern(Geometry& g, vec3 base) {
    g.pose = glm::translate(mat4(1), base);
    auto band = [&](float y, float top, float r, float rt, Finish m, int sides = 8) {
        g.column(Y*y, Y*top, r, rt, m, sides);
    };
    g.box(Y*.086f, {.92f,.172f,.92f}, granite, .046f);
    band(.168f,.29f,.485f,.33f,paleStone);
    band(.29f,.38f,.325f,.278f,granite);
    band(.38f,1.08f,.214f,.174f,paleStone,16);
    band(.46f,.503f,.233f,.226f,granite,16);
    band(.94f,.986f,.21f,.222f,granite,16);
    band(1.06f,1.18f,.224f,.512f,granite);
    band(1.18f,1.275f,.516f,.516f,paleStone);
    band(1.275f,1.308f,.45f,.40f,granite);
    g.box(Y*1.56f, {.477f,.512f,.477f}, paper, .025f);
    for (float x : {-.252f,.252f}) {
        for (float z : {-.252f,.252f})
            g.box({x,1.555f,z}, {.102f,.53f,.102f}, granite, .01f);
        for (int k = -1; k <= 1; ++k) {
            g.box({x,1.55f,.116f*k}, {.028f,.51f,.023f}, ebony);
            g.box({.116f*k,1.55f,x}, {.023f,.51f,.028f}, ebony);
        }
        g.box({x,1.58f,0}, {.032f,.026f,.466f}, ebony);
        g.box({0,1.58f,x}, {.466f,.026f,.032f}, ebony);
    }
    g.box(Y*1.815f, {.733f,.11f,.733f}, paleStone, .028f);
    band(1.855f,1.925f,.73f,.72f,granite);
    band(1.925f,1.995f,.72f,.44f,paleStone);
    band(1.995f,2.14f,.44f,.16f,granite);
    band(2.14f,2.21f,.16f,.15f,paleStone);
    g.sphere(Y*2.305f, {.122f,.128f,.122f}, granite);
    band(2.375f,2.49f,.105f,.018f,granite,16);
    g.pose = mat4(1);
}

void stand(Geometry& g) {
    g.pose = glm::rotate(glm::translate(mat4(1), {-2.17f,0,5.72f}), .18f, Y);
    g.box(Y*.081f, {2.45f,.162f,.689f}, granite, .033f);
    g.box(Y*.22f, {2.07f,.132f,.472f}, ebony, .029f);
    g.box(Y*.245f, {2.076f,.013f,.478f}, gold, .003f);
    for (float x : {-.65f,.65f}) {
        g.box({x,.58f,0}, {.134f,.66f,.144f}, ebony, .025f);
        g.box({x,.326f,0}, {.188f,.084f,.223f}, red, .017f);
        g.box({x,.833f,0}, {.153f,.057f,.182f}, gold, .008f);
        g.box({x,.902f,0}, {.168f,.085f,.4f}, ebony, .021f);
        for (float z : {-.15f,.15f}) {
            g.column({x,.902f,z}, {x,.999f,z*1.26f}, .052f, .04f, ebony);
            g.sphere({x,.996f,z*1.26f}, vec3(.043f), gold, 12, 8);
        }
    }
    g.box(Y*.482f, {1.31f,.155f,.081f}, red, .018f);
    g.column({0,.48f,.037f}, {0,.48f,.062f}, .089f,.089f,gold);
    g.column({0,.48f,.062f}, {0,.48f,.064f}, .062f,.062f,ebony);

    // A shallow curve and facets give the polished display piece several
    // different bands of reflected scenery even from the main viewpoint.
    g.column({-1.36f,1.024f,0},{-.738f,1.024f,0},.069f,.071f,ebony);
    for (int i = 0; i < 15; ++i) {
        float x = -1.33f + static_cast<float>(i)*.04f;
        g.column({x,1.024f,0}, {x+.021f,1.024f,0}, .074f,.074f,red,16);
    }
    g.column({-1.408f,1.024f,0}, {-1.349f,1.024f,0}, .063f,.078f,gold);
    g.column({-.771f,1.024f,0}, {-.73f,1.024f,0}, .18f,.18f,ebony,48);
    g.column({-.738f,1.024f,0}, {-.722f,1.024f,0}, .183f,.183f,gold,48);
    g.box({-.68f,1.024f,0}, {.11f,.168f,.069f},gold,.01f);
    auto point = [](float u, float height, float depth) -> vec3 {
        float taper = 1 - .99f * glm::smoothstep(.915f,1.f,u);
        return {-.65f + 2.15f*u, 1.024f + .112f*u*u + height*taper + (1 - taper)*.05f, depth*taper};
    };
    for (int i = 0; i < 56; ++i) {
        float u = static_cast<float>(i) / 56, v = static_cast<float>(i+1) / 56;
        for (float side : {-1.f,1.f}) {
            auto face = [&](float lo, float hi, float front, float back, Finish material) {
                vec3 a = point(u,lo,front*side), b = point(v,lo,front*side);
                vec3 c = point(v,hi,back*side), d = point(u,hi,back*side);
                if (side > 0) g.quad(a,b,c,d,material);
                else g.quad(b,a,d,c,material);
            };
            face(-.081f,-.048f,.002f,.016f,silver);
            face(-.048f,.034f,.016f,.025f,steel);
            face(.034f,.068f,.025f,.017f,silver);
            face(.068f,.076f,.017f,0,steel);
        }
    }
    g.object();
    g.pose = mat4(1);
}
void crest(Geometry& g, vec3 center, vec3 axis) {
    // Three tapered swirls on the hide, cut from one plane.
    for (int i = 0; i < 3; ++i) {
        float a = 2*pi*i/3;
        for (int j = -16; j <= 44; ++j) {
            float t = std::max(0.f, static_cast<float>(j)/44);
            float angle = a + t*1.88f;
            auto dir = std::cos(angle)*X + std::sin(angle)*Y;
            auto side = glm::cross(Z,dir);
            float arc = std::min(0.f, j*pi/32);
            float width = .133f*std::cos(arc)*(1-t*t);
            auto p = center + dir*(.178f+.196f*t) + side*(.133f*std::sin(arc));
            auto start = g.vertex(p-width*dir,axis,X,1,{0,t},pigment);
            g.vertex(p+width*dir,axis,X,1,{1,t},pigment);
            if (j != -16) g.cell(start-2,2);
        }
    }
}

} // namespace

void ornaments(Geometry& g, tatara::Scene& scene) {
    for (auto p : lanterns) {
        lantern(g,p);
        scene.lights.push_back({p + 1.56f*Y, 8.4f, {15.8f,5.86f,1.63f}, .66f, {1,0}, .01f});
    }
    stand(g);
    g.column(drumCenter,drumCenter+.105f*Y,1.294f,1.255f,granite,80);
    g.column(drumCenter+.105f*Y,drumCenter+.145f*Y,1.172f,1.172f,gold,80);
    for (float sign : {-1.f,1.f}) {
        for (int i = 0; i < 5; ++i) {
            vec3 p{sign*5.64f,0,-2.44f - i*2.85f};
            g.box(p + Y*.185f,{.49f,.37f,.49f},granite,.026f);
            g.column(p + Y*.37f,p + Y*1.45f,.142f,.136f,ebony,16);
            g.column(p + Y*1.31f,p + Y*1.36f,.153f,.153f,gold,16);
            g.column(p + Y*1.45f,p + Y*1.51f,.162f,.11f,tile,16);
            if (i) {
                auto a = p + Y*.84f, b = a + Z*2.85f;
                g.column(a,b,.079f,.079f,red,14);
            }
        }
    }
}

void drum(Geometry& g) {
    g.column(Y*.145f,Y*.196f,1.181f,1.162f,ebony,80);
    for (float x : {-1.f,1.f}) {
        g.box({x*.87f,.255f,0},{.24f,.16f,1.31f},ebony,.026f);
        g.box({x*.87f,.914f,0},{.176f,1.47f,.208f},red,.026f);
        g.box({x*.87f,1.306f,0},{.19f,.119f,.232f},gold,.018f);
        g.box({x*.87f,1.701f,0},{.219f,.156f,.235f},ebony,.026f);
        g.column({x*.71f,1.52f,0},{x*1.017f,1.52f,0},.092f,.092f,gold);
        for (float side : {-1.f,1.f})
            g.column({x*.87f,.31f,side*.544f},{x*.87f,.998f,0},.078f,.078f,ebony,10);
    }
    g.box({0,.414f,0},{1.86f,.157f,.137f},ebony,.014f);
    auto center = Y*1.547f;
    for (float sign : {-1.f,1.f}) {
        vec3 axis = Z*sign;
        auto disk = [&](float d, float h, float r0, float r1, Finish material) {
            g.column(center + axis*d, center + axis*h, r0, r1, material, 72);
        };
        disk(0,.275f,.819f,.795f,chestnut);
        disk(.275f,.58f,.795f,.705f,chestnut);
        disk(.283f,.319f,.799f,.793f,gold);
        disk(.501f,.61f,.748f,.723f,ebony);
        disk(.608f,.634f,.724f,.695f,gold);
        disk(.632f,.648f,.656f,.646f,leather);
        disk(.648f,.65f,.458f,.458f,pigment);
        disk(.65f,.652f,.439f,.439f,leather);
        crest(g,center + axis*.653f,axis);
        for (int i = 0; i < 32; ++i) {
            float a = i * (pi / 16);
            auto out = X*std::cos(a) + Y*std::sin(a);
            g.sphere(center + axis*.555f + out*.733f,vec3(.03f),gold,10,6);
            g.sphere(center + axis*.65f + out*.602f,vec3(.021f),ebony,8,6);
        }
        for (int i = 0; i < 16; ++i) {
            float a = i*pi/8;
            auto cord = [&](float angle, float depth, float radius) {
                return center + axis*depth + radius*(X*std::cos(angle)+Y*std::sin(angle));
            };
            auto from = cord(a,.532f,.753f);
            auto mid = cord(a+.104f,.279f,.818f);
            auto to = cord(a+pi/16,0,.839f);
            g.column(from,mid,.012f,.012f,rope,7,false);
            g.column(mid,to,.012f,.012f,rope,7,false);
            g.sphere(mid,vec3(.022f),rope,8,4);
        }
    }
}
} // namespace yard
