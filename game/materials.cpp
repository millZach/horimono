#include "geometry.hpp"
#include <glm/gtc/packing.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace yard {
namespace {
enum Pattern : uint32_t { plain, stone, stucco, timber, metal, pool, fiber, foliage, lacquer, scree, patternCount };
constexpr int size = 512;

float hash(int x, int y, int periodX, int periodY) {
    uint32_t h = (static_cast<uint32_t>(x) & (periodX - 1u)) * 0xb5297a4du
               + (static_cast<uint32_t>(y) & (periodY - 1u)) * 0x68e31da4u;
    h = (h ^ (h >> 16)) * 0x1b56c4e9u;
    h = (h ^ (h >> 13)) * 0x85ebca6bu;
    return static_cast<float>((h ^ (h >> 16)) >> 8) * (2.f / 16777216.f) - 1;
}

// Integer periods keep both the value and the height gradient seamless.
float noise(float u, float v, int nx, int ny) {
    u *= static_cast<float>(nx);
    v *= static_cast<float>(ny);
    int i = static_cast<int>(std::floor(u)), j = static_cast<int>(std::floor(v));
    float x = u - static_cast<float>(i), y = v - static_cast<float>(j);
    x *= x * (3 - 2 * x);
    y *= y * (3 - 2 * y);
    return std::lerp(std::lerp(hash(i, j, nx, ny), hash(i+1, j, nx, ny), x),
                     std::lerp(hash(i, j+1, nx, ny), hash(i+1, j+1, nx, ny), x), y);
}

void pattern(tatara::Scene& scene, Pattern kind) {
    const auto offset = scene.texturePixels.size();
    constexpr int count = size * size;
    scene.texturePixels.resize(offset + 3 * count);
    auto* pixels = scene.texturePixels.data() + offset;
    std::vector<float> height(count);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const int i = x + y * size;
            float u = static_cast<float>(x) / size, v = static_cast<float>(y) / size;
            float grain = hash(x, y, size, size);
            float broad = noise(u,v,4,4), medium = noise(u,v,16,16), speckle = noise(u,v,64,64);
            float strata = broad * .45f + medium * .27f + noise(u,v,32,32) * .14f + speckle * .09f + grain * .05f;
            float base = 1, rough = 1;
            vec3 cast{1};
            switch (kind) {
            case stone: {
                float chips = noise(u,v,128,128);
                float fine = noise(u,v,256,256);
                float seams = std::abs(noise(u+.12f*strata, v+.07f*medium, 4, 4));
                float vein = 1 - glm::smoothstep(.0f, .04f, seams);
                float pits = glm::smoothstep(.48f, .83f, speckle*.32f + chips*.43f + fine*.45f);
                float rift = std::abs(noise(u+.045f*strata, v+.02f*medium, 4, 8));
                float line = (1-glm::smoothstep(.0f,.025f,rift))*glm::smoothstep(-.4f,.4f,broad);
                float aggregate = .13f*chips + .18f*fine + .12f*grain;
                base += .49f*strata + aggregate - .42f*pits + .28f*vein - .47f*line;
                height[i] = .9f*strata + .41f*aggregate - .23f*pits + .065f*vein - .23f*line;
                rough += .41f*strata + .12f*medium + aggregate*.27f + .24f*pits;
                cast = {1 + broad*.115f, 1, 1 - broad*.16f};
                break;
            }
            case stucco:
                base += .25f*strata + .11f*grain - .15f*std::abs(noise(u,v,64,4));
                height[i] = .65f*strata + .09f*grain;
                rough += .18f*medium;
                break;
            case lacquer: {
                float flow = noise(u,v,16,2);
                float line = noise(u + flow*.011f,v,128,4);
                base += .12f*strata + .067f*flow + .054f*line + .021f*grain;
                height[i] = .21f*strata + .12f*flow + .013f*line + .004f*grain;
                cast = {1,1 + .33f*flow,1};
                rough += .23f*strata + .16f*line;
                break;
            }
            case timber: {
                float s = u + .02f * noise(u,v,4,2) + .006f * medium;
                float rings = std::sin(2 * pi * (s * 25 + noise(u,v,4,2)));
                float streaks = noise(s,v,128,4);
                float grainLine = noise(s,v,32,2) * .28f + rings * .09f + streaks * .19f;
                base += grainLine + .05f * grain;
                height[i] = .36f * grainLine;
                rough += grainLine * .58f;
                break;
            }
            case metal:
                base += .035f * grain + .05f * strata;
                rough += .19f * noise(u,v,4,128) + .16f * strata;
                height[i] = .014f * (noise(u,v,8,128) + grain);
                break;
            case pool:
                height[i] = .09f * noise(u,v,4,16) + .025f * medium;
                base += .1f * strata;
                break;
            case fiber:
                height[i] = .11f * std::sin(2 * pi * 56 * u) * std::cos(2 * pi * 56 * v) + .06f * grain;
                base += .10f * medium + .1f * grain;
                break;
            case scree: {
                float gravel = noise(u+.012f*medium,v,128,128);
                float tuft = noise(u,v,256,128);
                float fissure = std::abs(noise(u+.046f*medium,v+.054f*strata,8,16));
                float crevice = (1 - glm::smoothstep(.01f,.15f,fissure)) * glm::smoothstep(-.7f,.5f,broad);
                base += .84f*strata + .29f*speckle + .29f*gravel + .21f*tuft - .49f*crevice;
                height[i] = 1.41f*strata + .36f*gravel + .18f*tuft - .48f*crevice;
                cast = {1 + .19f*medium, 1 + .058f*medium, 1 - .21f*broad};
                break;
            }
            case foliage:
                base += .55f * strata + .11f * grain;
                height[i] = .35f * medium + .18f * speckle;
                cast = {1 + .32f * broad, 1, 1 - .23f * broad};
                break;
            default: break;
            }
            pixels[i] = glm::packUnorm4x8(vec4(cast * (.5f * base), 1));
            pixels[i + count * 2] = glm::packUnorm4x8(vec4(rough * .5f, 1, 0, 1));
        }
    }
    auto at = [&](int x, int y) { return height[(y & (size - 1)) * size + (x & (size - 1))]; };
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            vec3 n = glm::normalize(vec3(at(x-1,y) - at(x+1,y), at(x,y-1) - at(x,y+1), 1));
            pixels[count + y*size + x] = glm::packUnorm4x8(vec4(.5f + .5f*n, 1));
        }
    }
}
} // namespace

void paint(tatara::Scene& scene) {
    scene.textureSize = size;
    for (uint32_t k = 0; k < patternCount; ++k) pattern(scene, static_cast<Pattern>(k));
    scene.materials.resize(finishCount);
    auto add = [&](Finish name, uint32_t rgb, float roughness, float metallic, Pattern map,
                   float bump = 1.f, tatara::Brightness emission = {}) {
        vec3 srgb{rgb >> 16, (rgb >> 8) & 255u, rgb & 255u};
        auto& m = scene.materials[name];
        m.color = glm::pow(srgb / 255.f, vec3(2.2f));
        m.roughness = roughness;
        m.metallic = metallic;
        m.normalScale = bump;
        m.emission = emission;
        m.albedoMap = map * 3;
        m.normalMap = map * 3 + 1;
        m.surfaceMap = map * 3 + 2;
    };
    add(paving,    0x999892, .536f, 0, stone, 1.26f);
    add(granite,   0x656e74, .625f, 0, stone, 1.43f);
    add(paleStone, 0xc6bb9f, .76f, 0, stone, 1.8f);
    add(rock,      0x888780, .83f, 0, stone, 2.04f);
    add(moss,      0x4a6d2f, .92f, 0, foliage, 1.6f);
    add(plaster,   0xf2e7d1, .86f, 0, stucco);
    add(tile,      0x323b48, .34f, .06f, stucco, .25f);
    add(red,       0xc63210, .226f, .02f, lacquer, .55f);
    add(ebony,     0x34201d, .31f, 0, timber, .25f);
    add(wood,      0x8d4826, .52f, 0, timber, .55f);
    add(gold,      0xf4b954, .22f, .94f, metal, .32f);
    add(steel,     0xcad7e5, .08f, 1, metal, .1f);
    add(silver,    0xf5faff, .17f, .91f, metal, .24f);
    add(water,     0x103f3d, .042f, 0, pool, .052f);
    add(paper,     0xffae58, .65f, 0, fiber, .08f, {4.2f, 0});
    add(leather,   0xd1ad77, .63f, 0, stucco, .81f);
    add(rope,      0xd6994b, .8f, 0, fiber, 1.2f);
    add(green,     0x709e3b, .88f, 0, foliage);
    add(pine,      0x3c692e, .83f, 0, foliage, 1.33f);
    add(maple,     0xe96218, .72f, 0, foliage);
    add(sand,      0xb99f77, .92f, 0, stone);
    add(ball0, 0xe9eff9, .04f, 1, plain);
    add(ball1, 0xf9bc5d, .13f, .98f, plain);
    add(ball2, 0xc88154, .23f, .84f, plain);
    add(ball3, 0x609cad, .36f, .55f, plain);
    add(ball4, 0x285696, .47f, .32f, plain);
    add(ball5, 0xae3035, .65f, .11f, plain);
    add(ball6, 0xe6dbbd, .86f, 0, plain);
    add(hillside, 0xe1dfd0, .94f, 0, scree, 1.17f);
    add(bark, 0x573e2d, .92f, 0, timber, 2.4f);
    add(linen, 0xf5ede3, .78f, 0, fiber, .23f);
    add(pigment, 0x8b180f, .59f, 0, fiber, .57f);
    add(chestnut, 0x8b2f16, .29f, 0, timber, .28f);
    scene.materials[water].reflectance = .021f;
    scene.materials[green].transmission = .31f;
    scene.materials[maple].transmission = .44f;
    scene.materials[pine].transmission = .17f;
    scene.materials[linen].transmission = .15f;
}
} // namespace yard
