#pragma once
// Layout of Frame.controls.y (bit mask) and .z (view), shared with DXC.
#ifdef __cplusplus
#include <cstdint>
namespace tatara {
#endif

namespace Effect {
static const unsigned int shadows = 1u;
static const unsigned int indirect = 2u;
static const unsigned int reflections = 4u;
static const unsigned int filter = 8u;
}

namespace SurfaceKind {
static const unsigned int ordinary = 0u;
static const unsigned int skinFine = 1u;
static const unsigned int skin = 2u;
static const unsigned int eyeGlobe = 3u;
static const unsigned int eyeCornea = 4u;
static const unsigned int eyeMeniscus = 5u;
static const unsigned int hair = 6u;
static const unsigned int hairShort = 7u;
static const unsigned int cloth = 8u;
static const unsigned int clothThin = 9u;
}

namespace MaterialFlag {
static const unsigned int kindMask = 15u;
static const unsigned int stochasticAlpha = 16u;
static const unsigned int windTree = 32u;
static const unsigned int windCloth = 64u;
static const unsigned int clearLayer = 128u;
}

// Negative exact FP16 integers in cooked Motion.w identify special shading profiles.
namespace Profile {
static const int ordinary = 0;
static const int skinFine = -1;
static const int skin = -2;
static const int eyeGlobe = -3;
static const int hair = -4;
static const int hairShort = -5;
static const int cloth = -6;
static const int clothThin = -7;
}

#ifdef __cplusplus
enum class View : uint32_t {
#define TATARA_VIEW(name, id) name = id,
#else
namespace View {
#define TATARA_VIEW(name, id) static const uint name = id;
#endif
    TATARA_VIEW(lit, 0)
    TATARA_VIEW(albedo, 1)
    TATARA_VIEW(normals, 2)
    TATARA_VIEW(roughness, 3)
    TATARA_VIEW(shadow, 4)
    TATARA_VIEW(indirect, 5)
    TATARA_VIEW(reflection, 6)
    TATARA_VIEW(motion, 7)
#undef TATARA_VIEW
#ifdef __cplusplus
};
} // namespace tatara
#else
}
#endif
