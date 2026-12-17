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
