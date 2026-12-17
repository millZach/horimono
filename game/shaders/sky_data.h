// Shared by the scene builder and the sky shader. Each row is 16 bytes.
#ifdef __cplusplus
#include <glm/glm.hpp>
namespace yard {
using float3 = glm::vec3;
using float4 = glm::vec4;
#endif

struct SkyData {
    float4 orbitalBand;
    float3 zenithNight;   float nightDensity;
    float3 zenithDay;     float dayDensity;
    float3 horizonNight;  float hazeStart;
    float3 horizonDay;    float hazeStrength;
    float3 zenithDusk;    float fade;
    float3 horizonDusk;   float duskFade;
    float3 duskGlow;      float starScale;
    float3 cloudShade;    float opacity;
    float3 cloudLight;    float cloudHeight;
    float3 cloudNight;    float distortion;
    float3 duskShade;     float coverLow;
    float3 duskLight;     float coverHigh;
    float4 cloudScaleOffset;
};

#ifdef __cplusplus
static_assert(sizeof(SkyData) == 14 * 16);
} // namespace yard
#endif
