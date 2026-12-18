#pragma once
#include <glm/glm.hpp>
#include <algorithm>
#include <array>
#include <cstdint>

namespace tatara {
struct ShadowCasterBoxData {
    glm::vec4 minPos;
    glm::vec4 maxPos;
};
static_assert(sizeof(ShadowCasterBoxData) == 32);

constexpr uint32_t maxShadowDirtyBoxes = 128;

// Fixed-capacity dirty caster box list: coalesces multi-range draws sharing an
// origin/kind, prevents slow wind boxes from evicting fast skinned/rigid casters
// when full, and sorts fast casters first then slow casters by descending speed.
struct ShadowDirtyList {
    std::array<ShadowCasterBoxData, maxShadowDirtyBoxes> boxes{};
    std::array<glm::vec3, maxShadowDirtyBoxes> origins{};
    std::array<uint8_t, maxShadowDirtyBoxes> kinds{};
    uint32_t capacity = maxShadowDirtyBoxes;
    uint32_t count = 0;

    explicit ShadowDirtyList(uint32_t cap = maxShadowDirtyBoxes)
        : capacity(std::min(cap, maxShadowDirtyBoxes)) {}

    // kind: 1 = skinned (fast), 2 = wind (slow, boxStep > 0), 3 = rigidly moved (fast)
    void add(const glm::vec3& lo, const glm::vec3& hi, float boxStep,
             const glm::vec3& origin, uint8_t kind, bool allowMerge) {
        const bool fast = boxStep <= 0.f;
        if (allowMerge) {
            for (uint32_t bi = 0; bi < count; ++bi) {
                if (kinds[bi] == kind &&
                    glm::dot(origins[bi] - origin, origins[bi] - origin) < 1e-6f) {
                    const glm::vec3 mergedLo = glm::min(glm::vec3(boxes[bi].minPos), lo);
                    const glm::vec3 mergedHi = glm::max(glm::vec3(boxes[bi].maxPos), hi);
                    const float mergedStep = fast ? -1.f : std::max(boxes[bi].maxPos.w, boxStep);
                    boxes[bi] = {{mergedLo, 0.5f * glm::length(mergedHi - mergedLo)}, {mergedHi, mergedStep}};
                    return;
                }
            }
        }
        const ShadowCasterBoxData entry{{lo, 0.5f * glm::length(hi - lo)}, {hi, boxStep}};
        if (count < capacity) {
            origins[count] = origin;
            kinds[count] = kind;
            boxes[count++] = entry;
        } else if (fast) {
            // Never allow slow wind boxes to evict a skinned or rigidly moving caster.
            for (uint32_t bi = count; bi-- > 0;) {
                if (kinds[bi] == 2u) {
                    origins[bi] = origin;
                    kinds[bi] = kind;
                    boxes[bi] = entry;
                    return;
                }
            }
        }
    }

    void sortFastFirst() {
        const uint32_t n = std::min(count, maxShadowDirtyBoxes);
        if (n > 1) {
            std::sort(boxes.begin(), boxes.begin() + n,
                [](const ShadowCasterBoxData& a, const ShadowCasterBoxData& b) {
                    const bool af = a.maxPos.w <= 0.f;
                    const bool bf = b.maxPos.w <= 0.f;
                    if (af != bf) return af;
                    return a.maxPos.w > b.maxPos.w;
                });
        }
    }
};
} // namespace tatara
