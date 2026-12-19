#pragma once
#include <tatara/scene.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace tatara {
struct WindPlacement {
    glm::mat4 toWorld;
    glm::mat4 invLinear;
    glm::vec4 anchorFade;
    glm::uvec4 layout;
};
static_assert(sizeof(WindPlacement) == 160);

struct WindTemplate {
    uint32_t staticCrownMesh{};
    uint32_t firstSlot{};
    uint32_t slotCount{};
    uint32_t triCount{};
    float maxWeight{};
    bool isCloth{};
};

struct WindCandidate {
    uint32_t templateIndex{};
    glm::mat4 toWorld{1};
    glm::mat4 invLinear{1};
    glm::vec3 worldCenter{};
    int32_t slot = -1;
};

struct WindSlot {
    uint32_t templateIndex{};
    uint32_t dynMeshIndex{};
    uint32_t vertexCount{};
    uint32_t restBase{};
    uint32_t outputBase{};
    uint32_t prevBase{};
    int32_t candidate = -1;
    float lastFade = 0.f;
    float fadeStep = 0.f;
};

// Bounded per-template moving wind slot pool. Candidates are tied to Scene::objects
// by Object::windTag rather than vector index so games can reorder or erase objects
// safely without corrupting unrelated meshes or writing out of bounds.
struct WindPool {
    std::vector<WindTemplate> templates;
    std::vector<WindCandidate> candidates;
    std::vector<WindSlot> slots;
    std::vector<uint8_t> slotActive;
    std::vector<WindPlacement> placementsCpu;
    uint32_t maxActiveRanges{}, maxActiveTris{};
    glm::vec3 focusCurrent{0.f};
    bool focusInitialized = false;

    void clear() {
        templates.clear();
        candidates.clear();
        slots.clear();
        slotActive.clear();
        placementsCpu.clear();
        maxActiveRanges = maxActiveTris = 0;
        focusCurrent = glm::vec3(0.f);
        focusInitialized = false;
    }

    // Ease the wind focus smoothly toward target so a camera-mode switch (e.g. F2
    // jumping ~3.5 m from feet to eye) never pops fade-band trees in a single frame,
    // while keeping pace with fast flight (up to 14 m/s).
    glm::vec3 stepFocus(glm::vec3 target, float dt) {
        if (!focusInitialized || dt <= 0.f || !std::isfinite(dt)) {
            focusCurrent = target;
            focusInitialized = true;
            return focusCurrent;
        }
        const float stepDt = std::clamp(dt, 0.f, 0.05f);
        const glm::vec3 delta = target - focusCurrent;
        const float dist = glm::length(delta);
        if (dist <= 1e-5f) return focusCurrent;
        const float frac = 1.f - std::exp(-2.5f * stepDt);
        const float move = std::min(dist * frac, 14.f * stepDt);
        focusCurrent += delta * (move / dist);
        return focusCurrent;
    }

    uint32_t resolvedMesh(const Object& object) const {
        if (object.windTag < candidates.size()) {
            const auto& cand = candidates[object.windTag];
            const auto& tmpl = templates[cand.templateIndex];
            if (object.mesh == tmpl.staticCrownMesh && cand.slot >= 0) {
                return slots[static_cast<size_t>(cand.slot)].dynMeshIndex;
            }
        }
        return object.mesh;
    }

    // Updates slot assignments around focus without mutating scene.objects.
    // Pass dt > 0 to ease the focus smoothly across sudden focus jumps (e.g. F2).
    // Returns true when placementsCpu changed and should be uploaded to the GPU.
    bool update(const Scene& scene, glm::vec3 targetFocus, float dt = 0.f) {
        if (slots.empty()) return false;
        const glm::vec3 focus = stepFocus(targetFocus, dt);
        std::fill(slotActive.begin(), slotActive.end(), 0u);
        const size_t candCount = candidates.size();
        std::vector<uint8_t> candAlive(candCount, 0u);
        for (const auto& obj : scene.objects) {
            if (obj.windTag < candCount &&
                obj.mesh == templates[candidates[obj.windTag].templateIndex].staticCrownMesh) {
                candAlive[obj.windTag] = 1u;
            }
        }

        std::vector<float> candDist(candCount, 0.f);
        std::vector<float> desiredFade(candCount, 0.f);
        std::vector<uint32_t> order;
        order.reserve(candCount);

        const float rMax = (scene.wind.fadeEnd > scene.wind.fadeStart)
                         ? std::min(scene.wind.activeRadius, scene.wind.fadeEnd)
                         : scene.wind.activeRadius;
        const float fadeStart = std::min(scene.wind.fadeStart, rMax * 0.99f);
        if (scene.wind.strength > 0.f && rMax > 0.f) {
            for (size_t ci = 0; ci < candCount; ++ci) {
                if (!candAlive[ci]) continue;
                const auto& c = candidates[ci];
                const float r = glm::length(glm::vec2(c.worldCenter.x - focus.x, c.worldCenter.z - focus.z));
                candDist[ci] = r;
                if (r < rMax) order.push_back(static_cast<uint32_t>(ci));
            }
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                const bool ca = templates[candidates[a].templateIndex].isCloth;
                const bool cb = templates[candidates[b].templateIndex].isCloth;
                if (ca != cb) return ca;
                if (candDist[a] != candDist[b]) return candDist[a] < candDist[b];
                return candidates[a].templateIndex < candidates[b].templateIndex;
            });

            // Respect the global per-frame range/triangle budget by shrinking rCut smoothly
            // if a dense cluster ever exceeds the budget, so boundary trees fade to zero without pop.
            float rCut = rMax;
            uint32_t usedRanges = 0, usedTris = 0;
            float lastTreeR = -1.f;
            for (uint32_t ci : order) {
                const auto& tmpl = templates[candidates[ci].templateIndex];
                if (tmpl.isCloth) {
                    ++usedRanges;
                    usedTris += tmpl.triCount;
                    continue;
                }
                const bool samePlacement = lastTreeR >= 0.f && std::abs(candDist[ci] - lastTreeR) < 1e-3f;
                if (!samePlacement &&
                    ((maxActiveRanges > 0u && usedRanges + 1u > maxActiveRanges) ||
                     (maxActiveTris > 0u && usedTris + tmpl.triCount > maxActiveTris))) {
                    rCut = std::max(1.f, candDist[ci]);
                    break;
                }
                ++usedRanges;
                usedTris += tmpl.triCount;
                lastTreeR = candDist[ci];
            }

            // Enforce each template's bounded slot count with its own smooth fade cutoff.
            std::vector<float> tmplCut(templates.size(), rCut);
            std::vector<uint32_t> tmplSeen(templates.size(), 0u);
            for (uint32_t ci : order) {
                const uint32_t ti = candidates[ci].templateIndex;
                const auto& tmpl = templates[ti];
                if (tmpl.isCloth) continue;
                if (candDist[ci] >= rCut) continue;
                if (tmplSeen[ti] >= tmpl.slotCount) {
                    if (tmplSeen[ti] == tmpl.slotCount) tmplCut[ti] = std::max(1.f, candDist[ci]);
                    ++tmplSeen[ti];
                    continue;
                }
                ++tmplSeen[ti];
            }

            for (uint32_t ci : order) {
                const uint32_t ti = candidates[ci].templateIndex;
                const auto& tmpl = templates[ti];
                const float cEnd = tmpl.isCloth ? rMax : tmplCut[ti];
                const float r = candDist[ci];
                if (r >= cEnd) continue;
                const float cStart = (cEnd < rMax) ? std::min(fadeStart, cEnd * 0.80f) : fadeStart;
                float fade = (cEnd > cStart) ? (1.f - glm::smoothstep(cStart, cEnd, r)) : 1.f;
                if (tmpl.isCloth) fade = (cEnd > cStart) ? std::max(fade, r < fadeStart ? 1.f : fade) : 1.f;
                if (fade > 1e-4f) desiredFade[ci] = fade;
            }
        }

        bool anyWrite = false;
        // Step A: settle leaving live slots to exact rest for one frame before releasing.
        // Erased placements release immediately without touching any scene object.
        for (size_t si = 0; si < slots.size(); ++si) {
            auto& slot = slots[si];
            slot.fadeStep = 0.f;
            if (slot.candidate < 0) continue;
            const uint32_t ci = static_cast<uint32_t>(slot.candidate);
            if (!candAlive[ci]) {
                candidates[ci].slot = -1;
                slot.candidate = -1;
                slot.lastFade = 0.f;
                continue;
            }
            if (desiredFade[ci] > 0.f) continue;
            if (slot.lastFade > 0.f) {
                placementsCpu[si].anchorFade.w = 0.f;
                placementsCpu[si].layout.w = slot.prevBase;
                slotActive[si] = 1u;
                slot.fadeStep = slot.lastFade;
                slot.lastFade = 0.f;
                anyWrite = true;
            } else {
                candidates[ci].slot = -1;
                slot.candidate = -1;
            }
        }

        // Step B: update continuing active slots in place.
        for (size_t si = 0; si < slots.size(); ++si) {
            auto& slot = slots[si];
            if (slot.candidate < 0) continue;
            const uint32_t ci = static_cast<uint32_t>(slot.candidate);
            const float fade = desiredFade[ci];
            if (fade <= 0.f) continue;
            placementsCpu[si].anchorFade.w = fade;
            placementsCpu[si].layout.w = slot.prevBase;
            slotActive[si] = 1u;
            slot.fadeStep = std::abs(fade - slot.lastFade);
            slot.lastFade = fade;
            anyWrite = true;
        }

        // Step C: bind entering candidates (nearest first) into free template slots, resetting previousPositions.
        for (uint32_t ci : order) {
            const float fade = desiredFade[ci];
            if (fade <= 0.f) continue;
            auto& cand = candidates[ci];
            if (cand.slot >= 0) continue;
            const auto& tmpl = templates[cand.templateIndex];
            int32_t chosen = -1;
            for (uint32_t s = tmpl.firstSlot; s < tmpl.firstSlot + tmpl.slotCount; ++s) {
                if (slots[s].candidate < 0) {
                    chosen = static_cast<int32_t>(s);
                    break;
                }
            }
            if (chosen < 0) {
                // Rapid focus jump: steal a leaving/settling slot first, else a strictly farther owner.
                float bestScore = -1.f;
                for (uint32_t s = tmpl.firstSlot; s < tmpl.firstSlot + tmpl.slotCount; ++s) {
                    const int32_t owner = slots[s].candidate;
                    if (owner < 0) continue;
                    const bool leaving = desiredFade[static_cast<size_t>(owner)] <= 0.f;
                    const float dOwner = candDist[static_cast<size_t>(owner)];
                    if (!leaving && dOwner <= candDist[ci] + 0.5f) continue;
                    const float score = (leaving ? 1e6f : 0.f) + dOwner;
                    if (score > bestScore) {
                        bestScore = score;
                        chosen = static_cast<int32_t>(s);
                    }
                }
                if (chosen >= 0) {
                    auto& oldSlot = slots[static_cast<size_t>(chosen)];
                    candidates[static_cast<size_t>(oldSlot.candidate)].slot = -1;
                    oldSlot.candidate = -1;
                }
            }
            if (chosen < 0) continue;
            const size_t si = static_cast<size_t>(chosen);
            auto& slot = slots[si];
            slot.candidate = static_cast<int32_t>(ci);
            cand.slot = chosen;
            placementsCpu[si] = {
                cand.toWorld, cand.invLinear, glm::vec4(cand.worldCenter, fade),
                {slot.vertexCount, slot.restBase, slot.outputBase, slot.prevBase | 0x80000000u}
            };
            slotActive[si] = 1u;
            slot.fadeStep = fade;
            slot.lastFade = fade;
            anyWrite = true;
        }
        return anyWrite;
    }
};
} // namespace tatara
