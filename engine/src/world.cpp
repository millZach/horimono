#include "world.hpp"
#include <tatara/controls.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>

namespace tatara {
static_assert(sizeof(Vertex) == 64 && offsetof(Vertex, tangent) == 32);
static_assert(sizeof(Material) == 96 && offsetof(Material, albedoMap) == 32 &&
              offsetof(Material, emission) == 48 && offsetof(Material, flags) == 80);
static_assert(sizeof(ObjectData) == 144);

struct SkinVertex {
    Vertex rest;
    glm::vec4 weights;
    uint32_t joints, firstJoint, outputVertex, padding{};
};
static_assert(sizeof(SkinVertex) == 96);

struct WindRest {
    glm::vec3 position;
    uint32_t packed;
};
static_assert(sizeof(WindRest) == 16);

namespace {
struct WindBinding {
    uint32_t restBase{};
    uint32_t slotIndex{};
    bool isCloth{};
};

float wrapUnit(float v) {
    float f = v - std::floor(v);
    return f < 0.f ? f + 1.f : f;
}

uint32_t packWindRest(float weight, float phi, bool isCloth, bool hasFlutter) {
    const uint32_t wq = static_cast<uint32_t>(std::clamp<long>(std::lround(weight * 32767.f), 0, 32767));
    const uint32_t pq = static_cast<uint32_t>(std::clamp<long>(std::lround(wrapUnit(phi) * 32767.f), 0, 32767));
    return wq | (pq << 15u) | (isCloth ? 0x40000000u : 0u) | (hasFlutter ? 0x80000000u : 0u);
}
} // namespace

World::~World() {
    vkDestroySampler(gpu_.device, sampler, nullptr);
}

void World::load(Scene& scene) {
    uploadTextures(scene);
    scene.texturePixels = std::vector<uint32_t>{};

    // Prepare deterministic wind deformation for rigid foliage and cloth using a
    // bounded per-template moving slot pool that follows the focus point without pop.
    // Static trunks and rest-pose crowns share immutable static BLASes while active
    // dynamic slots receive private posed vertex slices, previous-position slices
    // and updatable BLASes sharing one compact 16-byte immutable rest copy per template.
    std::vector<WindRest> windRestCpu;
    windPlacementsCpu.clear();
    windTemplates.clear();
    windCandidates.clear();
    windSlots.clear();
    windSlotActive.clear();
    windDispatchCounts.clear();
    std::map<size_t, WindBinding> windBindings;
    const float windStrength = scene.wind.strength;
    const float windActiveRadius = scene.wind.activeRadius;
    const float windFadeStart = scene.wind.fadeStart;
    const float windFadeEnd = scene.wind.fadeEnd;
    const float windEffectiveRadius =
        (windFadeEnd > windFadeStart) ? std::min(windActiveRadius, windFadeEnd) : windActiveRadius;
    const glm::vec3 initFocus = scene.wind.hasFocus ? scene.wind.focus : scene.wind.origin;

    if (windStrength > 0.f && !scene.meshes.empty()) {
        const size_t origMeshes = scene.meshes.size();
        const size_t origObjects = scene.objects.size();
        std::vector<std::vector<float>> weights(origMeshes);
        std::vector<std::vector<uint8_t>> kinds(origMeshes);
        std::vector<bool> meshDynamic(origMeshes, false);
        std::vector<bool> meshHasCloth(origMeshes, false);
        std::vector<glm::vec3> groupLocalCenter(origMeshes, glm::vec3(0.f));

        // 1. Precondition wind weights per source asset group (solid + masked share branch phases).
        size_t gStart = 0;
        while (gStart < origMeshes) {
            size_t gEnd = gStart + 1;
            const bool rigid = scene.meshes[gStart].influences.empty() && !scene.meshes[gStart].clear &&
                               scene.meshes[gStart].emitters.empty();
            if (rigid) {
                while (gEnd < origMeshes && scene.meshes[gEnd].objectCount == 0 &&
                       scene.meshes[gEnd].influences.empty() && !scene.meshes[gEnd].clear &&
                       scene.meshes[gEnd].emitters.empty()) {
                    ++gEnd;
                }
            }
            if (rigid) {
                float maxB0 = 0.f;
                bool hasTree = false;
                for (size_t m = gStart; m < gEnd; ++m) {
                    const auto& mesh = scene.meshes[m];
                    weights[m].assign(mesh.vertices.size(), 0.f);
                    kinds[m].assign(mesh.vertices.size(), 0u);
                    for (size_t vi = 0; vi < mesh.vertices.size(); ++vi) {
                        const auto& v = mesh.vertices[vi];
                        const uint32_t mflags = scene.materials[v.material].flags;
                        if (mflags & MaterialFlag::windCloth) {
                            const float b0 = std::clamp(v.wind.x, 0.f, 1.f);
                            weights[m][vi] = b0;
                            kinds[m][vi] = 2u;
                            maxB0 = std::max(maxB0, b0);
                            if (b0 > 0.f) meshHasCloth[m] = true;
                        } else if (mflags & MaterialFlag::windTree) {
                            const float t = std::clamp((v.wind.x - 0.15f) / 0.85f, 0.f, 1.f);
                            const float b0 = t * t;
                            weights[m][vi] = b0;
                            kinds[m][vi] = 1u;
                            hasTree = true;
                            maxB0 = std::max(maxB0, b0);
                        }
                    }
                }
                if (maxB0 > 0.005f) {
                    if (hasTree) {
                        struct TreeRef { size_t mesh, vert; glm::vec3 pos; float b0; };
                        std::map<int, std::vector<TreeRef>> buckets;
                        for (size_t m = gStart; m < gEnd; ++m) {
                            const auto& mesh = scene.meshes[m];
                            for (size_t vi = 0; vi < mesh.vertices.size(); ++vi) {
                                if (kinds[m][vi] != 1u) continue;
                                const int key = static_cast<int>(std::lround(wrapUnit(mesh.vertices[vi].wind.y) * 1024.f)) & 1023;
                                buckets[key].push_back({m, vi, mesh.vertices[vi].position, weights[m][vi]});
                            }
                        }
                        for (auto& [key, list] : buckets) {
                            std::ranges::sort(list, {}, &TreeRef::b0);
                            for (size_t i = 0; i < list.size(); ++i) {
                                float b = list[i].b0;
                                if (b <= 0.f) continue;
                                for (size_t j = 0; j < list.size() && list[j].b0 < b; ++j) {
                                    const float cand = list[j].b0 + 0.40f * glm::length(list[i].pos - list[j].pos);
                                    if (cand < b) b = cand;
                                }
                                weights[list[i].mesh][list[i].vert] = b;
                            }
                        }
                    }
                    for (size_t m = gStart; m < gEnd; ++m) {
                        if (!meshHasCloth[m]) continue;
                        const auto& mesh = scene.meshes[m];
                        auto& w = weights[m];
                        const auto& k = kinds[m];
                        for (int iter = 0; iter < 24; ++iter) {
                            bool changed = false;
                            for (size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
                                const uint32_t tri[3]{mesh.indices[t], mesh.indices[t + 1], mesh.indices[t + 2]};
                                for (int e = 0; e < 3; ++e) {
                                    const uint32_t u = tri[e], v = tri[(e + 1) % 3];
                                    if (k[u] != 2u || k[v] != 2u) continue;
                                    const float step = 0.65f * glm::length(mesh.vertices[u].position - mesh.vertices[v].position);
                                    if (w[v] + step < w[u]) { w[u] = w[v] + step; changed = true; }
                                    if (w[u] + step < w[v]) { w[v] = w[u] + step; changed = true; }
                                }
                            }
                            if (!changed) break;
                        }
                    }
                    glm::vec3 gbmin(1e30f), gbmax(-1e30f);
                    for (size_t m = gStart; m < gEnd; ++m) {
                        const auto& mesh = scene.meshes[m];
                        for (size_t vi = 0; vi < weights[m].size(); ++vi) {
                            if (weights[m][vi] > 0.001f) {
                                meshDynamic[m] = true;
                                gbmin = glm::min(gbmin, mesh.vertices[vi].position);
                                gbmax = glm::max(gbmax, mesh.vertices[vi].position);
                            }
                        }
                    }
                    if (gbmin.x <= gbmax.x) {
                        const glm::vec3 gc = 0.5f * (gbmin + gbmax);
                        for (size_t m = gStart; m < gEnd; ++m) groupLocalCenter[m] = gc;
                    }
                }
            }
            gStart = gEnd;
        }

        // 2. Build shared static trunks, immutable rest-pose crowns, and bounded per-template
        //    dynamic slot pools so any tree entering the focus radius can animate smoothly.
        uint32_t windSlotTotal = 0, windDynTriangles = 0, windStaticSplitTriangles = 0;
        uint32_t initNearRanges = 0, initNearTris = 0;
        for (size_t m = 0; m < origMeshes; ++m) {
            if (!meshDynamic[m]) continue;
            const auto& src = scene.meshes[m];
            const auto& w = weights[m];
            const auto& k = kinds[m];
            const glm::vec3 localCenter = groupLocalCenter[m];
            struct CandidateObj { size_t objIdx; glm::vec3 worldCenter; glm::mat4 invLinear; };
            std::vector<CandidateObj> candidates;
            for (size_t oi = 0; oi < origObjects; ++oi) {
                if (scene.objects[oi].mesh != m) continue;
                const auto& xf = scene.objects[oi].transform;
                const float det = glm::determinant(glm::mat3(xf));
                if (!std::isfinite(det) || std::abs(det) <= 1e-12f) continue;
                const glm::vec3 wc = glm::vec3(xf * glm::vec4(localCenter, 1.f));
                if (!std::isfinite(wc.x + wc.y + wc.z)) continue;
                candidates.push_back({oi, wc, glm::mat4(glm::inverse(glm::mat3(xf)))});
            }
            if (candidates.empty()) continue;

            // Partition triangles: static (all 3 corners pinned) vs dynamic (any corner moves).
            std::vector<uint32_t> staticMap(src.vertices.size(), UINT32_MAX);
            std::vector<uint32_t> dynMap(src.vertices.size(), UINT32_MAX);
            Mesh staticMesh;
            staticMesh.masked = src.masked;
            staticMesh.objectCount = 0;
            std::vector<Vertex> dynVerts;
            std::vector<WindRest> dynRest;
            std::vector<uint32_t> dynIndices;
            float maxWeight = 0.f;
            for (size_t t = 0; t + 2 < src.indices.size(); t += 3) {
                const uint32_t i0 = src.indices[t], i1 = src.indices[t + 1], i2 = src.indices[t + 2];
                const bool moving = w[i0] > 0.f || w[i1] > 0.f || w[i2] > 0.f;
                if (moving) {
                    for (uint32_t idx : {i0, i1, i2}) {
                        if (dynMap[idx] == UINT32_MAX) {
                            dynMap[idx] = static_cast<uint32_t>(dynVerts.size());
                            Vertex v = src.vertices[idx];
                            v.wind.x = w[idx];
                            v.wind.y = wrapUnit(v.wind.y);
                            maxWeight = std::max(maxWeight, v.wind.x);
                            dynVerts.push_back(v);
                            const bool isCloth = k[idx] == 2u;
                            const bool hasFlutter = !isCloth && src.masked && w[idx] > 0.f;
                            dynRest.push_back({v.position, packWindRest(v.wind.x, v.wind.y, isCloth, hasFlutter)});
                        }
                        dynIndices.push_back(dynMap[idx]);
                    }
                } else {
                    for (uint32_t idx : {i0, i1, i2}) {
                        if (staticMap[idx] == UINT32_MAX) {
                            staticMap[idx] = static_cast<uint32_t>(staticMesh.vertices.size());
                            staticMesh.vertices.push_back(src.vertices[idx]);
                        }
                        staticMesh.indices.push_back(staticMap[idx]);
                    }
                }
            }
            if (dynIndices.empty()) continue;
            // Skip predominantly static architectural/terrain meshes with sparse decorative weeds.
            if (!src.masked && !meshHasCloth[m] && staticMesh.indices.size() > 6 * dynIndices.size()) continue;

            // Size this template's bounded slot pool from the denser of the initial focus
            // neighbourhood and local cluster density around its placements (capped per template).
            size_t initNear = 0;
            for (const auto& c : candidates) {
                const float r = glm::length(glm::vec2(c.worldCenter.x - initFocus.x, c.worldCenter.z - initFocus.z));
                if (r < windEffectiveRadius) ++initNear;
            }
            size_t maxCluster = 1;
            if (!meshHasCloth[m]) {
                for (const auto& a : candidates) {
                    size_t cnt = 0;
                    for (const auto& b : candidates) {
                        const float r = glm::length(glm::vec2(b.worldCenter.x - a.worldCenter.x,
                                                              b.worldCenter.z - a.worldCenter.z));
                        if (r < windEffectiveRadius) ++cnt;
                    }
                    maxCluster = std::max(maxCluster, cnt);
                }
            }
            const uint32_t triCount = static_cast<uint32_t>(dynIndices.size() / 3);
            initNearRanges += static_cast<uint32_t>(initNear);
            initNearTris += static_cast<uint32_t>(initNear) * triCount;
            const size_t slotCount = meshHasCloth[m]
                ? candidates.size()
                : std::min(candidates.size(), std::max(initNear, std::min<size_t>(maxCluster, 16u)));
            if (slotCount == 0) continue;

            const bool srcMasked = src.masked;
            const uint32_t srcObjectCount = src.objectCount;
            const uint32_t restBase = static_cast<uint32_t>(windRestCpu.size());
            windRestCpu.insert(windRestCpu.end(), dynRest.begin(), dynRest.end());

            uint32_t staticMeshIdx = UINT32_MAX;
            if (!staticMesh.indices.empty()) {
                staticMeshIdx = static_cast<uint32_t>(scene.meshes.size());
                scene.meshes.push_back(std::move(staticMesh));
                windStaticSplitTriangles += static_cast<uint32_t>(scene.meshes[staticMeshIdx].indices.size() / 3);
            }

            // Reuse mesh slot m as the shared immutable rest-pose crown for inactive placements.
            Mesh staticCrown;
            staticCrown.vertices = dynVerts;
            staticCrown.indices = dynIndices;
            staticCrown.masked = srcMasked;
            staticCrown.objectCount = srcObjectCount;
            scene.meshes[m] = std::move(staticCrown);
            const uint32_t staticCrownIdx = static_cast<uint32_t>(m);

            const uint32_t tmplIdx = static_cast<uint32_t>(windTemplates.size());
            const uint32_t firstSlot = static_cast<uint32_t>(windSlots.size());
            windTemplates.push_back({staticCrownIdx, restBase, firstSlot, static_cast<uint32_t>(slotCount),
                                     triCount, maxWeight, meshHasCloth[m]});

            for (size_t si = 0; si < slotCount; ++si) {
                const uint32_t slotIdx = static_cast<uint32_t>(windSlots.size());
                Mesh dyn;
                dyn.vertices = dynVerts;
                dyn.indices = dynIndices;
                dyn.masked = srcMasked;
                dyn.objectCount = srcObjectCount;
                const size_t dynMeshIdx = scene.meshes.size();
                scene.meshes.push_back(std::move(dyn));
                windPlacementsCpu.push_back({glm::mat4(1.f), glm::mat4(1.f), glm::vec4(0.f), {}});
                windSlots.push_back({tmplIdx, static_cast<uint32_t>(dynMeshIdx),
                                     static_cast<uint32_t>(dynVerts.size()), restBase, 0u, 0u, -1, 0.f, true});
                windBindings[dynMeshIdx] = {restBase, slotIdx, meshHasCloth[m]};
                windDynTriangles += triCount;
                ++windSlotTotal;
            }

            for (const auto& c : candidates) {
                const auto origObj = scene.objects[c.objIdx];
                scene.objects[c.objIdx].mesh = staticCrownIdx;
                windCandidates.push_back({static_cast<uint32_t>(c.objIdx), tmplIdx,
                                          origObj.transform, c.invLinear, c.worldCenter, -1});
                if (staticMeshIdx != UINT32_MAX)
                    scene.objects.push_back({staticMeshIdx, origObj.transform, origObj.previous});
            }
        }
        windMaxActiveRanges = std::max<uint32_t>(initNearRanges, 96u);
        windMaxActiveTris = std::max<uint32_t>(initNearTris, 280000u);
        if (windSlotTotal) {
            std::cout << "Wind: " << windSlotTotal << " dynamic slots (" << windCandidates.size()
                      << " candidates across " << windTemplates.size() << " templates), "
                      << windDynTriangles << " pool triangles, " << windRestCpu.size()
                      << " unique rest vertices, " << windStaticSplitTriangles
                      << " static trunk triangles split\n";
        }
    }

    uint32_t pointCount = 0, indexCount = 0;
    uint32_t totalSkinVerts = 0;
    for (const auto& mesh : scene.meshes)
        if (!mesh.influences.empty()) totalSkinVerts += static_cast<uint32_t>(mesh.vertices.size());
    std::vector<SkinVertex> skin;
    uint32_t windVertTotal = 0;
    for (const auto& mat : scene.materials) {
        const uint32_t kind = mat.flags & MaterialFlag::kindMask;
        if (kind == SurfaceKind::skinFine || kind == SurfaceKind::skin || kind == SurfaceKind::eyeGlobe)
            hasSkin = true;
        if (kind == SurfaceKind::hair || kind == SurfaceKind::hairShort)
            hasHair = true;
    }
    for (size_t mi = 0; mi < scene.meshes.size(); ++mi) {
        const auto& mesh = scene.meshes[mi];
        MeshRange part;
        part.firstIndex = indexCount;
        part.masked = mesh.masked;
        part.clear = mesh.clear;
        if (mesh.clear) {
            hasClear = true;
            // Group clear-layer vertices by their primary joint (or rigid UINT32_MAX)
            // so the renderer computes a tight conservative screen scissor each frame.
            std::map<uint32_t, std::pair<glm::vec3, glm::vec3>> boxes;
            for (size_t i = 0; i < mesh.vertices.size(); ++i) {
                const uint32_t j = mesh.influences.empty()
                                 ? UINT32_MAX
                                 : (mesh.firstJoint + (mesh.influences[i].joints & 255u));
                const auto p = mesh.vertices[i].position;
                auto [it, added] = boxes.emplace(j, std::pair{p, p});
                if (!added) {
                    it->second.first = glm::min(it->second.first, p);
                    it->second.second = glm::max(it->second.second, p);
                }
            }
            for (const auto& [joint, box] : boxes) {
                const glm::vec3 center = 0.5f * (box.first + box.second);
                const float radius = 0.5f * glm::length(box.second - box.first) + 0.015f;
                part.clearBounds.push_back({joint, center, radius});
            }
        }
        part.firstVertex = pointCount;
        part.indexCount = static_cast<uint32_t>(mesh.indices.size());
        part.vertexCount = static_cast<uint32_t>(mesh.vertices.size());
        glm::vec3 lo(std::numeric_limits<float>::infinity()), hi(-std::numeric_limits<float>::infinity());
        for (const auto& v : mesh.vertices) {
            if (std::isfinite(v.position.x) && std::isfinite(v.position.y) && std::isfinite(v.position.z)) {
                lo = glm::min(lo, v.position);
                hi = glm::max(hi, v.position);
            }
            const uint32_t vkind = scene.materials[v.material].flags & MaterialFlag::kindMask;
            if (vkind == SurfaceKind::skinFine || vkind == SurfaceKind::skin || vkind == SurfaceKind::eyeGlobe)
                part.hasSkin = true;
        }
        if (std::isfinite(lo.x)) {
            part.minBounds = lo;
            part.maxBounds = hi;
        }
        if (!mesh.influences.empty()) {
            if (mesh.influences.size() != mesh.vertices.size() || scene.joints.empty())
                throw std::logic_error("Incomplete vertex skin");
            part.skinned = true;
            part.staticBefore = part.firstVertex - static_cast<uint32_t>(skin.size());
            for (uint32_t i = 0; i < part.vertexCount; ++i) {
                const auto& influence = mesh.influences[i];
                skin.push_back({mesh.vertices[i], influence.weights, influence.joints, mesh.firstJoint,
                                part.firstVertex + i});
            }
        } else if (auto it = windBindings.find(mi); it != windBindings.end()) {
            part.wind = true;
            const uint32_t prevBase = totalSkinVerts + windVertTotal;
            if (part.firstVertex < prevBase)
                throw std::logic_error("Wind dynamic slice precedes previous-position base");
            part.staticBefore = part.firstVertex - prevBase;
            const auto& wb = it->second;
            part.windSlot = static_cast<int32_t>(wb.slotIndex);
            part.windFade = 0.f;
            part.windCloth = wb.isCloth;
            auto& slot = windSlots[wb.slotIndex];
            slot.outputBase = part.firstVertex;
            slot.prevBase = prevBase;
            windPlacementsCpu[wb.slotIndex].layout = {part.vertexCount, wb.restBase, part.firstVertex, prevBase};
            windVertTotal += part.vertexCount;
        }
        ranges.push_back(part);
        pointCount += part.vertexCount;
        indexCount += part.indexCount;
    }

    if (!skin.empty()) {
        skinCount = static_cast<uint32_t>(skin.size());
        bindPose.upload(gpu_, std::as_bytes(std::span(skin)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        palette.create(gpu_, scene.joints.size() * sizeof(glm::mat4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::upload);
    }
    if (windVertTotal > 0) {
        windCount = windVertTotal;
        windDispatchCounts.reserve(windPlacementsCpu.size());
        for (const auto& p : windPlacementsCpu) windDispatchCounts.push_back(p.layout.x);
        windSlotActive.assign(windSlots.size(), 0u);
        windRest.upload(gpu_, std::as_bytes(std::span(windRestCpu)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        windPlacements.create(gpu_, windPlacementsCpu.size() * sizeof(WindPlacement),
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::upload);
        windPlacements.write(windPlacementsCpu.data(), windPlacementsCpu.size() * sizeof(WindPlacement));
    }
    if (skinCount + windCount > 0) {
        previousPositions.create(gpu_, static_cast<size_t>(skinCount + windCount) * sizeof(glm::vec4),
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }

    // Upload each mesh once, however many placements refer to it.
    Buffer points, elements;
    points.create(gpu_, pointCount * sizeof(Vertex), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
    elements.create(gpu_, indexCount * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
    for (size_t i = 0; i < ranges.size(); ++i) {
        auto& mesh = scene.meshes[i];
        auto& part = ranges[i];
        if (part.vertexCount && part.indexCount) {
            for (auto& index : mesh.indices) index += part.firstVertex;
            points.write(mesh.vertices.data(), part.vertexCount * sizeof(Vertex), part.firstVertex * sizeof(Vertex));
            elements.write(mesh.indices.data(), part.indexCount * sizeof(uint32_t), part.firstIndex * sizeof(uint32_t));
        }
        mesh.vertices = std::vector<Vertex>{};
        mesh.indices = std::vector<uint32_t>{};
        mesh.influences = std::vector<Influences>{};
    }
    const VkBufferUsageFlags geometry = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    vertices.upload(gpu_, points, geometry);
    indices.upload(gpu_, elements, geometry | VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    materials.create(gpu_, sizeof(Material) * scene.materials.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::upload);
    if (scene.sky.empty()) {
        const glm::vec4 tint{1};
        auto bytes = std::as_bytes(std::span(&tint, 1));
        scene.sky.assign(bytes.begin(), bytes.end());
    }
    if (scene.sky.size() > gpu_.properties.limits.maxUniformBufferRange)
        throw std::logic_error("Invalid sky parameter size");
    sky.upload(gpu_, scene.sky, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
}

void World::updateWind(Scene& scene, glm::vec3 focus) {
    if (windSlots.empty()) return;
    std::fill(windSlotActive.begin(), windSlotActive.end(), 0u);
    const size_t candCount = windCandidates.size();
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
            const auto& c = windCandidates[ci];
            const float r = glm::length(glm::vec2(c.worldCenter.x - focus.x, c.worldCenter.z - focus.z));
            candDist[ci] = r;
            if (r < rMax) order.push_back(static_cast<uint32_t>(ci));
        }
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            const bool ca = windTemplates[windCandidates[a].templateIndex].isCloth;
            const bool cb = windTemplates[windCandidates[b].templateIndex].isCloth;
            if (ca != cb) return ca;
            if (candDist[a] != candDist[b]) return candDist[a] < candDist[b];
            return windCandidates[a].templateIndex < windCandidates[b].templateIndex;
        });

        // Respect the global per-frame range/triangle budget by shrinking rCut smoothly
        // if a dense cluster ever exceeds the budget, so boundary trees fade to zero without pop.
        float rCut = rMax;
        uint32_t usedRanges = 0, usedTris = 0;
        float lastTreeR = -1.f;
        for (uint32_t ci : order) {
            const auto& tmpl = windTemplates[windCandidates[ci].templateIndex];
            if (tmpl.isCloth) {
                ++usedRanges;
                usedTris += tmpl.triCount;
                continue;
            }
            const bool samePlacement = lastTreeR >= 0.f && std::abs(candDist[ci] - lastTreeR) < 1e-3f;
            if (!samePlacement &&
                (usedRanges + 1u > windMaxActiveRanges || usedTris + tmpl.triCount > windMaxActiveTris)) {
                rCut = std::max(1.f, candDist[ci]);
                break;
            }
            ++usedRanges;
            usedTris += tmpl.triCount;
            lastTreeR = candDist[ci];
        }

        // Enforce each template's bounded slot count with its own smooth fade cutoff.
        std::vector<float> tmplCut(windTemplates.size(), rCut);
        std::vector<uint32_t> tmplSeen(windTemplates.size(), 0u);
        for (uint32_t ci : order) {
            const uint32_t ti = windCandidates[ci].templateIndex;
            const auto& tmpl = windTemplates[ti];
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
            const uint32_t ti = windCandidates[ci].templateIndex;
            const auto& tmpl = windTemplates[ti];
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
    // Step A: settle leaving slots to exact rest for one frame before releasing back to static crown.
    for (size_t si = 0; si < windSlots.size(); ++si) {
        auto& slot = windSlots[si];
        if (slot.candidate < 0) continue;
        const uint32_t ci = static_cast<uint32_t>(slot.candidate);
        if (desiredFade[ci] > 0.f) continue;
        if (slot.lastFade > 0.f) {
            windPlacementsCpu[si].anchorFade.w = 0.f;
            windPlacementsCpu[si].layout.w = slot.prevBase;
            windSlotActive[si] = 1u;
            slot.lastFade = 0.f;
            slot.atRest = false;
            ranges[slot.dynMeshIndex].windFade = 0.f;
            anyWrite = true;
        } else {
            auto& cand = windCandidates[ci];
            const auto& tmpl = windTemplates[cand.templateIndex];
            scene.objects[cand.objectIndex].mesh = tmpl.staticCrownMesh;
            cand.slot = -1;
            slot.candidate = -1;
            slot.atRest = true;
            ranges[slot.dynMeshIndex].windFade = 0.f;
        }
    }

    // Step B: update continuing active slots in place.
    for (size_t si = 0; si < windSlots.size(); ++si) {
        auto& slot = windSlots[si];
        if (slot.candidate < 0) continue;
        const uint32_t ci = static_cast<uint32_t>(slot.candidate);
        const float fade = desiredFade[ci];
        if (fade <= 0.f) continue;
        const auto& tmpl = windTemplates[slot.templateIndex];
        windPlacementsCpu[si].anchorFade.w = fade;
        windPlacementsCpu[si].layout.w = slot.prevBase;
        windSlotActive[si] = 1u;
        slot.lastFade = fade;
        slot.atRest = false;
        ranges[slot.dynMeshIndex].windFade = fade * tmpl.maxWeight;
        anyWrite = true;
    }

    // Step C: bind entering candidates (nearest first) into free template slots, resetting previousPositions.
    for (uint32_t ci : order) {
        const float fade = desiredFade[ci];
        if (fade <= 0.f) continue;
        auto& cand = windCandidates[ci];
        if (cand.slot >= 0) continue;
        const auto& tmpl = windTemplates[cand.templateIndex];
        int32_t chosen = -1;
        for (uint32_t s = tmpl.firstSlot; s < tmpl.firstSlot + tmpl.slotCount; ++s) {
            if (windSlots[s].candidate < 0) {
                chosen = static_cast<int32_t>(s);
                break;
            }
        }
        if (chosen < 0) {
            // Rapid focus jump: steal a leaving/settling slot first, else a strictly farther owner.
            float bestScore = -1.f;
            for (uint32_t s = tmpl.firstSlot; s < tmpl.firstSlot + tmpl.slotCount; ++s) {
                const int32_t owner = windSlots[s].candidate;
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
                auto& oldSlot = windSlots[static_cast<size_t>(chosen)];
                auto& oldCand = windCandidates[static_cast<size_t>(oldSlot.candidate)];
                scene.objects[oldCand.objectIndex].mesh = tmpl.staticCrownMesh;
                oldCand.slot = -1;
                oldSlot.candidate = -1;
            }
        }
        if (chosen < 0) continue;
        const size_t si = static_cast<size_t>(chosen);
        auto& slot = windSlots[si];
        slot.candidate = static_cast<int32_t>(ci);
        cand.slot = chosen;
        scene.objects[cand.objectIndex].mesh = slot.dynMeshIndex;
        windPlacementsCpu[si] = {
            cand.toWorld, cand.invLinear, glm::vec4(cand.worldCenter, fade),
            {slot.vertexCount, slot.restBase, slot.outputBase, slot.prevBase | 0x80000000u}
        };
        windSlotActive[si] = 1u;
        slot.lastFade = fade;
        slot.atRest = false;
        ranges[slot.dynMeshIndex].windFade = fade * tmpl.maxWeight;
        anyWrite = true;
    }

    if (anyWrite) windPlacements.write(windPlacementsCpu.data(), windPlacementsCpu.size() * sizeof(WindPlacement));
}

uint32_t World::update(const Scene& scene) {
    if (scene.objects.size() > 0xffffffu) throw std::runtime_error("Too many acceleration structure instances");
    draws.clear();
    objects = triangles = 0;
    for (const auto& object : scene.objects) {
        const auto& part = ranges.at(object.mesh);
        const uint32_t taggedMesh = object.mesh | (part.skinned ? 0x80000000u : 0u);
        draws.push_back({object.transform, object.previous, part.firstIndex, part.indexCount, taggedMesh, part.staticBefore});
        objects += scene.meshes[object.mesh].objectCount;
        triangles += part.indexCount / 3;
    }
    uint32_t capacity = 0;
    if (!instances.handle || instances.bytes < sizeof(ObjectData) * draws.size()) {
        capacity = std::bit_ceil(std::max(1u, static_cast<uint32_t>(draws.size())));
        instances.reset();
        instances.create(gpu_, sizeof(ObjectData) * capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::upload);
        std::cout << "Scene: " << objects << " objects, " << triangles << " triangles, "
                  << scene.materials.size() << " materials, " << ranges.size() << " meshes, "
                  << draws.size() << " placements" << std::endl;
    }
    if (!draws.empty()) instances.write(draws.data(), sizeof(ObjectData) * draws.size());
    for (auto& m : scene.materials) {
        if (std::max({m.albedoMap, m.normalMap, m.surfaceMap}) >= textureCount ||
            (m.emissiveMap != noTexture && m.emissiveMap >= textureCount))
            throw std::logic_error("Material texture index out of bounds");
    }
    materials.write(scene.materials.data(), sizeof(Material) * scene.materials.size());
    if (skinCount) palette.write(scene.joints.data(), scene.joints.size() * sizeof(glm::mat4));
    return capacity;
}

void World::uploadTextures(Scene& scene) {
    if (!scene.textures.empty()) {
        textureCount = static_cast<uint32_t>(scene.textures.size());
        for (auto& texture : scene.textures) {
            auto image = std::make_unique<Image>(gpu_);
            image->uploadBlocks(texture);
            textures.push_back(std::move(image));
            compressedBytes += texture.blocks.size();
            texture.blocks = std::vector<std::byte>{};
        }
        std::cout << "Textures: " << textureCount << " BC5/BC7 images, " << compressedBytes << " bytes with mips\n";
    } else {
        const auto size = scene.textureSize;
        if (!std::has_single_bit(size)) throw std::logic_error("Textures must be power-of-two squares");
        textureCount = static_cast<uint32_t>(scene.texturePixels.size() / size / size);
        const uint32_t levels = std::bit_width(size);
        auto image = std::make_unique<Image>(gpu_);
        image->uploadRgba({size, size}, std::as_bytes(std::span(scene.texturePixels)), textureCount, levels);
        textures.push_back(std::move(image));
        std::cout << "Textures: " << textureCount << " layers of " << size << "px, " << levels << " mip levels\n";
    }

    auto info = vkInfo<VkSamplerCreateInfo>(VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO);
    info.magFilter = info.minFilter = VK_FILTER_LINEAR;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    info.maxLod = VK_LOD_CLAMP_NONE;
    info.anisotropyEnable = gpu_.anisotropy;
    info.maxAnisotropy = std::min(8.f, gpu_.properties.limits.maxSamplerAnisotropy);
    VK_CHECK(vkCreateSampler(gpu_.device, &info, nullptr, &sampler));
}
} // namespace tatara
