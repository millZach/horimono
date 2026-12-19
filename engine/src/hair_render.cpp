#include "hair_render.hpp"
#include "hair_sim.hpp"
#include "buffer.hpp"
#include "gpu.hpp"
#include "image.hpp"
#include "programs.hpp"
#include <tatara/application.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace tatara {
namespace {
constexpr uint32_t kMaxDomSize = 512u;
constexpr uint32_t kSet1BindingCount = 25u;

VkDeviceSize alignUp(VkDeviceSize v, VkDeviceSize align) {
    return (v + align - 1) & ~(align - 1);
}

bool isFiniteVec3(glm::vec3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

VkShaderModule loadHairRenderShader(Gpu& gpu, const char* entry, bool cooked) {
    auto path = executableDirectory() / "shaders" / (cooked ? "cooked" : "") / (std::string(entry) + ".spv");
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    auto len = static_cast<std::streamoff>(file.tellg());
    if (len <= 0 || len % 4 != 0) throw std::runtime_error("Missing or invalid hair shader: " + path.string());
    std::vector<uint32_t> code(static_cast<size_t>(len) / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(code.data()), len))
        throw std::runtime_error("Cannot read hair shader: " + path.string());
    auto info = vkInfo<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    info.codeSize = static_cast<size_t>(len);
    info.pCode = code.data();
    VkShaderModule mod{};
    VK_CHECK(vkCreateShaderModule(gpu.device, &info, nullptr, &mod));
    return mod;
}

void memoryBarrier(VkCommandBuffer cmd,
                   VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                   VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    auto b = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
    b.srcStageMask = srcStage;
    b.srcAccessMask = srcAccess;
    b.dstStageMask = dstStage;
    b.dstAccessMask = dstAccess;
    auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}

struct HairImage {
    Gpu* gpu{};
    VkImage image{};
    VkImageView view{};
    VmaAllocation allocation{};
    VkFormat format{};
    VkExtent2D extent{};
    VkDeviceSize allocBytes{};
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;

    HairImage() = default;
    ~HairImage() { reset(); }
    HairImage(const HairImage&) = delete;
    HairImage& operator=(const HairImage&) = delete;
    HairImage(HairImage&& o) noexcept { *this = std::move(o); }
    HairImage& operator=(HairImage&& o) noexcept {
        if (this != &o) {
            reset();
            gpu = o.gpu; image = o.image; view = o.view; allocation = o.allocation;
            format = o.format; extent = o.extent; allocBytes = o.allocBytes;
            samples = o.samples; layout = o.layout;
            o.gpu = nullptr; o.image = {}; o.view = {}; o.allocation = {};
            o.extent = {}; o.allocBytes = 0u; o.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        }
        return *this;
    }

    void reset() {
        if (gpu) {
            if (view) vkDestroyImageView(gpu->device, view, nullptr);
            if (image) vmaDestroyImage(gpu->allocator, image, allocation);
        }
        gpu = nullptr; image = {}; view = {}; allocation = {};
        extent = {}; allocBytes = 0u; layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    void create(Gpu& g, VkExtent2D size, VkFormat fmt, VkImageUsageFlags usage,
                VkSampleCountFlagBits sampleCount = VK_SAMPLE_COUNT_1_BIT) {
        reset();
        gpu = &g;
        format = fmt;
        extent = size;
        samples = sampleCount;
        layout = VK_IMAGE_LAYOUT_UNDEFINED;

        auto info = vkInfo<VkImageCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
        info.imageType = VK_IMAGE_TYPE_2D;
        info.extent = {std::max(1u, size.width), std::max(1u, size.height), 1u};
        info.format = fmt;
        info.mipLevels = 1;
        info.arrayLayers = 1;
        info.samples = sampleCount;
        info.usage = usage;
        VmaAllocationCreateInfo mem{};
        mem.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
        VmaAllocationInfo allocInfo{};
        VK_CHECK(vmaCreateImage(g.allocator, &info, &mem, &image, &allocation, &allocInfo));
        allocBytes = allocInfo.size;

        auto viewInfo = vkInfo<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
        viewInfo.image = image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = fmt;
        viewInfo.subresourceRange = {aspect(fmt), 0, 1, 0, 1};
        VK_CHECK(vkCreateImageView(g.device, &viewInfo, nullptr, &view));
    }

    void transition(VkCommandBuffer cmd, VkImageLayout newLayout,
                    VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                    VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess,
                    bool discardOld = false) {
        const VkImageLayout oldL = discardOld ? VK_IMAGE_LAYOUT_UNDEFINED : layout;
        auto b = vkInfo<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.srcStageMask = oldL == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : srcStage;
        b.srcAccessMask = oldL == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : srcAccess;
        b.dstStageMask = dstStage;
        b.dstAccessMask = dstAccess;
        b.oldLayout = oldL;
        b.newLayout = newLayout;
        b.image = image;
        b.subresourceRange = {aspect(format), 0, 1, 0, 1};
        auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cmd, &dep);
        layout = newLayout;
    }
};

struct ProxyBlas {
    Gpu* gpu{};
    VkAccelerationStructureKHR handle{};
    VkDeviceAddress address{};
    Buffer storage;
    Buffer scratch;
    VkDeviceSize alignment = 256;
    std::vector<VkAccelerationStructureGeometryKHR> geoms;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    std::vector<uint32_t> primCounts;
    VkAccelerationStructureBuildGeometryInfoKHR build{};
    bool valid = false;

    ~ProxyBlas() { reset(); }
    void reset() {
        if (gpu && handle) vkDestroyAccelerationStructureKHR(gpu->device, handle, nullptr);
        handle = {};
        address = 0;
        storage.reset();
        scratch.reset();
        geoms.clear();
        ranges.clear();
        primCounts.clear();
        valid = false;
        gpu = nullptr;
    }

    void init(Gpu& g, const HairSimGpu& sim) {
        reset();
        const uint32_t opTris = sim.proxyOpaqueIndexCount() / 3u;
        const uint32_t mkTris = sim.proxyMaskedIndexCount() / 3u;
        const uint32_t vCount = sim.proxyVertexCount();
        if (vCount == 0u || (opTris == 0u && mkTris == 0u)) return;

        gpu = &g;
        auto limits = vkInfo<VkPhysicalDeviceAccelerationStructurePropertiesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR);
        auto props = vkInfo<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
        props.pNext = &limits;
        vkGetPhysicalDeviceProperties2(g.physical, &props);
        alignment = std::max<VkDeviceSize>(1, limits.minAccelerationStructureScratchOffsetAlignment);

        auto addGeom = [&](uint32_t firstIndex, uint32_t triCount, bool opaque) {
            if (!triCount) return;
            auto geo = vkInfo<VkAccelerationStructureGeometryKHR>(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR);
            geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            geo.flags = opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR
                               : VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
            auto& tr = geo.geometry.triangles;
            tr.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            tr.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            tr.vertexData.deviceAddress = sim.proxyVertices().address();
            tr.vertexStride = sizeof(Vertex);
            tr.maxVertex = vCount - 1u;
            tr.indexType = VK_INDEX_TYPE_UINT32;
            tr.indexData.deviceAddress = sim.proxyIndices().address() + VkDeviceSize(firstIndex) * sizeof(uint32_t);
            geoms.push_back(geo);
            VkAccelerationStructureBuildRangeInfoKHR rng{};
            rng.primitiveCount = triCount;
            ranges.push_back(rng);
            primCounts.push_back(triCount);
        };
        addGeom(0u, opTris, true);
        addGeom(sim.proxyOpaqueIndexCount(), mkTris, false);

        build = vkInfo<VkAccelerationStructureBuildGeometryInfoKHR>(
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR);
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        build.geometryCount = static_cast<uint32_t>(geoms.size());
        build.pGeometries = geoms.data();

        auto sizes = vkInfo<VkAccelerationStructureBuildSizesInfoKHR>(
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
        vkGetAccelerationStructureBuildSizesKHR(g.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                &build, primCounts.data(), &sizes);

        storage.create(g, sizes.accelerationStructureSize,
                       VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                       VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        auto ci = vkInfo<VkAccelerationStructureCreateInfoKHR>(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR);
        ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        ci.buffer = storage.handle;
        ci.size = storage.bytes;
        VK_CHECK(vkCreateAccelerationStructureKHR(g.device, &ci, nullptr, &handle));
        build.dstAccelerationStructure = handle;

        const VkDeviceSize scratchNeed = std::max(sizes.buildScratchSize, sizes.updateScratchSize) + alignment;
        scratch.create(g, scratchNeed,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);

        auto ai = vkInfo<VkAccelerationStructureDeviceAddressInfoKHR>(
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR);
        ai.accelerationStructure = handle;
        address = vkGetAccelerationStructureDeviceAddressKHR(g.device, &ai);
        valid = true;
    }

    void record(VkCommandBuffer cmd, bool rebuild) {
        if (!valid) return;
        build.mode = rebuild ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR
                             : VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
        build.srcAccelerationStructure = rebuild ? VK_NULL_HANDLE : handle;
        build.scratchData.deviceAddress = alignUp(scratch.address(), alignment);
        const auto* rPtr = ranges.data();
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build, &rPtr);
        memoryBarrier(cmd,
                      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                      VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    }
};
} // namespace

// --- Pure CPU helpers ---

HairCoverageResult resolveHairCoverage(std::span<const HairCoverageSample> frontSamples,
                                       float totalTau, const glm::vec3& bulkColor) {
    HairCoverageResult out{};
    const float tau = (std::isfinite(totalTau) && totalTau > 0.0f) ? std::min(totalTau, 32.0f) : 0.0f;
    const float A = std::clamp(1.0f - std::exp(-tau), 0.0f, 1.0f);
    out.alpha = A;
    if (A <= 1e-6f) return out;

    std::array<HairCoverageSample, 4> sorted{};
    uint32_t count = 0;
    for (const auto& s : frontSamples) {
        if (count >= 4u) break;
        if (!std::isfinite(s.coverage) || !std::isfinite(s.depth) || !isFiniteVec3(s.color)) continue;
        if (s.coverage <= 0.0f) continue;
        sorted[count++] = s;
    }
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t j = i + 1; j < count; ++j) {
            if (sorted[j].depth > sorted[i].depth) std::swap(sorted[i], sorted[j]);
        }
    }

    float tFront = 1.0f;
    glm::vec3 frontPremul{0.0f};
    for (uint32_t i = 0; i < count; ++i) {
        const float a = std::clamp(sorted[i].coverage, 0.0f, 1.0f);
        const float frontUsed = 1.0f - tFront;
        const float contrib = std::min(tFront * a, std::max(0.0f, A - frontUsed));
        frontPremul += contrib * glm::max(sorted[i].color, glm::vec3(0.0f));
        tFront *= (1.0f - a);
    }

    out.frontWeight = std::min(1.0f - tFront, A);
    out.residualWeight = std::max(0.0f, A - out.frontWeight);
    const float tauFront = -std::log(std::max(1.0f - out.frontWeight, 1e-4f));
    out.tauRest = std::max(0.0f, tau - tauFront);
    const glm::vec3 safeBulk = isFiniteVec3(bulkColor) ? glm::max(bulkColor, glm::vec3(0.0f)) : glm::vec3(0.0f);
    out.premulColor = frontPremul + out.residualWeight * safeBulk;
    return out;
}

uint32_t hairDomBinIndex(float distBehindFrontMeters) {
    if (!std::isfinite(distBehindFrontMeters) || distBehindFrontMeters < 0.002f) return 0u;
    if (distBehindFrontMeters < 0.008f) return 1u;
    if (distBehindFrontMeters < 0.032f) return 2u;
    return 3u;
}

float hairDomStrandOpticalDepth(float alphaOne, uint32_t stride, bool isWisp) {
    if (!std::isfinite(alphaOne) || alphaOne <= 0.0f) return 0.0f;
    const float a = std::clamp(alphaOne, 0.0f, 0.99f);
    const float weight = isWisp ? 1.0f : static_cast<float>(std::max(1u, stride));
    return weight * (-std::log(std::max(1.0f - a, 1e-4f)));
}

float hairDomSegmentStepOpticalDepth(float diamMeters, float segPxLen, float texelSizeMeters,
                                     uint32_t stride, bool isWisp, uint32_t* outSteps) {
    if (!std::isfinite(diamMeters) || !std::isfinite(segPxLen) || !std::isfinite(texelSizeMeters) ||
        diamMeters <= 0.0f || texelSizeMeters <= 0.0f) {
        if (outSteps) *outSteps = 0u;
        return 0.0f;
    }
    const float safeLen = std::max(segPxLen, 1e-4f);
    const uint32_t steps = static_cast<uint32_t>(std::clamp(static_cast<int>(std::ceil(safeLen)), 1, 32));
    if (outSteps) *outSteps = steps;
    const float diamTexels = diamMeters / std::max(1e-5f, texelSizeMeters);
    const float effSegPx = std::max(segPxLen, diamTexels);
    const float alphaStep = std::clamp(diamTexels * (effSegPx / static_cast<float>(steps)), 0.0f, 1.0f);
    return hairDomStrandOpticalDepth(alphaStep, stride, isWisp);
}

float hairDomTransmittance(float distBehindFrontMeters, const std::array<float, 4>& binTau) {
    if (!std::isfinite(distBehindFrontMeters) || distBehindFrontMeters <= 0.0f) return 1.0f;
    auto sat = [](float v) { return std::clamp(v, 0.0f, 1.0f); };
    const float u = distBehindFrontMeters;
    const float t0 = (std::isfinite(binTau[0]) && binTau[0] > 0.0f) ? binTau[0] : 0.0f;
    const float t1 = (std::isfinite(binTau[1]) && binTau[1] > 0.0f) ? binTau[1] : 0.0f;
    const float t2 = (std::isfinite(binTau[2]) && binTau[2] > 0.0f) ? binTau[2] : 0.0f;
    const float t3 = (std::isfinite(binTau[3]) && binTau[3] > 0.0f) ? binTau[3] : 0.0f;
    const float tau = t0 * sat(u / 0.002f)
                    + t1 * sat((u - 0.002f) / 0.006f)
                    + t2 * sat((u - 0.008f) / 0.024f)
                    + t3 * sat((u - 0.032f) / 0.468f);
    return std::exp(-tau);
}

HairLodResolved resolveHairLod(const HairLodInput& in) {
    HairLodResolved out{};
    out.activeStrands = std::min(in.activeStrands, in.totalStrands);
    if (out.activeStrands > 0u && out.activeStrands < in.totalStrands) {
        out.denseWidthScale = std::min(1.8f, static_cast<float>(in.totalStrands) / static_cast<float>(out.activeStrands));
    } else {
        out.denseWidthScale = 1.0f;
    }
    if (in.domSize == 0u) out.domSize = 0u;
    else if (in.domSize <= 256u) out.domSize = 256u;
    else out.domSize = 512u;
    out.domStride = std::max(1u, in.domStride);
    return out;
}

HairLadderDecision resolveHairDistanceTier(float distanceMeters, float verticalFovDegrees,
                                           HairDistanceTier previousTier, bool hasPreviousTier) {
    const float safeDist = std::isfinite(distanceMeters) ? std::max(0.0f, distanceMeters) : 1e6f;
    const float clampedFov = std::isfinite(verticalFovDegrees)
        ? std::clamp(verticalFovDegrees, 1.0f, 170.0f) : 45.0f;
    const float tanHalf = std::tan(0.5f * glm::radians(clampedFov));
    const float refTanHalf = std::tan(0.5f * glm::radians(45.0f));
    const float effDist = safeDist * (tanHalf / refTanHalf);

    constexpr float kCloseLimit = 1.5f;
    constexpr float kFollowLimit = 8.0f;
    constexpr float kFarLimit = 12.0f;
    constexpr float kHyst = 0.05f;

    float closeBound = kCloseLimit;
    float followBound = kFollowLimit;
    float farBound = kFarLimit;
    if (hasPreviousTier) {
        const uint8_t prev = static_cast<uint8_t>(previousTier);
        closeBound = kCloseLimit * (prev <= 0u ? (1.0f + kHyst) : (1.0f - kHyst));
        followBound = kFollowLimit * (prev <= 1u ? (1.0f + kHyst) : (1.0f - kHyst));
        farBound = kFarLimit * (prev <= 2u ? (1.0f + kHyst) : (1.0f - kHyst));
    }

    HairLadderDecision out{};
    out.domStride = 8u;
    if (effDist <= closeBound) {
        out.tier = HairDistanceTier::close;
        out.activeStrandCount = 35000u;
        out.domSize = 512u;
        out.visible = true;
    } else if (effDist <= followBound) {
        out.tier = HairDistanceTier::follow;
        out.activeStrandCount = 20000u;
        out.domSize = 256u;
        out.visible = true;
    } else if (effDist <= farBound) {
        out.tier = HairDistanceTier::far;
        out.activeStrandCount = 10000u;
        out.domSize = 0u;
        out.visible = true;
    } else {
        out.tier = HairDistanceTier::cards;
        out.activeStrandCount = 0u;
        out.domSize = 0u;
        out.visible = false;
    }
    return out;
}

bool ProxyRebuildTracker::shouldRebuild(float currentSurfaceArea, uint32_t currentTopologyKey) {
    const bool areaOk = std::isfinite(currentSurfaceArea) && currentSurfaceArea > 1e-6f;
    if (!built || currentTopologyKey != topologyKey) {
        built = true;
        topologyKey = currentTopologyKey;
        baselineArea = areaOk ? currentSurfaceArea : 0.0f;
        inflatedFrames = 0u;
        return true;
    }
    if (!areaOk) return false;
    if (baselineArea <= 1e-6f) {
        baselineArea = currentSurfaceArea;
        inflatedFrames = 0u;
        return false;
    }
    if (currentSurfaceArea > 1.5f * baselineArea) {
        ++inflatedFrames;
        if (inflatedFrames >= 3u) {
            baselineArea = currentSurfaceArea;
            inflatedFrames = 0u;
            return true;
        }
    } else {
        inflatedFrames = 0u;
    }
    return false;
}

float quantizeHairDomRadius(float rawRadius, float prevQuantizedRadius) {
    constexpr float kMinRadius = 0.26f;
    constexpr float kMaxRadius = 0.85f;
    constexpr float kStep = 0.04f;
    constexpr float kShrinkHysteresis = 0.015f;
    const float clamped = std::isfinite(rawRadius) ? std::clamp(rawRadius, kMinRadius, kMaxRadius) : kMinRadius;
    auto quantizeUp = [](float r) {
        return std::clamp(std::ceil((r - 1e-4f) / kStep) * kStep, 0.28f, 0.88f);
    };
    if (!std::isfinite(prevQuantizedRadius) || prevQuantizedRadius <= 0.0f) return quantizeUp(clamped);
    if (clamped > prevQuantizedRadius) return quantizeUp(clamped);
    if (clamped < prevQuantizedRadius - (kStep + kShrinkHysteresis)) return quantizeUp(clamped);
    return prevQuantizedRadius;
}

glm::uvec4 computeHairScreenCrop(const glm::mat4& vp, const glm::mat4& headTransform,
                                 glm::vec3 localMin, glm::vec3 localMax, uint32_t width, uint32_t height) {
    if (width == 0u || height == 0u || !isFiniteVec3(localMin) || !isFiniteVec3(localMax)) return {0u, 0u, 0u, 0u};
    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    float minX = std::numeric_limits<float>::infinity();
    float minY = std::numeric_limits<float>::infinity();
    float maxX = -std::numeric_limits<float>::infinity();
    float maxY = -std::numeric_limits<float>::infinity();
    int inFront = 0;
    for (int ci = 0; ci < 8; ++ci) {
        const glm::vec3 lp{ci & 1 ? localMax.x : localMin.x,
                           ci & 2 ? localMax.y : localMin.y,
                           ci & 4 ? localMax.z : localMin.z};
        const glm::vec4 wp = headTransform * glm::vec4(lp, 1.0f);
        const glm::vec4 clip = vp * wp;
        if (!std::isfinite(clip.x) || !std::isfinite(clip.y) || !std::isfinite(clip.w)) continue;
        if (clip.w > 0.05f) {
            ++inFront;
            const float sx = (0.5f * clip.x / clip.w + 0.5f) * w;
            const float sy = (0.5f * clip.y / clip.w + 0.5f) * h;
            minX = std::min(minX, sx);
            minY = std::min(minY, sy);
            maxX = std::max(maxX, sx);
            maxY = std::max(maxY, sy);
        }
    }
    if (inFront == 0) return {0u, 0u, 0u, 0u};
    if (inFront < 8) return {0u, 0u, width, height};
    if (maxX < 0.0f || maxY < 0.0f || minX >= w || minY >= h) return {0u, 0u, 0u, 0u};

    const int pad = 24;
    const int ix0 = std::max(0, (static_cast<int>(std::floor(minX)) - pad) & ~7);
    const int iy0 = std::max(0, (static_cast<int>(std::floor(minY)) - pad) & ~7);
    const int ix1 = std::min(static_cast<int>(width), (static_cast<int>(std::ceil(maxX)) + pad + 7) & ~7);
    const int iy1 = std::min(static_cast<int>(height), (static_cast<int>(std::ceil(maxY)) + pad + 7) & ~7);
    if (ix0 >= ix1 || iy0 >= iy1) return {0u, 0u, 0u, 0u};
    return {static_cast<uint32_t>(ix0), static_cast<uint32_t>(iy0),
            static_cast<uint32_t>(ix1 - ix0), static_cast<uint32_t>(iy1 - iy0)};
}

// --- HairRenderer::Impl ---

struct HairRenderer::Impl {
    Gpu& gpu;
    Programs& programs;
    HairSimGpu& sim;
    bool cookedShaders = false;
    glm::vec3 restLocalMin{};
    glm::vec3 restLocalMax{};
    glm::vec3 liveLocalMin{};
    glm::vec3 liveLocalMax{};

    HairFrameConfig cfg{};
    FrameView view{};
    std::function<void(VkCommandBuffer)> preDisplayHook;

    const Buffer* renderPosBuf[2]{};
    Buffer paramsBuf;
    Buffer domFrontBuf;
    Buffer domBinsBuf;
    Buffer proxyBoundsBuf;
    Buffer proxyBoundsReadback;
    bool proxyBoundsValid = false;
    float lastMeasuredSurfaceArea = 0.0f;

    ProxyBlas proxyBlas;
    ProxyRebuildTracker rebuildTracker{};
    uint32_t topologyKey = 0u;
    uint32_t rebuildCount = 0u;
    uint32_t refitCount = 0u;
    VkAccelerationStructureInstanceKHR proxyInst{};
    bool proxyInstActive = false;

    VkExtent2D renderSize{};
    VkExtent2D prevRenderSize{};
    VkExtent2D cropAlloc{};
    bool allowMarginPoison = false;
    uint32_t targetAllocations = 0u;
    uint32_t poisonPatternMode = 0u;
    Buffer poisonR16F, poisonRGBA16F, poisonR32U;
    HairImage optDepth;
    HairImage msaaId;
    HairImage msaaDepth;
    std::array<HairImage, 2> indirectTile;
    HairImage hairRaw;
    HairImage hairMotion;
    std::array<HairImage, 2> hairHistory;
    std::array<HairImage, 2> hairTag;
    HairImage dummyGlintRead;
    HairImage dummyGlintWrite;
    uint32_t histSlot = 0u;
    glm::uvec4 prevCropRect{0u, 0u, 0u, 0u};
    glm::uvec4 currCropRect{0u, 0u, 0u, 0u};
    float quantizedDomRadius = 0.0f;
    float lastDomTexelSizeM = 0.001f;
    bool forceResetHistory = true;
    bool hasLastDrawnWorldBox = false;
    glm::vec3 lastDrawnWorldMin{};
    glm::vec3 lastDrawnWorldMax{};
    uint32_t activeRenderSlot = 0u;
    HairParamsGpu activeParams{};
    HairLodResolved activeLod{};
    bool frameActive = false;
    bool frameDomActive = false;

    VkDescriptorSetLayout set1Layout{};
    VkDescriptorPool descPool{};
    std::array<VkDescriptorSet, 2> sets1{};
    VkPipelineLayout pipeLayout{};

    VkPipeline domClearPipe{};
    VkPipeline domFrontPipe{};
    VkPipeline domAccumPipe{};
    VkPipeline proxyBoundsPipe{};
    VkPipeline strandBoundsPipe{};
    VkPipeline optDepthPipe{};
    VkPipeline seedDepthPipe{};
    VkPipeline visPipe{};
    VkPipeline indirectTilePipe{};
    VkPipeline resolvePipe{};
    VkPipeline taaPipe{};
    VkPipeline compositePipe{};

    static constexpr std::array<VkDescriptorType, kSet1BindingCount> kSlotTypes{
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 0: hairStrands
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 1: hairPosCurr
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 2: hairPosPrev
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 3: domFrontOut
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 4: domBinsOut
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, // 5: proxyBoundsOut
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  // 6: optDepthTex
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  // 7: msaaIdTex
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  // 8: msaaDepthTex
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  // 9: indirectTileOut
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  // 10: indirectTileTex
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  // 11: hairRawOut
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  // 12: hairRawTex
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  // 13: hairMotionOut
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  // 14: hairMotionTex
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  // 15: hairHistPrevTex
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  // 16: hairHistCurrOut
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  // 17: hairHistCurrTex
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  // 18: hairTagPrevTex
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  // 19: hairTagCurrOut
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  // 20: opaqueResolvedTex
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  // 21: compositedOut
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  // 22: indirectTilePrevTex
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  // 23: opticsGlintIn
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  // 24: opticsGlintOut
    };

    Impl(Gpu& g, Programs& p, HairSimGpu& s, bool cooked, glm::vec3 bMin, glm::vec3 bMax, bool marginPoison)
        : gpu(g), programs(p), sim(s), cookedShaders(cooked),
          restLocalMin(bMin), restLocalMax(bMax), liveLocalMin(bMin), liveLocalMax(bMax),
          allowMarginPoison(marginPoison) {
        // Verify 4x MSAA support on integer visibility ID and depth formats up front.
        auto supports4x = [&](VkFormat fmt, VkImageUsageFlags usage) {
            VkImageFormatProperties fp{};
            const VkResult res = vkGetPhysicalDeviceImageFormatProperties(
                gpu.physical, fmt, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage, 0, &fp);
            return res == VK_SUCCESS && (fp.sampleCounts & VK_SAMPLE_COUNT_4_BIT) != 0u;
        };
        auto require4xFormat = [&](VkFormat fmt, VkImageUsageFlags baseUsage, const char* label) {
            if (allowMarginPoison) {
                if (supports4x(fmt, baseUsage | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return;
                if (supports4x(fmt, baseUsage)) {
                    throw std::runtime_error(
                        std::string("HairRenderer --poison-margin requires 4x MSAA transfer-dst support on ") + label);
                }
            } else if (supports4x(fmt, baseUsage)) {
                return;
            }
            throw std::runtime_error(std::string("HairRenderer requires 4x MSAA support on ") + label);
        };
        require4xFormat(VK_FORMAT_R32_UINT,
                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        "VK_FORMAT_R32_UINT");
        require4xFormat(VK_FORMAT_D32_SFLOAT,
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                        "VK_FORMAT_D32_SFLOAT");

        renderPosBuf[0] = &sim.renderPositions();
        renderPosBuf[1] = &sim.previousRenderPositions();

        paramsBuf.create(gpu, sizeof(HairParamsGpu),
                         VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        domFrontBuf.create(gpu, VkDeviceSize(kMaxDomSize) * kMaxDomSize * sizeof(uint32_t),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        domBinsBuf.create(gpu, VkDeviceSize(kMaxDomSize) * kMaxDomSize * 4u * sizeof(uint32_t),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        proxyBoundsBuf.create(gpu, 16u * sizeof(uint32_t),
                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        proxyBoundsReadback.create(gpu, 16u * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
        dummyGlintRead.create(gpu, {1u, 1u}, VK_FORMAT_R16G16B16A16_SFLOAT,
                              VK_IMAGE_USAGE_SAMPLED_BIT);
        dummyGlintWrite.create(gpu, {1u, 1u}, VK_FORMAT_R16G16B16A16_SFLOAT,
                               VK_IMAGE_USAGE_STORAGE_BIT);

        // Zero-initialize paramsBuf, DOM buffers, and dummy glint layouts so frame 0 descriptors are valid.
        {
            HairParamsGpu zeroParams{};
            auto cmd = gpu.begin();
            vkCmdUpdateBuffer(cmd, paramsBuf.handle, 0, sizeof(zeroParams), &zeroParams);
            vkCmdFillBuffer(cmd, domFrontBuf.handle, 0, domFrontBuf.bytes, 0xffffffffu);
            vkCmdFillBuffer(cmd, domBinsBuf.handle, 0, domBinsBuf.bytes, 0u);
            dummyGlintRead.transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                      VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, true);
            dummyGlintWrite.transition(cmd, VK_IMAGE_LAYOUT_GENERAL,
                                       VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, true);
            gpu.finish();
        }

        topologyKey = sim.proxyVertexCount() ^ (sim.proxyOpaqueIndexCount() * 2654435761u) ^
                      (sim.proxyMaskedIndexCount() * 2246822519u);
        proxyBlas.init(gpu, sim);

        createSet1LayoutAndPipelines();
    }

    ~Impl() {
        auto destroyPipe = [&](VkPipeline& p) {
            if (p) vkDestroyPipeline(gpu.device, p, nullptr);
            p = {};
        };
        destroyPipe(domClearPipe);
        destroyPipe(domFrontPipe);
        destroyPipe(domAccumPipe);
        destroyPipe(proxyBoundsPipe);
        destroyPipe(strandBoundsPipe);
        destroyPipe(optDepthPipe);
        destroyPipe(seedDepthPipe);
        destroyPipe(visPipe);
        destroyPipe(indirectTilePipe);
        destroyPipe(resolvePipe);
        destroyPipe(taaPipe);
        destroyPipe(compositePipe);
        if (pipeLayout) vkDestroyPipelineLayout(gpu.device, pipeLayout, nullptr);
        if (descPool) vkDestroyDescriptorPool(gpu.device, descPool, nullptr);
        if (set1Layout) vkDestroyDescriptorSetLayout(gpu.device, set1Layout, nullptr);
    }

    void createSet1LayoutAndPipelines() {
        std::array<VkDescriptorSetLayoutBinding, kSet1BindingCount> bindings{};
        uint32_t nBuf = 0, nSampled = 0, nStorage = 0;
        for (uint32_t i = 0; i < kSet1BindingCount; ++i) {
            bindings[i] = {i, kSlotTypes[i], 1u, VK_SHADER_STAGE_ALL, nullptr};
            if (kSlotTypes[i] == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) ++nBuf;
            else if (kSlotTypes[i] == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) ++nSampled;
            else ++nStorage;
        }
        auto lInfo = vkInfo<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        lInfo.bindingCount = static_cast<uint32_t>(bindings.size());
        lInfo.pBindings = bindings.data();
        VK_CHECK(vkCreateDescriptorSetLayout(gpu.device, &lInfo, nullptr, &set1Layout));

        std::array<VkDescriptorPoolSize, 3> poolSizes{{
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nBuf * 2u},
            {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, nSampled * 2u},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, nStorage * 2u},
        }};
        auto pInfo = vkInfo<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        pInfo.maxSets = 2u;
        pInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
        pInfo.pPoolSizes = poolSizes.data();
        VK_CHECK(vkCreateDescriptorPool(gpu.device, &pInfo, nullptr, &descPool));

        std::array<VkDescriptorSetLayout, 2> layouts{set1Layout, set1Layout};
        auto aInfo = vkInfo<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        aInfo.descriptorPool = descPool;
        aInfo.descriptorSetCount = 2u;
        aInfo.pSetLayouts = layouts.data();
        VK_CHECK(vkAllocateDescriptorSets(gpu.device, &aInfo, sets1.data()));

        std::array<VkDescriptorSetLayout, 2> pipeSetLayouts{programs.setLayout(), set1Layout};
        auto plInfo = vkInfo<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        plInfo.setLayoutCount = static_cast<uint32_t>(pipeSetLayouts.size());
        plInfo.pSetLayouts = pipeSetLayouts.data();
        VK_CHECK(vkCreatePipelineLayout(gpu.device, &plInfo, nullptr, &pipeLayout));

        auto makeCompute = [&](const char* entry) {
            VkShaderModule mod = loadHairRenderShader(gpu, entry, cookedShaders);
            auto stage = vkInfo<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
            stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            stage.module = mod;
            stage.pName = entry;
            auto ci = vkInfo<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
            ci.stage = stage;
            ci.layout = pipeLayout;
            VkPipeline pipe{};
            VkResult r = vkCreateComputePipelines(gpu.device, {}, 1, &ci, nullptr, &pipe);
            vkDestroyShaderModule(gpu.device, mod, nullptr);
            VK_CHECK(r);
            return pipe;
        };

        auto makeGraphics = [&](const char* vs, const char* ps, VkFormat colorFmt, VkFormat depthFmt,
                                VkSampleCountFlagBits samples, bool depthWrite, VkCompareOp depthOp,
                                bool additiveBlend) {
            VkShaderModule vsMod = loadHairRenderShader(gpu, vs, cookedShaders);
            VkShaderModule psMod = loadHairRenderShader(gpu, ps, cookedShaders);
            VkPipelineShaderStageCreateInfo stages[2]{};
            stages[0] = vkInfo<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vsMod;
            stages[0].pName = vs;
            stages[1] = vkInfo<VkPipelineShaderStageCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = psMod;
            stages[1].pName = ps;

            auto input = vkInfo<VkPipelineVertexInputStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO);
            auto assembly = vkInfo<VkPipelineInputAssemblyStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO);
            assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            auto viewport = vkInfo<VkPipelineViewportStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO);
            viewport.viewportCount = viewport.scissorCount = 1;
            auto raster = vkInfo<VkPipelineRasterizationStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO);
            raster.cullMode = VK_CULL_MODE_NONE;
            raster.lineWidth = 1.0f;
            auto sampling = vkInfo<VkPipelineMultisampleStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO);
            sampling.rasterizationSamples = samples;
            auto depthTest = vkInfo<VkPipelineDepthStencilStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO);
            depthTest.depthTestEnable = depthFmt != VK_FORMAT_UNDEFINED;
            depthTest.depthWriteEnable = depthWrite;
            depthTest.depthCompareOp = depthOp;

            VkPipelineColorBlendAttachmentState att{};
            att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT;
            if (additiveBlend) {
                att.blendEnable = VK_TRUE;
                att.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
                att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
                att.colorBlendOp = VK_BLEND_OP_ADD;
                att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
                att.alphaBlendOp = VK_BLEND_OP_ADD;
            }
            auto blend = vkInfo<VkPipelineColorBlendStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO);
            blend.attachmentCount = colorFmt != VK_FORMAT_UNDEFINED ? 1u : 0u;
            blend.pAttachments = colorFmt != VK_FORMAT_UNDEFINED ? &att : nullptr;

            VkDynamicState dynStates[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
            auto dynamic = vkInfo<VkPipelineDynamicStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO);
            dynamic.dynamicStateCount = 2;
            dynamic.pDynamicStates = dynStates;

            auto rendering = vkInfo<VkPipelineRenderingCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO);
            rendering.colorAttachmentCount = colorFmt != VK_FORMAT_UNDEFINED ? 1u : 0u;
            rendering.pColorAttachmentFormats = colorFmt != VK_FORMAT_UNDEFINED ? &colorFmt : nullptr;
            rendering.depthAttachmentFormat = depthFmt;

            auto ci = vkInfo<VkGraphicsPipelineCreateInfo>(VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO);
            ci.pNext = &rendering;
            ci.layout = pipeLayout;
            ci.stageCount = 2;
            ci.pStages = stages;
            ci.pVertexInputState = &input;
            ci.pInputAssemblyState = &assembly;
            ci.pViewportState = &viewport;
            ci.pRasterizationState = &raster;
            ci.pMultisampleState = &sampling;
            ci.pDepthStencilState = &depthTest;
            ci.pColorBlendState = &blend;
            ci.pDynamicState = &dynamic;

            VkPipeline pipe{};
            VkResult r = vkCreateGraphicsPipelines(gpu.device, {}, 1, &ci, nullptr, &pipe);
            vkDestroyShaderModule(gpu.device, vsMod, nullptr);
            vkDestroyShaderModule(gpu.device, psMod, nullptr);
            VK_CHECK(r);
            return pipe;
        };

        domClearPipe = makeCompute("hairDomClearCS");
        domFrontPipe = makeCompute("hairDomFrontCS");
        domAccumPipe = makeCompute("hairDomAccumCS");
        proxyBoundsPipe = makeCompute("hairProxyBoundsCS");
        strandBoundsPipe = makeCompute("hairStrandBoundsCS");
        optDepthPipe = makeGraphics("hairOptDepthVS", "hairOptDepthPS",
                                    VK_FORMAT_R16_SFLOAT, VK_FORMAT_D32_SFLOAT,
                                    VK_SAMPLE_COUNT_1_BIT, false, VK_COMPARE_OP_GREATER, true);
        seedDepthPipe = makeGraphics("hairSeedDepthVS", "hairSeedDepthPS",
                                     VK_FORMAT_UNDEFINED, VK_FORMAT_D32_SFLOAT,
                                     VK_SAMPLE_COUNT_4_BIT, true, VK_COMPARE_OP_ALWAYS, false);
        visPipe = makeGraphics("hairVisVS", "hairVisPS",
                               VK_FORMAT_R32_UINT, VK_FORMAT_D32_SFLOAT,
                               VK_SAMPLE_COUNT_4_BIT, true, VK_COMPARE_OP_GREATER, false);
        indirectTilePipe = makeCompute("hairIndirectTileCS");
        resolvePipe = makeCompute("hairResolveCS");
        taaPipe = makeCompute("hairTaaCS");
        compositePipe = makeCompute("hairCompositeCS");
    }

    void ensureTargets(const FrameView& fv) {
        renderSize = {std::max(1u, fv.renderWidth), std::max(1u, fv.renderHeight)};
        // ADR 0023 single allocation: create full-size and crop hair targets once at the capped
        // maximum extent so render-scale steps and camera zooms use the active corner with zero
        // image reallocations.
        const VkExtent2D wantAlloc{
            std::max(renderSize.width, fv.allocWidth),
            std::max(renderSize.height, fv.allocHeight)
        };
        const VkImageUsageFlags marginDst =
            allowMarginPoison ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_TRANSFER_DST_BIT) : 0u;
        const bool allocChanged = !optDepth.image || !msaaId.image ||
                                  wantAlloc.width != cropAlloc.width || wantAlloc.height != cropAlloc.height;
        if (allocChanged) {
            cropAlloc = wantAlloc;
            ++targetAllocations;
            optDepth.create(gpu, cropAlloc, VK_FORMAT_R16_SFLOAT,
                            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | marginDst);
            msaaId.create(gpu, cropAlloc, VK_FORMAT_R32_UINT,
                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | marginDst,
                          VK_SAMPLE_COUNT_4_BIT);
            msaaDepth.create(gpu, cropAlloc, VK_FORMAT_D32_SFLOAT,
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | marginDst,
                             VK_SAMPLE_COUNT_4_BIT);
            hairRaw.create(gpu, cropAlloc, VK_FORMAT_R16G16B16A16_SFLOAT,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT | marginDst);
            hairMotion.create(gpu, cropAlloc, VK_FORMAT_R16G16B16A16_SFLOAT,
                              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | marginDst);
        }

        // Preserve previous history slot across capped backing-extent changes (e.g. Auto <-> 1.0 above
        // 1080p) so hairTaaCS and hairIndirectTileCS reproject seamlessly using allocExtents.zw.
        const uint32_t currH = histSlot;
        const uint32_t prevH = 1u - histSlot;
        const VkExtent2D tileExt{(cropAlloc.width + 7u) / 8u, (cropAlloc.height + 7u) / 8u};
        const VkImageUsageFlags histUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        const VkImageUsageFlags tileUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                            VK_IMAGE_USAGE_TRANSFER_SRC_BIT | marginDst;
        const VkImageUsageFlags tagUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT | marginDst;
        if (!hairHistory[currH].image ||
            hairHistory[currH].extent.width != cropAlloc.width ||
            hairHistory[currH].extent.height != cropAlloc.height) {
            hairHistory[currH].create(gpu, cropAlloc, VK_FORMAT_R16G16B16A16_SFLOAT, histUsage);
            hairTag[currH].create(gpu, cropAlloc, VK_FORMAT_R32_UINT, tagUsage);
            indirectTile[currH].create(gpu, tileExt, VK_FORMAT_R16G16B16A16_SFLOAT, tileUsage);
        }
        if (!hairHistory[prevH].image) {
            hairHistory[prevH].create(gpu, cropAlloc, VK_FORMAT_R16G16B16A16_SFLOAT, histUsage);
            hairTag[prevH].create(gpu, cropAlloc, VK_FORMAT_R32_UINT, tagUsage);
            indirectTile[prevH].create(gpu, tileExt, VK_FORMAT_R16G16B16A16_SFLOAT, tileUsage);
            forceResetHistory = true;
        }
    }

    void recordPoisonMargins(VkCommandBuffer cmd, uint32_t currH, uint32_t prevH,
                             glm::uvec4 currCrop, glm::uvec4 prevCrop) {
        if (!allowMarginPoison || view.poisonMargin == 0u) return;
        const bool isNan = (view.poisonMargin == 1u);
        auto ensureBuf = [&](Buffer& buf, VkDeviceSize needBytes, const void* pattern, size_t stride) {
            if (buf.handle && buf.bytes >= needBytes && poisonPatternMode == view.poisonMargin) return;
            const size_t count = static_cast<size_t>((needBytes + stride - 1u) / stride);
            std::vector<std::byte> bytes(count * stride);
            for (size_t i = 0; i < count; ++i)
                std::memcpy(bytes.data() + i * stride, pattern, stride);
            buf.reset();
            buf.create(gpu, bytes.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
            buf.write(bytes.data(), bytes.size());
        };
        auto marginNeed = [](VkExtent2D act, VkExtent2D tot, size_t stride) -> VkDeviceSize {
            if (act.width >= tot.width && act.height >= tot.height) return 0u;
            const size_t rightPx = size_t(tot.width - act.width) * tot.height;
            const size_t bottomPx = size_t(act.width) * (tot.height - act.height);
            return VkDeviceSize(std::max(rightPx, bottomPx)) * stride;
        };

        const VkExtent2D currCropExt{currCrop.z, currCrop.w};
        const VkExtent2D currTileExt{(currCrop.z + 7u) / 8u, (currCrop.w + 7u) / 8u};
        const VkExtent2D prevCropExt{prevCrop.z, prevCrop.w};
        const VkExtent2D prevTileExt{(prevCrop.z + 7u) / 8u, (prevCrop.w + 7u) / 8u};

        VkDeviceSize needR16 = frameActive
            ? VkDeviceSize(optDepth.extent.width) * optDepth.extent.height * 2u : VkDeviceSize{0u};
        VkDeviceSize needRGBA16 = std::max({
            marginNeed(currCropExt, hairRaw.extent, 8u),
            marginNeed(currCropExt, hairMotion.extent, 8u),
            marginNeed(currCropExt, hairHistory[currH].extent, 8u),
            marginNeed(currTileExt, indirectTile[currH].extent, 8u),
            (prevCrop.z > 0u && prevCrop.w > 0u) ? marginNeed(prevCropExt, hairHistory[prevH].extent, 8u) : VkDeviceSize{0u},
            (prevCrop.z > 0u && prevCrop.w > 0u) ? marginNeed(prevTileExt, indirectTile[prevH].extent, 8u) : VkDeviceSize{0u}
        });
        VkDeviceSize needR32U = std::max(
            marginNeed(currCropExt, hairTag[currH].extent, 4u),
            (prevCrop.z > 0u && prevCrop.w > 0u) ? marginNeed(prevCropExt, hairTag[prevH].extent, 4u) : VkDeviceSize{0u});

        if (needR16 > 0u) {
            const uint16_t p = isNan ? 0x7e00u : 0x5640u; // qNaN or +100.0 (fp16)
            ensureBuf(poisonR16F, needR16, &p, sizeof(p));
        }
        if (needRGBA16 > 0u) {
            const std::array<uint16_t, 4> p = isNan
                ? std::array<uint16_t, 4>{0x7e00u, 0x7c00u, 0xfc00u, 0x7e01u}
                : std::array<uint16_t, 4>{0x5640u, 0x0000u, 0x5640u, 0x3c00u};
            ensureBuf(poisonRGBA16F, needRGBA16, p.data(), sizeof(p));
        }
        if (needR32U > 0u) {
            const uint32_t p = isNan ? 0x7e007e00u : 0xffff00ffu;
            ensureBuf(poisonR32U, needR32U, &p, sizeof(p));
        }
        poisonPatternMode = view.poisonMargin;

        auto poisonOne = [&](HairImage& img, VkExtent2D act, VkBuffer src, bool preserveActive) {
            if (!img.image || !src || (act.width >= img.extent.width && act.height >= img.extent.height)) return;
            const VkImageLayout saved = img.layout;
            img.transition(cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           !preserveActive);
            if (act.width < img.extent.width) {
                VkBufferImageCopy right{};
                right.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                right.imageOffset = {static_cast<int32_t>(act.width), 0, 0};
                right.imageExtent = {img.extent.width - act.width, img.extent.height, 1};
                vkCmdCopyBufferToImage(cmd, src, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &right);
            }
            if (act.height < img.extent.height && act.width > 0u) {
                VkBufferImageCopy bottom{};
                bottom.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                bottom.imageOffset = {0, static_cast<int32_t>(act.height), 0};
                bottom.imageExtent = {act.width, img.extent.height - act.height, 1};
                vkCmdCopyBufferToImage(cmd, src, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bottom);
            }
            if (preserveActive && saved != VK_IMAGE_LAYOUT_UNDEFINED) {
                img.transition(cmd, saved,
                               VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            }
        };

        if (frameActive) {
            // Poison the full optDepth image before Hair OptDepth clears only currCropRect, so every
            // texel outside currCropRect (all 4 crop borders plus render-scale margin) stays poisoned.
            poisonOne(optDepth, {0u, 0u}, poisonR16F.handle, false);
            poisonOne(hairRaw, currCropExt, poisonRGBA16F.handle, false);
            poisonOne(hairMotion, currCropExt, poisonRGBA16F.handle, false);
            poisonOne(indirectTile[currH], currTileExt, poisonRGBA16F.handle, false);
            poisonOne(hairHistory[currH], currCropExt, poisonRGBA16F.handle, false);
            poisonOne(hairTag[currH], currCropExt, poisonR32U.handle, false);
            // vkCmdCopyBufferToImage requires 1x images; clear whole 4x MSAA visibility targets
            // before Hair Visibility rewrites only the active crop renderArea.
            const VkImageSubresourceRange colorRange{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
            const VkImageSubresourceRange depthRange{VK_IMAGE_ASPECT_DEPTH_BIT, 0u, 1u, 0u, 1u};
            const uint32_t pts = sim.pointsPerStrand();
            const uint32_t maxSeg = pts >= 2u ? activeLod.activeStrands * (pts - 1u) : 1u;
            VkClearColorValue idClear{};
            idClear.uint32[0] = isNan ? 1u : std::max(1u, maxSeg);
            const VkClearDepthStencilValue depthClear{1.0f, 0u};
            msaaId.transition(cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                              VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                              VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, msaaId.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &idClear, 1u, &colorRange);
            msaaDepth.transition(cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                 VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdClearDepthStencilImage(cmd, msaaDepth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                        &depthClear, 1u, &depthRange);
        }
        if (prevCrop.z > 0u && prevCrop.w > 0u) {
            if (hairHistory[prevH].layout != VK_IMAGE_LAYOUT_UNDEFINED)
                poisonOne(hairHistory[prevH], prevCropExt, poisonRGBA16F.handle, true);
            if (hairTag[prevH].layout != VK_IMAGE_LAYOUT_UNDEFINED)
                poisonOne(hairTag[prevH], prevCropExt, poisonR32U.handle, true);
            if (indirectTile[prevH].layout != VK_IMAGE_LAYOUT_UNDEFINED)
                poisonOne(indirectTile[prevH], prevTileExt, poisonRGBA16F.handle, true);
        }
    }

    void updateSet1Descriptors(VkImageView opaqueResolved, VkImageView compositedTarget,
                               VkImageView opticsGlintIn, VkImageView opticsGlintOut) {
        const uint32_t currH = histSlot;
        const uint32_t prevH = 1u - histSlot;
        const VkImageView opaqueView = opaqueResolved ? opaqueResolved : dummyGlintRead.view;
        const VkImageView compView = compositedTarget ? compositedTarget : dummyGlintWrite.view;
        const VkImageView glintInView = opticsGlintIn ? opticsGlintIn : dummyGlintRead.view;
        const VkImageView glintOutView = opticsGlintOut ? opticsGlintOut : dummyGlintWrite.view;

        for (uint32_t rs = 0u; rs < 2u; ++rs) {
            const uint32_t prevRs = 1u - rs;
            std::array<VkDescriptorBufferInfo, 6> bInfos{{
                {sim.renderStrands().handle, 0, sim.renderStrands().bytes},
                {renderPosBuf[rs]->handle, 0, renderPosBuf[rs]->bytes},
                {renderPosBuf[prevRs]->handle, 0, renderPosBuf[prevRs]->bytes},
                {domFrontBuf.handle, 0, domFrontBuf.bytes},
                {domBinsBuf.handle, 0, domBinsBuf.bytes},
                {proxyBoundsBuf.handle, 0, proxyBoundsBuf.bytes},
            }};
            std::array<VkDescriptorImageInfo, 19> iInfos{{
                {{}, optDepth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},              // 6
                {{}, msaaId.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},                // 7
                {{}, msaaDepth.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},             // 8
                {{}, indirectTile[currH].view, VK_IMAGE_LAYOUT_GENERAL},                    // 9
                {{}, indirectTile[currH].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},   // 10
                {{}, hairRaw.view, VK_IMAGE_LAYOUT_GENERAL},                                // 11
                {{}, hairRaw.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},               // 12
                {{}, hairMotion.view, VK_IMAGE_LAYOUT_GENERAL},                             // 13
                {{}, hairMotion.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},            // 14
                {{}, hairHistory[prevH].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},    // 15
                {{}, hairHistory[currH].view, VK_IMAGE_LAYOUT_GENERAL},                     // 16
                {{}, hairHistory[currH].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},    // 17
                {{}, hairTag[prevH].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},        // 18
                {{}, hairTag[currH].view, VK_IMAGE_LAYOUT_GENERAL},                         // 19
                {{}, opaqueView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},                 // 20
                {{}, compView, VK_IMAGE_LAYOUT_GENERAL},                                    // 21
                {{}, indirectTile[prevH].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},   // 22
                {{}, glintInView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},                // 23
                {{}, glintOutView, VK_IMAGE_LAYOUT_GENERAL},                                // 24
            }};
            std::array<VkWriteDescriptorSet, kSet1BindingCount> writes{};
            for (uint32_t i = 0; i < kSet1BindingCount; ++i) {
                writes[i] = vkInfo<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
                writes[i].dstSet = sets1[rs];
                writes[i].dstBinding = i;
                writes[i].descriptorCount = 1u;
                writes[i].descriptorType = kSlotTypes[i];
                if (i < 6u) writes[i].pBufferInfo = &bInfos[i];
                else writes[i].pImageInfo = &iInfos[i - 6u];
            }
            vkUpdateDescriptorSets(gpu.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        }
    }

    void readBackLiveBounds() {
        if (!proxyBoundsValid) return;
        const auto* data = static_cast<const uint32_t*>(proxyBoundsReadback.read());
        auto decodeCoord = [](uint32_t q) {
            return (static_cast<float>(q) - 1000000.0f) * 1e-4f;
        };

        glm::vec3 lo(std::numeric_limits<float>::infinity());
        glm::vec3 hi(-std::numeric_limits<float>::infinity());
        bool haveBounds = false;

        if (data[7] > 0u) {
            const glm::vec3 pLo{decodeCoord(data[0]), decodeCoord(data[1]), decodeCoord(data[2])};
            const glm::vec3 pHi{decodeCoord(data[3]), decodeCoord(data[4]), decodeCoord(data[5])};
            if (isFiniteVec3(pLo) && isFiniteVec3(pHi) && pLo.x <= pHi.x && pLo.y <= pHi.y && pLo.z <= pHi.z) {
                lo = glm::min(lo, pLo);
                hi = glm::max(hi, pHi);
                haveBounds = true;
            }
            const float sa = static_cast<float>(data[6]) * (1.0f / 1048576.0f);
            if (std::isfinite(sa) && sa > 0.0f) lastMeasuredSurfaceArea = sa;
        }

        // Union with actual live active strand bounds so loose flyaway wisps reaching
        // further than 4 cm outside the proxy are never cropped off.
        if (data[14] > 0u) {
            const glm::vec3 sLo{decodeCoord(data[8]), decodeCoord(data[9]), decodeCoord(data[10])};
            const glm::vec3 sHi{decodeCoord(data[11]), decodeCoord(data[12]), decodeCoord(data[13])};
            if (isFiniteVec3(sLo) && isFiniteVec3(sHi) && sLo.x <= sHi.x && sLo.y <= sHi.y && sLo.z <= sHi.z) {
                lo = glm::min(lo, sLo);
                hi = glm::max(hi, sHi);
                haveBounds = true;
            }
        }

        if (haveBounds) {
            // Small 2 cm frame-to-frame motion slack on top of true live strand + proxy reach.
            liveLocalMin = glm::max(glm::vec3(-4.0f), lo - glm::vec3(0.02f));
            liveLocalMax = glm::min(glm::vec3(4.0f), hi + glm::vec3(0.02f));
        }
    }

    void bindSets(VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipeline pipe) const {
        vkCmdBindPipeline(cmd, point, pipe);
        VkDescriptorSet both[2]{programs.set, sets1[activeRenderSlot]};
        vkCmdBindDescriptorSets(cmd, point, pipeLayout, 0, 2, both, 0, nullptr);
    }

    void computeDomMatrix(const glm::mat4& headXform, uint32_t domSize,
                          glm::mat4& outLightVP, float& outDepthSpan, float& outTexelSizeM,
                          glm::vec3& outWorldCenter, float& outRadius) {
        const glm::vec3 localCenter = 0.5f * (liveLocalMin + liveLocalMax);
        outWorldCenter = glm::vec3(headXform * glm::vec4(localCenter, 1.0f));
        const float halfDiag = 0.5f * glm::length(liveLocalMax - liveLocalMin);
        const float rawRadius = std::clamp(halfDiag + 0.06f, 0.26f, 0.85f);
        // Quantize DOM radius to fixed steps with shrink hysteresis so texel size
        // stays constant during wind and normal head motion.
        quantizedDomRadius = quantizeHairDomRadius(rawRadius, quantizedDomRadius);
        outRadius = quantizedDomRadius;
        outDepthSpan = 2.0f * outRadius + 0.30f;
        outTexelSizeM = domSize > 0u ? (2.0f * outRadius) / static_cast<float>(domSize) : 0.001f;
        lastDomTexelSizeM = outTexelSizeM;

        glm::vec3 lightL = view.sunDir;
        const float l2 = glm::dot(lightL, lightL);
        lightL = (std::isfinite(l2) && l2 > 1e-8f) ? (lightL / std::sqrt(l2)) : glm::vec3(0.0f, 1.0f, 0.0f);
        const glm::vec3 refUp = std::abs(lightL.y) > 0.99f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
        const glm::vec3 lightU = glm::normalize(glm::cross(refUp, lightL));
        const glm::vec3 lightV = glm::cross(lightL, lightU);

        // Snap DOM center to light-space texel increments so slow linear translation does not swim DOM texels.
        const float snappedU = std::round(glm::dot(outWorldCenter, lightU) / outTexelSizeM) * outTexelSizeM;
        const float snappedV = std::round(glm::dot(outWorldCenter, lightV) / outTexelSizeM) * outTexelSizeM;
        const float projL = glm::dot(outWorldCenter, lightL);
        const glm::vec3 snappedCenter = lightU * snappedU + lightV * snappedV + lightL * projL;

        const glm::vec3 lightEye = snappedCenter + lightL * (outRadius + 0.15f);
        const glm::mat4 lightView = glm::lookAt(lightEye, snappedCenter, lightV);
        const glm::mat4 lightProj = glm::ortho(-outRadius, outRadius, -outRadius, outRadius,
                                               0.01f, outDepthSpan + 0.01f);
        outLightVP = lightProj * lightView;
    }
};

HairRenderer::HairRenderer(Gpu& gpu, Programs& programs, HairSimGpu& sim, bool cookedShaders,
                           glm::vec3 localBoundsMin, glm::vec3 localBoundsMax, bool allowMarginPoison)
    : impl_(std::make_unique<Impl>(gpu, programs, sim, cookedShaders, localBoundsMin, localBoundsMax, allowMarginPoison)) {
    impl_->sim.setSuspended(!impl_->cfg.visible);
}

HairRenderer::~HairRenderer() = default;

void HairRenderer::detach() {
    if (impl_) impl_->sim.setSuspended(false);
}

void HairRenderer::setConfig(const HairFrameConfig& config) {
    const bool visChanged = config.visible != impl_->cfg.visible;
    impl_->cfg = config;
    if (!config.visible) impl_->hasLastDrawnWorldBox = false;
    if (visChanged) impl_->sim.setSuspended(!config.visible);
}
const HairFrameConfig& HairRenderer::config() const { return impl_->cfg; }
void HairRenderer::resetTemporalState() {
    impl_->forceResetHistory = true;
    impl_->frameActive = false;
    impl_->frameDomActive = false;
    impl_->proxyInstActive = false;
    impl_->currCropRect = {0u, 0u, 0u, 0u};
    impl_->prevCropRect = {0u, 0u, 0u, 0u};
}
void HairRenderer::setPreDisplayHook(std::function<void(VkCommandBuffer)> hook) {
    impl_->preDisplayHook = std::move(hook);
}

void HairRenderer::bindSceneDescriptors(Programs& programs) const {
    programs.buffer(Binding::hairParams, impl_->paramsBuf);
    programs.buffer(Binding::hairDomFront, impl_->domFrontBuf);
    programs.buffer(Binding::hairDomBins, impl_->domBinsBuf);
    programs.buffer(Binding::hairProxyVertices, impl_->sim.proxyVertices());
    programs.buffer(Binding::hairProxyIndices, impl_->sim.proxyIndices());
}

bool HairRenderer::predictScreenCropActive(const glm::mat4& vp, uint32_t renderWidth, uint32_t renderHeight) {
    auto& d = *impl_;
    d.readBackLiveBounds();
    if (!d.cfg.visible || d.sim.waitingForResetPose() || d.sim.strandCount() == 0u ||
        renderWidth == 0u || renderHeight == 0u) return false;
    const auto lod = resolveHairLod({d.sim.strandCount(), d.cfg.activeStrandCount, d.cfg.domSize, d.cfg.domStride});
    if (lod.activeStrands == 0u) return false;
    const glm::mat4 nextHead = d.sim.nextHeadTransform(d.cfg.displayAlpha);
    const glm::uvec4 crop = computeHairScreenCrop(vp, nextHead, d.liveLocalMin, d.liveLocalMax,
                                                  renderWidth, renderHeight);
    return crop.z > 0u && crop.w > 0u;
}

bool HairRenderer::waitingForResetPose() const {
    return impl_->sim.waitingForResetPose();
}

void HairRenderer::prepare(const FrameView& view) {
    impl_->view = view;
    impl_->readBackLiveBounds();
    impl_->histSlot = 1u - impl_->histSlot;
    impl_->ensureTargets(view);
    impl_->updateSet1Descriptors(view.opaqueResolved, view.compositedTarget,
                                 view.opticsGlintSource, view.opticsGlintTarget);
}

bool HairRenderer::currentWorldBox(glm::vec3& outMin, glm::vec3& outMax) const {
    if (!impl_->cfg.visible || impl_->sim.waitingForResetPose() || impl_->sim.strandCount() == 0u) return false;
    const glm::mat4 nextHead = impl_->sim.nextHeadTransform(impl_->cfg.displayAlpha);
    glm::vec3 lo(std::numeric_limits<float>::infinity());
    glm::vec3 hi(-std::numeric_limits<float>::infinity());
    const glm::vec3 bMin = impl_->liveLocalMin - glm::vec3(0.08f);
    const glm::vec3 bMax = impl_->liveLocalMax + glm::vec3(0.08f);
    for (int ci = 0; ci < 8; ++ci) {
        const glm::vec3 p{ci & 1 ? bMax.x : bMin.x, ci & 2 ? bMax.y : bMin.y, ci & 4 ? bMax.z : bMin.z};
        const glm::vec3 w = glm::vec3(nextHead * glm::vec4(p, 1.0f));
        lo = glm::min(lo, w);
        hi = glm::max(hi, w);
    }
    if (!isFiniteVec3(lo) || !isFiniteVec3(hi)) return false;
    outMin = lo;
    outMax = hi;
    return true;
}

bool HairRenderer::worldShadowBoxes(std::vector<std::pair<glm::vec3, glm::vec3>>& outBoxes) const {
    outBoxes.clear();
    glm::vec3 curLo{}, curHi{};
    const bool hasCur = currentWorldBox(curLo, curHi);
    const bool hasPrev = impl_->hasLastDrawnWorldBox &&
                         isFiniteVec3(impl_->lastDrawnWorldMin) && isFiniteVec3(impl_->lastDrawnWorldMax);
    if (!hasCur && !hasPrev) return false;
    if (hasCur && hasPrev) {
        // Merge into one box when overlapping or close; emit two tight boxes across large teleport jumps.
        const glm::vec3 gap = glm::max(glm::vec3(0.0f),
                                       glm::max(curLo - impl_->lastDrawnWorldMax, impl_->lastDrawnWorldMin - curHi));
        if (glm::length(gap) <= 0.25f) {
            outBoxes.push_back({glm::min(curLo, impl_->lastDrawnWorldMin), glm::max(curHi, impl_->lastDrawnWorldMax)});
        } else {
            outBoxes.push_back({impl_->lastDrawnWorldMin, impl_->lastDrawnWorldMax});
            outBoxes.push_back({curLo, curHi});
        }
    } else if (hasCur) {
        outBoxes.push_back({curLo, curHi});
    } else {
        outBoxes.push_back({impl_->lastDrawnWorldMin, impl_->lastDrawnWorldMax});
    }
    return !outBoxes.empty();
}

bool HairRenderer::worldBounds(glm::vec3& outMin, glm::vec3& outMax) const {
    std::vector<std::pair<glm::vec3, glm::vec3>> boxes;
    if (!worldShadowBoxes(boxes)) return false;
    glm::vec3 lo(std::numeric_limits<float>::infinity());
    glm::vec3 hi(-std::numeric_limits<float>::infinity());
    for (const auto& [bLo, bHi] : boxes) {
        lo = glm::min(lo, bLo);
        hi = glm::max(hi, bHi);
    }
    outMin = lo;
    outMax = hi;
    return true;
}

void HairRenderer::recordDeform(VkCommandBuffer cmd) {
    auto& d = *impl_;
    d.activeLod = resolveHairLod({d.sim.strandCount(), d.cfg.activeStrandCount, d.cfg.domSize, d.cfg.domStride});

    // If the solver resumed from suspension without a pose yet, skip strand draw and proxy update
    // until a step()/reset() supplies the current pose so strands never appear at an old head location.
    if (d.sim.waitingForResetPose()) {
        d.currCropRect = {0u, 0u, 0u, 0u};
        d.frameActive = false;
        d.frameDomActive = false;
        d.proxyInstActive = false;
        HairParamsGpu params{};
        d.activeParams = params;
        vkCmdUpdateBuffer(cmd, d.paramsBuf.handle, 0, sizeof(params), &params);
        memoryBarrier(cmd,
                      VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_UNIFORM_READ_BIT);
        return;
    }

    // 1. Run queued hair solver ticks, optional pre-display hook (e.g. poison test), and display expand + proxy deform.
    d.sim.recordSolve(cmd);
    if (d.preDisplayHook) {
        auto hook = std::move(d.preDisplayHook);
        d.preDisplayHook = nullptr;
        hook(cmd);
    }
    if (d.cfg.visible && d.activeLod.activeStrands > 0u) {
        d.sim.recordDisplay(cmd, d.cfg.displayAlpha, d.activeLod.activeStrands);
    } else if (d.cfg.visible) {
        // Still advance HairSimGpu::displayHead / prevDisplayHead when zero strands are drawn
        // so the RT proxy instance transform tracks head motion without dispatching strand expansion.
        d.sim.recordExpand(cmd, d.cfg.displayAlpha, 0u);
        d.sim.recordProxyDeform(cmd, d.cfg.displayAlpha);
    }

    // 2. Capture the newly-swapped render position buffer slot and updated head transforms.
    d.activeRenderSlot = (d.sim.renderPositions().handle == d.renderPosBuf[0]->handle) ? 0u : 1u;
    const glm::mat4 head = d.sim.headTransform();
    const glm::mat4 prevHead = d.sim.previousHeadTransform();

    // Record the exact drawn world box so the next frame's shadow dirty list still covers the vacated
    // shadow after a >1.5 m solver reset (teleport), hide, or detach.
    if (d.cfg.visible && d.sim.strandCount() > 0u) {
        glm::vec3 wLo(std::numeric_limits<float>::infinity());
        glm::vec3 wHi(-std::numeric_limits<float>::infinity());
        const glm::vec3 bMin = d.liveLocalMin - glm::vec3(0.08f);
        const glm::vec3 bMax = d.liveLocalMax + glm::vec3(0.08f);
        for (int ci = 0; ci < 8; ++ci) {
            const glm::vec3 p{ci & 1 ? bMax.x : bMin.x, ci & 2 ? bMax.y : bMin.y, ci & 4 ? bMax.z : bMin.z};
            const glm::vec3 w = glm::vec3(head * glm::vec4(p, 1.0f));
            wLo = glm::min(wLo, w);
            wHi = glm::max(wHi, w);
        }
        if (isFiniteVec3(wLo) && isFiniteVec3(wHi)) {
            d.lastDrawnWorldMin = wLo;
            d.lastDrawnWorldMax = wHi;
            d.hasLastDrawnWorldBox = true;
        }
    }

    // 3. Compute exact screen crop clamped to cropAlloc, and sun-space DOM orthographic projection.
    glm::uvec4 crop{0u, 0u, 0u, 0u};
    if (d.cfg.visible && d.activeLod.activeStrands > 0u && d.view.screenCompositeEnabled) {
        crop = computeHairScreenCrop(d.view.vp, head, d.liveLocalMin, d.liveLocalMax,
                                     d.renderSize.width, d.renderSize.height);
        crop.z = std::min(crop.z, d.cropAlloc.width);
        crop.w = std::min(crop.w, d.cropAlloc.height);
        if (crop.x + crop.z > d.renderSize.width) crop.x = d.renderSize.width - crop.z;
        if (crop.y + crop.w > d.renderSize.height) crop.y = d.renderSize.height - crop.w;
    }
    d.currCropRect = crop;
    d.frameActive = d.cfg.visible && d.activeLod.activeStrands > 0u && d.view.screenCompositeEnabled &&
                    crop.z > 0u && crop.w > 0u;
    d.frameDomActive = d.cfg.visible && d.activeLod.activeStrands > 0u &&
                       d.activeLod.domSize > 0u && d.view.sunIrradiance > 0.0f && d.view.shadowsEnabled;

    glm::mat4 lightVP{1.0f};
    float domDepthSpan = 0.90f;
    float domTexelSizeM = 0.001f;
    glm::vec3 worldCenter{0.0f};
    float worldRadius = 0.30f;
    d.computeDomMatrix(head, d.activeLod.domSize, lightVP, domDepthSpan, domTexelSizeM, worldCenter, worldRadius);

    const bool hasPrevDim = d.prevRenderSize.width > 0u && d.prevRenderSize.height > 0u;
    const bool resetHist = d.forceResetHistory || d.cfg.resetHistory || !d.view.historyValid || !hasPrevDim;
    const uint32_t flags = (d.frameActive ? 1u : 0u) |
                           (resetHist ? 2u : 0u) |
                           (d.frameDomActive ? 4u : 0u) |
                           (d.view.opticsGlintSource && d.view.opticsGlintTarget ? 8u : 0u);
    const uint32_t prevH = 1u - d.histSlot;

    HairParamsGpu hp{};
    hp.headTransform = head;
    hp.prevHeadTransform = prevHead;
    hp.currUnjitteredVP = d.view.unjitteredVP;
    hp.lightVP = lightVP;
    hp.baseAlbedoRough = {glm::clamp(d.cfg.material.baseAlbedo, glm::vec3(1e-4f), glm::vec3(0.98f)),
                          std::clamp(d.cfg.material.baseRoughness, 0.15f, 0.95f)};
    hp.shadingTuning = {std::clamp(d.cfg.material.pigmentVariation, 0.0f, 0.8f),
                        std::max(0.0f, d.cfg.material.multipleScatterGain),
                        std::clamp(d.cfg.material.forwardScatterFraction, 0.0f, 0.85f),
                        d.activeLod.denseWidthScale};
    hp.domInfo = {domDepthSpan, domTexelSizeM,
                  std::clamp(d.cfg.material.taaBlendMin, 0.04f, 0.5f),
                  std::clamp(d.cfg.material.taaBlendMax, 0.04f, 1.0f)};
    hp.headCenterBound = {worldCenter, worldRadius};
    hp.counts = {d.activeLod.activeStrands, d.sim.pointsPerStrand(), d.activeLod.domSize, d.activeLod.domStride};
    hp.proxyCounts = {d.sim.proxyOpaqueIndexCount(), d.sim.proxyMaskedIndexCount(), d.sim.proxyVertexCount(), flags};
    hp.cropRect = crop;
    hp.prevCropRect = d.prevCropRect;
    hp.allocExtents = {d.cropAlloc.width, d.cropAlloc.height,
                       d.hairHistory[prevH].extent.width, d.hairHistory[prevH].extent.height};
    hp.prevRenderSize = {hasPrevDim ? d.prevRenderSize.width : d.renderSize.width,
                         hasPrevDim ? d.prevRenderSize.height : d.renderSize.height, 0u, 0u};
    d.activeParams = hp;

    vkCmdUpdateBuffer(cmd, d.paramsBuf.handle, 0, sizeof(hp), &hp);
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_UNIFORM_READ_BIT);

    // 4. Compute live deformed proxy AABB/surface-area and active render-strand AABB (read back next frame).
    const uint32_t totalProxyTris = (d.sim.proxyOpaqueIndexCount() + d.sim.proxyMaskedIndexCount()) / 3u;
    const bool runProxyBounds = d.cfg.visible && totalProxyTris > 0u;
    const bool runStrandBounds = d.cfg.visible && d.activeLod.activeStrands > 0u && d.sim.pointsPerStrand() > 0u;
    if (runProxyBounds || runStrandBounds) {
        const std::array<uint32_t, 16> initBounds{
            0xffffffffu, 0xffffffffu, 0xffffffffu, 0u, 0u, 0u, 0u, 0u,
            0xffffffffu, 0xffffffffu, 0xffffffffu, 0u, 0u, 0u, 0u, 0u
        };
        vkCmdUpdateBuffer(cmd, d.proxyBoundsBuf.handle, 0, sizeof(initBounds), initBounds.data());
        memoryBarrier(cmd,
                      VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        if (runProxyBounds) {
            d.bindSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.proxyBoundsPipe);
            vkCmdDispatch(cmd, (totalProxyTris + 63u) / 64u, 1u, 1u);
        }
        if (runStrandBounds) {
            d.bindSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.strandBoundsPipe);
            vkCmdDispatch(cmd, (d.activeLod.activeStrands + 63u) / 64u, 1u, 1u);
        }
        memoryBarrier(cmd,
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferCopy cp{0, 0, d.proxyBoundsBuf.bytes};
        vkCmdCopyBuffer(cmd, d.proxyBoundsBuf.handle, d.proxyBoundsReadback.handle, 1, &cp);
        memoryBarrier(cmd,
                      VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        d.proxyBoundsValid = true;
    }

    d.recordPoisonMargins(cmd, d.histSlot, prevH, crop, d.prevCropRect);

    d.forceResetHistory = false;
    d.prevCropRect = d.frameActive ? crop : glm::uvec4{0u, 0u, 0u, 0u};
    d.prevRenderSize = d.renderSize;
}

void HairRenderer::recordProxyBlas(VkCommandBuffer cmd) {
    auto& d = *impl_;
    d.proxyInstActive = false;
    if (!d.cfg.visible || d.sim.waitingForResetPose() || !d.proxyBlas.valid) return;

    const bool rebuild = d.rebuildTracker.shouldRebuild(d.lastMeasuredSurfaceArea, d.topologyKey);
    d.proxyBlas.record(cmd, rebuild);
    if (rebuild) ++d.rebuildCount;
    else ++d.refitCount;

    const glm::mat4 head = d.sim.headTransform();
    d.proxyInst = {};
    d.proxyInst.instanceCustomIndex = kProxyInstanceId;
    d.proxyInst.mask = kProxyInstanceMask;
    d.proxyInst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    d.proxyInst.accelerationStructureReference = d.proxyBlas.address;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 4; ++col)
            d.proxyInst.transform.matrix[row][col] = head[col][row];
    d.proxyInstActive = true;
}

std::span<const VkAccelerationStructureInstanceKHR> HairRenderer::proxyInstances() const {
    if (!impl_->proxyInstActive) return {};
    return {&impl_->proxyInst, 1u};
}

void HairRenderer::recordDom(VkCommandBuffer cmd) {
    auto& d = *impl_;
    if (!d.frameDomActive) return;
    const uint32_t domSize = d.activeLod.domSize;
    const uint32_t pts = d.sim.pointsPerStrand();
    if (domSize == 0u || pts < 2u) return;
    const uint32_t totalSegs = d.activeLod.activeStrands * (pts - 1u);

    d.bindSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.domClearPipe);
    vkCmdDispatch(cmd, (domSize + 7u) / 8u, (domSize + 7u) / 8u, 1u);
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    d.bindSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.domFrontPipe);
    vkCmdDispatch(cmd, (totalSegs + 63u) / 64u, 1u, 1u);
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    d.bindSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.domAccumPipe);
    vkCmdDispatch(cmd, (totalSegs + 63u) / 64u, 1u, 1u);
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

void HairRenderer::recordOpticalDepth(VkCommandBuffer cmd, VkImageView opaqueDepthView) {
    auto& d = *impl_;
    if (!d.frameActive) {
        if (d.optDepth.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            d.optDepth.transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, true);
        }
        return;
    }

    const uint32_t pts = d.sim.pointsPerStrand();
    const uint32_t totalSegs = pts >= 2u ? d.activeLod.activeStrands * (pts - 1u) : 0u;
    const glm::uvec4 crop = d.currCropRect;

    const bool discardOpt = d.optDepth.layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    d.optDepth.transition(cmd, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                          discardOpt ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                          discardOpt ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_TRANSFER_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                          VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, discardOpt);

    auto colAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
    colAtt.imageView = d.optDepth.view;
    colAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    auto depAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
    depAtt.imageView = opaqueDepthView;
    depAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    depAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    depAtt.storeOp = VK_ATTACHMENT_STORE_OP_NONE;

    auto ri = vkInfo<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
    ri.renderArea = {{static_cast<int32_t>(crop.x), static_cast<int32_t>(crop.y)}, {crop.z, crop.w}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &colAtt;
    ri.pDepthAttachment = &depAtt;

    vkCmdBeginRendering(cmd, &ri);
    VkViewport vp{0.0f, 0.0f, static_cast<float>(d.renderSize.width), static_cast<float>(d.renderSize.height), 0.0f, 1.0f};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &ri.renderArea);
    d.bindSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d.optDepthPipe);
    if (totalSegs > 0u) vkCmdDraw(cmd, totalSegs * 6u, 1u, 0u, 0u);
    vkCmdEndRendering(cmd);

    d.optDepth.transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                          VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

void HairRenderer::recordVisibility(VkCommandBuffer cmd) {
    auto& d = *impl_;
    if (!d.frameActive) {
        if (d.msaaId.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            d.msaaId.transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, true);
        }
        if (d.msaaDepth.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            d.msaaDepth.transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                   VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, true);
        }
        return;
    }

    const uint32_t pts = d.sim.pointsPerStrand();
    const uint32_t totalSegs = pts >= 2u ? d.activeLod.activeStrands * (pts - 1u) : 0u;
    const glm::uvec4 crop = d.currCropRect;
    const VkRect2D area{{0, 0}, {crop.z, crop.w}};
    const VkViewport vp{0.0f, 0.0f, static_cast<float>(crop.z), static_cast<float>(crop.w), 0.0f, 1.0f};

    // Pass 1: seed cropped 4x MSAA depth buffer from 1x opaque scene depth.
    const bool discardDepth = d.msaaDepth.layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    d.msaaDepth.transition(cmd, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                           discardDepth ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           discardDepth ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                           discardDepth);
    {
        auto depAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        depAtt.imageView = d.msaaDepth.view;
        depAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depAtt.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        depAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        auto ri = vkInfo<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
        ri.renderArea = area;
        ri.layerCount = 1;
        ri.pDepthAttachment = &depAtt;

        vkCmdBeginRendering(cmd, &ri);
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &area);
        d.bindSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d.seedDepthPipe);
        vkCmdDraw(cmd, 3u, 1u, 0u, 0u);
        vkCmdEndRendering(cmd);
    }

    // Ensure seeded 4x depth is visible to early-Z before strand rasterization.
    d.msaaDepth.transition(cmd, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                           VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                           VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);

    // Pass 2: 4x MSAA strand segment ID + reversed-Z depth pass.
    const bool discardId = d.msaaId.layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    d.msaaId.transition(cmd, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                        discardId ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                        discardId ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                        discardId ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                                  : (VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT),
                        discardId);
    {
        auto idAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        idAtt.imageView = d.msaaId.view;
        idAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        idAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        idAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        auto depAtt = vkInfo<VkRenderingAttachmentInfo>(VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO);
        depAtt.imageView = d.msaaDepth.view;
        depAtt.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
        depAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        depAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        auto ri = vkInfo<VkRenderingInfo>(VK_STRUCTURE_TYPE_RENDERING_INFO);
        ri.renderArea = area;
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &idAtt;
        ri.pDepthAttachment = &depAtt;

        vkCmdBeginRendering(cmd, &ri);
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &area);
        d.bindSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d.visPipe);
        if (totalSegs > 0u) vkCmdDraw(cmd, totalSegs * 6u, 1u, 0u, 0u);
        vkCmdEndRendering(cmd);
    }

    d.msaaId.transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    d.msaaDepth.transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

void HairRenderer::recordIndirectTiles(VkCommandBuffer cmd) {
    auto& d = *impl_;
    const uint32_t currH = d.histSlot;
    const uint32_t prevH = 1u - d.histSlot;
    if (!d.frameActive) {
        if (d.indirectTile[currH].layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            d.indirectTile[currH].transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                             VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                                             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                             VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, true);
        }
        return;
    }

    if (d.indirectTile[prevH].layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        d.indirectTile[prevH].transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                         VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, true);
    }

    const uint32_t tilesX = (d.currCropRect.z + 7u) / 8u;
    const uint32_t tilesY = (d.currCropRect.w + 7u) / 8u;

    const bool discardTile = d.indirectTile[currH].layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    d.indirectTile[currH].transition(cmd, VK_IMAGE_LAYOUT_GENERAL,
                                     discardTile ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                                     discardTile ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                     discardTile);
    d.bindSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.indirectTilePipe);
    vkCmdDispatch(cmd, (tilesX + 7u) / 8u, (tilesY + 7u) / 8u, 1u);
    d.indirectTile[currH].transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

void HairRenderer::recordResolve(VkCommandBuffer cmd) {
    auto& d = *impl_;
    if (!d.frameActive) {
        if (d.hairRaw.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            d.hairRaw.transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                 VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, true);
        }
        if (d.hairMotion.layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            d.hairMotion.transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, true);
        }
        return;
    }

    const bool discardRaw = d.hairRaw.layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    d.hairRaw.transition(cmd, VK_IMAGE_LAYOUT_GENERAL,
                         discardRaw ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                         discardRaw ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, discardRaw);
    const bool discardMot = d.hairMotion.layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    d.hairMotion.transition(cmd, VK_IMAGE_LAYOUT_GENERAL,
                            discardMot ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                            discardMot ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_TRANSFER_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, discardMot);

    d.bindSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.resolvePipe);
    vkCmdDispatch(cmd, (d.currCropRect.z + 7u) / 8u, (d.currCropRect.w + 7u) / 8u, 1u);

    d.hairRaw.transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    d.hairMotion.transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

void HairRenderer::recordTaaAndComposite(VkCommandBuffer cmd) {
    auto& d = *impl_;
    const uint32_t currH = d.histSlot;
    const uint32_t prevH = 1u - d.histSlot;

    if (d.frameActive) {
        if (d.hairHistory[prevH].layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            d.hairHistory[prevH].transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, true);
        }
        if (d.hairTag[prevH].layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            d.hairTag[prevH].transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, true);
        }

        const bool discardHist = d.hairHistory[currH].layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        d.hairHistory[currH].transition(cmd, VK_IMAGE_LAYOUT_GENERAL,
                                        discardHist ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                                        discardHist ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                        discardHist);
        const bool discardTag = d.hairTag[currH].layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        d.hairTag[currH].transition(cmd, VK_IMAGE_LAYOUT_GENERAL,
                                    discardTag ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                                    discardTag ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                    discardTag);

        d.bindSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.taaPipe);
        vkCmdDispatch(cmd, (d.currCropRect.z + 7u) / 8u, (d.currCropRect.w + 7u) / 8u, 1u);

        d.hairHistory[currH].transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        d.hairTag[currH].transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    } else if (d.hairHistory[currH].layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        d.hairHistory[currH].transition(cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, true);
    }

    // Composite resolved premultiplied hair over linear opaque Resolved HDR into Composited before Bloom
    // (and copy/attenuate clear-layer eye glints into Composited glint when present).
    d.bindSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.compositePipe);
    vkCmdDispatch(cmd, (d.renderSize.width + 7u) / 8u, (d.renderSize.height + 7u) / 8u, 1u);
}

uint32_t HairRenderer::proxyRebuildCount() const { return impl_->rebuildCount; }
uint32_t HairRenderer::proxyRefitCount() const { return impl_->refitCount; }
glm::uvec4 HairRenderer::lastCropRect() const { return impl_->currCropRect; }
glm::uvec2 HairRenderer::allocatedCropExtent() const { return {impl_->cropAlloc.width, impl_->cropAlloc.height}; }
uint32_t HairRenderer::targetAllocationCount() const { return impl_->targetAllocations; }
size_t HairRenderer::targetVramBytes() const {
    const auto& d = *impl_;
    return static_cast<size_t>(
        d.optDepth.allocBytes + d.msaaId.allocBytes + d.msaaDepth.allocBytes +
        d.hairRaw.allocBytes + d.hairMotion.allocBytes +
        d.indirectTile[0].allocBytes + d.indirectTile[1].allocBytes +
        d.hairHistory[0].allocBytes + d.hairHistory[1].allocBytes +
        d.hairTag[0].allocBytes + d.hairTag[1].allocBytes);
}
float HairRenderer::lastDomTexelSizeMeters() const { return impl_->lastDomTexelSizeM; }
float HairRenderer::lastDomRadiusMeters() const { return impl_->quantizedDomRadius; }

HairRenderer::TargetNonFiniteCounts HairRenderer::countNonFiniteTargets() {
    auto& d = *impl_;
    TargetNonFiniteCounts out{};
    const uint32_t currH = d.histSlot;

    auto countImage = [&](HairImage& img, VkExtent2D roi, uint32_t* lastCol = nullptr, uint32_t* lastRow = nullptr) -> uint32_t {
        if (!img.image || img.layout == VK_IMAGE_LAYOUT_UNDEFINED || roi.width == 0u || roi.height == 0u) return 0u;
        const uint32_t w = std::min(roi.width, img.extent.width);
        const uint32_t h = std::min(roi.height, img.extent.height);
        if (w == 0u || h == 0u) return 0u;
        const VkDeviceSize bytes = VkDeviceSize(w) * h * 8u;
        Buffer rb;
        rb.create(d.gpu, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);

        const VkImageLayout saved = img.layout;
        VkCommandBuffer cmd = d.gpu.begin();
        img.transition(cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                       VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        VkBufferImageCopy cp{};
        cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.imageExtent = {w, h, 1u};
        vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.handle, 1, &cp);
        img.transition(cmd, saved,
                       VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                       VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        memoryBarrier(cmd,
                      VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
        d.gpu.finish();

        const auto* px = static_cast<const uint16_t*>(rb.read());
        uint32_t bad = 0u;
        for (uint32_t y = 0u; y < h; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                const size_t i = size_t(y) * w + x;
                const uint16_t r = px[i * 4 + 0], g = px[i * 4 + 1], b = px[i * 4 + 2], a = px[i * 4 + 3];
                if ((r & 0x7c00u) == 0x7c00u || (g & 0x7c00u) == 0x7c00u ||
                    (b & 0x7c00u) == 0x7c00u || (a & 0x7c00u) == 0x7c00u) {
                    ++bad;
                } else if (lastCol && (a & 0x7fffu) != 0u) {
                    if (x + 1u == w) ++(*lastCol);
                    if (y + 1u == h) ++(*lastRow);
                }
            }
        }
        return bad;
    };

    const VkExtent2D cropExt{d.currCropRect.z, d.currCropRect.w};
    const VkExtent2D tileExt{(cropExt.width + 7u) / 8u, (cropExt.height + 7u) / 8u};
    out.rawPixels = countImage(d.hairRaw, cropExt, &out.rawLastColCovered, &out.rawLastRowCovered);
    out.historyPixels = countImage(d.hairHistory[currH], cropExt);
    out.indirectTilePixels = countImage(d.indirectTile[currH], tileExt);
    return out;
}

void HairRenderer::poisonHistoryTargets() {
    auto& d = *impl_;
    const uint32_t currH = d.histSlot;
    auto& img = d.hairHistory[currH];
    if (!img.image || d.currCropRect.z == 0u || d.currCropRect.w == 0u) return;

    const uint32_t w = std::min(d.currCropRect.z, img.extent.width);
    const uint32_t h = std::min(d.currCropRect.w, img.extent.height);
    const uint32_t px = w / 4u, py = h / 4u;
    const uint32_t pw = std::max(1u, w / 2u), ph = std::max(1u, h / 2u);

    std::vector<uint16_t> bad(size_t(pw) * ph * 4u);
    for (size_t i = 0; i < size_t(pw) * ph; ++i) {
        bad[i * 4 + 0] = 0x7e00u; // qNaN
        bad[i * 4 + 1] = 0x7c00u; // +Inf
        bad[i * 4 + 2] = 0xfc00u; // -Inf
        bad[i * 4 + 3] = 0x7e01u; // qNaN alpha
    }
    Buffer staging;
    staging.create(d.gpu, bad.size() * sizeof(uint16_t), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
    staging.write(bad.data(), bad.size() * sizeof(uint16_t));

    const VkImageLayout saved = img.layout == VK_IMAGE_LAYOUT_UNDEFINED
                              ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : img.layout;
    VkCommandBuffer cmd = d.gpu.begin();
    img.transition(cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkBufferImageCopy cp{};
    cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cp.imageOffset = {static_cast<int32_t>(px), static_cast<int32_t>(py), 0};
    cp.imageExtent = {pw, ph, 1u};
    vkCmdCopyBufferToImage(cmd, staging.handle, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
    img.transition(cmd, saved,
                   VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    d.gpu.finish();
}

HairRenderer::HistoryAgeStats HairRenderer::readHistoryAgeStats() {
    auto& d = *impl_;
    HistoryAgeStats out{};
    const uint32_t currH = d.histSlot;
    auto& img = d.hairTag[currH];
    if (!img.image || img.layout == VK_IMAGE_LAYOUT_UNDEFINED ||
        d.currCropRect.z == 0u || d.currCropRect.w == 0u) {
        return out;
    }
    const uint32_t w = std::min(d.currCropRect.z, img.extent.width);
    const uint32_t h = std::min(d.currCropRect.w, img.extent.height);
    if (w == 0u || h == 0u) return out;

    Buffer rb;
    rb.create(d.gpu, VkDeviceSize(w) * h * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
    const VkImageLayout saved = img.layout;
    VkCommandBuffer cmd = d.gpu.begin();
    img.transition(cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    VkBufferImageCopy cp{};
    cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cp.imageExtent = {w, h, 1u};
    vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.handle, 1, &cp);
    img.transition(cmd, saved,
                   VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    memoryBarrier(cmd,
                  VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    d.gpu.finish();

    const auto* tags = static_cast<const uint32_t*>(rb.read());
    const size_t n = size_t(w) * h;
    uint64_t ageSum = 0u;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t age = (tags[i] >> 16u) & 63u;
        if (age > 0u) {
            ++out.coveredPixels;
            if (age >= 2u) ++out.preservedPixels;
            out.maxAge = std::max(out.maxAge, age);
            ageSum += age;
        }
    }
    if (out.coveredPixels > 0u) {
        out.meanAge = static_cast<double>(ageSum) / static_cast<double>(out.coveredPixels);
    }
    return out;
}
} // namespace tatara
