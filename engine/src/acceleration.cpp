#include "acceleration.hpp"
#include <algorithm>
#include <iostream>

namespace tatara {
namespace {
VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}
// Consecutive builds share scratch storage and the top level reads the
// updated bottom levels. Both dependencies must be visible before reuse.
void afterBuild(VkCommandBuffer cmd) {
    auto barrier = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
    barrier.srcStageMask = barrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}
} // namespace
Acceleration::~Acceleration() {
    vkDestroyAccelerationStructureKHR(gpu_.device, top.handle, nullptr);
    for (auto& s : bottoms)
        if (s) vkDestroyAccelerationStructureKHR(gpu_.device, s->handle, nullptr);
}

VkDeviceSize Acceleration::Structure::allocate(Gpu& gpu, VkAccelerationStructureTypeKHR type, uint32_t count,
                                                bool update) {
    range.primitiveCount = count;
    build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = type;
    build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    if (update) build.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    build.geometryCount = 1;
    build.pGeometries = &geometry;
    auto sizes = vkInfo<VkAccelerationStructureBuildSizesInfoKHR>(
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
    vkGetAccelerationStructureBuildSizesKHR(gpu.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &build, &count, &sizes);
    storage.create(gpu, sizes.accelerationStructureSize, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                                       VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    auto info = vkInfo<VkAccelerationStructureCreateInfoKHR>(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR);
    info.type = type;
    info.size = storage.bytes;
    info.buffer = storage.handle;
    VK_CHECK(vkCreateAccelerationStructureKHR(gpu.device, &info, nullptr, &handle));
    build.dstAccelerationStructure = handle;
    updateScratchSize = sizes.updateScratchSize;
    return std::max(sizes.buildScratchSize, sizes.updateScratchSize);
}

void Acceleration::Structure::record(VkCommandBuffer cmd, VkDeviceAddress scratch, bool refit) {
    build.mode = refit ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.srcAccelerationStructure = refit ? handle : VK_NULL_HANDLE;
    build.scratchData.deviceAddress = scratch;
    const auto* ranges = &range;
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build, &ranges);
}

VkDeviceAddress Acceleration::aligned(const Buffer& buffer) const {
    return (buffer.address() + alignment - 1) & ~(alignment - 1);
}

void Acceleration::create(const World& world) {
    auto limits = vkInfo<VkPhysicalDeviceAccelerationStructurePropertiesKHR>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR);
    auto props = vkInfo<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
    props.pNext = &limits;
    vkGetPhysicalDeviceProperties2(gpu_.physical, &props);
    alignment = std::max<VkDeviceSize>(1, limits.minAccelerationStructureScratchOffsetAlignment);
    constexpr VkBufferUsageFlags work = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    // One BLAS per batch, updatable on skinned and active wind geometry. Raster and
    // trace share the same vertex/index buffers, so a hit's primitive ID identifies its material.
    VkDeviceSize largest{}, totalDynamicScratch{}, maxDynamicScratch{}, dynamicStorage{};
    uint32_t dynamicTris = 0;
    for (size_t i = 0; i < world.ranges.size(); ++i) {
        const auto& draw = world.ranges[i];
        if (draw.clear || !draw.indexCount) {
            bottoms.emplace_back();
            continue;
        }
        auto& s = *bottoms.emplace_back(std::make_unique<Structure>());
        s.geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        s.geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        s.geometry.flags = draw.masked ? VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR : VK_GEOMETRY_OPAQUE_BIT_KHR;
        auto& triangles = s.geometry.geometry.triangles;
        triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        triangles.vertexData.deviceAddress = world.vertices.address();
        triangles.vertexStride = sizeof(Vertex);
        triangles.maxVertex = draw.firstVertex + draw.vertexCount - 1;
        triangles.indexType = VK_INDEX_TYPE_UINT32;
        triangles.indexData.deviceAddress = world.indices.address() + draw.firstIndex * sizeof(uint32_t);
        const bool dynamic = draw.staticBefore != UINT32_MAX;
        auto size = s.allocate(gpu_, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, draw.indexCount / 3, dynamic);
        largest = std::max(largest, size);
        if (dynamic) {
            dynamicBottoms.push_back(i);
            const VkDeviceSize slice = alignUp(std::max<VkDeviceSize>(1, s.updateScratchSize), alignment);
            totalDynamicScratch += slice;
            maxDynamicScratch = std::max(maxDynamicScratch, slice);
            dynamicStorage += s.storage.bytes;
            dynamicTris += draw.indexCount / 3;
        }
    }
    constexpr VkDeviceSize batchCap = 16ull * 1024 * 1024;
    refitBytes = std::max(maxDynamicScratch, std::min(totalDynamicScratch, batchCap));
    batchBuilds.reserve(dynamicBottoms.size());
    batchRanges.reserve(dynamicBottoms.size());
    if (dynamicBottoms.size() > 2) {
        std::cout << "Acceleration: " << dynamicBottoms.size() << " dynamic BLASes, " << dynamicTris
                  << " dynamic tris, " << (dynamicStorage / (1024.0 * 1024.0)) << " MiB BLAS, "
                  << (refitBytes / (1024.0 * 1024.0)) << " MiB batched scratch\n";
    }
    Buffer temporary;
    temporary.create(gpu_, largest + alignment, work);
    auto cmd = gpu_.begin();
    for (auto& s : bottoms) {
        if (!s) continue;
        s->record(cmd, aligned(temporary), false);
        afterBuild(cmd);
    }
    gpu_.finish();

    for (auto& s : bottoms) {
        if (!s) continue;
        auto info = vkInfo<VkAccelerationStructureDeviceAddressInfoKHR>(
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR);
        info.accelerationStructure = s->handle;
        s->address = vkGetAccelerationStructureDeviceAddressKHR(gpu_.device, &info);
    }
}

void Acceleration::reserve(uint32_t capacity) {
    vkDestroyAccelerationStructureKHR(gpu_.device, top.handle, nullptr);
    top.handle = {};
    top.storage.reset();
    instanceData.reset();
    scratch.reset();
    instanceCapacity = capacity;
    built = false;
    instanceData.create(gpu_, capacity * sizeof(VkAccelerationStructureInstanceKHR),
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        Memory::upload);
    top.geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    top.geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    auto& data = top.geometry.geometry.instances;
    data.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    data.data.deviceAddress = instanceData.address();
    auto bytes = top.allocate(gpu_, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, capacity, true);
    constexpr VkBufferUsageFlags work = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    scratch.create(gpu_, std::max(bytes, refitBytes) + alignment, work);
}

void Acceleration::update(VkCommandBuffer cmd, const World& world,
                          std::span<const VkAccelerationStructureInstanceKHR> extraInstances) {
    if (!dynamicBottoms.empty()) {
        const VkDeviceAddress base = aligned(scratch);
        batchBuilds.clear();
        batchRanges.clear();
        VkDeviceSize offset = 0;
        auto flush = [&] {
            if (batchBuilds.empty()) return;
            vkCmdBuildAccelerationStructuresKHR(cmd, static_cast<uint32_t>(batchBuilds.size()),
                                                batchBuilds.data(), batchRanges.data());
            afterBuild(cmd);
            batchBuilds.clear();
            batchRanges.clear();
            offset = 0;
        };
        for (size_t i : dynamicBottoms) {
            if (!world.isDynamicActive(i)) continue;
            auto& s = *bottoms[i];
            const VkDeviceSize need = alignUp(std::max<VkDeviceSize>(1, s.updateScratchSize), alignment);
            if (!batchBuilds.empty() && offset + need > refitBytes) flush();
            s.build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
            s.build.srcAccelerationStructure = s.handle;
            s.build.scratchData.deviceAddress = base + offset;
            batchBuilds.push_back(s.build);
            batchRanges.push_back(&s.range);
            offset += need;
        }
        flush();
    }
    // The refit path requires an unchanged primitive count. A different
    // number of placements needs a fresh build, but reuses reserved storage.
    instances.clear();
    instances.reserve(world.draws.size() + extraInstances.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(world.draws.size()); ++i) {
        const auto& draw = world.draws[i];
        const uint32_t mesh = draw.meshIndex();
        if (!bottoms[mesh]) continue;
        auto& instance = instances.emplace_back();
        instance.instanceCustomIndex = i & 0xffffffu;
        instance.mask = 0x01;
        instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        instance.accelerationStructureReference = bottoms[mesh]->address;
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 4; ++col)
                instance.transform.matrix[row][col] = draw.transform[col][row];
    }
    for (const auto& extra : extraInstances) {
        if (instances.size() >= instanceCapacity) break;
        instances.push_back(extra);
    }
    const auto count = static_cast<uint32_t>(instances.size());
    const bool refit = built && count == top.range.primitiveCount;
    top.range.primitiveCount = count;
    if (count) instanceData.write(instances.data(), instances.size() * sizeof(instances.front()));
    top.record(cmd, aligned(scratch), refit);
    if (!refit) ++topBuildCount_;
    built = true;
}
} // namespace tatara
