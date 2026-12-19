#pragma once
#include "world.hpp"
#include <memory>

namespace tatara {
class Acceleration {
public:
    explicit Acceleration(Gpu& gpu) : gpu_(gpu) {}
    ~Acceleration();
    Acceleration(const Acceleration&) = delete;
    Acceleration& operator=(const Acceleration&) = delete;
    void create(const World& world);
    void reserve(uint32_t capacity);
    void update(VkCommandBuffer cmd, const World& world,
                std::span<const VkAccelerationStructureInstanceKHR> extraInstances = {});
    void invalidateTop() { built = false; }
    uint32_t capacity() const { return instanceCapacity; }
    uint64_t topBuildCount() const { return topBuildCount_; }
    VkAccelerationStructureKHR handle() const { return top.handle; }

private:
    struct Structure {
        VkAccelerationStructureKHR handle{};
        VkDeviceAddress address{};
        Buffer storage;
        VkAccelerationStructureGeometryKHR geometry{};
        VkAccelerationStructureBuildGeometryInfoKHR build{};
        VkAccelerationStructureBuildRangeInfoKHR range{};
        VkDeviceSize updateScratchSize{};
        VkDeviceSize allocate(Gpu& gpu, VkAccelerationStructureTypeKHR type, uint32_t count, bool update);
        void record(VkCommandBuffer cmd, VkDeviceAddress scratch, bool refit);
    };
    VkDeviceAddress aligned(const Buffer& buffer) const;
    Gpu& gpu_;
    Structure top;
    std::vector<std::unique_ptr<Structure>> bottoms;
    std::vector<size_t> dynamicBottoms;
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> batchBuilds;
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> batchRanges;
    std::vector<VkAccelerationStructureInstanceKHR> instances;
    Buffer instanceData, scratch;
    VkDeviceSize alignment{}, refitBytes{};
    uint32_t instanceCapacity{};
    uint64_t topBuildCount_{};
    bool built = false;
};
} // namespace tatara
