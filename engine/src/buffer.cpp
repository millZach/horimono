#include "buffer.hpp"
#include <cstring>

namespace tatara {
Buffer::~Buffer() { reset(); }

void Buffer::reset() {
    if (handle) vmaDestroyBuffer(gpu_->allocator, handle, allocation);
    handle = {};
    mapped = nullptr;
    bytes = 0;
}

void Buffer::create(Gpu& gpu, VkDeviceSize size, VkBufferUsageFlags usage, Memory kind) {
    if (!size || handle) throw std::logic_error("Invalid buffer creation");
    gpu_ = &gpu;
    bytes = size;
    auto info = vkInfo<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    info.size = size;
    info.usage = usage;
    VmaAllocationCreateInfo memory{};
    memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (kind != Memory::device) {
        memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        memory.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
            (kind == Memory::upload ? VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
                                    : VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
    }
    VmaAllocationInfo result{};
    VK_CHECK(vmaCreateBuffer(gpu.allocator, &info, &memory, &handle, &allocation, &result));
    mapped = result.pMappedData;
}

void Buffer::write(const void* data, size_t size, size_t offset) {
    if (!mapped || offset > bytes || size > bytes - offset) throw std::logic_error("Invalid buffer write");
    std::memcpy(static_cast<std::byte*>(mapped) + offset, data, size);
    VK_CHECK(vmaFlushAllocation(gpu_->allocator, allocation, offset, size));
}

void* Buffer::read() {
    if (!mapped) throw std::logic_error("Invalid buffer read");
    VK_CHECK(vmaInvalidateAllocation(gpu_->allocator, allocation, 0, bytes));
    return mapped;
}

VkDeviceAddress Buffer::address() const {
    auto info = vkInfo<VkBufferDeviceAddressInfo>(VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO);
    info.buffer = handle;
    return vkGetBufferDeviceAddress(gpu_->device, &info);
}

void Buffer::upload(Gpu& gpu, std::span<const std::byte> data, VkBufferUsageFlags usage) {
    Buffer staging;
    staging.create(gpu, data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
    staging.write(data.data(), data.size());
    upload(gpu, staging, usage);
}

void Buffer::upload(Gpu& gpu, const Buffer& staging, VkBufferUsageFlags usage) {
    create(gpu, staging.bytes, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    auto cmd = gpu.begin();
    VkBufferCopy region{0, 0, bytes};
    vkCmdCopyBuffer(cmd, staging.handle, handle, 1, &region);
    auto barrier = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
    auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
    gpu.finish();
}
} // namespace tatara
