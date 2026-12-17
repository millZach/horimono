#pragma once
#include "gpu.hpp"
#include <span>

namespace tatara {
enum class Memory { device, upload, readback };

class Buffer {
public:
    Buffer() = default;
    ~Buffer();
    void reset();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void create(Gpu& gpu, VkDeviceSize size, VkBufferUsageFlags usage, Memory kind = Memory::device);
    void write(const void* data, size_t size, size_t offset = 0);
    void* read();
    void upload(Gpu& gpu, std::span<const std::byte> data, VkBufferUsageFlags usage);
    void upload(Gpu& gpu, const Buffer& staging, VkBufferUsageFlags usage);
    VkDeviceAddress address() const;

    VkBuffer handle{};
    VkDeviceSize bytes{};
private:
    Gpu* gpu_{};
    VmaAllocation allocation{};
    void* mapped{};
};
} // namespace tatara
