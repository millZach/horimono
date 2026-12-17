#pragma once
#include "gpu.hpp"
#include <span>

namespace tatara {
struct Texture;
struct ImageView {
    VkImage image{};
    VkImageView view{};
    VkFormat format{};
};

class Image : public ImageView {
public:
    explicit Image(Gpu& gpu) : gpu_(gpu) {}
    ~Image();
    Image(const Image&) = delete;
    Image& operator=(const Image&) = delete;
    void create(VkExtent2D size, VkFormat pixelFormat, VkImageUsageFlags usage,
                uint32_t layers = 1, uint32_t levels = 1);
    void uploadRgba(VkExtent2D size, std::span<const std::byte> rgba, uint32_t layers = 1, uint32_t levels = 1);
    void uploadBlocks(const Texture& texture);
private:
    void upload(VkExtent2D size, VkFormat pixelFormat, std::span<const std::byte> data,
                uint32_t layers, uint32_t levels);
    Gpu& gpu_;
    VmaAllocation allocation{};
};

VkImageAspectFlags aspect(VkFormat format);
} // namespace tatara
