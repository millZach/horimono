#pragma once
#include "gpu.hpp"

namespace tatara {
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
private:
    Gpu& gpu_;
    VmaAllocation allocation{};
};

VkImageAspectFlags aspect(VkFormat format);
} // namespace tatara
