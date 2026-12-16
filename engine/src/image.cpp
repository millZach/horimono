#include "image.hpp"

namespace tatara {
VkImageAspectFlags aspect(VkFormat format) {
    return format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}

void Image::create(VkExtent2D size, VkFormat pixelFormat, VkImageUsageFlags usage, uint32_t layers, uint32_t levels) {
    format = pixelFormat;
    auto info = vkInfo<VkImageCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
    info.imageType = VK_IMAGE_TYPE_2D;
    info.extent = {size.width, size.height, 1};
    info.format = format;
    info.mipLevels = levels;
    info.arrayLayers = layers;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.usage = usage;
    VmaAllocationCreateInfo memory{};
    memory.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    VK_CHECK(vmaCreateImage(gpu_.allocator, &info, &memory, &image, &allocation, nullptr));

    // Transfer-only scratch images need no image view.
    if (usage & (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)) {
        auto details = vkInfo<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
        details.image = image;
        details.viewType = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        details.format = format;
        details.subresourceRange = {aspect(format), 0, levels, 0, layers};
        VK_CHECK(vkCreateImageView(gpu_.device, &details, nullptr, &view));
    }
}

Image::~Image() {
    vkDestroyImageView(gpu_.device, view, nullptr);
    if (image) vmaDestroyImage(gpu_.allocator, image, allocation);
}
} // namespace tatara
