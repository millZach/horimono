#include "image.hpp"
#include "buffer.hpp"
#include <tatara/assets.hpp>
#include <bit>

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

void Image::uploadRgba(VkExtent2D size, std::span<const std::byte> rgba, uint32_t layers, uint32_t levels) {
    if (rgba.size() != size_t(size.width) * size.height * layers * 4) throw std::logic_error("Texture size mismatch");
    upload(size, VK_FORMAT_R8G8B8A8_UNORM, rgba, layers, levels);
}

void Image::uploadBlocks(const Texture& texture) {
    if (texture.blocks.size() != textureBytes(texture.size)) throw std::logic_error("Invalid BC mip chain");
    VkFormat pixels = VK_FORMAT_BC7_UNORM_BLOCK;
    if (texture.format == TextureFormat::bc7Srgb) pixels = VK_FORMAT_BC7_SRGB_BLOCK;
    if (texture.format == TextureFormat::bc5) pixels = VK_FORMAT_BC5_UNORM_BLOCK;
    upload({texture.size, texture.size}, pixels, texture.blocks, 1, std::bit_width(texture.size));
}

void Image::upload(VkExtent2D size, VkFormat pixelFormat, std::span<const std::byte> data,
                   uint32_t layers, uint32_t levels) {
    const bool compressed = pixelFormat != VK_FORMAT_R8G8B8A8_UNORM;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!compressed) usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    create(size, pixelFormat, usage, layers, levels);
    Buffer staging;
    staging.create(gpu_, data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
    staging.write(data.data(), data.size());
    auto cmd = gpu_.begin();
    auto transition = [&](uint32_t first, uint32_t count, VkImageLayout from, VkImageLayout to) {
        auto barrier = vkInfo<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, first, count, 0, layers};
        barrier.oldLayout = from;
        barrier.newLayout = to;
        if (from != VK_IMAGE_LAYOUT_UNDEFINED) {
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        }
        if (to == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        } else {
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        }
        auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
    };
    transition(0, levels, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    if (compressed) {
        // Copy the entire chain verbatim. Sub-block levels still occupy a
        // full block but the image extent is the actual mip size.
        std::vector<VkBufferImageCopy> copies(levels);
        VkDeviceSize offset = 0;
        for (uint32_t i = 0; i < levels; ++i) {
            const auto side = size.width >> i;
            copies[i].bufferOffset = offset;
            copies[i].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i, 0, 1};
            copies[i].imageExtent = {side, side, 1};
            offset += mipBytes(side);
        }
        vkCmdCopyBufferToImage(cmd, staging.handle, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, levels, copies.data());
        transition(0, levels, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        gpu_.finish();
        return;
    }
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
    copy.imageExtent = {size.width, size.height, 1};
    vkCmdCopyBufferToImage(cmd, staging.handle, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    for (uint32_t i = 0; i < levels; ++i) {
        transition(i, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        if (i + 1 == levels) break;
        auto width = static_cast<int32_t>(size.width >> i);
        auto height = static_cast<int32_t>(size.height >> i);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i, 0, layers};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i + 1, 0, layers};
        blit.srcOffsets[1] = {width, height, 1};
        blit.dstOffsets[1] = {width / 2, height / 2, 1};
        vkCmdBlitImage(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
    }
    transition(0, levels, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    gpu_.finish();
}

Image::~Image() {
    vkDestroyImageView(gpu_.device, view, nullptr);
    if (image) vmaDestroyImage(gpu_.allocator, image, allocation);
}
} // namespace tatara
