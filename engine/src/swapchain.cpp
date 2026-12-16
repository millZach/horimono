#include "gpu.hpp"
#include <algorithm>
#include <iostream>

namespace tatara {
Swapchain::~Swapchain() {
    vkDeviceWaitIdle(gpu_.device);
    release();
    vkDestroySemaphore(gpu_.device, acquired, nullptr);
}

void Swapchain::suspend() {
    VK_CHECK(vkDeviceWaitIdle(gpu_.device));
    release();
    dirty = true;
}

void Swapchain::release() {
    for (auto view : views) vkDestroyImageView(gpu_.device, view, nullptr);
    for (auto semaphore : ready) vkDestroySemaphore(gpu_.device, semaphore, nullptr);
    views.clear();
    ready.clear();
    vkDestroySwapchainKHR(gpu_.device, chain, nullptr);
    chain = {};
}

bool Swapchain::resize(uint32_t width, uint32_t height) {
    if (!width || !height) return false;
    if (!dirty && width == extent.width && height == extent.height) return true;

    VkSurfaceCapabilitiesKHR caps{};
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(gpu_.physical, gpu_.surface, &caps));
    auto size = caps.currentExtent;
    if (size.width == UINT32_MAX) {
        size.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        size.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (!size.width || !size.height) return false;

    uint32_t count{};
    VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_.physical, gpu_.surface, &count, nullptr));
    std::vector<VkSurfaceFormatKHR> formats(count);
    VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(gpu_.physical, gpu_.surface, &count, formats.data()));
    if (!count) throw std::runtime_error("No display formats available");
    auto chosen = formats[0];
    for (const auto& f : formats) {
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) &&
            f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen = f;
            break;
        }
    }
    VK_CHECK(vkDeviceWaitIdle(gpu_.device));
    auto info = vkInfo<VkSwapchainCreateInfoKHR>(VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR);
    info.surface = gpu_.surface;
    info.minImageCount = caps.minImageCount + 1;
    if (caps.maxImageCount) info.minImageCount = std::min(info.minImageCount, caps.maxImageCount);
    info.imageFormat = chosen.format;
    info.imageColorSpace = chosen.colorSpace;
    info.imageExtent = size;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.preTransform = caps.currentTransform;
    info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & info.compositeAlpha))
        info.compositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    info.clipped = true;
    info.oldSwapchain = chain;
    VkSwapchainKHR replacement{};
    auto status = vkCreateSwapchainKHR(gpu_.device, &info, nullptr, &replacement);
    if (status == VK_ERROR_OUT_OF_DATE_KHR) {
        release();
        dirty = true;
        return false;
    }
    check(status, "vkCreateSwapchainKHR");
    release();
    chain = replacement;
    format = info.imageFormat;
    extent = info.imageExtent;
    VK_CHECK(vkGetSwapchainImagesKHR(gpu_.device, chain, &count, nullptr));
    images.resize(count);
    VK_CHECK(vkGetSwapchainImagesKHR(gpu_.device, chain, &count, images.data()));
    if (!acquired) acquired = gpu_.semaphore();
    for (auto image : images) {
        auto viewInfo = vkInfo<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
        viewInfo.image = image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = format;
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView view{};
        VK_CHECK(vkCreateImageView(gpu_.device, &viewInfo, nullptr, &view));
        views.push_back(view);
        // Presentation may still own a semaphore after the submission fence.
        // Reuse it only when the corresponding image comes back.
        ready.push_back(gpu_.semaphore());
    }
    dirty = false;
    std::cout << "Swapchain " << extent.width << 'x' << extent.height << std::endl;
    return true;
}

bool Swapchain::acquire() {
    auto status = vkAcquireNextImageKHR(gpu_.device, chain, 50'000'000, acquired, {}, &current);
    if (status == VK_TIMEOUT || status == VK_NOT_READY) return false;
    if (status == VK_ERROR_OUT_OF_DATE_KHR || status == VK_SUBOPTIMAL_KHR) {
        dirty = true;
        return status == VK_SUBOPTIMAL_KHR;
    }
    check(status, "vkAcquireNextImageKHR");
    return true;
}

void Swapchain::present() {
    auto info = vkInfo<VkPresentInfoKHR>(VK_STRUCTURE_TYPE_PRESENT_INFO_KHR);
    info.swapchainCount = 1;
    info.pSwapchains = &chain;
    info.pImageIndices = &current;
    info.waitSemaphoreCount = 1;
    info.pWaitSemaphores = &ready[current];
    auto status = vkQueuePresentKHR(gpu_.queue, &info);
    if (status == VK_SUBOPTIMAL_KHR || status == VK_ERROR_OUT_OF_DATE_KHR) dirty = true;
    else check(status, "vkQueuePresentKHR");
}
} // namespace tatara
