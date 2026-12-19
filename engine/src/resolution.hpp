#pragma once
#include <tatara/application.hpp>
#include <vulkan/vulkan_core.h>
#include <array>

namespace tatara {
// The output belongs to the window or capture. Only the scene tracks GPU load.
class Resolution {
public:
    VkExtent2D select(VkExtent2D output, const RenderScale& scale);
    VkExtent2D maximum(VkExtent2D output, const RenderScale& scale) const;
    void observe(double gpuMs);
private:
    VkExtent2D display{};
    RenderScale mode{};
    int percent = 100;
    std::array<double, 16> costs{};
    size_t count{};
    int spareWindows{};
};
} // namespace tatara
