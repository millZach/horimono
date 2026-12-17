#include <tatara/device.hpp>
#include <vulkan/vulkan_core.h>
#include <stdexcept>

namespace tatara {
size_t selectDevice(std::span<const DeviceCandidate> devices, bool windowed) {
    std::string reason = "No suitable Vulkan 1.3 device (VK_KHR_acceleration_structure and VK_KHR_ray_query required)";
    size_t best = devices.size();
    for (size_t i = 0; i < devices.size(); ++i) {
        const auto& d = devices[i];
        std::string missing;
        if (d.apiVersion < VK_API_VERSION_1_3) missing += " Vulkan 1.3";
        if (!d.acceleration) missing += " VK_KHR_acceleration_structure";
        if (!d.rayQueries) missing += " VK_KHR_ray_query";
        if (!d.deferredOperations) missing += " VK_KHR_deferred_host_operations";
        if (!d.bufferAddress) missing += " bufferDeviceAddress";
        if (!d.synchronization2) missing += " synchronization2";
        if (!d.dynamicRendering) missing += " dynamicRendering";
        if (!d.maintenance4) missing += " maintenance4";
        if (!d.bcTextures) missing += " textureCompressionBC";
        if (!d.textureIndexing) missing += " runtimeDescriptorArray and shaderSampledImageArrayNonUniformIndexing";
        if (!d.shaderDemote) missing += " shaderDemoteToHelperInvocation";
        if (!d.queue) missing += " graphics/compute queue with timestamps and required surface support";
        if (windowed && !d.swapchain) missing += " VK_KHR_swapchain";
        if (!missing.empty()) {
            reason += "\n" + d.name + " missing:" + missing;
        } else if (best == devices.size() || (d.discrete && !devices[best].discrete)) {
            best = i;
        }
    }
    if (best == devices.size()) throw std::runtime_error(reason);
    return best;
}
} // namespace tatara
