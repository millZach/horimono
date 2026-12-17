#include <doctest/doctest.h>
#include <tatara/device.hpp>
#include <vulkan/vulkan_core.h>
#include <array>
#include <stdexcept>

using namespace tatara;
TEST_CASE("select a usable discrete device, then a capable integrated device") {
    DeviceCandidate a{"integrated", VK_API_VERSION_1_3};
    a.acceleration = a.rayQueries = a.deferredOperations = a.bufferAddress = true;
    a.dynamicRendering = a.synchronization2 = a.maintenance4 = a.queue = a.swapchain = true;
    a.bcTextures = a.textureIndexing = a.shaderDemote = true;
    auto b = a;
    b.discrete = true;
    b.name = "discrete";
    std::array devices{a, b};
    CHECK(selectDevice(devices, true) == 1);
    devices[1].swapchain = false;
    CHECK(selectDevice(devices, true) == 0);
    CHECK(selectDevice(devices, false) == 1);
    devices[1].rayQueries = false;
    CHECK(selectDevice(devices, false) == 0);
    devices[0].acceleration = false;
    CHECK_THROWS_WITH_AS(selectDevice(devices, false),
        doctest::Contains("integrated missing: VK_KHR_acceleration_structure"), std::runtime_error);
    CHECK_THROWS_WITH_AS(selectDevice(devices, false),
        doctest::Contains("discrete missing: VK_KHR_ray_query"), std::runtime_error);
    devices[0] = a;
    devices[0].bcTextures = false;
    devices[1].textureIndexing = false;
    CHECK_THROWS_WITH_AS(selectDevice(devices, false), doctest::Contains("textureCompressionBC"), std::runtime_error);
    CHECK_THROWS_WITH_AS(selectDevice(devices, false), doctest::Contains("runtimeDescriptorArray"), std::runtime_error);
    devices[0] = a;
    devices[0].shaderDemote = false;
    CHECK_THROWS_WITH_AS(selectDevice(devices, false), doctest::Contains("shaderDemote"), std::runtime_error);
    devices[0] = a;
    devices[0].apiVersion = VK_API_VERSION_1_2;
    CHECK_THROWS_WITH_AS(selectDevice(devices, false),
        doctest::Contains("integrated missing: Vulkan 1.3"), std::runtime_error);
    CHECK_THROWS_AS(selectDevice({}, true), std::runtime_error);
}
