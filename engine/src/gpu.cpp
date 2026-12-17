#include "gpu.hpp"
#include <tatara/device.hpp>
#include <SDL3/SDL_error.h>
#include <SDL3/SDL_vulkan.h>
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <string_view>

namespace tatara {
namespace {
VKAPI_ATTR VkBool32 VKAPI_CALL message(VkDebugUtilsMessageSeverityFlagBitsEXT,
    VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
    ++static_cast<Validation*>(user)->messages;
    std::fprintf(stderr, "Vulkan validation: %s\n", data->pMessage);
    return VK_FALSE;
}

struct Features {
    VkPhysicalDeviceVulkan12Features core12 = vkInfo<VkPhysicalDeviceVulkan12Features>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    VkPhysicalDeviceVulkan13Features core13 = vkInfo<VkPhysicalDeviceVulkan13Features>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    VkPhysicalDeviceAccelerationStructureFeaturesKHR acceleration =
        vkInfo<VkPhysicalDeviceAccelerationStructureFeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR);
    VkPhysicalDeviceRayQueryFeaturesKHR ray =
        vkInfo<VkPhysicalDeviceRayQueryFeaturesKHR>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR);
    Features() {
        core12.pNext = &core13;
        core13.pNext = &acceleration;
        acceleration.pNext = &ray;
    }
};

struct Support {
    uint32_t family{}, timestampBits{};
    bool budget{}, anisotropy{};
    DeviceCandidate inspect(VkPhysicalDevice card, VkSurfaceKHR surface) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(card, &properties);
        DeviceCandidate result;
        result.name = properties.deviceName;
        result.apiVersion = properties.apiVersion;
        result.discrete = properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;

        uint32_t count = 0;
        VK_CHECK(vkEnumerateDeviceExtensionProperties(card, nullptr, &count, nullptr));
        std::vector<VkExtensionProperties> extensions(count);
        VK_CHECK(vkEnumerateDeviceExtensionProperties(card, nullptr, &count, extensions.data()));
        auto has = [&](std::string_view name) {
            return std::any_of(extensions.begin(), extensions.end(),
                [&](const auto& extension) { return name == extension.extensionName; });
        };
        Features features;
        auto query = vkInfo<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
        query.pNext = &features.core12;
        vkGetPhysicalDeviceFeatures2(card, &query);
        result.acceleration = has(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)
                              && features.acceleration.accelerationStructure;
        result.rayQueries = has(VK_KHR_RAY_QUERY_EXTENSION_NAME) && features.ray.rayQuery;
        result.deferredOperations = has(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        result.swapchain = has(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        result.bufferAddress = features.core12.bufferDeviceAddress;
        result.dynamicRendering = features.core13.dynamicRendering;
        result.synchronization2 = features.core13.synchronization2;
        result.maintenance4 = features.core13.maintenance4;
        result.bcTextures = query.features.textureCompressionBC;
        result.shaderDemote = features.core13.shaderDemoteToHelperInvocation;
        result.textureIndexing = features.core12.runtimeDescriptorArray &&
                                 features.core12.shaderSampledImageArrayNonUniformIndexing;
        budget = has(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        anisotropy = query.features.samplerAnisotropy;
        vkGetPhysicalDeviceQueueFamilyProperties(card, &count, nullptr);
        std::vector<VkQueueFamilyProperties> queues(count);
        vkGetPhysicalDeviceQueueFamilyProperties(card, &count, queues.data());
        constexpr VkQueueFlags flags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        for (uint32_t i = 0; i < count; ++i) {
            if ((queues[i].queueFlags & flags) != flags || !queues[i].timestampValidBits) continue;
            VkBool32 present = true;
            if (surface) VK_CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(card, i, surface, &present));
            if (present) {
                family = i;
                timestampBits = queues[i].timestampValidBits;
                result.queue = true;
                break;
            }
        }
        return result;
    }
};
} // namespace

void Validation::check() const {
    if (messages) throw std::runtime_error("Vulkan validation reported " + std::to_string(messages.load()) + " message(s)");
}

void Gpu::open(SDL_Window* window, bool validate, Validation& validation) {
    if (volkInitialize() != VK_SUCCESS || volkGetInstanceVersion() < VK_API_VERSION_1_3)
        throw std::runtime_error("Vulkan 1.3 loader required, with VK_KHR_acceleration_structure and VK_KHR_ray_query");
    std::vector<const char*> extensions;
    if (window) {
        uint32_t count{};
        auto names = SDL_Vulkan_GetInstanceExtensions(&count);
        if (!names) throw std::runtime_error(SDL_GetError());
        extensions.assign(names, names + count);
    }

    auto app = vkInfo<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
    app.pEngineName = "Tatara";
    app.apiVersion = VK_API_VERSION_1_3;
    auto info = vkInfo<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    info.pApplicationInfo = &app;
    auto debug = vkInfo<VkDebugUtilsMessengerCreateInfoEXT>(VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT);
    const char* layer = "VK_LAYER_KHRONOS_validation";
#ifndef NDEBUG
    validate = true;
#endif
    if (validate) {
        debug.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        debug.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        debug.pfnUserCallback = message;
        debug.pUserData = &validation;
        info.pNext = &debug;
        info.enabledLayerCount = 1;
        info.ppEnabledLayerNames = &layer;
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();
    auto status = vkCreateInstance(&info, nullptr, &instance);
    if (status == VK_ERROR_LAYER_NOT_PRESENT) throw std::runtime_error("Install VK_LAYER_KHRONOS_validation");
    if (status == VK_ERROR_INCOMPATIBLE_DRIVER)
        throw std::runtime_error("No Vulkan 1.3 driver with VK_KHR_acceleration_structure and VK_KHR_ray_query");
    check(status, "vkCreateInstance");
    volkLoadInstance(instance);
    if (validate) VK_CHECK(vkCreateDebugUtilsMessengerEXT(instance, &debug, nullptr, &messenger));
    if (window && !SDL_Vulkan_CreateSurface(window, instance, nullptr, &surface))
        throw std::runtime_error(SDL_GetError());
    createDevice();
    std::cout << "Vulkan: " << properties.deviceName << " / " << driver.driverInfo
              << ", ray queries on, validation " << (validate ? "on" : "off") << std::endl;

    auto poolInfo = vkInfo<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    poolInfo.queueFamilyIndex = family;
    VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &pool));
    auto alloc = vkInfo<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    alloc.commandPool = pool;
    alloc.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(device, &alloc, &commands));
    auto fence = vkInfo<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
    VK_CHECK(vkCreateFence(device, &fence, nullptr, &done));
    validation.check();
}

void Gpu::createDevice() {
    uint32_t count{};
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
    std::vector<VkPhysicalDevice> cards(count);
    VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, cards.data()));
    std::vector<DeviceCandidate> candidates;
    std::vector<Support> support(count);
    for (uint32_t i = 0; i < count; ++i) candidates.push_back(support[i].inspect(cards[i], surface));
    const size_t best = selectDevice(candidates, surface != VK_NULL_HANDLE);
    physical = cards[best];
    family = support[best].family;
    timestampMask = UINT64_MAX >> (64 - support[best].timestampBits);
    anisotropy = support[best].anisotropy;
    driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    auto props = vkInfo<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
    props.pNext = &driver;
    vkGetPhysicalDeviceProperties2(physical, &props);
    properties = props.properties;

    std::vector<const char*> extensions{VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
    if (surface) extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (support[best].budget) extensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    const float priority = 1.f;
    auto queueInfo = vkInfo<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    queueInfo.queueFamilyIndex = family;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;

    Features features;
    features.core12.bufferDeviceAddress = true;
    features.core12.runtimeDescriptorArray = true;
    features.core12.shaderSampledImageArrayNonUniformIndexing = true;
    features.core13.dynamicRendering = true;
    features.core13.shaderDemoteToHelperInvocation = true;
    features.core13.synchronization2 = true;
    features.core13.maintenance4 = true;
    features.acceleration.accelerationStructure = true;
    features.ray.rayQuery = true;
    VkPhysicalDeviceFeatures base{};
    base.samplerAnisotropy = anisotropy;
    base.textureCompressionBC = true;
    auto info = vkInfo<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    info.pNext = &features.core12;
    info.pEnabledFeatures = &base;
    info.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();
    info.queueCreateInfoCount = 1;
    info.pQueueCreateInfos = &queueInfo;
    VK_CHECK(vkCreateDevice(physical, &info, nullptr, &device));
    volkLoadDevice(device);
    vkGetDeviceQueue(device, family, 0, &queue);

    VmaVulkanFunctions functions{};
    functions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
    functions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    VmaAllocatorCreateInfo memory{};
    memory.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    if (support[best].budget) memory.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
    memory.instance = instance;
    memory.physicalDevice = physical;
    memory.device = device;
    memory.vulkanApiVersion = VK_API_VERSION_1_3;
    memory.pVulkanFunctions = &functions;
    VK_CHECK(vmaCreateAllocator(&memory, &allocator));
}

Gpu::~Gpu() {
    if (device) {
        vkDeviceWaitIdle(device);
        vkDestroyFence(device, done, nullptr);
        vkDestroyCommandPool(device, pool, nullptr);
        if (allocator) vmaDestroyAllocator(allocator);
        vkDestroyDevice(device, nullptr);
    }
    if (surface) SDL_Vulkan_DestroySurface(instance, surface, nullptr);
    if (messenger) vkDestroyDebugUtilsMessengerEXT(instance, messenger, nullptr);
    if (instance) vkDestroyInstance(instance, nullptr);
    volkFinalize();
}

VkSemaphore Gpu::semaphore() const {
    auto info = vkInfo<VkSemaphoreCreateInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO);
    VkSemaphore result{};
    VK_CHECK(vkCreateSemaphore(device, &info, nullptr, &result));
    return result;
}

VkCommandBuffer Gpu::begin() {
    VK_CHECK(vkResetCommandPool(device, pool, 0));
    auto beginInfo = vkInfo<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VK_CHECK(vkBeginCommandBuffer(commands, &beginInfo));
    return commands;
}

void Gpu::submit(VkSemaphore wait, VkSemaphore signal) {
    peakLocalBytes = std::max(peakLocalBytes, localMemory());
    VK_CHECK(vkEndCommandBuffer(commands));
    auto submission = vkInfo<VkSubmitInfo2>(VK_STRUCTURE_TYPE_SUBMIT_INFO_2);
    auto cmd = vkInfo<VkCommandBufferSubmitInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO);
    cmd.commandBuffer = commands;
    submission.commandBufferInfoCount = 1;
    submission.pCommandBufferInfos = &cmd;
    auto acquire = vkInfo<VkSemaphoreSubmitInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO);
    acquire.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    acquire.semaphore = wait;
    auto release = acquire;
    release.semaphore = signal;
    if (wait) {
        submission.waitSemaphoreInfoCount = 1;
        submission.pWaitSemaphoreInfos = &acquire;
    }
    if (signal) {
        submission.signalSemaphoreInfoCount = 1;
        submission.pSignalSemaphoreInfos = &release;
    }
    VK_CHECK(vkResetFences(device, 1, &done));
    VK_CHECK(vkQueueSubmit2(queue, 1, &submission, done));
}

void Gpu::wait() {
    VK_CHECK(vkWaitForFences(device, 1, &done, true, UINT64_MAX));
}

uint64_t Gpu::localMemory() const {
    VmaBudget heaps[VK_MAX_MEMORY_HEAPS]{};
    vmaGetHeapBudgets(allocator, heaps);
    const VkPhysicalDeviceMemoryProperties* memory{};
    vmaGetMemoryProperties(allocator, &memory);
    uint64_t total = 0;
    for (uint32_t i = 0; i < memory->memoryHeapCount; ++i)
        if (memory->memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            total += heaps[i].statistics.blockBytes;
    return total;
}
} // namespace tatara
