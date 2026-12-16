#pragma once
#include <volk.h>
#include <vk_mem_alloc.h>
#include <atomic>
#include <stdexcept>
#include <string>
#include <vector>

struct SDL_Window;

namespace tatara {
template<class T> T vkInfo(VkStructureType type) {
    T value{};
    value.sType = type;
    return value;
}

inline void check(VkResult result, const char* call) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(call) + " failed (VkResult " + std::to_string(result) + ")");
}
#define VK_CHECK(call) ::tatara::check((call), #call)

struct Validation {
    std::atomic_uint messages = 0;
    void check() const;
};

// One graphics queue owns the frame and the history images. All work submitted
// through finish() has completed before the caller reuses mapped memory.
class Gpu {
public:
    Gpu() = default;
    ~Gpu();
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;
    void open(SDL_Window* window, bool validate, Validation& validation);
    VkCommandBuffer begin();
    void submit(VkSemaphore wait = {}, VkSemaphore signal = {});
    void wait();
    void finish() { submit(); wait(); }
    VkSemaphore semaphore() const;
    uint64_t localMemory() const;

    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceDriverProperties driver{};
    uint32_t family{};
    uint64_t timestampMask{};
    VkQueue queue{};
    VkSurfaceKHR surface{};
    VmaAllocator allocator{};
    bool anisotropy{};
    uint64_t peakLocalBytes{};

private:
    void createDevice();
    VkDebugUtilsMessengerEXT messenger{};
    VkCommandPool pool{};
    VkCommandBuffer commands{};
    VkFence done{};
};

class Swapchain {
public:
    explicit Swapchain(Gpu& gpu) : gpu_(gpu) {}
    ~Swapchain();
    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;
    bool resize(uint32_t width, uint32_t height);
    bool acquire();
    void present();
    void invalidate() { dirty = true; }
    void suspend();

    VkExtent2D extent{};
    VkFormat format{};
    VkImage image() const { return images[current]; }
    VkImageView view() const { return views[current]; }
    VkSemaphore acquired{};
    VkSemaphore rendered() const { return ready[current]; }

private:
    void release();
    Gpu& gpu_;
    VkSwapchainKHR chain{};
    std::vector<VkImage> images;
    std::vector<VkImageView> views;
    std::vector<VkSemaphore> ready;
    uint32_t current{};
    bool dirty = true;
};
} // namespace tatara
