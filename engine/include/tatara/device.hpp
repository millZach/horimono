#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace tatara {
// A failed feature bit matters just as much as a missing extension string.
struct DeviceCandidate {
    std::string name;
    uint32_t apiVersion = 0;
    bool discrete = false;
    bool acceleration = false;
    bool rayQueries = false;
    bool deferredOperations = false;
    bool bufferAddress = false;
    bool dynamicRendering = false;
    bool synchronization2 = false;
    bool maintenance4 = false;
    bool queue = false;
    bool swapchain = false;
    bool bcTextures = false;
    bool textureIndexing = false;
    bool shaderDemote = false;
};

size_t selectDevice(std::span<const DeviceCandidate> devices, bool windowed);
} // namespace tatara
