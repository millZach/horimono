#pragma once
#include "frame_graph.hpp"
#include <tatara/application.hpp>
#include <optional>
#include <span>

namespace tatara {
struct FrameTime {
    double frameMs{}, cpuMs{}, gpuMs{};
    VkExtent2D renderSize{};
    std::vector<PassTime> passes;
    bool eyeAdapt{};
    float eyeMeanLog2{}, eyeTargetStops{}, eyeAdaptedStops{};
};

void saveTimings(const Options& options, const Gpu& gpu, std::span<const FrameTime> samples,
                 std::optional<glm::vec3> finalPosition = std::nullopt);
} // namespace tatara
