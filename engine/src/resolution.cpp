#include "resolution.hpp"
#include <algorithm>
#include <cmath>

namespace tatara {
VkExtent2D Resolution::select(VkExtent2D output, const RenderScale& scale) {
    if (display.width != output.width || display.height != output.height ||
        mode.automatic != scale.automatic || mode.budgetMs != scale.budgetMs) {
        display = output;
        percent = 100;
        count = 0;
        spareWindows = 0;
    }
    mode = scale;
    if (!mode.automatic) {
        auto fixed = [&](uint32_t axis) {
            return std::max(1u, static_cast<uint32_t>(std::lround(double(axis) * mode.fixed)));
        };
        return {fixed(output.width), fixed(output.height)};
    }
    // Round the ceiling down to respect the pixel cap, and the floor up.
    const double area = double(output.width) * output.height;
    const double limit = std::min(1., std::sqrt(2'073'600. / area));
    auto automatic = [&](uint32_t axis) {
        auto maximum = std::max(1u, static_cast<uint32_t>(axis * limit));
        return (maximum * percent + 99u) / 100u;
    };
    return {automatic(output.width), automatic(output.height)};
}

VkExtent2D Resolution::maximum(VkExtent2D output, const RenderScale& scale) const {
    if (!scale.automatic) {
        auto fixed = [&](uint32_t axis) {
            return std::max(1u, static_cast<uint32_t>(std::lround(double(axis) * scale.fixed)));
        };
        return {std::max(output.width, fixed(output.width)), std::max(output.height, fixed(output.height))};
    }
    const double area = double(output.width) * output.height;
    const double limit = std::min(1., std::sqrt(2'073'600. / area));
    auto cap = [&](uint32_t axis) { return std::max(1u, static_cast<uint32_t>(axis * limit)); };
    return {cap(output.width), cap(output.height)};
}

void Resolution::observe(double gpuMs) {
    if (!mode.automatic || gpuMs <= 0) return;
    costs[count++] = gpuMs;
    if (count < costs.size()) return;
    count = 0;
    // Use the median to ignore isolated stalls. Lower after one over-budget
    // interval, but require sustained headroom (48 frames) before adding pixels back.
    std::sort(costs.begin(), costs.end());
    const auto mid = costs.size() / 2;
    double load = (costs[mid - 1] + costs[mid]) * .5 / mode.budgetMs;
    if (load < .84 && percent < 100) {
        if (++spareWindows < 3) return;
    } else {
        spareWindows = 0;
        if (load <= 1. || percent == 60) return;
    }
    // Pixel cost varies with the square of the linear resolution. When
    // reducing, allow for work that does not shrink with the image (scene
    // traversal, submission and the extra scaling pass). Keep the recovery
    // target higher so a small increase always adds pixels.
    const double target = load > 1 ? .89 : .94;
    percent = static_cast<int>(std::clamp(percent * std::sqrt(target / load), 60., 100.));
    spareWindows = 0;
}
} // namespace tatara
