#include "timings.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <fstream>
#include <numeric>

namespace tatara {
namespace {
using nlohmann::json;

json distribution(std::span<const FrameTime> samples, double FrameTime::* metric) {
    std::vector<double> values;
    values.reserve(samples.size());
    for (const auto& sample : samples) values.push_back(sample.*metric);
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    return {{"average", std::accumulate(values.begin(), values.end(), 0.0) / static_cast<double>(n)},
            {"median", (values[n / 2] + values[(n - 1) / 2]) / 2},
            {"p99", values[(99 * n + 99) / 100 - 1]},
            {"max", values.back()}};
}
} // namespace

void saveTimings(const Options& options, const Gpu& gpu, std::span<const FrameTime> samples,
                 std::optional<glm::vec3> finalPosition) {
    const auto& settings = options.settings;
    json output{
        {"gpu", gpu.properties.deviceName}, {"driver", gpu.driver.driverInfo},
        {"driver_version", gpu.properties.driverVersion}, {"peak_graphics_bytes", gpu.peakLocalBytes},
        {"camera", options.camera}, {"width", options.width}, {"height", options.height},
        {"hours", settings.hours}, {"warmup", options.warmup}, {"step_hz", 60},
        {"render_scale", options.renderScale.automatic ? json("auto") : json(options.renderScale.fixed)},
        {"frame_budget_ms", options.renderScale.budgetMs},
        {"effects", {{"shadows", settings.shadows}, {"ambient", settings.indirect}, {"indirect", settings.indirect},
                     {"reflections", settings.reflections}, {"filter", settings.filter}}},
        {"summary", {{"frame_ms", distribution(samples, &FrameTime::frameMs)},
                     {"cpu_ms", distribution(samples, &FrameTime::cpuMs)},
                     {"gpu_ms", distribution(samples, &FrameTime::gpuMs)}}}
    };
    if (finalPosition)
        output["final_position"] = {finalPosition->x, finalPosition->y, finalPosition->z};
    if (!samples.empty() && samples.front().eyeAdapt) output["eye_adapt"] = true;
    auto& frames = output["frames"];
    for (const auto& time : samples) {
        json row{{"frame_ms", time.frameMs}, {"cpu_ms", time.cpuMs}, {"gpu_ms", time.gpuMs},
                 {"render_width", time.renderSize.width}, {"render_height", time.renderSize.height}};
        if (time.eyeAdapt) {
            row["eye_mean_log2"] = time.eyeMeanLog2;
            row["eye_target_stops"] = time.eyeTargetStops;
            row["eye_adapted_stops"] = time.eyeAdaptedStops;
        }
        for (const auto& pass : time.passes) {
            row["gpu_pass_ms"][pass.name] = pass.gpuMs;
            row["cpu_pass_ms"][pass.name] = pass.cpuMs;
        }
        frames.push_back(std::move(row));
    }
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(options.timings);
    file << output.dump(2) << '\n';
    file.close();
}
} // namespace tatara
