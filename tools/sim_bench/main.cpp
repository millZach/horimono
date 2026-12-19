// Usage: sim_bench [--fixtures build/sim-fixtures] [--out review/sim-bench] [--warmup 30] [--frames 120] [--only all|strand|draw|rt|cloth] [--validate] [--wait-idle] [--max-wait 300]
// GPU benchmark suite for Tatara simulated strand hair and layered pleated cloth.
#include "bench_vk.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <thread>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace {
#ifndef _WIN32
std::vector<std::string> otherGpuComputeApps(int selfPid) {
    std::vector<std::string> others;
    FILE* pipe = popen("nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader 2>/dev/null", "r");
    if (!pipe) return others;
    char line[512];
    while (std::fgets(line, sizeof(line), pipe)) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        if (s.empty()) continue;
        int pid = 0;
        if (std::sscanf(s.c_str(), "%d", &pid) == 1 && pid == selfPid) continue;
        others.push_back(s);
    }
    pclose(pipe);
    return others;
}

// Keep a light compute workload active on the GPU until all other compute apps finish
// their current batch (up to maxWaitSeconds), so opportunistic renders do not start mid-timing.
bool waitForIdleGpu(tatara::Gpu& gpu, int selfPid, int maxWaitSeconds) {
    auto others = otherGpuComputeApps(selfPid);
    if (others.empty()) return true;
    std::cout << "Waiting for " << others.size() << " active GPU compute app(s) to finish batch (max "
              << maxWaitSeconds << "s)...\n";
    for (const auto& line : others) std::cout << "  active: " << line << '\n';

    tatara::Buffer pBuf, s0, s1, st;
    // DrawParams layout: vp(16) + lightVP(16) + eye(4) + sunDir(4) + w,h,str,pts,minX,minY,cropW,cropH = indices 40..47
    std::array<uint32_t, 56> rawParams{};
    rawParams[40] = 2048; rawParams[41] = 2048;
    rawParams[46] = 2048; rawParams[47] = 2048;
    pBuf.create(gpu, sizeof(rawParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, tatara::Memory::upload);
    pBuf.write(rawParams.data(), sizeof(rawParams));
    const VkDeviceSize nBytes = 2048ull * 2048ull * sizeof(uint32_t);
    s0.create(gpu, nBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    s1.create(gpu, nBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    st.create(gpu, nBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    bench::BenchImage dummyImg;
    dummyImg.create(gpu, {8, 8}, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    bench::BenchImage dummyMsaa;
    dummyMsaa.create(gpu, {8, 8}, VK_FORMAT_R32_UINT, VK_IMAGE_USAGE_SAMPLED_BIT, VK_SAMPLE_COUNT_4_BIT);

    bench::BenchCmd runner(gpu);
    {
        auto cmd = runner.begin();
        bench::imageBarrier(cmd, dummyImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                            0, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        bench::imageBarrier(cmd, dummyMsaa, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            0, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        runner.finish("waitForIdleGpu init");
    }

    bench::DescriptorPack pack(gpu);
    constexpr VkDescriptorType U = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    constexpr VkDescriptorType SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    constexpr VkDescriptorType SI = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    constexpr VkDescriptorType ST = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    pack.init(std::array{U, SB, SB, SI, SI, SB, SB, SB, ST, SB, SB, SI, SI, SI});
    pack.bindBuffer(0, pBuf);
    pack.bindBuffer(1, s0);
    pack.bindBuffer(2, s0);
    pack.bindImage(3, dummyImg.view, VK_IMAGE_LAYOUT_GENERAL);
    pack.bindImage(4, dummyImg.view, VK_IMAGE_LAYOUT_GENERAL);
    pack.bindBuffer(5, s0);
    pack.bindBuffer(6, s1);
    pack.bindBuffer(7, st);
    pack.bindImage(8, dummyImg.view, VK_IMAGE_LAYOUT_GENERAL);
    pack.bindBuffer(9, s0);
    pack.bindBuffer(10, s1);
    pack.bindImage(11, dummyMsaa.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    pack.bindImage(12, dummyMsaa.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    pack.bindImage(13, dummyImg.view, VK_IMAGE_LAYOUT_GENERAL);
    VkPipeline busyPipe = pack.compute("visClearCS");

    auto tStart = std::chrono::steady_clock::now();
    auto lastCheck = tStart;
    while (true) {
        auto cmd = runner.begin();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, busyPipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
        for (int k = 0; k < 96; ++k) {
            vkCmdDispatch(cmd, 256, 256, 1);
            bench::computeBarrier(cmd);
        }
        runner.finish("waitForIdleGpu keepbusy");

        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::seconds>(now - lastCheck).count() >= 3) {
            lastCheck = now;
            others = otherGpuComputeApps(selfPid);
            auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - tStart).count();
            if (others.empty()) {
                std::cout << "GPU idle confirmed after " << elapsed << "s (no other compute apps).\n";
                return true;
            }
            if (elapsed >= maxWaitSeconds) {
                std::cout << "Timed out after " << elapsed << "s waiting for GPU idle; " << others.size()
                          << " other compute app(s) still active.\n";
                return false;
            }
        }
    }
}
#endif
} // namespace

namespace bench {
nlohmann::json runHairStripSuite(Gpu& gpu, const BenchOptions& opt);
nlohmann::json runHairRenderSuite(Gpu& gpu, const BenchOptions& opt, const std::string& mode);
} // namespace bench

int main(int argc, char** argv) {
    std::cout << std::unitbuf;
    bench::BenchOptions opt;
    bool validate = false;
    bool waitIdle = false;
    int maxWaitSec = 300;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + std::string(arg));
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: sim_bench [--fixtures DIR] [--out DIR] [--groom FILE] [--rig FILE] [--warmup N] [--frames N] "
                         "[--rest-ticks N] [--nudge-mm F] [--rest-only] "
                         "[--only all|strand|draw|rt|cloth|strip-hair|check-groom] [--validate] [--wait-idle] [--max-wait SEC]\n";
            return 0;
        } else if (arg == "--fixtures") opt.fixturesDir = next();
        else if (arg == "--out") opt.outDir = next();
        else if (arg == "--groom") opt.groomPath = next();
        else if (arg == "--rig") opt.rigPath = next();
        else if (arg == "--warmup") opt.warmup = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--frames") opt.frames = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--rest-ticks") opt.restTicks = static_cast<uint32_t>(std::stoul(next()));
        else if (arg == "--nudge-mm") opt.nudgeMm = std::stof(next());
        else if (arg == "--rest-only") opt.restOnly = true;
        else if (arg == "--only") opt.only = next();
        else if (arg == "--validate") validate = true;
        else if (arg == "--wait-idle") waitIdle = true;
        else if (arg == "--max-wait") maxWaitSec = std::stoi(next());
        else {
            std::cerr << "Unknown option: " << arg << '\n';
            return 2;
        }
    }

    try {
        tatara::Gpu gpu;
        tatara::Validation validation;
        gpu.open(nullptr, validate, validation);

        bool idleAtStart = true;
        bool idleAtEnd = true;
        std::vector<std::string> startApps, endApps;
        tatara::Buffer vramHoldGuard;
        uint64_t guardBytes = 0;

#ifndef _WIN32
        const int selfPid = static_cast<int>(getpid());
        if (waitIdle) {
            idleAtStart = waitForIdleGpu(gpu, selfPid, maxWaitSec);
            startApps = otherGpuComputeApps(selfPid);
            idleAtStart = startApps.empty();
            if (idleAtStart) {
                // Hold 2.0 GiB device-local guard during the short timed run so opportunistic background
                // renderers (which yield when another process holds > 1.8 GB) do not start during CPU gaps.
                constexpr VkDeviceSize kGuard = 2048ull * 1024ull * 1024ull;
                vramHoldGuard.create(gpu, kGuard, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                guardBytes = kGuard;
                gpu.peakLocalBytes = 0; // Reset so peak reflects benchmark + guard, subtracted on report.
            }
        } else {
            startApps = otherGpuComputeApps(selfPid);
            idleAtStart = startApps.empty();
            if (!idleAtStart) {
                std::cout << "NOTE: " << startApps.size() << " other GPU compute app(s) present at start.\n";
            }
        }
#else
        (void)waitIdle;
        (void)maxWaitSec;
#endif

        nlohmann::json report{
            {"gpu", gpu.properties.deviceName},
            {"driver", gpu.driver.driverInfo},
            {"warmup", opt.warmup},
            {"frames", opt.frames},
            {"validate", validate},
            {"gpu_idle_start", idleAtStart},
            {"gpu_apps_start", startApps},
        };

        auto runSuite = [&](const char* key, auto&& fn) {
#ifndef _WIN32
            auto pre = otherGpuComputeApps(selfPid);
            auto data = fn();
            auto post = otherGpuComputeApps(selfPid);
            std::cout << "  [" << key << " idle check: start=" << (pre.empty() ? "clean" : "BUSY")
                      << ", end=" << (post.empty() ? "clean" : "BUSY") << "]\n";
            report[key] = std::move(data);
            report[std::string(key) + "_idle_check"] = {
                {"start_clean", pre.empty()}, {"end_clean", post.empty()},
                {"apps_start", pre}, {"apps_end", post},
            };
#else
            report[key] = fn();
#endif
        };

        const bool all = opt.only == "all";
        if (all || opt.only == "strand") runSuite("strand_solve", [&] { return bench::runStrandSolveBench(gpu, opt); });
        if (all || opt.only == "draw")   runSuite("strand_draw",  [&] { return bench::runStrandDrawBench(gpu, opt); });
        if (all || opt.only == "rt")     runSuite("hair_rt",      [&] { return bench::runHairRtBench(gpu, opt); });
        if (all || opt.only == "cloth")  runSuite("cloth_solve",  [&] { return bench::runClothSolveBench(gpu, opt); });
        if (opt.only == "strip-hair")    runSuite("strip_hair",   [&] { return bench::runHairStripSuite(gpu, opt); });
        if (opt.only == "strip-hair-render")          runSuite("strip_hair_render", [&] { return bench::runHairRenderSuite(gpu, opt, "all"); });
        if (opt.only == "strip-hair-render-validate") runSuite("strip_hair_render", [&] { return bench::runHairRenderSuite(gpu, opt, "validate"); });
        if (opt.only == "strip-hair-render-views")    runSuite("strip_hair_render", [&] { return bench::runHairRenderSuite(gpu, opt, "views"); });
        if (opt.only == "strip-hair-render-cost")     runSuite("strip_hair_render", [&] { return bench::runHairRenderSuite(gpu, opt, "cost"); });
        if (opt.only == "strip-hair-render-audit")    runSuite("strip_hair_render", [&] { return bench::runHairRenderSuite(gpu, opt, "audit"); });
        if (opt.only == "strip-hair-render-states")   runSuite("strip_hair_render", [&] { return bench::runHairRenderSuite(gpu, opt, "states"); });
        if (opt.only == "strip-hair-render-groom")    runSuite("strip_hair_render", [&] { return bench::runHairRenderSuite(gpu, opt, "groom"); });
        if (opt.only == "check-groom")                runSuite("check_groom",       [&] { return bench::runRealGroomCheckSuite(gpu, opt); });

        uint64_t benchPeak = gpu.peakLocalBytes > guardBytes ? (gpu.peakLocalBytes - guardBytes) : gpu.peakLocalBytes;
        vramHoldGuard.reset();

#ifndef _WIN32
        endApps = otherGpuComputeApps(selfPid);
        idleAtEnd = endApps.empty();
        std::cout << "\nGPU compute apps at end (excluding self): "
                  << (idleAtEnd ? "none (clean idle timing)" : std::to_string(endApps.size()) + " active") << '\n';
#endif
        report["gpu_idle_end"] = idleAtEnd;
        report["gpu_apps_end"] = endApps;
        report["peak_local_bytes"] = benchPeak;
        std::cout << "Peak benchmark device-local memory (excluding hold guard): " << std::fixed << std::setprecision(1)
                  << (static_cast<double>(benchPeak) / 1048576.0) << " MiB\n";

        bench::fs::create_directories(opt.outDir);
        const auto jsonPath = opt.outDir / "sim-bench-results.json";
        std::ofstream out(jsonPath);
        out << report.dump(2) << '\n';
        std::cout << "Wrote " << jsonPath.filename().string() << '\n';
        validation.check();
        if (opt.only == "check-groom" && report.contains("check_groom") &&
            !report["check_groom"].value("passed", true)) {
            std::cerr << "check-groom FAILED threshold check(s):";
            if (report["check_groom"].contains("failures")) {
                for (const auto& f : report["check_groom"]["failures"]) std::cerr << " " << f.get<std::string>() << ";";
            }
            std::cerr << '\n';
            return 1;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "sim_bench failed: " << e.what() << '\n';
        return 1;
    }
}
