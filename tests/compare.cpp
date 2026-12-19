// Usage: compare_frames reference.png actual.png [--night | --stability | --scaled | --scale-change | --mode-switch]
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

#define STBI_ONLY_PNG
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace {
auto readRgb(const char* path, int& width, int& height, bool anySize) {
    int w{}, h{}, channels{};
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load(path, &w, &h, &channels, 3), stbi_image_free);
    if (!pixels) throw std::runtime_error(std::string("Cannot read ") + path + ": " + stbi_failure_reason());
    if (anySize && width == 0 && height == 0) {
        width = w;
        height = h;
    } else if (w != width || h != height) {
        throw std::runtime_error("Expected " + std::to_string(width) + "x" + std::to_string(height) + ": " + path);
    }
    return pixels;
}
} // namespace

int main(int argc, char** argv) try {
    std::string_view mode = argc == 4 ? argv[3] : "";
    const bool hd = mode == "--scaled" || mode == "--scale-change";
    const bool anySize = mode == "--mode-switch";
    if (argc < 3 || argc > 4 || (!mode.empty() && mode != "--night" && mode != "--stability" && !hd && !anySize))
        throw std::runtime_error(
            "Expected reference.png actual.png [--night | --stability | --scaled | --scale-change | --mode-switch]");
    int width = anySize ? 0 : (hd ? 1920 : 960);
    int height = anySize ? 0 : (hd ? 1080 : 540);
    auto reference = readRgb(argv[1], width, height, anySize);
    auto actual = readRgb(argv[2], width, height, false);
    const int count = width * height;
    int outliers = 0;
    uint64_t error = 0, brightness = 0;
    for (int i = 0; i < count; ++i) {
        int worst = 0;
        for (int channel = 0; channel < 3; ++channel) {
            int k = i * 3 + channel;
            int delta = std::abs(actual.get()[k] - reference.get()[k]);
            error += delta;
            brightness += actual.get()[k];
            worst = std::max(worst, delta);
        }
        if (worst > 16) ++outliers;
    }
    const double samples = count * 3.;
    double mean = static_cast<double>(error) / samples;
    double fraction = outliers * 100. / count;
    double level = static_cast<double>(brightness) / samples;
    bool pass = mean <= 2 && fraction <= .5;
    if (mode == "--stability") pass = mean < 1;
    if (mode == "--scale-change") pass = mean <= 1;
    if (mode == "--mode-switch") pass = mean <= 2 && fraction <= 1.0;
    if (mode == "--night" && level < 40) pass = false;
    std::cout << (pass ? "PASS " : "FAIL ") << argv[2] << "  mean difference " << mean
              << "/255, pixels over 16/255 " << fraction << "%, mean brightness " << level << "/255\n";
    return pass ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
