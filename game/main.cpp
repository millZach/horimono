#include "yard.hpp"
#include <tatara/application.hpp>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {
template<class T> T number(std::string_view input, T low, T high) {
    T value{};
    auto result = std::from_chars(input.data(), input.data() + input.size(), value);
    if (result.ec != std::errc{} || result.ptr != input.data() + input.size() || !(value >= low && value <= high))
        throw std::runtime_error("Invalid number: " + std::string(input));
    return value;
}
} // namespace

int main(int argc, char** argv) try {
    tatara::Options options{"Horimono"};
    std::filesystem::path art, script;
    std::string scene;
    std::optional<float> lightAzimuthDeg, subjectYawDeg;
    std::optional<glm::vec3> subjectPosition;
    bool requestedScale = false, timeSet = false, framesSet = false, stepHzSet = false, strandHair = false, testHairSync = false;
    float testHairSyncHz = 0.f;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        auto value = [&]() -> std::string_view {
            if (++i == argc || !argv[i][0]) throw std::runtime_error("Missing value for " + std::string(arg));
            return argv[i];
        };
        auto parseView = [](std::string_view name) {
            const auto& names = tatara::viewNames;
            if (name == "ambient") name = "indirect"; // Old capture scripts.
            auto found = std::ranges::find(names, name, &tatara::ViewName::argument);
            if (found == names.end()) throw std::runtime_error("Unknown view: " + std::string(name));
            return static_cast<tatara::View>(found - names.begin());
        };
        if (arg == "--help") {
            std::cout << "Horimono [--validate] [--selftest window] [--dump-graph FILE]\n"
                      << "  [--capture PNG | --capture-sequence DIR] [--size WIDTHxHEIGHT --timings JSON --warmup N] [--script FILE --frames N]\n"
                      << "  [--reference-shadows N --reference-seed S]\n"
                      << "  [--render-scale auto|0.5..1] [--frame-budget MS] [--eye-adapt] [--exposure-stops STOPS]\n"
                      << "  [--switch-scale FRAME:auto|0.5..1] [--switch-view FRAME:<view>] (capture-only test seams, repeatable)\n"
                      << "  [--art FOLDER] [--scene NAME] [--time HOURS] [--camera NAME]\n"
                      << "  [--light-azimuth DEG] [--subject-position X,Y,Z] [--subject-yaw DEG] [--strand-hair]\n"
                      << "  --scene yard: follow or authored camera (ref-yard, ref-face, ref-front, ref-side, ref-back).\n"
                      << "  --scene playground: follow|stride|side. --scene fixture: wide|cutout.\n"
                      << "  --scene test: wide|spheres|gate|basin|blade|drum|path\n"
                      << "  [--view ";
            for (auto& view : tatara::viewNames)
                std::cout << (&view == tatara::viewNames.data() ? "" : "|") << view.argument;
            std::cout << "]\n"
                      << "Window mode uses auto (13.3 ms). Captures use 1 unless a scale or budget is set.\n"
                      << "WASD or left stick moves, Shift or RT runs, Space or south button jumps.\n"
                      << "Orbit with mouse or right stick. Hold right mouse or LT for a close look.\n"
                      << "F2 toggles fly mode (mouse, WASD, Q/E and Shift). [ and ] move the sun.\n"
                      << "F1 inspector and pointer, F11 fullscreen, Esc quit.\n";
            return 0;
        }
        if (arg == "--version") {
            std::cout << "Horimono " << PROJECT_VERSION << " / Tatara\n";
            return 0;
        }
        if (arg == "--validate") options.validate = true;
        else if (arg == "--strand-hair") strandHair = true;
        else if (arg == "--eye-adapt") options.eyeAdapt = true;
        else if (arg == "--exposure-stops") options.exposureStops = number(value(), -10.f, 10.f);
        else if (arg == "--art") art = value();
        else if (arg == "--scene") scene = value();
        else if (arg == "--dump-graph") options.dumpGraph = value();
        else if (arg == "--capture") options.capture = value();
        else if (arg == "--capture-sequence") options.captureSequence = value();
        else if (arg == "--script") script = value();
        else if (arg == "--timings") options.timings = value();
        else if (arg == "--camera") options.camera = value();
        else if (arg == "--warmup") options.warmup = number(value(), 0u, 1'000'000u);
        else if (arg == "--reference-shadows") options.referenceShadowSamples = number(value(), 1u, 4096u);
        else if (arg == "--reference-seed") options.referenceShadowSeed = number(value(), 0u, 1'000'000u);
        else if (arg == "--poison-history") options.poisonFrame = number(value(), 1u, 1'000'000u);
        else if (arg == "--poison-margin") {
            auto mode = value();
            if (mode == "nan") options.poisonMargin = tatara::MarginPoison::nan;
            else if (mode == "magenta") options.poisonMargin = tatara::MarginPoison::magenta;
            else throw std::runtime_error("Expected --poison-margin nan|magenta");
        }
        else if (arg == "--time") {
            options.settings.hours = number(value(), 0.f, 24.f);
            timeSet = true;
        } else if (arg == "--light-azimuth") {
            lightAzimuthDeg = number(value(), -180.f, 180.f);
        } else if (arg == "--subject-position") {
            auto text = value();
            auto c1 = text.find(',');
            auto c2 = c1 == text.npos ? text.npos : text.find(',', c1 + 1);
            if (c1 == text.npos || c2 == text.npos || text.find(',', c2 + 1) != text.npos)
                throw std::runtime_error("Expected --subject-position X,Y,Z");
            subjectPosition = glm::vec3(
                number(text.substr(0, c1), -100000.f, 100000.f),
                number(text.substr(c1 + 1, c2 - c1 - 1), -100000.f, 100000.f),
                number(text.substr(c2 + 1), -100000.f, 100000.f));
        } else if (arg == "--subject-yaw") {
            subjectYawDeg = number(value(), -360.f, 360.f);
        } else if (arg == "--frames") {
            options.frames = number(value(), 1u, 1'000'000u);
            framesSet = true;
        } else if (arg == "--render-scale") {
            auto scale = value();
            requestedScale = true;
            options.renderScale.automatic = scale == "auto";
            if (!options.renderScale.automatic) options.renderScale.fixed = number(scale, .5f, 1.f);
        } else if (arg == "--switch-scale") {
            auto text = value();
            auto sep = text.find(':');
            if (sep == text.npos) throw std::runtime_error("Expected --switch-scale FRAME:auto|0.5..1");
            tatara::ScaleSwitch sw{};
            sw.frame = number(text.substr(0, sep), 0u, 1'000'000u);
            auto mode = text.substr(sep + 1);
            sw.automatic = mode == "auto";
            if (!sw.automatic) sw.fixed = number(mode, .5f, 1.f);
            options.scaleSwitches.push_back(sw);
        } else if (arg == "--switch-view") {
            auto text = value();
            auto sep = text.find(':');
            if (sep == text.npos) throw std::runtime_error("Expected --switch-view FRAME:<view>");
            options.viewSwitches.push_back({number(text.substr(0, sep), 0u, 1'000'000u),
                                            parseView(text.substr(sep + 1))});
        } else if (arg == "--step-hz") {
            options.stepHz = number(value(), 1.f, 10000.f);
            stepHzSet = true;
        } else if (arg == "--frame-budget") {
            requestedScale = true;
            options.renderScale.budgetMs = number(value(), std::numeric_limits<float>::min(),
                                                   std::numeric_limits<float>::max());
        } else if (arg == "--size") {
            auto dimensions = value();
            auto split = dimensions.find('x');
            if (split == dimensions.npos) throw std::runtime_error("Expected --size WIDTHxHEIGHT");
            options.width = number(dimensions.substr(0, split), 1u, 16384u);
            options.height = number(dimensions.substr(split + 1), 1u, 16384u);
        } else if (arg == "--view") {
            options.settings.view = parseView(value());
        } else if (arg == "--selftest") {
            auto mode = value();
            if (mode == "window") options.testWindow = true;
            else if (mode == "hair-sync") testHairSync = true;
            else throw std::runtime_error("Unknown selftest: " + std::string(mode));
        } else if (arg == "--sync-hz") {
            testHairSyncHz = number(value(), 15.f, 240.f);
        } else throw std::runtime_error("Unknown argument: " + std::string(arg));
    }
    const bool headless = !options.capture.empty() || !options.captureSequence.empty();
    if (headless && options.testWindow)
        throw std::runtime_error("--capture/--capture-sequence and --selftest window are mutually exclusive");
    if (options.testWindow && testHairSync)
        throw std::runtime_error("--selftest window and --selftest hair-sync are mutually exclusive");
    if (testHairSyncHz > 0.f && !testHairSync)
        throw std::runtime_error("--sync-hz needs --selftest hair-sync");
    if (testHairSync) {
        std::string ignored;
        auto reject = [&](std::string_view name) {
            if (!ignored.empty()) ignored += ", ";
            ignored += name;
        };
        if (!options.timings.empty()) reject("--timings");
        if (options.warmup) reject("--warmup");
        if (!options.scaleSwitches.empty()) reject("--switch-scale");
        if (!options.viewSwitches.empty()) reject("--switch-view");
        if (!script.empty()) reject("--script");
        if (framesSet) reject("--frames");
        if (stepHzSet) reject("--step-hz");
        if (!options.captureSequence.empty()) reject("--capture-sequence");
        if (lightAzimuthDeg) reject("--light-azimuth");
        if (subjectPosition) reject("--subject-position");
        if (subjectYawDeg) reject("--subject-yaw");
        if (!ignored.empty())
            throw std::runtime_error(ignored + " cannot be used with --selftest hair-sync");
    }
    if (!headless && !testHairSync &&
        (!options.timings.empty() || options.warmup || options.referenceShadowSamples ||
         options.poisonFrame || options.poisonMargin != tatara::MarginPoison::none ||
         !options.scaleSwitches.empty() || !options.viewSwitches.empty()))
        throw std::runtime_error("--timings, --warmup, --reference-shadows, --poison-history, --poison-margin, --switch-scale and --switch-view need --capture or --capture-sequence");
    if (options.referenceShadowSeed && !options.referenceShadowSamples)
        throw std::runtime_error("--reference-seed needs --reference-shadows");
    if (!script.empty()) options.script = yard::readScript(script);
    if (!headless && !testHairSync && framesSet) options.maxWindowFrames = options.frames;
    if ((headless || testHairSync) && !requestedScale) options.renderScale.automatic = false;
    if (testHairSync && testHairSyncHz == 0.f) {
        const std::string baseCapture = options.capture;
        for (float hz : {45.f, 90.f, 144.f}) {
            tatara::Options runOpt = options;
            runOpt.capture = (hz == 90.f) ? baseCapture : std::string{};
            auto world = yard::open(runOpt, art, scene, timeSet, lightAzimuthDeg, subjectPosition, subjectYawDeg, strandHair);
            tatara::runHairSyncCheck(runOpt, std::move(world), yard::hairSyncPlan(hz));
        }
        return 0;
    }
    auto world = yard::open(options, art, scene, timeSet, lightAzimuthDeg, subjectPosition, subjectYawDeg, strandHair);
    if (testHairSync) tatara::runHairSyncCheck(options, std::move(world), yard::hairSyncPlan(testHairSyncHz));
    else tatara::run(options, std::move(world));
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Horimono: " << e.what() << '\n';
    return 1;
}
