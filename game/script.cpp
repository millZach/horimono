#include "yard.hpp"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <fstream>
#include <map>
#include <stdexcept>

namespace yard {
std::function<tatara::Input(uint32_t)> readScript(const std::filesystem::path& path) try {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("Cannot open input script");
    auto keys = nlohmann::json::parse(stream);
    if (!keys.is_array() || keys.empty()) throw std::runtime_error("Expected an array of input frames");
    std::map<uint32_t, tatara::Input> frames;
    for (const auto& key : keys) {
        if (!key.is_object() || !key.contains("frame") || !key.at("frame").is_number_unsigned() ||
            key.at("frame").get<uint64_t>() >= 1'000'000)
            throw std::runtime_error("Expected a frame number from 0 to 999999");
        for (const auto& [name, _] : key.items())
            if (name != "frame" && name != "hold" && name != "look" && name != "move")
                throw std::runtime_error("Unknown script input " + name);
        auto frame = key.at("frame").get<uint32_t>();
        if (!frames.empty() && frame <= frames.rbegin()->first)
            throw std::runtime_error("Frame numbers must increase");
        auto& input = frames[frame];
        auto pair = [&](const char* name, float limit) {
            const auto& values = key.at(name);
            if (!values.is_array() || values.size() != 2)
                throw std::runtime_error(std::string("Expected two numbers in ") + name);
            auto xy = values.get<std::array<float, 2>>();
            if (std::max(std::abs(xy[0]), std::abs(xy[1])) > limit)
                throw std::runtime_error(std::string("Out of range: ") + name);
            return glm::vec2(xy[0], xy[1]);
        };
        if (key.contains("look")) input.look = glm::radians(pair("look", 360));
        if (key.contains("move")) input.move = pair("move", 1);
        for (const auto& button : key.value("hold", std::vector<std::string>{})) {
            if (button == "W") input.move.y += 1;
            else if (button == "A") input.move.x -= 1;
            else if (button == "S") input.move.y -= 1;
            else if (button == "D") input.move.x += 1;
            else if (button == "E") input.vertical += 1;
            else if (button == "Q") input.vertical -= 1;
            else if (button == "Shift") input.fast = input.flyFast = true;
            else if (button == "Space") input.primary = true;
            else if (button == "RMB") input.secondary = true;
            else if (button == "F2") input.toggleCamera = true;
            else if (button == "[") input.timeChange -= 2.35f / 60.f;
            else if (button == "]") input.timeChange += 2.35f / 60.f;
            else throw std::runtime_error("Unknown script button " + button);
        }
        input.digital = !key.contains("move") && input.move != glm::vec2(0);
        input.move /= std::max(1.f, glm::length(input.move));
    }
    return [frames = std::move(frames)](uint32_t frame) {
        auto it = frames.upper_bound(frame);
        if (it == frames.begin()) return tatara::Input{};
        auto [first, input] = *std::prev(it);
        if (frame != first) {
            input.look = {};
            input.toggleCamera = false;
        }
        return input;
    };
} catch (const std::exception& e) {
    throw std::runtime_error(path.string() + ": " + e.what());
}
} // namespace yard
