#include "yard.hpp"
#include "player.hpp"
#include <tatara/assets.hpp>
#include <glm/gtc/constants.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace yard {
namespace {
namespace fs = std::filesystem;

fs::path siblingArt(fs::path base) {
    // Development builds live in build/<preset>/bin. An unpacked package
    // instead looks for a checkout beside the package itself.
    if (base.filename() == "bin" && base.parent_path().parent_path().filename() == "build")
        base = base.parent_path().parent_path().parent_path();
    return base.parent_path() / "horimono-art";
}

tatara::Camera camera(const tatara::Scene& scene, std::string& name) {
    if (name.empty() && !scene.cameras.empty()) name = scene.cameras.front().pose.name;
    tatara::Camera result;
    tatara::Pose pose;
    if (name.empty()) {
        auto start = std::ranges::find(scene.markers, "player-start", &tatara::Pose::name);
        if (start == scene.markers.end()) throw std::runtime_error("No camera or player-start marker");
        pose = *start;
        pose.position.y += 1.6f;
        name = pose.name;
    } else {
        auto found = std::ranges::find_if(scene.cameras, [&](const auto& c) { return c.pose.name == name; });
        if (found == scene.cameras.end()) throw std::runtime_error("Unknown camera: " + name);
        pose = found->pose;
        result.verticalFov = found->verticalFov;
    }
    result.eye = pose.position;
    auto forward = pose.rotation * glm::vec3(0, 0, -1);
    auto up = pose.rotation * glm::vec3(0, 1, 0);
    result.aimAt(result.eye + forward);
    glm::vec3 right{std::cos(result.yaw), 0, std::sin(result.yaw)};
    result.roll = std::atan2(glm::dot(up, right), glm::dot(up, glm::cross(right, forward)));
    return result;
}
} // namespace

tatara::Scene open(tatara::Options& options, fs::path art, std::string name, bool timeSet) {
    if (name == "test") {
        if (options.camera.empty()) options.camera = "wide";
        return create(options.camera);
    }
    const auto base = tatara::executableDirectory();
    const bool automatic = art.empty();
    if (automatic) art = siblingArt(base);
    if (name.empty())
        name = automatic && !fs::exists(art / "cooked" / "yard.scene") ? "playground" : "yard";
    if (fs::path(name).filename() != name) throw std::runtime_error("Expected a scene name, not a path");
    auto folder = automatic && (name == "fixture" || name == "playground") ? base / "fixtures" : art / "cooked";
    auto path = folder / (name + ".scene");
    if (!fs::exists(path)) throw std::runtime_error("Missing " + path.string() + ". Run tatara-cook first.");
    std::cout << "Loading " << path.string() << '\n';
    auto scene = tatara::loadScene(path);
    if (name == "yard" || name == "playground") {
        auto start = std::ranges::find(scene.markers, "player-start", &tatara::Pose::name);
        if (start == scene.markers.end()) throw std::runtime_error("Missing player-start in " + name);
        auto model = folder / "arata.rig";
        if (!fs::exists(model) || tatara::clipNames(model).empty()) model = base / "fixtures" / "figure.rig";
        std::cout << "Loading " << model.string() << '\n';
        auto rig = tatara::loadRig(scene, model);
        auto player = std::make_shared<Player>(scene, std::move(rig), *start);
        scene.update = [player](tatara::Frame frame) { player->update(frame); };
        if (options.camera.empty() || options.camera == "follow") {
            scene.followCamera = true;
            options.camera = "follow";
            scene.camera = [player](float) { return player->camera(); };
        }
    }
    if (!scene.camera) scene.camera = [view = camera(scene, options.camera)](float) { return view; };
    lightYard(scene);
    if (!timeSet) options.settings.hours = scene.sun.hour;
    // Orient the whole time-of-day path to pass through the authored direction.
    auto& env = scene.environment;
    float angle = (scene.sun.hour - 12) * glm::pi<float>() / 12;
    auto atHour = glm::normalize(env.evening * std::sin(angle) + env.noon * std::cos(angle));
    glm::quat align(atHour, glm::normalize(scene.sun.direction));
    env.noon = align * env.noon;
    env.evening = align * env.evening;
    return scene;
}
} // namespace yard
