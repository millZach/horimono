#include "yard.hpp"
#include "player.hpp"
#include "rig_view.hpp"
#include <tatara/assets.hpp>
#include <tatara/sim.hpp>
#include <glm/trigonometric.hpp>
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
    tatara::Pose pose;
    float verticalFov = 0.f;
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
        verticalFov = found->verticalFov;
    }
    return cameraFromPose(pose, verticalFov);
}
} // namespace

tatara::Scene open(tatara::Options& options, fs::path art, std::string name, bool timeSet,
                   std::optional<float> lightAzimuthDeg,
                   std::optional<glm::vec3> subjectPosition,
                   std::optional<float> subjectYawDeg,
                   bool strandHair) {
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
    auto folder = automatic && (name == "fixture" || name == "playground" || name == "materials")
                ? base / "fixtures" : art / "cooked";
    auto path = folder / (name + ".scene");
    if (!fs::exists(path)) throw std::runtime_error("Missing " + path.string() + ". Run tatara-cook first.");
    std::cout << "Loading " << path.string() << '\n';
    auto scene = tatara::loadScene(path);
    lightYard(scene);
    if (!timeSet) options.settings.hours = scene.sun.hour;
    if (name == "yard" || name == "playground") {
        auto start = std::ranges::find(scene.markers, "player-start", &tatara::Pose::name);
        if (start == scene.markers.end()) throw std::runtime_error("Missing player-start in " + name);
        auto standIn = base / "fixtures" / "figure.rig";
        auto model = name == "yard" && fs::exists(folder / "arata.rig") ? folder / "arata.rig" : standIn;
        std::cout << "Loading " << model.string() << '\n';
        auto rig = tatara::loadRig(scene, model);
        if (strandHair) {
            auto groomPath = model;
            groomPath.replace_extension(".groom");
            if (fs::exists(groomPath)) {
                std::cout << "Loading " << groomPath.string() << '\n';
                tatara::StrandHairAttachment binding{};
                binding.groomPath = groomPath;
                binding.firstObject = rig.firstObject;
                binding.objectCount = rig.objectCount;
                binding.firstJoint = rig.firstJoint;
                binding.skeletonKey = tatara::skeletonCompatibilityKey(rig.skeleton);
                binding.bindMatrices.reserve(rig.skeleton.size());
                for (const auto& j : rig.skeleton) binding.bindMatrices.push_back(glm::inverse(j.inverseBind));
                scene.strandHair = std::move(binding);
                scene.wantsSimSteps = true;
            } else {
                std::cout << "No cooked groom beside " << model.string() << "; using hair cards\n";
            }
        }
        auto rigCam = options.camera.empty() ? rig.cameras.end()
                    : std::ranges::find_if(rig.cameras, [&](const tatara::RigCamera& c) {
                          return c.view.pose.name == options.camera;
                      });
        if (rigCam != rig.cameras.end()) {
            auto activeCam = *rigCam;
            if (lightAzimuthDeg) {
                activeCam.alignLight = true;
                activeCam.lightAzimuth = glm::radians(*lightAzimuthDeg);
            }
            if (!timeSet && activeCam.hour >= 0.f) options.settings.hours = activeCam.hour;
            if (activeCam.hasExposure) scene.exposureStops = activeCam.exposureStops;
            tatara::Pose stand = *start;
            if (subjectPosition) stand.position = *subjectPosition;
            glm::quat rigRot{};
            if (subjectYawDeg && !lightAzimuthDeg) {
                rigRot = glm::angleAxis(glm::radians(*subjectYawDeg), glm::vec3(0.f, 1.f, 0.f));
            } else {
                rigRot = rigCameraRotation(scene, activeCam, stand, options.settings.hours);
            }
            glm::mat4 rigTransform = glm::mat4_cast(rigRot);
            rigTransform[3] = glm::vec4(stand.position, 1.f);
            for (size_t i = 0; i < rig.objectCount; ++i)
                scene.objects.at(rig.firstObject + i).transform =
                    scene.objects.at(rig.firstObject + i).previous = rigTransform;
            auto worldPose = rigCameraWorldPose(activeCam, stand, rigRot);
            auto view = cameraFromPose(worldPose, activeCam.view.verticalFov);
            auto staticPose = activeCam.pose.empty() ? restPose(rig.skeleton) : activeCam.pose;
            auto sharedRig = std::make_shared<tatara::Rig>(std::move(rig));
            auto prev = std::move(scene.update);
            scene.update = [sharedRig, rigTransform, staticPose = std::move(staticPose), prev = std::move(prev)](
                               tatara::Frame frame) {
                sharedRig->pose(frame, rigTransform, staticPose);
                if (prev) prev(frame);
            };
            scene.camera = [view](float) { return view; };
        } else {
            if (rig.clips.empty() && model != standIn && fs::exists(standIn)) {
                std::cout << "Using stand-in clips from " << standIn.string() << '\n';
                addStandInClips(rig, standIn);
            }
            auto player = std::make_shared<Player>(scene, std::move(rig), *start);
            auto prev = std::move(scene.update);
            scene.update = [player, prev = std::move(prev)](tatara::Frame frame) {
                player->update(frame);
                if (prev) prev(frame);
            };
            scene.subjectPosition = [player] { return player->position(); };
            if (options.camera.empty() || options.camera == "follow") {
                scene.followCamera = true;
                options.camera = "follow";
                scene.camera = [player](float) { return player->camera(); };
            }
        }
    }
    if (options.exposureStops) scene.exposureStops = *options.exposureStops;
    if (!scene.camera) scene.camera = [view = camera(scene, options.camera)](float) { return view; };
    if (name != "fixture" && name != "playground") {
        auto start = std::ranges::find(scene.markers, "player-start", &tatara::Pose::name);
        const glm::vec3 origin = start != scene.markers.end() ? start->position : glm::vec3(0.f);
        scene.wind = {glm::normalize(glm::vec3(0.8f, 0.f, 0.6f)), 0.75f, origin, 35.6f, 29.f, 36.5f};
    }
    return scene;
}

tatara::SyncCheckPlan hairSyncPlan(float hz) {
    tatara::SyncCheckPlan plan{};
    plan.hz = hz;
    plan.endSeconds = 7.75f;
    plan.hitchAtSeconds = 2.95f;
    plan.hitchDt = 0.50f;
    plan.requireFallbackCheck = true;
    plan.requireRootProbe = true;

    // Measure from frame 0 through walking, fast turns, a 0.5 s hitch, a far-limit round-trip out
    // into cards and back into strands, and a follow-up walk.
    plan.windows = {
        {"walk", 0.0f, 1.95f, 10u, true, false, 1, 0.5, 0.5, 0.5, 1.5, 1.0, 0.0},
        {"turn", 1.95f, 2.95f, 10u, true, false, 0, 1.0, 1.0, 1.0, 1.5, 0.0, 60.0},
        {"hitch", 2.95f, 3.65f, 2u, true, false, 0, 1.0, 1.0, 1.0, 1.5, 0.0, 0.0},
        {"distance", 3.65f, 7.20f, 10u, false, true, 1, 1.0, 1.0, 1.0, 1.5, 0.0, 0.0},
        {"post-walk", 7.20f, 7.75f, 5u, true, false, 0, 0.5, 0.5, 0.5, 1.5, 0.25, 0.0},
    };
    plan.captures = {
        {"_walk_", 1.00f, 1.90f, 0.10f, 8u},
        {"_turn_", 1.98f, 2.92f, 0.10f, 8u},
    };

    struct ScriptState {
        bool detached = false;
        bool reattached = false;
    };
    auto state = std::make_shared<ScriptState>();
    plan.inputAt = [state](float seconds, float dt, uint32_t) -> tatara::Input {
        tatara::Input input{};
        if (seconds < 3.65f) {
            input.secondary = true;
            if (seconds < 0.45f) {
                input.look = {-2.2f * dt, 0.f};
            } else if (seconds < 1.95f) {
                input.move = {0.f, 1.f};
                input.digital = true;
            } else if (seconds < 2.30f) {
                input.move = {1.f, 0.f};
                input.digital = true;
            } else if (seconds < 2.65f) {
                input.move = {-1.f, 0.f};
                input.digital = true;
            } else if (seconds < 2.95f) {
                input.move = {0.f, -1.f};
                input.digital = true;
            } else {
                input.move = {0.f, 1.f};
                input.digital = true;
            }
        } else if (seconds < 4.25f) {
            // Release close-look so the camera smoothly returns to follow distance (~3.45 m, 48 deg FOV).
            input.secondary = false;
        } else if (seconds < 5.70f) {
            // Detach free camera once and pull out past the 12.6 m effective far limit (~22 m) into cards.
            if (!state->detached) {
                input.toggleCamera = true;
                state->detached = true;
            }
            input.move = {0.f, -1.f};
            input.flyFast = true;
        } else if (seconds < 7.15f) {
            // Fly back inside the far limit (~3.4 m) so strands return cleanly.
            input.move = {0.f, 1.f};
            input.flyFast = true;
        } else {
            // Re-attach follow camera once and resume walking.
            if (!state->reattached) {
                input.toggleCamera = true;
                state->reattached = true;
            }
            input.move = {0.f, 1.f};
            input.digital = true;
        }
        return input;
    };
    return plan;
}
} // namespace yard
