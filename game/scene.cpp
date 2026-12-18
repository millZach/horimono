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

tatara::Camera cameraFromPose(const tatara::Pose& pose, float verticalFov) {
    tatara::Camera result;
    if (verticalFov > 0.f) result.verticalFov = verticalFov;
    result.eye = pose.position;
    auto forward = pose.rotation * glm::vec3(0, 0, -1);
    auto up = pose.rotation * glm::vec3(0, 1, 0);
    result.aimAt(result.eye + forward);
    glm::vec3 right{std::cos(result.yaw), 0, std::sin(result.yaw)};
    result.roll = std::atan2(glm::dot(up, right), glm::dot(up, glm::cross(right, forward)));
    return result;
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

tatara::LocalPose restPose(const tatara::Skeleton& skeleton) {
    tatara::LocalPose local;
    local.reserve(skeleton.size());
    for (const auto& joint : skeleton) local.push_back(joint.rest);
    return local;
}

void addStandInClips(tatara::Rig& rig, const fs::path& donor) {
    auto trajectories = tatara::loadTrajectories(donor);
    tatara::LocalPose basePose;
    auto standing = std::ranges::find_if(rig.cameras, [](const tatara::RigCamera& c) {
        return c.view.pose.name == "ref-front" && !c.pose.empty();
    });
    basePose = standing != rig.cameras.end() ? standing->pose : restPose(rig.skeleton);
    for (auto& [clipName, trajectory] : trajectories) {
        tatara::Clip clip;
        clip.poses.reserve(trajectory.size() * basePose.size());
        for (size_t i = 0; i < trajectory.size(); ++i)
            clip.poses.insert(clip.poses.end(), basePose.begin(), basePose.end());
        clip.trajectory = std::move(trajectory);
        rig.clips.emplace(clipName, std::move(clip));
    }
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
        auto rigCam = options.camera.empty() ? rig.cameras.end()
                    : std::ranges::find_if(rig.cameras, [&](const tatara::RigCamera& c) {
                          return c.view.pose.name == options.camera;
                      });
        if (rigCam != rig.cameras.end()) {
            if (!timeSet && rigCam->hour >= 0.f) options.settings.hours = rigCam->hour;
            glm::quat rigRot = start->rotation;
            if (rigCam->alignLight) {
                const auto sunDir = tatara::lightDirection(scene, options.settings.hours);
                const auto localFwd = rigCam->view.pose.rotation * glm::vec3(0, 0, -1);
                if (std::hypot(sunDir.x, sunDir.z) > 1e-4f && std::hypot(localFwd.x, localFwd.z) > 1e-4f) {
                    const float sunAz = std::atan2(sunDir.x, sunDir.z);
                    const float worldFwdAz = sunAz - glm::pi<float>() + rigCam->lightAzimuth;
                    const float localFwdAz = std::atan2(localFwd.x, localFwd.z);
                    rigRot = glm::angleAxis(worldFwdAz - localFwdAz, glm::vec3(0, 1, 0));
                }
            }
            glm::mat4 rigTransform = glm::mat4_cast(rigRot);
            rigTransform[3] = glm::vec4(start->position, 1.f);
            for (size_t i = 0; i < rig.objectCount; ++i)
                scene.objects.at(rig.firstObject + i).transform =
                    scene.objects.at(rig.firstObject + i).previous = rigTransform;
            tatara::Pose worldPose{rigCam->view.pose.name,
                                   start->position + rigRot * rigCam->view.pose.position,
                                   glm::normalize(rigRot * rigCam->view.pose.rotation)};
            auto view = cameraFromPose(worldPose, rigCam->view.verticalFov);
            auto staticPose = rigCam->pose.empty() ? restPose(rig.skeleton) : rigCam->pose;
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
            if (options.camera.empty() || options.camera == "follow") {
                scene.followCamera = true;
                options.camera = "follow";
                scene.camera = [player](float) { return player->camera(); };
            }
        }
    }
    if (!scene.camera) scene.camera = [view = camera(scene, options.camera)](float) { return view; };
    if (name != "fixture" && name != "playground") {
        auto start = std::ranges::find(scene.markers, "player-start", &tatara::Pose::name);
        const glm::vec3 origin = start != scene.markers.end() ? start->position : glm::vec3(0.f);
        scene.wind = {glm::normalize(glm::vec3(0.8f, 0.f, 0.6f)), 0.75f, origin, 35.6f, 29.f, 36.5f, 0.f};
    }
    return scene;
}
} // namespace yard
