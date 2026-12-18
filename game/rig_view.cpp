#include "rig_view.hpp"
#include <glm/gtc/constants.hpp>
#include <algorithm>
#include <cmath>

namespace yard {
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

tatara::LocalPose restPose(const tatara::Skeleton& skeleton) {
    tatara::LocalPose local;
    local.reserve(skeleton.size());
    for (const auto& joint : skeleton) local.push_back(joint.rest);
    return local;
}

glm::quat rigCameraRotation(const tatara::Scene& scene, const tatara::RigCamera& camera,
                            const tatara::Pose& start, float hours) {
    glm::quat rigRot = start.rotation;
    if (camera.alignLight) {
        const auto sunDir = tatara::lightDirection(scene, hours);
        const auto localFwd = camera.view.pose.rotation * glm::vec3(0, 0, -1);
        if (std::hypot(sunDir.x, sunDir.z) > 1e-4f && std::hypot(localFwd.x, localFwd.z) > 1e-4f) {
            const float sunAz = std::atan2(sunDir.x, sunDir.z);
            const float worldFwdAz = sunAz - glm::pi<float>() + camera.lightAzimuth;
            const float localFwdAz = std::atan2(localFwd.x, localFwd.z);
            rigRot = glm::angleAxis(worldFwdAz - localFwdAz, glm::vec3(0, 1, 0));
        }
    }
    return rigRot;
}

tatara::Pose rigCameraWorldPose(const tatara::RigCamera& camera, const tatara::Pose& start, glm::quat rigRot) {
    return {camera.view.pose.name,
            start.position + rigRot * camera.view.pose.position,
            glm::normalize(rigRot * camera.view.pose.rotation)};
}

void addStandInClips(tatara::Rig& rig, const std::filesystem::path& donor) {
    auto trajectories = tatara::loadTrajectories(donor);
    auto standing = std::ranges::find_if(rig.cameras, [](const tatara::RigCamera& c) {
        return c.view.pose.name == "ref-front" && !c.pose.empty();
    });
    tatara::LocalPose basePose = standing != rig.cameras.end() ? standing->pose : restPose(rig.skeleton);
    for (auto& [clipName, trajectory] : trajectories) {
        tatara::Clip clip;
        clip.poses.reserve(trajectory.size() * basePose.size());
        for (size_t i = 0; i < trajectory.size(); ++i)
            clip.poses.insert(clip.poses.end(), basePose.begin(), basePose.end());
        clip.trajectory = std::move(trajectory);
        rig.clips.emplace(clipName, std::move(clip));
    }
}
} // namespace yard
