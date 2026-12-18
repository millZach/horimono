#pragma once
#include <tatara/assets.hpp>
#include <filesystem>

namespace yard {
tatara::Camera cameraFromPose(const tatara::Pose& pose, float verticalFov);
tatara::LocalPose restPose(const tatara::Skeleton& skeleton);
glm::quat rigCameraRotation(const tatara::Scene& scene, const tatara::RigCamera& camera,
                            const tatara::Pose& start, float hours);
tatara::Pose rigCameraWorldPose(const tatara::RigCamera& camera, const tatara::Pose& start, glm::quat rigRot);
void addStandInClips(tatara::Rig& rig, const std::filesystem::path& donor);
} // namespace yard
