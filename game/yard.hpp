#pragma once
#include <tatara/application.hpp>
#include <optional>
#include <string>

namespace yard {
std::function<tatara::Input(uint32_t)> readScript(const std::filesystem::path& path);
tatara::Scene open(tatara::Options& options, std::filesystem::path art, std::string name, bool timeSet,
                   std::optional<float> lightAzimuthDeg = std::nullopt,
                   std::optional<glm::vec3> subjectPosition = std::nullopt,
                   std::optional<float> subjectYawDeg = std::nullopt,
                   bool strandHair = false);
tatara::SyncCheckPlan hairSyncPlan(float hz);
tatara::Scene create(const std::string& camera);
void lightYard(tatara::Scene& scene);
} // namespace yard
