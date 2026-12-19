#pragma once
#include <glm/glm.hpp>

namespace tatara {
struct Camera {
    glm::vec3 eye{};
    float yaw{}, pitch{};
    float verticalFov = 55.0f;
    float roll{};
    bool cut = false;

    glm::vec3 forward() const;
    void aimAt(glm::vec3 target);
    glm::mat4 viewProjection(float aspect) const;
};
} // namespace tatara
