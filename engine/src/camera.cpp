#include <tatara/camera.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <cmath>

namespace tatara {
glm::vec3 Camera::forward() const {
    return {std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch)};
}

void Camera::aimAt(glm::vec3 target) {
    auto d = target - eye;
    yaw = std::atan2(d.x, -d.z);
    pitch = std::atan2(d.y, std::hypot(d.x, d.z));
}

glm::mat4 Camera::viewProjection(float aspect) const {
    // Right-handed infinite projection with reversed floating-point depth.
    // The near plane maps to one, and depth approaches zero at infinity.
    const float scale = 1.f / std::tan(.5f * glm::radians(verticalFov));
    glm::mat4 projection(0);
    projection[0][0] = scale / aspect;
    projection[1][1] = -scale;
    projection[2][3] = -1;
    projection[3][2] = .045f;
    glm::vec3 up{0, 1, 0};
    if (roll != 0) {
        glm::vec3 right{std::cos(yaw), 0, std::sin(yaw)};
        up = glm::cross(right, forward()) * std::cos(roll) + right * std::sin(roll);
    }
    return projection * glm::lookAt(eye, eye + forward(), up);
}
} // namespace tatara
