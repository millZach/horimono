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
    auto projection = glm::perspective(glm::radians(verticalFov), aspect, 0.045f, 600.f);
    projection[1][1] *= -1;
    glm::vec3 up{0, 1, 0};
    if (roll != 0) {
        glm::vec3 right{std::cos(yaw), 0, std::sin(yaw)};
        up = glm::cross(right, forward()) * std::cos(roll) + right * std::sin(roll);
    }
    return projection * glm::lookAt(eye, eye + forward(), up);
}
} // namespace tatara
