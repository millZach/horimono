#pragma once
#include <glm/glm.hpp>

namespace tatara {
// One displayed frame. Stick responses and mouse deltas are combined
// before reaching the application. Look is a delta in radians (+right/down).
struct Input {
    glm::vec2 move{}, look{}; // +right/forward
    float vertical{}, timeChange{};
    bool digital{}, fast{}, primary{}, secondary{}, toggleCamera{};
    bool flyFast{};
};
} // namespace tatara
