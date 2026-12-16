#pragma once
#include <tatara/camera.hpp>
#include <SDL3/SDL.h>

namespace tatara {
class Flight {
public:
    Flight();
    ~Flight();
    Flight(const Flight&) = delete;
    Flight& operator=(const Flight&) = delete;
    void event(const SDL_Event& e, bool mouseLook);
    void update(Camera& camera, float& hours, float dt);
    SDL_JoystickID controller() const;

private:
    void connect();
    SDL_Gamepad* pad{};
    glm::vec2 mouse{};
    float timeStep{};
};
} // namespace tatara
