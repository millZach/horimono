#pragma once
#include <tatara/scene.hpp>
#include <SDL3/SDL.h>
#include <array>

namespace tatara {
class Flight {
public:
    Flight();
    ~Flight();
    Flight(const Flight&) = delete;
    Flight& operator=(const Flight&) = delete;
    void event(const SDL_Event& e, bool mouseLook);
    Input read(float& hours, float dt);
    static void fly(Camera& camera, const Input& input, float dt);
    SDL_JoystickID controller() const;

private:
    void connect();
    SDL_Gamepad* pad{};
    glm::vec2 mouse{};
    std::array<bool, SDL_SCANCODE_COUNT> keys{};
    bool alternate{}, pressed{}, toggle{};
    float timeStep{};
};

// Advance simulation before choosing the view. A detached camera leaves
// the scene running while directing input exclusively to flight.
struct Navigation {
    Camera camera;
    bool detached{};
    Camera advance(Scene& scene, Input input, float dt, float seconds, bool windowed, float hours = 12);
};
} // namespace tatara
