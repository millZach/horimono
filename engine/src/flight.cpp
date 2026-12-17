#include "flight.hpp"
#include <algorithm>
#include <cmath>

namespace tatara {
namespace {
glm::vec2 stick(float x, float y) {
    constexpr float deadZone = .165f;
    glm::vec2 value{x, y};
    float length = glm::length(value);
    if (length <= deadZone) return {};
    float s = (std::min(length, 1.f) - deadZone) / (1 - deadZone);
    return (value / length) * (s * (.42f + .58f * s));
}
} // namespace

Flight::Flight() { connect(); }
Flight::~Flight() {
    if (pad) SDL_CloseGamepad(pad);
}
SDL_JoystickID Flight::controller() const {
    return pad ? SDL_GetGamepadID(pad) : 0;
}
void Flight::connect() {
    int count = 0;
    auto ids = SDL_GetGamepads(&count);
    for (int i = 0; !pad && i < count; ++i) pad = SDL_OpenGamepad(ids[i]);
    SDL_free(ids);
}

void Flight::event(const SDL_Event& e, bool mouseLook) {
    if (e.type == SDL_EVENT_GAMEPAD_ADDED && !pad) connect();
    if (e.type == SDL_EVENT_GAMEPAD_REMOVED && e.gdevice.which == controller()) {
        SDL_CloseGamepad(pad);
        pad = nullptr;
        connect();
    }
    if (e.type == SDL_EVENT_MOUSE_MOTION && mouseLook)
        mouse += glm::vec2(e.motion.xrel, e.motion.yrel);
    if (e.type == SDL_EVENT_WINDOW_FOCUS_LOST) mouse = {};
    if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat) {
        if (e.key.scancode == SDL_SCANCODE_LEFTBRACKET) timeStep -= .25f;
        if (e.key.scancode == SDL_SCANCODE_RIGHTBRACKET) timeStep += .25f;
    }
}

void Flight::update(Camera& camera, float& hours, float dt) {
    dt = std::clamp(dt, 0.f, .05f);
    auto keys = SDL_GetKeyboardState(nullptr);
    auto axis = [&](SDL_Scancode positive, SDL_Scancode negative) {
        return static_cast<float>(keys[positive]) - static_cast<float>(keys[negative]);
    };
    glm::vec3 move{axis(SDL_SCANCODE_D, SDL_SCANCODE_A), axis(SDL_SCANCODE_E, SDL_SCANCODE_Q),
                   axis(SDL_SCANCODE_W, SDL_SCANCODE_S)};
    glm::vec2 look = mouse * .0021f;
    mouse = {};
    bool fast = keys[SDL_SCANCODE_LSHIFT] || keys[SDL_SCANCODE_RSHIFT];
    if (pad && SDL_GamepadConnected(pad)) {
        auto value = [&](SDL_GamepadAxis a) { return SDL_GetGamepadAxis(pad, a) / 32767.f; };
        auto left = stick(value(SDL_GAMEPAD_AXIS_LEFTX), -value(SDL_GAMEPAD_AXIS_LEFTY));
        auto right = stick(value(SDL_GAMEPAD_AXIS_RIGHTX), value(SDL_GAMEPAD_AXIS_RIGHTY));
        move += glm::vec3(left.x, value(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) - value(SDL_GAMEPAD_AXIS_LEFT_TRIGGER), left.y);
        look += right * (2.32f * dt);
        fast |= SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER);
    }
    camera.yaw += look.x;
    camera.pitch = std::clamp(camera.pitch - look.y, -1.548f, 1.548f);
    auto forward = camera.forward();
    const glm::vec3 up{0,1,0};
    auto right = glm::normalize(glm::cross(forward, up));
    auto direction = right * move.x + up * move.y + forward * move.z;
    camera.eye += direction * ((fast ? 13.f : 4.1f) * dt / std::max(1.f, glm::length(direction)));
    float change = timeStep + 2.35f * dt * axis(SDL_SCANCODE_RIGHTBRACKET, SDL_SCANCODE_LEFTBRACKET);
    if (change != 0) hours = std::fmod(hours + change + 24, 24.f);
    timeStep = 0;
}
} // namespace tatara
