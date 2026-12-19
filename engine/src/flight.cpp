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
    if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && mouseLook && e.button.button == SDL_BUTTON_RIGHT)
        alternate = true;
    if ((e.type == SDL_EVENT_MOUSE_BUTTON_UP && e.button.button == SDL_BUTTON_RIGHT) || !mouseLook)
        alternate = false;
    if (e.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
        mouse = {};
        keys.fill(false);
        pressed = alternate = toggle = false;
    }
    if (e.type == SDL_EVENT_KEY_DOWN || e.type == SDL_EVENT_KEY_UP)
        keys[e.key.scancode] = e.type == SDL_EVENT_KEY_DOWN;
    if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && e.gbutton.which == controller() &&
        e.gbutton.button == SDL_GAMEPAD_BUTTON_SOUTH) pressed = true;
    if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat) {
        if (e.key.scancode == SDL_SCANCODE_F2) toggle = true;
        if (e.key.scancode == SDL_SCANCODE_SPACE) pressed = true;
        if (e.key.scancode == SDL_SCANCODE_LEFTBRACKET) timeStep -= .25f;
        if (e.key.scancode == SDL_SCANCODE_RIGHTBRACKET) timeStep += .25f;
    }
}

Input Flight::read(float& hours, float dt) {
    dt = std::clamp(dt, 0.f, .05f);
    auto axis = [&](SDL_Scancode positive, SDL_Scancode negative) {
        return static_cast<float>(keys[positive]) - static_cast<float>(keys[negative]);
    };
    Input input;
    input.move = {axis(SDL_SCANCODE_D, SDL_SCANCODE_A), axis(SDL_SCANCODE_W, SDL_SCANCODE_S)};
    input.digital = input.move != glm::vec2(0);
    input.vertical = axis(SDL_SCANCODE_E, SDL_SCANCODE_Q);
    input.look = mouse * .0021f;
    input.flyFast = input.fast = keys[SDL_SCANCODE_LSHIFT] || keys[SDL_SCANCODE_RSHIFT];
    input.primary = pressed || keys[SDL_SCANCODE_SPACE];
    input.secondary = alternate;
    input.toggleCamera = toggle;
    mouse = {};
    toggle = pressed = false;
    if (pad && SDL_GamepadConnected(pad)) {
        auto value = [&](SDL_GamepadAxis a) { return SDL_GetGamepadAxis(pad, a) / 32767.f; };
        input.move += stick(value(SDL_GAMEPAD_AXIS_LEFTX), -value(SDL_GAMEPAD_AXIS_LEFTY));
        input.look += stick(value(SDL_GAMEPAD_AXIS_RIGHTX), value(SDL_GAMEPAD_AXIS_RIGHTY)) * (2.32f * dt);
        float right = value(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER), left = value(SDL_GAMEPAD_AXIS_LEFT_TRIGGER);
        input.vertical += right - left;
        input.flyFast |= SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER);
        input.fast |= right > .5f;
        input.primary |= SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_SOUTH);
        input.secondary |= left > .5f;
    }
    input.move /= std::max(1.f, glm::length(input.move));
    float change = timeStep != 0 ? timeStep : 2.35f * dt * axis(SDL_SCANCODE_RIGHTBRACKET, SDL_SCANCODE_LEFTBRACKET);
    if (change != 0) hours = std::fmod(hours + change + 24, 24.f);
    timeStep = 0;
    return input;
}

void Flight::fly(Camera& camera, const Input& input, float dt) {
    camera.yaw += input.look.x;
    camera.pitch = std::clamp(camera.pitch - input.look.y, -1.548f, 1.548f);
    auto forward = camera.forward();
    const glm::vec3 up{0,1,0};
    auto right = glm::normalize(glm::cross(forward, up));
    auto direction = right * input.move.x + up * input.vertical + forward * input.move.y;
    float distance = (input.flyFast ? 13.f : 4.1f) * std::clamp(dt, 0.f, .05f);
    camera.eye += direction * (distance / std::max(1.f, glm::length(direction)));
}

Camera Navigation::advance(Scene& scene, Input input, float dt, float seconds, bool windowed, float hours) {
    bool toggled = false;
    if (scene.followCamera && input.toggleCamera) {
        detached = !detached;
        toggled = true;
    }
    const bool flying = detached || (!scene.followCamera && windowed);
    scene.advance(dt, seconds, flying ? Input{} : input, hours);
    if (flying) {
        Flight::fly(camera, input, dt);
        scene.wind.focus = camera.eye;
    } else camera = scene.camera(seconds);
    camera.cut = flying ? toggled : (camera.cut || toggled);
    return camera;
}
} // namespace tatara
