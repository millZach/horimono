#include "flight.hpp"
#include <doctest/doctest.h>

namespace {
struct Session {
    Session() {
        SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
        SDL_SetHint(SDL_HINT_GAMECONTROLLER_IGNORE_DEVICES_EXCEPT, "0xfeed/0x0001");
        REQUIRE(SDL_Init(SDL_INIT_GAMEPAD));
    }
    ~Session() { SDL_Quit(); }
};

SDL_JoystickID attach() {
    SDL_VirtualJoystickDesc desc{};
    SDL_INIT_INTERFACE(&desc);
    desc.type = SDL_JOYSTICK_TYPE_GAMEPAD;
    desc.name = "Virtual flight test";
    desc.vendor_id = 0xfeed;
    desc.product_id = 1;
    desc.naxes = SDL_GAMEPAD_AXIS_COUNT;
    desc.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
    auto id = SDL_AttachVirtualJoystick(&desc);
    REQUIRE(id != 0);
    REQUIRE(SDL_IsGamepad(id));
    return id;
}

void pump(tatara::Flight& flight) {
    SDL_UpdateJoysticks();
    SDL_Event event;
    while (SDL_PollEvent(&event)) flight.event(event, true);
}
} // namespace

TEST_CASE("fly with a controller at startup, unplug and plug in again") {
    Session session;
    auto id = attach();
    tatara::Flight flight;
    float hours = 12;
    for (int i = 0; i < 2; ++i) {
        pump(flight);
        REQUIRE(flight.controller() == id);
        auto pad = SDL_GetGamepadFromID(id);
        REQUIRE(pad != nullptr);
        auto joy = SDL_GetGamepadJoystick(pad);
        REQUIRE(joy != nullptr);
        tatara::Camera camera;
        REQUIRE(SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_LEFTX, 1200));
        pump(flight);
        flight.update(camera, hours, .016f);
        CHECK(glm::length(camera.eye) == doctest::Approx(0.f));
        REQUIRE(SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_LEFTY, -30000));
        REQUIRE(SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_RIGHTX, 24000));
        REQUIRE(SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER, 32767));
        pump(flight);
        flight.update(camera, hours, .016f);
        CHECK(camera.eye.z < -.02f);
        CHECK(camera.eye.y > .02f);
        CHECK(camera.yaw > .01f);
        REQUIRE(SDL_DetachVirtualJoystick(id));
        pump(flight);
        auto eye = camera.eye;
        flight.update(camera, hours, .016f);
        CHECK(camera.eye == eye);
        CHECK(flight.controller() != id);
        if (i == 0) id = attach();
    }
}

TEST_CASE("mouse deltas apply once and the time keys wrap at midnight") {
    Session session;
    tatara::Flight flight;
    tatara::Camera camera;
    SDL_Event mouse{};
    mouse.type = SDL_EVENT_MOUSE_MOTION;
    mouse.motion.xrel = 32;
    mouse.motion.yrel = -20;
    flight.event(mouse, true);
    SDL_Event key{};
    key.type = SDL_EVENT_KEY_DOWN;
    key.key.scancode = SDL_SCANCODE_LEFTBRACKET;
    flight.event(key, true);
    float hours = 0;
    flight.update(camera, hours, .016f);
    CHECK(hours == doctest::Approx(23.75));
    CHECK(camera.yaw > 0);
    CHECK(camera.pitch > 0);
    float yaw = camera.yaw;
    flight.event(mouse, false);
    key.key.scancode = SDL_SCANCODE_RIGHTBRACKET;
    flight.event(key, false);
    flight.update(camera, hours, .016f);
    CHECK(camera.yaw == yaw);
    CHECK(hours == doctest::Approx(0));
}
