#pragma once
#include "flight.hpp"
#include <doctest/doctest.h>

namespace gamepad {
struct Session {
    Session() {
        SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
        SDL_SetHint(SDL_HINT_GAMECONTROLLER_IGNORE_DEVICES_EXCEPT, "0xfeed/0x0001");
        REQUIRE(SDL_Init(SDL_INIT_GAMEPAD));
    }
    ~Session() { SDL_Quit(); }
};

inline SDL_JoystickID attach() {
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

inline void pump(tatara::Flight& flight) {
    SDL_UpdateJoysticks();
    SDL_Event event;
    while (SDL_PollEvent(&event)) flight.event(event, true);
}
} // namespace gamepad
