#include "gamepad.hpp"

using namespace gamepad;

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
        flight.fly(camera, flight.read(hours, .016f), .016f);
        CHECK(glm::length(camera.eye) == doctest::Approx(0.f));
        REQUIRE(SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_LEFTY, -30000));
        REQUIRE(SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_RIGHTX, 24000));
        REQUIRE(SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER, 32767));
        pump(flight);
        flight.fly(camera, flight.read(hours, .016f), .016f);
        CHECK(camera.eye.z < -.02f);
        CHECK(camera.eye.y > .02f);
        CHECK(camera.yaw > .01f);
        REQUIRE(SDL_DetachVirtualJoystick(id));
        pump(flight);
        auto eye = camera.eye;
        flight.fly(camera, flight.read(hours, .016f), .016f);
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
    flight.fly(camera, flight.read(hours, .016f), .016f);
    CHECK(hours == doctest::Approx(23.75));
    CHECK(camera.yaw > 0);
    CHECK(camera.pitch > 0);
    float yaw = camera.yaw;
    flight.event(mouse, false);
    key.key.scancode = SDL_SCANCODE_RIGHTBRACKET;
    flight.event(key, false);
    flight.fly(camera, flight.read(hours, .016f), .016f);
    CHECK(camera.yaw == yaw);
    CHECK(hours == doctest::Approx(0));
}

TEST_CASE("navigation marks fly-camera toggles as explicit camera cuts even at zero displacement") {
    tatara::Scene scene;
    scene.followCamera = true;
    scene.camera = [](float) {
        tatara::Camera c{};
        c.eye = {1.f, 2.f, 3.f};
        return c;
    };
    tatara::Navigation nav{scene.camera(0.f)};
    tatara::Input steady{};
    CHECK_FALSE(nav.advance(scene, steady, 1.f / 60.f, 0.f, false, 12.f).cut);
    tatara::Input toggle{};
    toggle.toggleCamera = true;
    auto enterFly = nav.advance(scene, toggle, 1.f / 60.f, 1.f / 60.f, false, 12.f);
    CHECK(enterFly.cut);
    CHECK_FALSE(nav.advance(scene, steady, 1.f / 60.f, 2.f / 60.f, false, 12.f).cut);
    auto exitFly = nav.advance(scene, toggle, 1.f / 60.f, 3.f / 60.f, false, 12.f);
    CHECK(exitFly.cut);
    CHECK_FALSE(nav.advance(scene, steady, 1.f / 60.f, 4.f / 60.f, false, 12.f).cut);
}

TEST_CASE("navigation preserves a game-flagged camera cut when not flying") {
    tatara::Scene scene;
    scene.followCamera = true;
    bool flagCut = false;
    scene.camera = [&](float) {
        tatara::Camera c{};
        c.eye = {1.f, 2.f, 3.f};
        c.cut = flagCut;
        return c;
    };
    tatara::Navigation nav{scene.camera(0.f)};
    tatara::Input steady{};
    CHECK_FALSE(nav.advance(scene, steady, 1.f / 60.f, 0.f, false, 12.f).cut);

    // Game flags a short teleport/cut while following: Navigation must keep cut=true.
    flagCut = true;
    CHECK(nav.advance(scene, steady, 1.f / 60.f, 1.f / 60.f, false, 12.f).cut);
    flagCut = false;
    CHECK_FALSE(nav.advance(scene, steady, 1.f / 60.f, 2.f / 60.f, false, 12.f).cut);

    // Entering fly mode still reports a cut on toggle, then clears it while flying
    // even if the underlying scene callback would have flagged one.
    tatara::Input toggle{};
    toggle.toggleCamera = true;
    flagCut = true;
    CHECK(nav.advance(scene, toggle, 1.f / 60.f, 3.f / 60.f, false, 12.f).cut);
    CHECK_FALSE(nav.advance(scene, steady, 1.f / 60.f, 4.f / 60.f, false, 12.f).cut);
}
