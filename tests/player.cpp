#include "gamepad.hpp"
#include "player.hpp"
#include "rig_view.hpp"
#include "yard.hpp"
#include <glm/gtc/constants.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>

namespace {
using namespace tatara;
using State = yard::Player::State;

struct Course {
    Scene scene = loadScene("fixtures/playground.scene");
    std::unique_ptr<yard::Player> player;
    Navigation navigation;
    size_t ankle{};
    glm::vec4 rest{};
    float seconds{};

    explicit Course(glm::vec3 offset = {}) {
        scene.markers.at(0).position += offset;
        auto rig = loadRig(scene, "fixtures/figure.rig");
        auto foot = std::ranges::find(rig.skeleton, "foot.L", &Joint::name);
        REQUIRE(foot != rig.skeleton.end());
        ankle = rig.firstJoint + (foot - rig.skeleton.begin());
        rest = glm::inverse(foot->inverseBind)[3];
        player = std::make_unique<yard::Player>(scene, std::move(rig), scene.markers.at(0));
        scene.update = [&](Frame frame) { player->update(frame); };
        scene.followCamera = true;
        scene.camera = [&](float) { return player->camera(); };
        frame({}, 0);
    }

    Camera frame(Input input = {}, float dt = physicsStep) {
        seconds += dt;
        return navigation.advance(scene, input, dt, seconds, true);
    }
    glm::mat4 transform() const { return scene.objects.back().transform; }
    glm::vec3 root() const { return transform()[3]; }
    glm::vec3 foot() const { return transform() * scene.joints[ankle] * rest; }
};

Input walk() {
    Input input;
    input.move.y = 1;
    input.digital = true;
    return input;
}
} // namespace

TEST_CASE("movement from the input event to the first displayed root displacement") {
    gamepad::Session session;
    auto id = gamepad::attach();
    Flight device;
    gamepad::pump(device);
    REQUIRE(device.controller() == id);
    auto pad = SDL_GetGamepadFromID(id);
    REQUIRE(pad);
    auto joy = SDL_GetGamepadJoystick(pad);
    REQUIRE(joy);
    float hours = 12;
    for (bool stick : {false, true}) {
        for (int hz : {30, 60, 144}) {
            Course c;
            float dt = 1.f / static_cast<float>(hz);
            for (int i = 0; i < hz; ++i) c.frame({}, dt);
            float start = c.root().z;
            SDL_Event event{};
            event.type = SDL_EVENT_KEY_DOWN;
            event.key.scancode = SDL_SCANCODE_W;
            if (stick) REQUIRE(SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_LEFTY, -32767));
            else REQUIRE(SDL_PushEvent(&event));
            // Event just after the previous frame. Include input sampling,
            // simulation and interpolation, counting full frame intervals.
            int frames = 0;
            do {
                gamepad::pump(device);
                c.frame(device.read(hours, dt), dt);
                ++frames;
            } while (c.root().z == start && frames < hz);
            float ms = static_cast<float>(frames) * dt * 1000;
            std::cout << (stick ? "Virtual pad" : "W key") << " at " << hz << " Hz to root movement: " << ms << " ms\n";
            CHECK(c.root().z > start);
            CHECK(ms <= 100);
            event.type = SDL_EVENT_KEY_UP;
            if (stick) REQUIRE(SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_LEFTY, 0));
            else REQUIRE(SDL_PushEvent(&event));
            gamepad::pump(device);
        }
    }
    REQUIRE(SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_RIGHTX, 32000));
    REQUIRE(SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_RIGHTY, -20000));
    REQUIRE(SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER, 32767));
    REQUIRE(SDL_SetJoystickVirtualAxis(joy, SDL_GAMEPAD_AXIS_LEFT_TRIGGER, 32767));
    REQUIRE(SDL_SetJoystickVirtualButton(joy, SDL_GAMEPAD_BUTTON_SOUTH, true));
    gamepad::pump(device);
    auto input = device.read(hours, physicsStep);
    CHECK(input.look.x > 0);
    CHECK(input.look.y < 0);
    CHECK(input.fast);
    CHECK(input.secondary);
    CHECK(input.primary);
    Course c;
    c.frame(input);
    CHECK(c.player->state() == State::takeoff);
    REQUIRE(SDL_DetachVirtualJoystick(id));
    gamepad::pump(device);
    CHECK_FALSE(device.read(hours, physicsStep).primary);
}

TEST_CASE("fixed steps interpolate the root and the pose, planted foot stays put") {
    Course c;
    auto input = walk();
    c.frame(input);
    CHECK(c.player->state() == State::starting);
    for (int i = 1; i < 60; ++i) c.frame(input);
    REQUIRE(c.player->state() == State::moving);
    float start = c.root().z;
    auto ankle = c.foot();
    for (int i = 0; i < 15; ++i) {
        c.frame(input);
        CHECK(glm::distance(ankle, c.foot()) < .003f);
    }
    for (int i = 15; i < 60; ++i) c.frame(input);
    CHECK(c.root().z - start == doctest::Approx(1.34).epsilon(.001));
    float before = c.root().z;
    auto leg = c.scene.joints[c.ankle];
    c.frame(input, physicsStep / 2);
    float half = c.root().z;
    CHECK(c.scene.joints[c.ankle] != leg);
    c.frame(input, physicsStep / 2);
    CHECK(half == doctest::Approx((before + c.root().z) / 2));
    before = c.root().z;
    input.digital = false;
    for (int i = 0; i < 30; ++i) c.frame(input);
    float jog = c.root().z;
    CHECK(jog - before > 1.2f);
    input.fast = true;
    for (int i = 0; i < 30; ++i) c.frame(input);
    CHECK(c.root().z - jog > 2.2f);
    c.frame();
    CHECK(c.player->state() == State::stopping);
    for (int i = 0; i < 20; ++i) c.frame();
    CHECK(c.player->state() == State::idle);
}

TEST_CASE("turn clips, camera-relative movement and an edge-triggered jump") {
    for (float side : {-1.f, 1.f}) {
        Course c;
        Input turn;
        turn.look.x = side * glm::half_pi<float>();
        c.frame(turn);
        CHECK(c.player->state() == (side < 0 ? State::left : State::right));
        for (int i = 0; i < 18; ++i) c.frame();
        auto planted = c.foot();
        for (int i = 0; i < 17; ++i) {
            c.frame();
            CHECK(glm::distance(planted, c.foot()) < .004f);
        }
        CHECK(c.player->state() == State::idle);
        CHECK(c.transform()[2].x == doctest::Approx(-side));
        for (int i = 0; i < 20; ++i) c.frame(walk());
        CHECK(c.root().x * side < -.2f);
        CHECK(c.root().z == doctest::Approx(-3.5));
    }
    Course c;
    Input held;
    held.primary = true;
    c.frame(held, physicsStep * .25f);
    c.frame(held, physicsStep * .75f);
    CHECK(c.player->state() == State::takeoff);
    bool airborne = false, landed = false;
    for (int i = 0; i < 110; ++i) {
        c.frame(held);
        airborne |= c.player->state() == State::air && c.root().y > .9f;
        landed |= c.player->state() == State::landing;
    }
    CHECK(airborne);
    CHECK(landed);
    CHECK(c.player->state() == State::idle);
    CHECK(c.root().y < .03f);
}

TEST_CASE("the orbit shortens at walls and the close look or fly camera returns to follow") {
    Course c;
    auto run = walk();
    run.fast = true;
    for (int i = 0; i < 160; ++i) c.frame(run);
    CHECK(c.root().z > 5.45f);
    CHECK(c.root().z < 5.55f);
    CHECK(c.player->state() == State::idle);
    Input turn;
    turn.look.x = glm::pi<float>();
    auto camera = c.frame(turn);
    CHECK(camera.eye.z < 5.72f);
    CHECK(camera.eye.z > c.root().z);
    CHECK(glm::distance(camera.eye, c.root()) < 3.f);

    Course look;
    Input close;
    close.secondary = true;
    for (int i = 0; i < 24; ++i) camera = look.frame(close);
    CHECK(camera.eye.z - look.root().z == doctest::Approx(.85).epsilon(.1));
    CHECK(camera.eye.y > 1.55f);
    close.look.x = .75f;
    auto moved = look.frame(close);
    CHECK(glm::distance(camera.eye, moved.eye) > .4f);
    for (int i = 0; i < 24; ++i) camera = look.frame();
    CHECK(camera.eye.z < look.root().z - 3);
    auto start = look.root();
    auto toggle = walk();
    toggle.toggleCamera = true;
    look.frame(toggle);
    for (int i = 0; i < 12; ++i) moved = look.frame(walk());
    CHECK(look.root() == start);
    CHECK(glm::distance(camera.eye, moved.eye) > .8f);
    toggle.move = {};
    auto returned = look.frame(toggle);
    CHECK(returned.eye == look.player->camera().eye);
    CHECK_FALSE(look.navigation.detached);
}

TEST_CASE("a partial motion set fails at startup with its source filename") {
    auto scene = loadScene("fixtures/playground.scene");
    auto rig = loadRig(scene, "fixtures/figure.rig");
    REQUIRE(clipNames("fixtures/figure.rig").size() == 11);
    rig.clips.erase("jump-air");
    CHECK_THROWS_WITH_AS(yard::Player(scene, std::move(rig), scene.markers.at(0)),
                         doctest::Contains("jump-air.glb"), std::runtime_error);
}

TEST_CASE("a post between the normal camera position and the player shortens the orbit") {
    Course c({4.25f, 0, .65f}); // between the posts at -4 and -2 metres
    auto camera = c.frame();
    CHECK(camera.eye.z > -3.72f);
    CHECK(camera.eye.z < -3.5f);
    for (int i = 0; i < 60; ++i) c.frame(walk());
    CHECK(c.root().z < -2.45f);
    CHECK(c.root().z > -2.5f);
}

TEST_CASE("input recordings hold keys and apply relative look only once") {
    std::filesystem::path file = "input-test.json";
    std::ofstream(file) << R"([{"frame":2,"hold":["W","Shift"],"look":[45,-5]},{"frame":8,"move":[0.5,0]}])";
    auto read = yard::readScript(file);
    CHECK(read(1).move == glm::vec2(0));
    CHECK(read(2).look.x == doctest::Approx(glm::radians(45.f)));
    CHECK(read(3).look == glm::vec2(0));
    CHECK(read(7).fast);
    CHECK(read(7).move.y == 1);
    CHECK(read(8).move.x == .5f);
    CHECK_FALSE(read(8).digital);
    CHECK_FALSE(read(8).fast);
    std::ofstream(file) << R"([{"frame":3},{"frame":3}])";
    CHECK_THROWS_WITH_AS(yard::readScript(file), doctest::Contains("increase"), std::runtime_error);
    std::filesystem::remove(file);
}

TEST_CASE("rig camera light alignment turns the character and camera together around +Y") {
    auto scene = loadScene("fixtures/playground.scene");
    auto rig = loadRig(scene, "fixtures/figure.rig");
    REQUIRE(rig.cameras.size() == 4);
    const auto start = scene.markers.at(0);
    for (float hour : {7.5f, 12.f, 15.5f}) {
        const auto sunDir = lightDirection(scene, hour);
        const glm::vec3 sunHoriz = glm::normalize(glm::vec3(sunDir.x, 0.f, sunDir.z));
        for (const auto& rigCam : rig.cameras) {
            const glm::quat rigRot = yard::rigCameraRotation(scene, rigCam, start, hour);
            // Only rotates around +Y.
            const glm::vec3 upAxis = rigRot * glm::vec3(0, 1, 0);
            CHECK(upAxis.y == doctest::Approx(1.f));
            const auto worldPose = yard::rigCameraWorldPose(rigCam, start, rigRot);
            const auto cam = yard::cameraFromPose(worldPose, rigCam.view.verticalFov);
            // Rig-local distance and height are preserved.
            CHECK(glm::distance(cam.eye, start.position) == doctest::Approx(glm::length(rigCam.view.pose.position)));
            CHECK(cam.eye.y - start.position.y == doctest::Approx(rigCam.view.pose.position.y));
            // Active light arrives at the requested azimuth to the viewer's left of subject-to-camera.
            const glm::vec3 worldFwd = worldPose.rotation * glm::vec3(0, 0, -1);
            const glm::vec3 fwdHoriz = glm::normalize(glm::vec3(worldFwd.x, 0.f, worldFwd.z));
            const glm::vec3 camLeft = glm::normalize(glm::cross(glm::vec3(0, 1, 0), fwdHoriz));
            const glm::vec3 toCam = -fwdHoriz;
            const float measuredLeft = std::atan2(glm::dot(sunHoriz, camLeft), glm::dot(sunHoriz, toCam));
            CHECK(std::remainder(measuredLeft - rigCam.lightAzimuth, glm::two_pi<float>()) ==
                  doctest::Approx(0.f).epsilon(1e-4f));
        }
    }
}

TEST_CASE("stand-in clips supply root trajectories and hold ref-front pose or bind rest") {
    auto scene = loadScene("fixtures/playground.scene");
    auto rig = loadRig(scene, "fixtures/figure.rig");
    REQUIRE(rig.cameras.size() == 4);
    rig.clips.clear();
    yard::addStandInClips(rig, "fixtures/figure.rig");
    REQUIRE(rig.clips.size() == 11);
    // Uses ref-front's relaxed pose on arm.L.
    auto armIt = std::ranges::find(rig.skeleton, "arm.L", &Joint::name);
    REQUIRE(armIt != rig.skeleton.end());
    const size_t armIdx = static_cast<size_t>(armIt - rig.skeleton.begin());
    CHECK(rig.clips.at("walk").poses[armIdx].rotation.z == doctest::Approx(0.1305262f));

    // Character moves forward cleanly with stand-in clips.
    auto player = std::make_unique<yard::Player>(scene, std::move(rig), scene.markers.at(0));
    scene.update = [&](Frame frame) { player->update(frame); };
    scene.followCamera = true;
    scene.camera = [&](float) { return player->camera(); };
    Navigation nav;
    const float startZ = player->position().z;
    for (int i = 0; i < 60; ++i)
        nav.advance(scene, walk(), physicsStep, static_cast<float>(i) * physicsStep, true);
    CHECK(player->position().z > startZ + 0.5f);

    // Without a ref-front camera, falls back cleanly to bind rest pose.
    auto scene2 = loadScene("fixtures/playground.scene");
    auto rig2 = loadRig(scene2, "fixtures/figure.rig");
    rig2.clips.clear();
    rig2.cameras.clear();
    yard::addStandInClips(rig2, "fixtures/figure.rig");
    REQUIRE(rig2.clips.size() == 11);
    CHECK(rig2.clips.at("idle").poses[armIdx].rotation.z == doctest::Approx(rig2.skeleton[armIdx].rest.rotation.z));
}
