#include "player.hpp"
#include <glm/gtc/constants.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace yard {
namespace {
using tatara::physicsStep;
using State = Player::State;
constexpr glm::vec3 up{0, 1, 0};
constexpr float pi = glm::pi<float>();

// Index by State. A moving character samples the four gaits together.
constexpr const char* actions[]{"idle", "walk", "start", "stop", "turn-left", "turn-right",
                                "jump-takeoff", "jump-air", "jump-land"};
constexpr const char* gaits[]{"idle", "walk", "jog", "run"};

float wrapped(float angle) {
    return std::remainder(angle, 2 * pi);
}

glm::vec3 forward(float heading) {
    return {std::sin(heading), 0, std::cos(heading)};
}

float headingOf(glm::vec3 direction) {
    return std::atan2(direction.x, direction.z);
}
} // namespace

Player::Player(const tatara::Scene& scene, tatara::Rig model, const tatara::Pose& start)
    : world(scene), body(world, start.position, 1.75f, .28f), rig(std::move(model)) {
    auto require = [&](const char* name) {
        if (!rig.clips.contains(name))
            throw std::runtime_error(std::string("Missing required animation ") + name + ".glb. Cook the full clip set.");
    };
    for (auto name : actions) require(name);
    for (auto name : gaits) require(name);
    current.feet = start.position;
    followHeight = current.feet.y;
    current.heading = orbit = headingOf(start.rotation * forward(0));
    current.joints.resize(rig.skeleton.size());
    tatara::sample(rig.clips.at("idle"), 0, true, current.joints);
    previous = current;
    fadeFrom = display = current.joints;

    // Track the animated skull through the palette, including its rest
    // offset. A rig without a named head can still use the normal camera.
    auto joint = std::ranges::find(rig.skeleton, "head", &tatara::Joint::name);
    head = joint - rig.skeleton.begin();
    face = joint == rig.skeleton.end() ? glm::vec4(0, 1.62f, 0, 1)
                                      : glm::inverse(joint->inverseBind)[3] + glm::vec4(0, .105f, .03f, 0);
    follow(current.feet, current.feet + glm::vec3(face), 0);
}

void Player::enter(State state) {
    fadeFrom = current.joints;
    action = state;
    elapsed = 0;
    if (state == State::moving) {
        phase = .14f; // first support foot is just behind the hips at the end of the start
        gait = 1;
    }
}

tatara::Motion Player::stride(float target) {
    // Input chooses weights, never a displacement. Keep corresponding
    // footfalls in phase even when the two cycles have different lengths.
    gait += std::clamp(target - gait, -9 * physicsStep, 9 * physicsStep);
    int first = std::min(2, static_cast<int>(gait));
    float f = gait - static_cast<float>(first);
    const auto& a = rig.clips.at(gaits[first]);
    const auto& b = rig.clips.at(gaits[first + 1]);
    float next = phase + physicsStep / glm::mix(a.duration(), b.duration(), f);
    std::array<tatara::WeightedClip, 2> clips{{{a, 1 - f}, {b, f}}};
    auto delta = tatara::blend(clips, phase, next, current.joints);
    phase = next - std::floor(next);
    return delta;
}

void Player::step(const tatara::Input& input) {
    previous = current;
    const float amount = glm::length(input.move);
    float azimuth = glm::mix(orbit, closeOrbit, glm::smoothstep(0.f, 1.f, closeAmount));
    float direction = azimuth - std::atan2(input.move.x, input.move.y);
    if (amount <= .001f || glm::dot(blockedDirection, forward(direction)) < .98f) blockedDirection = {};
    bool moving = amount > .001f && blockedDirection == glm::vec3(0);
    bool jump = std::exchange(jumpRequested, false);
    if (!body.grounded()) {
        if (action != State::air) enter(State::air);
    } else if (action == State::air) {
        enter(State::landing);
    } else if (jump && action != State::takeoff) {
        enter(State::takeoff);
    } else if (action != State::takeoff && action != State::landing) {
        if (moving && action != State::moving && action != State::starting) enter(State::starting);
        if (!moving && (action == State::moving || action == State::starting)) enter(State::stopping);
        if (action == State::idle && !inspecting) {
            float turn = wrapped(orbit - current.heading);
            if (std::abs(turn) > 1.15f) enter(turn > 0 ? State::left : State::right);
        }
    }

    if (moving && (action == State::moving || action == State::starting)) {
        float limit = 16 * physicsStep;
        current.heading += std::clamp(wrapped(direction - current.heading), -limit, limit);
    }
    const auto& clip = rig.clips.at(actions[static_cast<size_t>(action)]);
    float end = elapsed + physicsStep;
    tatara::Motion delta;
    if (action == State::moving) {
        delta = stride(amount * (input.fast ? 3.f : input.digital ? 1.f : 2.f));
    } else {
        bool loop = action == State::idle || action == State::air;
        tatara::sample(clip, end, loop, current.joints);
        delta = tatara::movement(clip, elapsed, end, loop);
    }
    elapsed = end;
    if (elapsed < .10f) tatara::crossFade(fadeFrom, current.joints, elapsed / .10f);

    auto travel = glm::angleAxis(current.heading, up) * delta.translation;
    current.heading = wrapped(current.heading + headingOf(delta.rotation * forward(0)));
    bool finished = elapsed + .00001f >= clip.duration();
    bool launching = action == State::takeoff && finished;
    if (action == State::air || launching) travel += momentum;
    body.step(travel, launching ? 4.5f : 0);
    current.feet = body.position();
    if (action != State::takeoff && action != State::air)
        momentum = (current.feet - previous.feet) * glm::vec3(1, 0, 1);
    // Do not keep cycling the feet against a solid wall. A turn, release
    // or jump lets the next step try the path again.
    if (launching) blockedDirection = {};
    if (action == State::moving && glm::length(travel) > .001f &&
        glm::length(momentum) < .05f * glm::length(travel) &&
        glm::dot(forward(direction), forward(current.heading)) > .98f) {
        blockedDirection = forward(direction);
        enter(State::stopping);
        return;
    }

    if (!finished) return;
    switch (action) {
    case State::starting: enter(State::moving); break;
    case State::landing: enter(moving ? State::moving : State::idle); break;
    case State::takeoff: enter(State::air); break;
    case State::left:
    case State::right:
    case State::stopping: enter(State::idle); break;
    case State::air:
    case State::idle: elapsed -= clip.duration(); break;
    case State::moving: break;
    }
}

tatara::SimulationTickPose Player::tickPose(const Pose& pose, float tickSeconds) const {
    tatara::SimulationTickPose out;
    out.root = glm::mat4_cast(glm::angleAxis(pose.heading, up));
    out.root[3] = glm::vec4(pose.feet, 1);
    out.skinJoints.resize(rig.skeleton.size(), glm::mat4(1));
    tatara::modelMatrices(rig.skeleton, pose.joints, out.skinJoints);
    for (size_t i = 0; i < rig.skeleton.size(); ++i) out.skinJoints[i] *= rig.skeleton[i].inverseBind;
    out.seconds = tickSeconds;
    return out;
}

void Player::update(tatara::Frame frame) {
    const auto& input = frame.input;
    if (input.secondary && !inspecting) {
        closeOrbit = orbit + wrapped(current.heading + pi - orbit);
        closeElevation = .04f;
    }
    // A full orbit during inspection should not be replayed backwards
    // on release. At full zoom, whole turns are visually equivalent.
    if (!input.secondary && inspecting && closeAmount == 1)
        closeOrbit = orbit + wrapped(closeOrbit - orbit);
    inspecting = input.secondary;
    float& angle = inspecting ? closeOrbit : orbit;
    float& pitch = inspecting ? closeElevation : elevation;
    angle -= input.look.x;
    pitch = std::clamp(pitch + input.look.y, -.65f, 1.25f);

    // Keep a press across render frames with no physics tick. A held
    // button cannot re-trigger on landing or on a second tick this frame.
    jumpRequested |= input.primary && !wasJumping;
    wasJumping = input.primary;
    float dt = std::clamp(frame.dt, 0.f, .25f);
    if (!simClockInitialized) {
        simTime = static_cast<double>(frame.seconds) - static_cast<double>(dt);
        simClockInitialized = true;
    }
    if (frame.simSteps) {
        frame.simSteps->active = true;
        if (!simSeeded) {
            frame.simSteps->ticks.push_back(tickPose(previous, static_cast<float>(simTime)));
            simSeeded = true;
        }
    }
    lag += dt;
    while (lag >= physicsStep) {
        step(input);
        lag -= physicsStep;
        simTime += static_cast<double>(physicsStep);
        if (frame.simSteps) frame.simSteps->ticks.push_back(tickPose(current, static_cast<float>(simTime)));
    }
    float t = lag / physicsStep;
    if (frame.simSteps) frame.simSteps->displayAlpha = t;
    auto feet = glm::mix(previous.feet, current.feet, t);
    if (frame.windFocus) *frame.windFocus = feet;
    float heading = previous.heading + t * wrapped(current.heading - previous.heading);
    display = current.joints;
    tatara::crossFade(previous.joints, display, t);
    auto transform = glm::mat4_cast(glm::angleAxis(heading, up));
    transform[3] = glm::vec4(feet, 1);
    rig.pose(frame, transform, display);
    auto point = head < rig.skeleton.size() ? frame.joints[rig.firstJoint + head] * face : face;
    follow(feet, transform * point, dt);
}

void Player::follow(glm::vec3 feet, glm::vec3 focus, float dt) {
    closeAmount = std::clamp(closeAmount + dt * (inspecting ? 3.5f : -3.5f), 0.f, 1.f);
    float f = glm::smoothstep(0.f, 1.f, closeAmount);
    // Follow changes of ground level promptly, but let a jump rise in
    // the frame so the player can see the gap below the feet.
    float rate = action == State::air ? 2.2f : 18.f;
    followHeight = glm::mix(followHeight, feet.y, 1 - std::exp(-rate * dt));
    followHeight = std::clamp(followHeight, feet.y - .5f, feet.y + .12f);
    auto pivot = glm::mix(glm::vec3(feet.x, followHeight + 1.04f, feet.z), focus, f);
    float pitch = glm::mix(elevation, closeElevation, f);
    auto back = -forward(glm::mix(orbit, closeOrbit, f));
    auto direction = back * std::cos(pitch) + up * std::sin(pitch);
    float reach = glm::mix(3.45f, .82f, f);
    auto clear = [&](glm::vec3 offset) {
        return world.sweep(pivot, pivot + offset, .115f);
    };
    float available = reach * clear(direction * reach);
    // Against a wall the normal line of sight can put the eye inside
    // the torso. Lift the shortened arm, then sweep that path too.
    float minimum = glm::mix(1.65f, .55f, f);
    if (available < minimum) {
        auto raised = direction * available + up * ((minimum - available) * 1.22f);
        available = glm::length(raised) * clear(raised);
        direction = glm::normalize(raised);
    }
    distance = std::min(available, distance + dt * 6);
    view.eye = pivot + direction * std::max(.001f, distance);
    view.aimAt(pivot);
    float widen = 20.f * (1 - glm::smoothstep(1.5f, 3.2f, distance));
    widen += 8.f * std::max(0.f, feet.y - followHeight);
    view.verticalFov = glm::mix(48.f + widen, 37.f, f);
}
} // namespace yard
