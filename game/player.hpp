#pragma once
#include <tatara/assets.hpp>
#include <tatara/physics.hpp>

namespace yard {
class Player {
public:
    enum class State { idle, moving, starting, stopping, left, right, takeoff, air, landing };

    Player(const tatara::Scene& scene, tatara::Rig rig, const tatara::Pose& start);
    void update(tatara::Frame frame);
    tatara::Camera camera() const { return view; }
    glm::vec3 position() const { return current.feet; }
    State state() const { return action; }

private:
    struct Pose {
        glm::vec3 feet{};
        float heading{};
        tatara::LocalPose joints;
    };
    tatara::PhysicsWorld world;
    tatara::Character body;
    tatara::Rig rig;
    Pose previous, current;
    tatara::LocalPose fadeFrom, display;
    float lag{}, elapsed{}, phase{}, gait{};
    State action = State::idle;
    bool wasJumping{}, jumpRequested{};
    glm::vec3 momentum{};
    glm::vec3 blockedDirection{};

    tatara::Camera view;
    size_t head{};
    glm::vec4 face{};
    float orbit{}, elevation = .19f, closeOrbit{}, closeElevation{}, closeAmount{};
    float distance = 3.45f, followHeight{};
    bool inspecting{};
    bool simSeeded{};
    bool simClockInitialized{};
    double simTime{};

    void enter(State state);
    void step(const tatara::Input& input);
    tatara::SimulationTickPose tickPose(const Pose& pose, float tickSeconds) const;
    tatara::Motion stride(float target);
    void follow(glm::vec3 feet, glm::vec3 focus, float dt);
};
} // namespace yard
