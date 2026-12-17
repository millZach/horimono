#pragma once
#include <glm/glm.hpp>
#include <memory>

namespace tatara {
struct Scene;
inline constexpr float physicsStep = 1.f / 60.f;

// The world owns only the placed collision hulls. Characters query it and
// must be destroyed before it. Their positions are at the feet, in metres.
class PhysicsWorld {
    struct Impl;
    std::unique_ptr<Impl> impl;
    friend class Character;
public:
    explicit PhysicsWorld(const Scene& scene);
    ~PhysicsWorld();

    // Fraction of the segment a sphere can traverse, including its radius.
    float sweep(glm::vec3 from, glm::vec3 to, float radius) const;
};

class Character {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    Character(PhysicsWorld& world, glm::vec3 position, float height, float radius);
    ~Character();
    glm::vec3 position() const;
    bool grounded() const;

    // One fixed step. The caller supplies horizontal travel in metres and
    // an optional launch speed in m/s. Contacts and gravity resolve height.
    void step(glm::vec3 travel, float jumpSpeed = 0);
};
} // namespace tatara
