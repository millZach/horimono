#include <tatara/physics.hpp>
#include <tatara/scene.hpp>
#include <Jolt/Jolt.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Character/CharacterVirtual.h>
#include <Jolt/Physics/Collision/BroadPhase/BroadPhaseLayerInterfaceTable.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/ShapeCast.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/CylinderShape.h>
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <algorithm>
#include <stdexcept>

namespace tatara {
namespace {
struct Library {
    Library() {
        JPH::RegisterDefaultAllocator();
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
    }
    ~Library() {
        JPH::UnregisterTypes();
        delete JPH::Factory::sInstance;
        JPH::Factory::sInstance = nullptr;
    }
};

JPH::Vec3 vector(glm::vec3 v) { return {v.x, v.y, v.z}; }
} // namespace

struct PhysicsWorld::Impl {
    JPH::BroadPhaseLayerInterfaceTable layers{1, 1};
    JPH::ObjectVsBroadPhaseLayerFilter broad;
    JPH::ObjectLayerPairFilter pairs;
    JPH::TempAllocatorImpl scratch{1024 * 1024};
    JPH::PhysicsSystem system;

    explicit Impl(const Scene& scene) {
        // One layer of static bodies. Virtual characters perform queries
        // against it directly and never enter the broad phase.
        system.Init(static_cast<uint32_t>(scene.colliders.size()) + 1, 1, 1024, 1024, layers, broad, pairs);
        for (const auto& instance : scene.colliders) {
            const auto& mesh = scene.collisionMeshes.at(instance.mesh);
            JPH::ConvexHullShapeSettings hull;
            for (auto p : mesh.vertices)
                hull.mPoints.push_back(vector(glm::mat3(instance.transform) * p));
            auto shape = hull.Create();
            if (shape.HasError()) throw std::runtime_error(mesh.name + ": " + shape.GetError().c_str());
            JPH::BodyCreationSettings body(shape.Get(), vector(instance.transform[3]),
                                           JPH::Quat::sIdentity(), JPH::EMotionType::Static, 0);
            if (system.GetBodyInterface().CreateAndAddBody(body, JPH::EActivation::DontActivate).IsInvalid())
                throw std::runtime_error("Cannot create collision body " + mesh.name);
        }
        system.OptimizeBroadPhase();
    }

    float sweep(const JPH::Shape& shape, JPH::Vec3 from, JPH::Vec3 travel) const {
        JPH::RShapeCast cast(&shape, JPH::Vec3::sOne(), JPH::RMat44::sTranslation(from), travel);
        JPH::ClosestHitCollisionCollector<JPH::CastShapeCollector> hit;
        system.GetNarrowPhaseQuery().CastShape(cast, {}, from, hit);
        return hit.HadHit() ? hit.mHit.mFraction : 1.f;
    }
};

PhysicsWorld::PhysicsWorld(const Scene& scene) {
    static Library library;
    impl = std::make_unique<Impl>(scene);
}
PhysicsWorld::~PhysicsWorld() = default;

float PhysicsWorld::sweep(glm::vec3 from, glm::vec3 to, float radius) const {
    JPH::SphereShape sphere(radius);
    sphere.SetEmbedded();
    return impl->sweep(sphere, vector(from), vector(to - from));
}

struct Character::Impl final : JPH::CharacterContactListener {
    PhysicsWorld::Impl& world;
    JPH::Ref<JPH::CharacterVirtual> body;
    JPH::Ref<JPH::CylinderShape> stepProbe;
    bool stationary{};

    Impl(PhysicsWorld::Impl& physics, glm::vec3 position, float height, float radius) : world(physics) {
        if (radius <= 0 || height <= 2 * radius) throw std::invalid_argument("Invalid capsule size");
        JPH::CharacterVirtualSettings settings;
        settings.mShape = new JPH::CapsuleShape(height * .5f - radius, radius);
        stepProbe = new JPH::CylinderShape(.01f, radius + settings.mCharacterPadding, 0);
        settings.mShapeOffset = {0, height * .5f, 0};
        settings.mSupportingVolume = JPH::Plane(JPH::Vec3::sAxisY(), -radius);
        // Allow for float rounding in the normal of an exactly 45 degree ramp.
        settings.mMaxSlopeAngle = glm::radians(45.f) + 1e-5f;
        body = new JPH::CharacterVirtual(&settings, vector(position), JPH::Quat::sIdentity(), 0, &world.system);
        body->SetListener(this);
        body->RefreshContacts({}, {}, {}, {}, world.scratch);
    }

    void OnContactSolve(const JPH::CharacterVirtual* character, const JPH::BodyID&, const JPH::SubShapeID&,
                        JPH::RVec3Arg, JPH::Vec3Arg normal, JPH::Vec3Arg, const JPH::PhysicsMaterial*,
                        JPH::Vec3Arg, JPH::Vec3& velocity) override {
        if (stationary && !character->IsSlopeTooSteep(normal)) velocity = JPH::Vec3::sZero();
    }
};

Character::Character(PhysicsWorld& world, glm::vec3 position, float height, float radius)
    : impl(std::make_unique<Impl>(*world.impl, position, height, radius)) {}
Character::~Character() = default;

glm::vec3 Character::position() const {
    auto p = impl->body->GetPosition();
    return {p.GetX(), p.GetY(), p.GetZ()};
}

bool Character::grounded() const {
    return impl->body->GetGroundState() == JPH::CharacterBase::EGroundState::OnGround;
}

void Character::step(glm::vec3 travel, float jumpSpeed) {
    auto& body = *impl->body;
    auto gravity = impl->world.system.GetGravity();
    float vy = grounded() ? jumpSpeed : body.GetLinearVelocity().GetY();
    impl->stationary = travel.x == 0 && travel.z == 0;
    JPH::Vec3 velocity(travel.x / physicsStep, vy, travel.z / physicsStep);
    body.SetLinearVelocity(velocity + gravity * physicsStep);
    JPH::CharacterVirtual::ExtendedUpdateSettings settings;
    // Lifting a round capsule by 30 cm can leave it balanced on the
    // corner of a taller ledge. Check the full footprint above the riser
    // before allowing the controller's stair assist.
    bool clear = !impl->stationary && impl->world.sweep(*impl->stepProbe,
        body.GetPosition() + JPH::Vec3(0, .312f, 0), {travel.x, 0, travel.z}) == 1.f;
    settings.mWalkStairsStepUp = {0, clear ? .3f : 0.f, 0};
    settings.mStickToFloorStepDown = {0, -.3f, 0};
    body.ExtendedUpdate(physicsStep, gravity, settings, {}, {}, {}, {}, impl->world.scratch);
}
} // namespace tatara
