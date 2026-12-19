#include <tatara/sim.hpp>
#include "cooked.hpp"
#include <doctest/doctest.h>
#include <glm/gtc/matrix_transform.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>

using namespace tatara;

namespace {
struct TestWind final : WindField {
    glm::vec3 velocity{};
    mutable uint32_t queries{};
    mutable std::vector<float> queryTimes;
    WindSample sample(glm::vec3, float seconds) const override {
        ++queries;
        queryTimes.push_back(seconds);
        return {velocity, 1.225f};
    }
};

struct RecordingSolver final : SimSolver {
    uint32_t resets{};
    uint32_t steps{};
    float lastDt{};
    glm::vec3 lastStartPos{};
    glm::vec3 lastEndPos{};
    glm::vec3 lastWind{};
    std::vector<float> stepSpeeds;

    void reset(const SimPose& pose) override {
        ++resets;
        lastStartPos = lastEndPos = glm::vec3(pose.root[3]);
    }
    void step(float dt, const SimPose& start, const SimPose& end, const WindField& wind) override {
        ++steps;
        lastDt = dt;
        lastStartPos = glm::vec3(start.root[3]);
        lastEndPos = glm::vec3(end.root[3]);
        stepSpeeds.push_back(glm::length(lastEndPos - lastStartPos) / dt);
        lastWind = wind.sample(lastEndPos, end.seconds).velocity;
    }
};

// Signed dihedral angle & exact gradients matching ADR 0015 / C2 formulation.
float signedDihedral(glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d,
                     glm::vec3& ga, glm::vec3& gb, glm::vec3& gc, glm::vec3& gd) {
    glm::vec3 e = b - a;
    float L = glm::length(e);
    glm::vec3 t = e / L;
    glm::vec3 Nc = glm::cross(e, c - a);
    glm::vec3 Nd = glm::cross(d - a, e);
    glm::vec3 nc = glm::normalize(Nc);
    glm::vec3 nd = glm::normalize(Nd);
    float phi = std::atan2(glm::dot(t, glm::cross(nc, nd)), glm::dot(nc, nd));
    float sc = glm::dot(c - a, e) / (L * L);
    float sd = glm::dot(d - a, e) / (L * L);
    gc = -(L / glm::dot(Nc, Nc)) * Nc;
    gd = -(L / glm::dot(Nd, Nd)) * Nd;
    ga = -(1.f - sc) * gc - (1.f - sd) * gd;
    gb = -sc * gc - sd * gd;
    return phi;
}

// Canonical triangle frame Q = [T, Bi, N] used for paired-thickness cloth render transfer.
glm::mat3 triangleFrame(glm::vec3 x0, glm::vec3 x1, glm::vec3 x2) {
    glm::vec3 T = glm::normalize(x1 - x0);
    glm::vec3 N = glm::normalize(glm::cross(x1 - x0, x2 - x0));
    glm::vec3 Bi = glm::cross(N, T);
    return glm::mat3(T, Bi, N);
}
} // namespace

TEST_CASE("skeleton colliders evaluate tapered capsules with firstJoint, history and on-axis projection") {
    std::vector<BodyCapsule> bind{
        {{0, 0, 0}, 0.10f, {0, 0.40f, 0}, 0.06f, 0u, colliderCloth, 0.35f},
        {{0, 1.65f, 0}, 0.095f, {0, 1.65f, 0}, 0.095f, 1u, colliderHair, 0.2f},
    };
    std::vector<glm::mat4> skinJoints{
        glm::mat4(1.f), // padding slot 0 so firstJoint = 1 is tested
        glm::mat4(1.f),
        glm::translate(glm::mat4(1.f), {0.f, 0.1f, 0.f}),
    };
    std::vector<WorldCapsule> world(2);

    evaluateColliders(bind, skinJoints, glm::translate(glm::mat4(1.f), {1.f, 0.f, 0.f}), world, true, 1u);
    CHECK(glm::distance(world[0].a, glm::vec3(1.f, 0.f, 0.f)) < 1e-5f);
    CHECK(glm::distance(world[0].prevA, world[0].a) < 1e-5f);
    CHECK(glm::distance(world[1].a, glm::vec3(1.f, 1.75f, 0.f)) < 1e-5f);

    // Move root by +0.2 m on X without resetPrevious; prevA retains old position.
    evaluateColliders(bind, skinJoints, glm::translate(glm::mat4(1.f), {1.2f, 0.f, 0.f}), world, false, 1u);
    CHECK(glm::distance(world[0].prevA, glm::vec3(1.f, 0.f, 0.f)) < 1e-5f);
    CHECK(glm::distance(world[0].a, glm::vec3(1.2f, 0.f, 0.f)) < 1e-5f);

    // Project a penetrating point onto the tapered leg capsule.
    bool hit = false;
    glm::vec3 normal{};
    glm::vec3 inside{1.24f, 0.20f, 0.f};
    glm::vec3 pushed = projectTaperedCapsule(inside, world[0], 0.002f, &hit, &normal);
    CHECK(hit);
    CHECK(normal.x > 0.9f);
    CHECK(normal.y > 0.05f); // Slanted outward normal of tapered cone (rA=0.10 -> rB=0.06)

    // Re-projecting the pushed point must report no penetration.
    bool hitAgain = true;
    glm::vec3 pushedAgain = projectTaperedCapsule(pushed, world[0], 0.002f, &hitAgain);
    CHECK_FALSE(hitAgain);
    CHECK(glm::distance(pushedAgain, pushed) < 1e-5f);

    // On-axis penetrating point must use the taper-aware cone normal and leave zero residual penetration.
    bool hitAxis = false;
    glm::vec3 axisNormal{};
    glm::vec3 onAxis{1.2f, 0.20f, 0.f};
    glm::vec3 pushedAxis = projectTaperedCapsule(onAxis, world[0], 0.002f, &hitAxis, &axisNormal);
    CHECK(hitAxis);
    CHECK(axisNormal.y > 0.05f); // Taper slope k = -0.1 -> -k * axis has +Y component
    bool hitAxisAgain = true;
    glm::vec3 recheck = projectTaperedCapsule(pushedAxis, world[0], 0.002f, &hitAxisAgain);
    CHECK_FALSE(hitAxisAgain);
    CHECK(glm::distance(recheck, pushedAxis) < 1e-5f);

    // Invalid joint index throws cleanly.
    bind[0].joint = 5;
    CHECK_THROWS_AS(evaluateColliders(bind, skinJoints, glm::mat4(1.f), world, true, 1u), std::out_of_range);
}

TEST_CASE("fixed-step driver preserves constant velocity at 90 Hz, supports direct ticks and resets on teleports") {
    FixedStepConfig cfg;
    cfg.stepSeconds = 1.f / 60.f;
    cfg.maxStepsPerFrame = 4;
    cfg.teleportDistance = 1.5f;
    FixedStepDriver driver(cfg);
    RecordingSolver solver;
    TestWind wind;
    wind.velocity = {3.f, 0.f, -1.f};
    std::vector<glm::mat4> joints(2, glm::mat4(1.f));

    // Constant 1.0 m/s motion sampled at 90 Hz must yield exact 1.0 m/s every simulation tick (zero 1.33/0.67 oscillation).
    constexpr float dt90 = 1.f / 90.f;
    auto r0 = driver.advance(dt90, {glm::mat4(1.f), joints, joints, 0u, 0.f}, wind, solver);
    CHECK(r0.resetOccurred);
    CHECK(solver.resets == 1);

    for (int f = 1; f <= 18; ++f) {
        float t = static_cast<float>(f) * dt90;
        glm::mat4 root = glm::translate(glm::mat4(1.f), {t, 0.f, 0.f});
        auto r = driver.advance(dt90, {root, joints, joints, 0u, t}, wind, solver);
        CHECK_FALSE(r.resetOccurred);
    }
    REQUIRE(solver.stepSpeeds.size() == 12); // 18 frames @ 90 Hz = 0.20 s = exactly 12 ticks @ 60 Hz
    for (float spd : solver.stepSpeeds) CHECK(spd == doctest::Approx(1.0f).epsilon(1e-3f));
    CHECK(wind.queries == 12);
    CHECK(solver.lastWind.x == doctest::Approx(3.f));

    // Excessive backlog hitch (> maxStepsPerFrame + 1 ticks) resynchronizes cleanly via reset.
    auto rHitch = driver.advance(0.25f, {glm::translate(glm::mat4(1.f), {0.45f, 0.f, 0.f}), joints, joints, 0u, 0.45f},
                                 wind, solver);
    CHECK(rHitch.resetOccurred);
    CHECK(solver.resets == 2);

    // Direct stepTick() entry (used by Player::update's own 60 Hz clock) steps without adding a second accumulator.
    bool didReset = driver.stepTick({glm::translate(glm::mat4(1.f), {0.47f, 0.f, 0.f}), joints, joints, 0u, 0.4667f},
                                    wind, solver);
    CHECK_FALSE(didReset);
    CHECK(solver.steps == 13);

    // Teleport (> 1.5 m jump) triggers automatic reset.
    bool didTeleport = driver.stepTick({glm::translate(glm::mat4(1.f), {5.0f, 0.f, 0.f}), joints, joints, 0u, 0.4833f},
                                       wind, solver);
    CHECK(didTeleport);
    CHECK(solver.resets == 3);

    // Explicit reset request also resets without moving.
    driver.requestReset();
    bool didExplicit = driver.stepTick({glm::translate(glm::mat4(1.f), {5.0f, 0.f, 0.f}), joints, joints, 0u, 0.50f},
                                       wind, solver);
    CHECK(didExplicit);
    CHECK(solver.resets == 4);
}

TEST_CASE("FixedStepDriver::stepTick advances tick time itself across multi-tick frames and default-zero timestamps") {
    std::vector<glm::mat4> joints{glm::mat4(1.f)};
    constexpr float step = 1.f / 60.f;

    // Case A: several ticks in one frame passing the same frame timestamp must still receive distinct increasing tick times.
    {
        FixedStepDriver driver;
        TestWind wind;
        RecordingSolver solver;
        REQUIRE(driver.stepTick({glm::mat4(1.f), joints, joints, 0u, 1.0f}, wind, solver));
        for (int k = 1; k <= 4; ++k) {
            const glm::mat4 root = glm::translate(glm::mat4(1.f), {0.02f * static_cast<float>(k), 0.f, 0.f});
            REQUIRE_FALSE(driver.stepTick({root, joints, joints, 0u, 1.0f}, wind, solver));
        }
        REQUIRE(wind.queryTimes.size() == 4u);
        for (size_t i = 0; i < wind.queryTimes.size(); ++i) {
            CHECK(wind.queryTimes[i] == doctest::Approx(1.0f + static_cast<float>(i + 1u) * step).epsilon(1e-4f));
            if (i > 0u) CHECK(wind.queryTimes[i] > wind.queryTimes[i - 1u] + 0.5f * step);
        }
    }

    // Case B: a caller leaving SimPose::seconds at its default 0.f must not freeze wind sampling time at zero.
    {
        FixedStepDriver driver;
        TestWind wind;
        RecordingSolver solver;
        REQUIRE(driver.stepTick({glm::mat4(1.f), joints, joints, 0u}, wind, solver));
        for (int k = 1; k <= 4; ++k) {
            const glm::mat4 root = glm::translate(glm::mat4(1.f), {0.02f * static_cast<float>(k), 0.f, 0.f});
            REQUIRE_FALSE(driver.stepTick({root, joints, joints, 0u}, wind, solver));
        }
        REQUIRE(wind.queryTimes.size() == 4u);
        for (size_t i = 0; i < wind.queryTimes.size(); ++i) {
            CHECK(wind.queryTimes[i] == doctest::Approx(static_cast<float>(i + 1u) * step).epsilon(1e-4f));
        }
    }
}

TEST_CASE("skeleton compatibility key detects joint name and hierarchy changes") {
    std::vector<Joint> skelA{{"root", UINT32_MAX, {}, {}}, {"head", 0, {}, {}}};
    std::vector<Joint> skelB{{"root", UINT32_MAX, {}, {}}, {"head", 0, {}, {}}};
    std::vector<Joint> skelC{{"root", UINT32_MAX, {}, {}}, {"neck", 0, {}, {}}};
    CHECK(skeletonCompatibilityKey(skelA) == skeletonCompatibilityKey(skelB));
    CHECK(skeletonCompatibilityKey(skelA) != skeletonCompatibilityKey(skelC));
}

TEST_CASE("cooked groom and cloth layouts round-trip cleanly and reject stale or truncated files") {
    namespace fs = std::filesystem;
    const fs::path groomPath = "test_roundtrip.groom";
    const fs::path clothPath = "test_roundtrip.cloth";

    std::vector<Joint> skel{{"root", UINT32_MAX, {}, {}}, {"head", 0, {}, {}}};
    const uint64_t skelKey = skeletonCompatibilityKey(skel);

    GroomAsset gOut;
    gOut.skeletonKey = skelKey;
    gOut.rootJoint = 1;
    gOut.tieJoint = 0;
    gOut.fallbackMeshIndex = 1;
    gOut.bindGravity = {0.f, -9.81f, 0.f};
    gOut.guides.push_back({0, 2, 1, groomHeroWisp, {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX}});
    gOut.guidePoints.push_back({{0.f, 1.7f, 0.f}, 0.f, {0.f, 0.f, 0.f}, 0.02f, {0, 0, 0, 1}, 50.f, 1e-4f, 0.5f, 4e-5f});
    gOut.guidePoints.push_back({{0.f, 1.68f, 0.01f}, 1.f, {0.1f, 0.f, 0.f}, 0.f, {0, 0, 0, 1}, 40.f, 1e-4f, 0.5f, 2e-5f});
    gOut.strands.push_back({0, 2, {0, UINT32_MAX, UINT32_MAX}, {1.f, 0.f, 0.f}, 1, groomHeroWisp, 4e-5f, 1.5e-5f, 42u, 0.02f, 0.035f, 0u});
    gOut.strandPoints.push_back({{0.f, 1.7f, 0.f}, 0.f});
    gOut.strandPoints.push_back({{0.f, 1.68f, 0.01f}, 1.f});
    gOut.proxyBindings.push_back({{0, UINT32_MAX, UINT32_MAX}, {1.f, 0.f, 0.f}, 0.5f, 0u, {0.001f, 0.f, 0.f}, 0u});
    gOut.colliders.push_back({{0.f, 1.65f, 0.f}, 0.095f, {0.f, 1.65f, 0.f}, 0.095f, 1u, colliderHair, 0.3f});

    {
        cooked::Writer w(groomPath);
        cooked::groom(w, gOut);
        w.finish();
    }
    GroomAsset gIn;
    {
        cooked::Reader r(groomPath);
        cooked::groom(r, gIn);
        r.finish();
    }
    CHECK(gIn.skeletonKey == skelKey);
    CHECK(gIn.rootJoint == gOut.rootJoint);
    CHECK(gIn.tieJoint == gOut.tieJoint);
    CHECK(gIn.fallbackMeshIndex == 1u);
    REQUIRE(gIn.guides.size() == 1);
    REQUIRE(gIn.guidePoints.size() == 2);
    CHECK(gIn.guidePoints[1].restBend.x == doctest::Approx(0.1f));
    REQUIRE(gIn.strands.size() == 1);
    CHECK(gIn.strands[0].colorSeed == 42u);
    REQUIRE(gIn.colliders.size() == 1);

    // Reject wrong version/magic and truncated file.
    fs::resize_file(groomPath, 10);
    CHECK_THROWS_AS([&] { cooked::Reader r(groomPath); GroomAsset bad; cooked::groom(r, bad); }(), std::runtime_error);
    fs::remove(groomPath);

    ClothAsset cOut;
    cOut.skeletonKey = skelKey;
    cOut.particles.push_back({{0.f, 1.f, 0.f}, 0.f, {0.f, 0.f, 1.f}, 0.f, 0.f, 0.f, 0.002f, 0u, {1, 0, 0, 0}, 0u});
    cOut.particles.push_back({{0.05f, 1.f, 0.f}, 1.f, {0.f, 0.f, 1.f}, 0.05f, 0.005f, 0.05f, 0.002f, 0u, {1, 0, 0, 0}, 0u});
    cOut.particles.push_back({{0.f, 0.95f, 0.f}, 1.f, {0.f, 0.f, 1.f}, 0.05f, 0.005f, 0.05f, 0.002f, 0u, {1, 0, 0, 0}, 0u});
    cOut.particles.push_back({{0.05f, 0.95f, 0.01f}, 1.f, {0.f, 0.f, 1.f}, 0.05f, 0.005f, 0.05f, 0.002f, 0u, {1, 0, 0, 0}, 0u});
    cOut.triangles.push_back({{0, 1, 2}, 0u, {20.f, 0.f}, {0.f, -20.f}, 0.00125f, 1e-4f, 1e-4f, 5e-4f});
    cOut.hinges.push_back({1, 2, 0, 3, -0.4f, 0.002f, 0u, clothPressedCrease});
    cOut.renderBindings.push_back({0u, clothBindTriangle, {0.25f, 0.25f}, {0.f, 0.f, 0.f}, 1.f, {0.f, 0.f, 0.0015f}, 0u});
    cOut.renderBindings.push_back({0u, clothBindHemEdge | (1u << clothHemEdgeShift), {0.5f, 0.f}, {0.f, 0.f, 0.f}, 0.f, {0.f, 0.f, 0.f}, 1u});
    cOut.renderRanges.push_back({0u, 0u, 2u, 0u});
    cOut.proxyContacts.push_back({3u, 0u, 0u, 0.004f, {0.3f, 0.3f}});
    cOut.triangleColorOffsets = {0u, 1u};
    cOut.hingeColorOffsets = {0u, 1u};

    {
        cooked::Writer w(clothPath);
        cooked::cloth(w, cOut);
        w.finish();
    }
    ClothAsset cIn;
    {
        cooked::Reader r(clothPath);
        cooked::cloth(r, cIn);
        r.finish();
    }
    CHECK(cIn.skeletonKey == skelKey);
    REQUIRE(cIn.particles.size() == 4);
    REQUIRE(cIn.triangles.size() == 1);
    REQUIRE(cIn.hinges.size() == 1);
    CHECK(cIn.hinges[0].restAngle == doctest::Approx(-0.4f));
    CHECK(cIn.hinges[0].flags == clothPressedCrease);
    REQUIRE(cIn.renderBindings.size() == 2);
    CHECK(((cIn.renderBindings[1].flags & clothHemEdgeMask) >> clothHemEdgeShift) == 1u);
    REQUIRE(cIn.renderRanges.size() == 1);
    REQUIRE(cIn.proxyContacts.size() == 1);
    CHECK(cIn.renderBindings[0].restHalfThickness.z == doctest::Approx(0.0015f));

    // Wrong magic (attempting to load a cloth file as a groom) fails with version/type error.
    CHECK_THROWS_WITH_AS([&] { cooked::Reader r(clothPath); GroomAsset bad; cooked::groom(r, bad); }(),
                         doctest::Contains("Wrong file type"), std::runtime_error);
    fs::remove(clothPath);
}

TEST_CASE("paired-thickness cloth transfer reproduces rest positions and is invariant under rigid rotation") {
    glm::vec3 x0{0.0f, 1.0f, 0.0f}, x1{0.04f, 1.01f, 0.01f}, x2{0.01f, 0.96f, 0.02f};
    glm::vec2 bary{0.3f, 0.4f};
    glm::vec3 B0 = (1.f - bary.x - bary.y) * x0 + bary.x * x1 + bary.y * x2;
    glm::mat3 Q0 = triangleFrame(x0, x1, x2);
    glm::vec3 outerRest = B0 + Q0 * glm::vec3(0.001f, -0.0005f, 0.0018f);
    glm::vec3 liningRest = B0 + Q0 * glm::vec3(0.001f, -0.0005f, -0.0018f);

    // Cook frame-local midpoint and half-thickness vectors.
    glm::vec3 midLocal = glm::transpose(Q0) * (0.5f * (outerRest + liningRest) - B0);
    glm::vec3 halfLocal = glm::transpose(Q0) * (0.5f * (outerRest - liningRest));

    // Exact rest reconstruction.
    CHECK(glm::distance(B0 + Q0 * (midLocal + halfLocal), outerRest) < 1e-6f);
    CHECK(glm::distance(B0 + Q0 * (midLocal - halfLocal), liningRest) < 1e-6f);

    // Exact rigid rotation + translation equivariance.
    glm::mat4 rigid = glm::translate(glm::mat4(1.f), {0.3f, -0.2f, 0.5f}) *
                      glm::rotate(glm::mat4(1.f), 1.15f, glm::normalize(glm::vec3(0.4f, 0.8f, -0.3f)));
    auto xform = [&](glm::vec3 p) { return glm::vec3(rigid * glm::vec4(p, 1.f)); };
    glm::vec3 rx0 = xform(x0), rx1 = xform(x1), rx2 = xform(x2);
    glm::vec3 B1 = (1.f - bary.x - bary.y) * rx0 + bary.x * rx1 + bary.y * rx2;
    glm::mat3 Q1 = triangleFrame(rx0, rx1, rx2);
    CHECK(glm::distance(B1 + Q1 * (midLocal + halfLocal), xform(outerRest)) < 1e-5f);
    CHECK(glm::distance(B1 + Q1 * (midLocal - halfLocal), xform(liningRest)) < 1e-5f);
}

TEST_CASE("signed dihedral hinge gradients match finite differences and satisfy rigid invariance") {
    glm::vec3 a{0.0f, 0.0f, 0.0f};
    glm::vec3 b{0.02f, 0.004f, -0.003f};
    glm::vec3 c{0.008f, 0.022f, 0.009f};
    glm::vec3 d{0.011f, -0.018f, 0.015f};
    glm::vec3 ga, gb, gc, gd;
    float phi = signedDihedral(a, b, c, d, ga, gb, gc, gd);
    CHECK(std::abs(phi) > 0.2f);
    // Translation and rotation invariance: sum(g) = 0, sum(x x g) = 0.
    CHECK(glm::length(ga + gb + gc + gd) < 1e-4f);
    CHECK(glm::length(glm::cross(a, ga) + glm::cross(b, gb) + glm::cross(c, gc) + glm::cross(d, gd)) < 1e-4f);

    // Central finite difference check on all four vertices.
    constexpr float eps = 1e-4f;
    glm::vec3 pts[4]{a, b, c, d};
    glm::vec3 grads[4]{ga, gb, gc, gd};
    for (int v = 0; v < 4; ++v) {
        for (int axis = 0; axis < 3; ++axis) {
            glm::vec3 pPlus[4]{pts[0], pts[1], pts[2], pts[3]};
            glm::vec3 pMinus[4]{pts[0], pts[1], pts[2], pts[3]};
            pPlus[v][axis] += eps;
            pMinus[v][axis] -= eps;
            glm::vec3 u0, u1, u2, u3;
            float fd = (signedDihedral(pPlus[0], pPlus[1], pPlus[2], pPlus[3], u0, u1, u2, u3) -
                        signedDihedral(pMinus[0], pMinus[1], pMinus[2], pMinus[3], u0, u1, u2, u3)) / (2.f * eps);
            CHECK(grads[v][axis] == doctest::Approx(fd).epsilon(1e-3f));
        }
    }
}
