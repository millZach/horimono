#pragma once
#include <tatara/assets.hpp>
#include <glm/glm.hpp>
#include <cstdint>
#include <span>
#include <vector>

namespace tatara {
enum ColliderLayer : uint32_t {
    colliderHair = 1u << 0,
    colliderCloth = 1u << 1,
};

// Bind-pose linearly tapered capsule bound to a skeleton joint.
struct BodyCapsule {
    glm::vec3 a{};
    float radiusA{};
    glm::vec3 b{};
    float radiusB{};
    uint32_t joint{};          // Skeleton joint index (relative to character firstJoint)
    uint32_t layers{};         // ColliderLayer bitmask
    float friction = 0.35f;    // Coulomb friction coefficient
    uint32_t padding{};
};

// World-space or attachment-space tapered capsule carrying current and previous tick endpoints for swept contact.
struct WorldCapsule {
    glm::vec3 a{};
    float radiusA{};
    glm::vec3 b{};
    float radiusB{};
    glm::vec3 prevA{};
    float prevRadiusA{};
    glm::vec3 prevB{};
    float prevRadiusB{};
    uint32_t layers{};
    float friction{};
    uint32_t padding[2]{};
};

// Transform bind-pose capsules into world space using skinning matrices (model * inverseBind) and preserve history.
// When resetPrevious is true (initial frame or teleport), prev* matches current endpoints.
void evaluateColliders(std::span<const BodyCapsule> bind, std::span<const glm::mat4> skinJoints,
                       const glm::mat4& root, std::vector<WorldCapsule>& out, bool resetPrevious,
                       uint32_t firstJoint = 0);

// Exact closed-form projection of a point outside a linearly tapered capsule (with margin).
// Handles degenerate on-axis points using the taper-aware cone normal sqrt(1 - k^2) * radial - k * axis.
// Returns the projected position; sets hit and outward unit normal when penetrating.
glm::vec3 projectTaperedCapsule(glm::vec3 point, const WorldCapsule& capsule, float margin,
                                bool* hit = nullptr, glm::vec3* normal = nullptr);

// Deterministic compatibility key hashed from a skeleton's joint count and names.
uint64_t skeletonCompatibilityKey(std::span<const Joint> skeleton);

// Pure interface backed by the scene's single wind field (implemented outside simulation).
struct WindSample {
    glm::vec3 velocity{};      // Metres per second in world space
    float airDensity = 1.225f; // kg/m^3
};

class WindField {
public:
    virtual ~WindField() = default;
    virtual WindSample sample(glm::vec3 worldPosition, float seconds) const = 0;
};

// Character pose handed to simulation solvers at one fixed simulation tick boundary.
// skinJoints holds (model * inverseBind) matrices for bind-space geometry (colliders, cloth pins).
// modelJoints holds rig-local joint model transforms for attachment frames (head/tie frames for hair).
// Never linearly interpolate skinning matrices: evaluate consecutive ticks from local TRS + forward kinematics.
struct SimPose {
    glm::mat4 root{1.f};
    std::span<const glm::mat4> skinJoints;
    std::span<const glm::mat4> modelJoints;
    uint32_t firstJoint{};
    float seconds{};
};

// Interface implemented by hair and cloth solvers driven by the character's 60 Hz simulation clock.
class SimSolver {
public:
    virtual ~SimSolver() = default;
    virtual void reset(const SimPose& pose) = 0;
    virtual void step(float dt, const SimPose& start, const SimPose& end, const WindField& wind) = 0;
};

struct FixedStepConfig {
    float stepSeconds = 1.f / 60.f;
    uint32_t maxStepsPerFrame = 4;
    float teleportDistance = 1.5f; // Metres of root jump in one frame that triggers an automatic reset
};

struct StepResult {
    uint32_t stepsRun{};
    float alpha{}; // Interpolation fraction in [0, 1) between the last two simulation ticks
    bool resetOccurred{};
};

// Rigid transform interpolation (polar rotation slerp + linear translation) for root/attachment frames only.
// Do NOT pass skinning matrices (model * inverseBind) to this function.
glm::mat4 interpolateTransform(const glm::mat4& a, const glm::mat4& b, float t);

// Fixed-step clock helper for simulation solvers.
// In-game characters that already run a fixed 60 Hz loop should call stepTick() on each physics tick and
// display using the character's own alpha (avoiding a second nested accumulator). Standalone tools and
// tests without an outer physics clock may call advance().
class FixedStepDriver {
public:
    explicit FixedStepDriver(FixedStepConfig config = {});

    void requestReset() { resetPending_ = true; }
    const FixedStepConfig& config() const { return config_; }

    // Direct tick entry for characters that already own the 60 Hz fixed-step clock and display alpha.
    // Returns true if a reset occurred instead of a step (initial pose, teleport, joint mismatch, or requestReset).
    bool stepTick(const SimPose& tickPose, const WindField& wind, SimSolver& solver);

    // Standalone accumulator entry for tools and unit tests without an outer character physics loop.
    // Advances simulation at exact stepSeconds intervals along the segment from the previous frame pose.
    StepResult advance(float frameDt, const SimPose& framePose, const WindField& wind, SimSolver& solver);

private:
    bool needsReset(const SimPose& pose) const;
    void capturePose(const SimPose& pose);

    FixedStepConfig config_;
    bool initialized_ = false;
    bool resetPending_ = false;
    float accumulator_ = 0.f;
    float simSeconds_ = 0.f;
    glm::mat4 prevFrameRoot_{1.f};
    float prevFrameSeconds_ = 0.f;
    glm::mat4 prevTickRoot_{1.f};
    std::vector<glm::mat4> prevSkinJoints_;
    std::vector<glm::mat4> prevModelJoints_;
    uint32_t prevFirstJoint_ = 0;
};

// --- Cooked simulation layouts (TGRM v1 / TCLT v1, Vulkan 1.3 std430 aligned) ---

enum GroomGuideFlags : uint32_t {
    groomPinnedAtTie = 1u << 0, // Gathered crown lock constrained to tie frame
    groomBrushTail = 1u << 1,   // Tail/brush strand exiting behind tie
    groomHeroWisp = 1u << 2,    // Independent brow/cheek curl or silhouette flyaway
};

struct GroomGuidePoint {
    glm::vec3 restPosition{};  // Head-local bind-pose position (metres)
    float invMass{};           // 0 = pinned (scalp root or tie anchor)
    glm::vec3 restBend{};      // Signed rest curvature vector b*_i in Bishop frame B*_{i-1}
    float restLength{};        // Rest segment length to next vertex (metres; 0 on tip)
    glm::vec4 restFrame{0, 0, 0, 1}; // Rest Bishop frame quaternion (x, y, z, w)
    float globalOmega{};       // Global shape spring angular frequency (rad/s)
    float bendCompliance{};    // XPBD curvature compliance alpha_b
    float inertiaScale = 0.5f; // Relative head-motion inertia scale beta in [0, 1]
    float radius = 4e-5f;      // Physical strand radius (metres)
};

struct GroomGuideStrand {
    uint32_t firstPoint{};
    uint32_t pointCount{};
    uint32_t clumpId{};
    uint32_t flags{};          // GroomGuideFlags
    uint32_t neighbors[4]{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX}; // Sibling guides for clump volume
};

struct GroomRenderStrand {
    uint32_t firstPoint{};
    uint32_t pointCount{};
    uint32_t guides[3]{UINT32_MAX, UINT32_MAX, UINT32_MAX}; // 1..3 same-clump, same-tie-side guides
    float weights[3]{1.f, 0.f, 0.f};
    uint32_t clumpId{};
    uint32_t flags{};
    float rootRadius = 4e-5f;
    float tipRadius = 1.5e-5f;
    uint32_t colorSeed{};
    float roughnessShift{};
    float cuticleTiltRad = 0.035f; // ~2 deg natural cuticle tilt
    uint32_t padding{};
};

struct GroomRenderPoint {
    glm::vec3 restPosition{};  // Head-local bind-pose position
    float arcS{};              // Normalized arc coordinate [0, 1] along guide
};

// Binds each vertex of the ray-query hair proxy mesh to up to three simulated guides.
struct GroomProxyBinding {
    uint32_t guides[3]{UINT32_MAX, UINT32_MAX, UINT32_MAX};
    float weights[3]{1.f, 0.f, 0.f};
    float arcS{};
    uint32_t padding{};
    glm::vec3 restOffset{};
    uint32_t padding2{};
};

struct GroomAsset {
    uint64_t skeletonKey{};    // Must match character skeletonCompatibilityKey()
    uint32_t rootJoint{};      // Typically head joint index
    uint32_t tieJoint = UINT32_MAX;
    uint32_t fallbackMeshIndex = UINT32_MAX; // Hair-card mesh index in character model for distant fallback
    glm::vec3 bindGravity{0.f, -9.81f, 0.f};
    std::vector<GroomGuideStrand> guides;
    std::vector<GroomGuidePoint> guidePoints;
    std::vector<GroomRenderStrand> strands;
    std::vector<GroomRenderPoint> strandPoints;
    std::vector<GroomProxyBinding> proxyBindings;
    Mesh proxyOpaque;
    Mesh proxyMasked;
    std::vector<BodyCapsule> colliders;
};

// Load a versioned cooked strand groom (.groom).
GroomAsset loadGroom(const std::filesystem::path& path);

enum ClothHingeFlags : uint32_t {
    clothPressedCrease = 1u << 0,  // Knife pleat crease (mountain or valley chain)
    clothUnilateralFold = 1u << 1, // Enforce minimum fold angle to prevent pleat inversion
};

enum ClothBindingFlags : uint32_t {
    clothBindTriangle = 0u,       // Paired front/lining transfer from sim triangle frame
    clothBindHemEdge = 1u << 0,   // Rolled hem transfer from local directed edge of simIndex triangle
    clothHemEdgeMask = 3u << 2,   // Local edge index (0=(i0,i1), 1=(i1,i2), 2=(i2,i0)) shifted by 2
    clothHemEdgeShift = 2u,
};

struct ClothParticle {
    glm::vec3 restPosition{};
    float invMass{};               // 0 = pinned to skinned reference
    glm::vec3 restNormal{};
    float maxDistance{};           // Max travel from skinned reference in metres (0 = pinned)
    float backstopDistance{};      // Allowed inward travel before backstop sphere engages
    float backstopRadius{};        // Backstop sphere radius in metres (0 = disabled)
    float thickness = 0.0015f;     // Half-thickness + fit allowance in metres
    uint32_t layer{};              // One-way contact layer order (0 = inner, increasing outward)
    glm::vec4 skinWeights{};       // Normalized weights matching the 4 packed joint indices (offset 48, std430 aligned)
    uint32_t skinJoints{};         // Four packed 8-bit skeleton joint indices (offset 64)
    uint32_t padding[3]{};
};

struct ClothTriangle {
    uint32_t indices[3]{};
    uint32_t color{};              // Non-overlapping Gauss-Seidel color batch
    glm::vec2 dmInvCol0{};         // Column 0 of inverse 2x2 rest material coordinate matrix
    glm::vec2 dmInvCol1{};         // Column 1 of inverse 2x2 rest material coordinate matrix
    float restArea{};
    float warpCompliance{};
    float weftCompliance{};
    float shearCompliance{};
};

struct ClothHinge {
    uint32_t a{}, b{}, c{}, d{};   // Shared edge (a,b), faces (a,b,c) and (b,a,d)
    float restAngle{};             // Signed rest dihedral angle phi_0 in radians
    float compliance{};            // XPBD bending compliance alpha_b
    uint32_t color{};              // Non-overlapping Gauss-Seidel color batch
    uint32_t flags{};              // ClothHingeFlags
};

// Binds each render vertex (paired outer/lining or rolled hem) to a simulation triangle frame.
// For clothBindHemEdge, simIndex is still a valid ClothTriangle index and bits 2..3 of flags select its directed edge.
struct ClothRenderBinding {
    uint32_t simIndex{};           // Simulation triangle index
    uint32_t flags{};              // ClothBindingFlags (and local directed hem edge in bits 2..3)
    glm::vec2 bary{};              // (b1, b2) for triangle or (u, 0) along local hem edge
    glm::vec3 restMidOffset{};     // (m0 - B0) expressed in canonical rest triangle/edge frame Q0
    float thicknessSign = 1.f;     // +1 outer, -1 lining, 0 hem
    glm::vec3 restHalfThickness{}; // d0 half-thickness vector expressed in canonical rest frame Q0
    uint32_t renderVertex{};       // Target vertex index in character dynamic vertex buffer
};

// Identifies one simulated garment's vertex slice in the character render mesh so skinCS skips vertices owned by cloth.
struct ClothSubmeshRange {
    uint32_t meshIndex{};          // Render mesh object index counted from the rig's first object
    uint32_t firstRenderVertex{};
    uint32_t renderVertexCount{};
    uint32_t layer{};
};

// Pre-bound one-way inter-layer proxy contact (outer garment particle pushed outside inner layer triangle).
struct ClothProxyContact {
    uint32_t particleIndex{};      // Outer layer particle index
    uint32_t targetTriangle{};     // Inner layer ClothTriangle index
    uint32_t targetLayer{};        // Inner layer ID (< particle.layer)
    float clearance = 0.004f;      // Minimum outward separation along inner triangle normal (metres)
    glm::vec2 restBary{};          // Initial barycentric anchor on target triangle
    uint32_t padding[2]{};
};

struct ClothAsset {
    uint64_t skeletonKey{};        // Must match character skeletonCompatibilityKey()
    std::vector<ClothParticle> particles;
    std::vector<ClothTriangle> triangles;
    std::vector<ClothHinge> hinges;
    std::vector<ClothRenderBinding> renderBindings;
    std::vector<ClothSubmeshRange> renderRanges;
    std::vector<ClothProxyContact> proxyContacts;
    std::vector<BodyCapsule> colliders;
    std::vector<uint32_t> triangleColorOffsets; // Size = numTriangleColors + 1
    std::vector<uint32_t> hingeColorOffsets;    // Size = numHingeColors + 1
};
} // namespace tatara
