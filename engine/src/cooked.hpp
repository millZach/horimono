#pragma once
#include <tatara/assets.hpp>
#include <tatara/sim.hpp>
#include <bit>
#include <compare>
#include <fstream>
#include <stdexcept>
#include <type_traits>

// Private binary contract between the offline cooker and loader. Desktop
// builds share the little-endian renderer layout. Bump version on any change
// to the layout or the cooking rules to invalidate old content keys.
namespace tatara::cooked {
namespace fs = std::filesystem;
inline constexpr uint32_t version = 9;
// A new manifest or mesh layout need not invalidate compressed mip chains.
inline constexpr uint32_t textureVersion = 2;
// Independent versions for simulation assets so mesh/scene caches stay valid.
inline constexpr uint32_t groomVersion = 1;
inline constexpr uint32_t clothVersion = 1;
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(Vertex) == 64 && sizeof(Material) == 96 && sizeof(glm::mat4) == 64);
static_assert(sizeof(Influences) == 20 && sizeof(Transform) == 40 && sizeof(Motion) == 28);
static_assert(sizeof(Emitter) == 36);
static_assert(sizeof(BodyCapsule) == 48 && sizeof(WorldCapsule) == 80);
static_assert(sizeof(GroomGuidePoint) == 64 && sizeof(GroomGuideStrand) == 32);
static_assert(sizeof(GroomRenderStrand) == 64 && sizeof(GroomRenderPoint) == 16);
static_assert(sizeof(GroomProxyBinding) == 48);
static_assert(sizeof(ClothParticle) == 80 && sizeof(ClothTriangle) == 48);
static_assert(sizeof(ClothHinge) == 32 && sizeof(ClothRenderBinding) == 48);
static_assert(sizeof(ClothSubmeshRange) == 16 && sizeof(ClothProxyContact) == 32);

struct Key {
    uint64_t high{}, low{};
    auto operator<=>(const Key&) const = default;
    std::string hex() const {
        std::string value;
        for (auto word : {high, low})
            for (int bit = 60; bit >= 0; bit -= 4) value += "0123456789abcdef"[(word >> bit) & 15];
        return value;
    }
};

struct TextureRef {
    Key key;
    TextureFormat format{};
    uint32_t size{};
};

struct Model {
    std::vector<TextureRef> textures;
    std::vector<Material> materials;
    std::vector<std::string> names;
    Mesh solid, masked, clear;
    Skeleton skeleton;
    std::vector<CollisionMesh> hulls;
    uint32_t triangles() const {
        return static_cast<uint32_t>((solid.indices.size() + masked.indices.size() + clear.indices.size()) / 3);
    }
};

struct RigFiles {
    std::vector<Key> models;
    std::vector<std::string> clips;
    std::vector<RigCamera> cameras;
};

struct Placement {
    uint32_t asset{};
    glm::mat4 transform{1};
};

struct Manifest {
    std::vector<Key> assets;
    std::vector<Placement> placements;
    std::vector<NamedCamera> cameras;
    std::vector<Pose> markers;
    Sun sun;
    float exposureStops = .9f;
    bool eyeAdaptation = false;
    bool hasEyeAnchor = false;
    float eyeAnchorLog2 = 0.f;
    glm::vec2 exposureRangeStops{eyeMinOffsetStops, eyeMaxOffsetStops};
    Air air;
};

// The writer implements the same scalar, array and list operations. Strings
// and flat arrays are length-prefixed. No host pointers or size_t on disk.
class Reader {
    std::ifstream file;
    size_t remaining{};
    std::string path;

    uint32_t length(size_t stride) {
        uint32_t count{};
        scalar(count);
        if (count > remaining / stride) invalid();
        return count;
    }
    [[noreturn]] void invalid() const {
        throw std::runtime_error("Invalid or truncated cooked file: " + path);
    }
public:
    explicit Reader(const fs::path& name) : file(name, std::ios::binary | std::ios::ate), path(name.string()) {
        if (!file) throw std::runtime_error("Missing cooked file: " + path);
        remaining = static_cast<size_t>(file.tellg());
        file.seekg(0);
    }
    void bytes(void* data, size_t n) {
        if (n > remaining || (n && !file.read(static_cast<char*>(data), static_cast<std::streamsize>(n)))) invalid();
        remaining -= n;
    }
    void finish() const {
        if (remaining) invalid();
    }
    template<class T> void scalar(T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        bytes(&value, sizeof(T));
    }
    template<class Container> void array(Container& values) {
        using T = typename Container::value_type;
        static_assert(std::is_trivially_copyable_v<T>);
        values.resize(length(sizeof(T)));
        bytes(values.data(), values.size() * sizeof(T));
    }
    template<class T, class F> void list(std::vector<T>& values, F item) {
        values.resize(length(sizeof(uint32_t)));
        for (auto& value : values) item(value);
    }
};

class Writer {
    std::ofstream file;
    std::string path;

    void writeLength(size_t count) {
        if (count > UINT32_MAX) throw std::runtime_error("Cooked array exceeds uint32_t length: " + path);
        uint32_t n = static_cast<uint32_t>(count);
        scalar(n);
    }
public:
    explicit Writer(const fs::path& name) : file(name, std::ios::binary | std::ios::trunc), path(name.string()) {
        if (!file) throw std::runtime_error("Cannot open cooked file for write: " + path);
    }
    void bytes(const void* data, size_t n) {
        if (n && !file.write(static_cast<const char*>(data), static_cast<std::streamsize>(n)))
            throw std::runtime_error("Failed writing cooked file: " + path);
    }
    void finish() {
        file.flush();
        if (!file) throw std::runtime_error("Failed flushing cooked file: " + path);
    }
    template<class T> void scalar(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        bytes(&value, sizeof(T));
    }
    template<class Container> void array(const Container& values) {
        using T = typename Container::value_type;
        static_assert(std::is_trivially_copyable_v<T>);
        writeLength(values.size());
        bytes(values.data(), values.size() * sizeof(T));
    }
    template<class T, class F> void list(std::vector<T>& values, F item) {
        writeLength(values.size());
        for (auto& value : values) item(value);
    }
};

template<class IO> void header(IO& io, uint32_t magic, uint32_t expected = version) {
    uint32_t tag = magic, revision = expected;
    io.scalar(tag);
    io.scalar(revision);
    if (tag != magic || revision != expected)
        throw std::runtime_error("Wrong file type or cooked version, rerun tatara-cook");
}

template<class IO> void model(IO& io, Model& data) {
    header(io, 0x48534d54); // TMSH
    io.array(data.textures);
    io.array(data.materials);
    io.list(data.names, [&](std::string& name) { io.array(name); });
    for (auto mesh : {&data.solid, &data.masked, &data.clear}) {
        io.array(mesh->vertices);
        io.array(mesh->indices);
        io.array(mesh->influences);
        io.array(mesh->emitters);
    }
    io.list(data.skeleton, [&](Joint& joint) {
        io.array(joint.name);
        io.scalar(joint.parent);
        io.scalar(joint.rest);
        io.scalar(joint.inverseBind);
    });
    io.list(data.hulls, [&](CollisionMesh& hull) {
        io.array(hull.name);
        io.array(hull.vertices);
        io.array(hull.indices);
    });
}

template<class IO> void rig(IO& io, RigFiles& files) {
    header(io, 0x47495254); // TRIG
    io.array(files.models);
    io.list(files.clips, [&](std::string& name) { io.array(name); });
    io.list(files.cameras, [&](RigCamera& camera) {
        io.array(camera.view.pose.name);
        io.scalar(camera.view.pose.position);
        io.scalar(camera.view.pose.rotation);
        io.scalar(camera.view.verticalFov);
        io.array(camera.pose);
        io.scalar(camera.hour);
        uint8_t flags = (camera.alignLight ? 1u : 0u) | (camera.hasExposure ? 2u : 0u);
        io.scalar(flags);
        camera.alignLight = (flags & 1u) != 0u;
        camera.hasExposure = (flags & 2u) != 0u;
        io.scalar(camera.lightAzimuth);
        io.scalar(camera.exposureStops);
    });
}

template<class IO> void clip(IO& io, Key& key, Clip& data) {
    header(io, 0x504c4354); // TCLP
    io.scalar(key);
    io.array(data.trajectory);
    io.array(data.poses);
}

template<class IO> void manifest(IO& io, Manifest& data) {
    header(io, 0x4e435354); // TSCN
    io.array(data.assets);
    io.array(data.placements);
    auto pose = [&](Pose& p) {
        io.array(p.name);
        io.scalar(p.position);
        io.scalar(p.rotation);
    };
    io.list(data.cameras, [&](NamedCamera& camera) {
        pose(camera.pose);
        io.scalar(camera.verticalFov);
    });
    io.list(data.markers, pose);
    io.scalar(data.sun);
    io.scalar(data.exposureStops);
    uint8_t eyeFlags = (data.eyeAdaptation ? 1u : 0u) | (data.hasEyeAnchor ? 2u : 0u);
    io.scalar(eyeFlags);
    data.eyeAdaptation = (eyeFlags & 1u) != 0u;
    data.hasEyeAnchor = (eyeFlags & 2u) != 0u;
    io.scalar(data.eyeAnchorLog2);
    io.scalar(data.exposureRangeStops);
    io.scalar(data.air.color);
    io.array(data.air.stops);
}

template<class IO> void groom(IO& io, GroomAsset& data) {
    header(io, 0x4d524754, groomVersion); // TGRM
    io.scalar(data.skeletonKey);
    io.scalar(data.rootJoint);
    io.scalar(data.tieJoint);
    io.scalar(data.fallbackMeshIndex);
    io.scalar(data.bindGravity);
    io.array(data.guides);
    io.array(data.guidePoints);
    io.array(data.strands);
    io.array(data.strandPoints);
    io.array(data.proxyBindings);
    for (auto mesh : {&data.proxyOpaque, &data.proxyMasked}) {
        io.array(mesh->vertices);
        io.array(mesh->indices);
        io.array(mesh->influences);
        io.array(mesh->emitters);
    }
    io.array(data.colliders);
}

template<class IO> void cloth(IO& io, ClothAsset& data) {
    header(io, 0x544c4354, clothVersion); // TCLT
    io.scalar(data.skeletonKey);
    io.array(data.particles);
    io.array(data.triangles);
    io.array(data.hinges);
    io.array(data.renderBindings);
    io.array(data.renderRanges);
    io.array(data.proxyContacts);
    io.array(data.colliders);
    io.array(data.triangleColorOffsets);
    io.array(data.hingeColorOffsets);
}
} // namespace tatara::cooked
