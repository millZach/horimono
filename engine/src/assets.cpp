#include "cooked.hpp"
#include "daylight.hpp"
#include <algorithm>
#include <cmath>
#include <map>

namespace tatara {
namespace {
using namespace cooked;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Parts {
    size_t firstMesh, endMesh, firstHull, endHull;
};

struct Loader {
    fs::path folder;
    Scene& scene;
    std::map<Key, uint32_t> textures;

    uint32_t loadTexture(const TextureRef& ref) {
        require(ref.size <= 4096 && std::has_single_bit(ref.size) && ref.format <= TextureFormat::bc7,
                "Invalid cooked texture dimensions or format");
        auto [it, added] = textures.emplace(ref.key, static_cast<uint32_t>(scene.textures.size()));
        if (added) {
            Reader input(folder / (ref.key.hex() + ".bc"));
            auto& texture = scene.textures.emplace_back();
            texture.size = ref.size;
            texture.format = ref.format;
            texture.blocks.resize(textureBytes(ref.size));
            input.bytes(texture.blocks.data(), texture.blocks.size());
            input.finish();
        }
        return it->second;
    }

    Parts loadModel(Key key, Rig* rig = nullptr) {
        Reader input(folder / (key.hex() + ".mesh"));
        Model data;
        model(input, data);
        input.finish();
        require(!data.materials.empty() && data.materials.size() == data.names.size(),
                "Invalid cooked material table");
        const auto count = data.skeleton.size();
        size_t palette = scene.joints.size();
        if (count) {
            require(count <= maxJoints && data.skeleton.front().name == "root" &&
                    data.skeleton.front().parent == UINT32_MAX, "Invalid cooked skeleton");
            for (size_t i = 1; i < count; ++i)
                require(data.skeleton[i].parent < i, "Invalid joint parent");
            if (rig && !rig->skeleton.empty()) {
                require(count == rig->skeleton.size(), "Incompatible rig parts");
                palette = rig->firstJoint;
            } else {
                scene.joints.resize(palette + count, glm::mat4(1));
                if (rig) rig->skeleton = std::move(data.skeleton);
            }
        } else require(!rig, "Rig contains an unskinned model");
        const auto firstMaterial = static_cast<uint32_t>(scene.materials.size());
        auto map = [&](uint32_t index, TextureFormat format) {
            require(index < data.textures.size() && data.textures[index].format == format,
                    "Invalid cooked material texture reference");
            return loadTexture(data.textures[index]);
        };
        for (auto& material : data.materials) {
            material.albedoMap = map(material.albedoMap, TextureFormat::bc7Srgb);
            material.normalMap = map(material.normalMap, TextureFormat::bc5);
            material.surfaceMap = map(material.surfaceMap, TextureFormat::bc7);
            if (material.emissiveMap != noTexture)
                material.emissiveMap = map(material.emissiveMap, TextureFormat::bc7Srgb);
            scene.materials.push_back(material);
        }
        for (auto& name : data.names) scene.materialNames.push_back(std::move(name));
        const size_t firstMesh = scene.meshes.size(), firstHull = scene.collisionMeshes.size();
        auto checkTriangles = [](const auto& mesh) {
            require(!mesh.indices.empty() && mesh.indices.size() % 3 == 0 &&
                    std::ranges::max(mesh.indices) < mesh.vertices.size(), "Invalid cooked triangle indices");
        };
        for (auto mesh : {&data.solid, &data.masked, &data.clear}) {
            if (mesh->indices.empty()) continue;
            checkTriangles(*mesh);
            require(mesh->influences.size() == (count ? mesh->vertices.size() : 0), "Missing skin weights");
            mesh->firstJoint = static_cast<uint32_t>(palette);
            for (auto skin : mesh->influences) {
                for (int i = 0; i < 4; ++i)
                    require(((skin.joints >> (i * 8)) & 255) < count, "Invalid joint palette index");
            }
            for (auto& vertex : mesh->vertices) {
                require(vertex.material < data.materials.size(), "Invalid cooked material index");
                vertex.material += firstMaterial;
            }
            for (auto& light : mesh->emitters) {
                require(light.material < data.materials.size() && light.area > 0 && light.radius > 0 &&
                        std::isfinite(light.area + light.radius + glm::dot(light.center, light.center)) &&
                        glm::all(glm::greaterThanEqual(light.mean, glm::vec3(0))) &&
                        glm::all(glm::lessThanEqual(light.mean, glm::vec3(1))), "Invalid cooked emitter");
                light.material += firstMaterial;
            }
            mesh->masked = mesh == &data.masked;
            mesh->clear = mesh == &data.clear;
            mesh->objectCount = scene.meshes.size() == firstMesh ? 1u : 0u;
            scene.meshes.push_back(std::move(*mesh));
        }
        require(scene.meshes.size() > firstMesh, "Cooked asset has no drawable geometry");
        for (auto& hull : data.hulls) {
            checkTriangles(hull);
            scene.collisionMeshes.push_back(std::move(hull));
        }
        return {firstMesh, scene.meshes.size(), firstHull, scene.collisionMeshes.size()};
    }
};
} // namespace

Scene loadScene(const std::filesystem::path& path) {
    try {
        cooked::Reader input(path);
        cooked::Manifest data;
        cooked::manifest(input, data);
        input.finish();
        auto validExposureStops = [](float stops) {
            const float gain = std::exp2(stops);
            return std::isfinite(stops) && std::isfinite(gain) && gain > 0.f;
        };
        require(validExposureStops(data.exposureStops), "Invalid cooked exposure_stops");
        require(!data.hasEyeAnchor || validExposureStops(data.eyeAnchorLog2), "Invalid cooked eye_anchor_log2");
        require(std::isfinite(data.exposureRangeStops.x) && std::isfinite(data.exposureRangeStops.y) &&
                data.exposureRangeStops.x <= data.exposureRangeStops.y &&
                validExposureStops(data.exposureStops + data.exposureRangeStops.x) &&
                validExposureStops(data.exposureStops + data.exposureRangeStops.y),
                "Invalid cooked exposure_range_stops");
        Scene scene;
        Loader loader{path.parent_path(), scene, {}};
        scene.sun = data.sun;
        scene.exposureStops = data.exposureStops;
        scene.eyeAdaptation = data.eyeAdaptation;
        scene.hasEyeAnchor = data.hasEyeAnchor;
        scene.eyeAnchorLog2 = data.eyeAnchorLog2;
        scene.exposureRangeStops = data.exposureRangeStops;
        scene.air = std::move(data.air);
        scene.cameras = std::move(data.cameras);
        scene.markers = std::move(data.markers);
        std::map<cooked::Key, Parts> loaded;
        for (auto key : data.assets)
            if (!loaded.contains(key)) loaded.emplace(key, loader.loadModel(key));
        for (const auto& p : data.placements) {
            require(p.asset < data.assets.size(), "Invalid cooked placement");
            const auto& parts = loaded.at(data.assets[p.asset]);
            for (size_t i = parts.firstMesh; i < parts.endMesh; ++i)
                scene.objects.push_back({static_cast<uint32_t>(i), p.transform});
            for (size_t i = parts.firstHull; i < parts.endHull; ++i)
                scene.colliders.push_back({static_cast<uint32_t>(i), p.transform});
        }
        require(!scene.objects.empty(), "Cooked scene has no placements");
        return scene;
    } catch (const std::exception& error) {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}

static cooked::RigFiles rigFiles(const std::filesystem::path& path) {
    cooked::Reader input(path);
    cooked::RigFiles files;
    cooked::rig(input, files);
    input.finish();
    require(!files.models.empty(), "Empty rig");
    return files;
}

std::vector<std::string> clipNames(const std::filesystem::path& path) {
    return rigFiles(path).clips;
}

std::map<std::string, std::vector<Motion>> loadTrajectories(const std::filesystem::path& path) {
    try {
        auto files = rigFiles(path);
        std::map<std::string, std::vector<Motion>> result;
        for (const auto& name : files.clips) {
            require(!name.empty() && fs::path(name).filename() == name, "Invalid clip name");
            auto file = path.parent_path() / path.stem() / (name + ".clip");
            cooked::Reader reader(file);
            Clip data;
            cooked::Key key;
            cooked::clip(reader, key, data);
            reader.finish();
            require(data.trajectory.size() >= 2, "Invalid cooked animation tracks");
            result.emplace(name, std::move(data.trajectory));
        }
        return result;
    } catch (const std::exception& error) {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}

Rig loadRig(Scene& scene, const std::filesystem::path& path) {
    try {
        auto files = rigFiles(path);
        Loader loader{path.parent_path(), scene, {}};
        Rig rig;
        rig.firstObject = scene.objects.size();
        rig.firstJoint = scene.joints.size();
        for (auto key : files.models) {
            const auto parts = loader.loadModel(key, &rig);
            for (size_t i = parts.firstMesh; i < parts.endMesh; ++i)
                scene.objects.push_back({static_cast<uint32_t>(i)});
        }
        rig.objectCount = scene.objects.size() - rig.firstObject;
        for (const auto& name : files.clips) {
            require(!name.empty() && fs::path(name).filename() == name, "Invalid clip name");
            auto file = path.parent_path() / path.stem() / (name + ".clip");
            cooked::Reader reader(file);
            auto& data = rig.clips[name];
            cooked::Key key;
            cooked::clip(reader, key, data);
            reader.finish();
            require(data.trajectory.size() >= 2 && data.poses.size() == rig.skeleton.size() * data.trajectory.size(),
                    "Invalid cooked animation tracks");
        }
        for (const auto& cam : files.cameras) {
            require(!cam.view.pose.name.empty() && cam.view.verticalFov > 0 && cam.view.verticalFov < 180 &&
                    std::isfinite(cam.view.verticalFov) &&
                    std::isfinite(cam.hour) && cam.hour <= 24.f && std::isfinite(cam.lightAzimuth) &&
                    (!cam.hasExposure || (std::isfinite(std::exp2(cam.exposureStops)) && std::exp2(cam.exposureStops) > 0)) &&
                    (cam.pose.empty() || cam.pose.size() == rig.skeleton.size()),
                    "Invalid cooked rig camera");
        }
        rig.cameras = std::move(files.cameras);
        return rig;
    } catch (const std::exception& error) {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}

glm::vec3 lightDirection(const Scene& scene, float hours) {
    return lightingAt(scene.environment, scene.sun, hours).direction;
}

GroomAsset loadGroom(const std::filesystem::path& path) {
    try {
        cooked::Reader input(path);
        GroomAsset data;
        cooked::groom(input, data);
        input.finish();
        require(!data.guides.empty() && !data.guidePoints.empty(), "Cooked groom has no guide strands");
        require(!data.strands.empty() && !data.strandPoints.empty(), "Cooked groom has no render strands");
        require(std::isfinite(data.bindGravity.x) && std::isfinite(data.bindGravity.y) &&
                std::isfinite(data.bindGravity.z), "Cooked groom has non-finite bindGravity");
        for (const auto& g : data.guides) {
            require(g.pointCount >= 2u && static_cast<size_t>(g.firstPoint) + g.pointCount <= data.guidePoints.size(),
                    "Cooked groom guide point range out of bounds");
        }
        for (const auto& s : data.strands) {
            require(s.pointCount >= 2u && static_cast<size_t>(s.firstPoint) + s.pointCount <= data.strandPoints.size(),
                    "Cooked groom strand point range out of bounds");
        }
        return data;
    } catch (const std::exception& error) {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}

void Rig::pose(Frame frame, glm::mat4 transform, std::span<const Transform> local) const {
    auto palette = frame.joints.subspan(firstJoint, skeleton.size());
    modelMatrices(skeleton, local, palette);
    for (size_t i = 0; i < skeleton.size(); ++i) palette[i] *= skeleton[i].inverseBind;
    for (size_t i = 0; i < objectCount; ++i) frame.objects.at(firstObject + i).transform = transform;
}
} // namespace tatara
