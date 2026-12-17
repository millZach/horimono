#include "cooked.hpp"
#include <algorithm>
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
    Scene scene;
    std::map<Key, uint32_t> textures;

    uint32_t loadTexture(const TextureRef& ref) {
        require(ref.size <= 4096 && std::has_single_bit(ref.size) && ref.format <= TextureFormat::bc7,
                "Invalid cooked texture dimensions or format");
        auto [it, added] = textures.emplace(ref.key, static_cast<uint32_t>(textures.size()));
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

    Parts loadModel(Key key) {
        Reader input(folder / (key.hex() + ".mesh"));
        Model data;
        model(input, data);
        input.finish();
        require(!data.materials.empty() && data.materials.size() == data.names.size(),
                "Invalid cooked material table");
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
        for (auto mesh : {&data.solid, &data.masked}) {
            if (mesh->indices.empty()) continue;
            checkTriangles(*mesh);
            for (auto& vertex : mesh->vertices) {
                require(vertex.material < data.materials.size(), "Invalid cooked material index");
                vertex.material += firstMaterial;
            }
            mesh->masked = mesh == &data.masked;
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
        Loader loader;
        loader.folder = path.parent_path();
        auto& scene = loader.scene;
        scene.sun = data.sun;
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
        return std::move(loader.scene);
    } catch (const std::exception& error) {
        throw std::runtime_error(path.string() + ": " + error.what());
    }
}
} // namespace tatara
