#include "world.hpp"
#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <bit>
#include <iostream>

namespace tatara {
static_assert(sizeof(Vertex) == 64 && offsetof(Vertex, tangent) == 32);
static_assert(sizeof(Material) == 48 && offsetof(Material, albedoMap) == 32);
static_assert(sizeof(ObjectData) == 144);

World::~World() {
    vkDestroySampler(gpu_.device, sampler, nullptr);
}

void World::load(const Scene& scene) {
    uploadTextures(scene);
    std::vector<Vertex> points;
    std::vector<uint32_t> elements;
    size_t pointCount = 0, indexCount = 0;
    for (const auto& mesh : scene.meshes) {
        pointCount += mesh.vertices.size();
        indexCount += mesh.indices.size();
    }
    points.reserve(pointCount);
    elements.reserve(indexCount);
    for (const auto& mesh : scene.meshes) {
        ObjectData part;
        part.transform = mesh.transform;
        part.firstIndex = static_cast<uint32_t>(elements.size());
        part.indexCount = static_cast<uint32_t>(mesh.indices.size());
        part.firstVertex = static_cast<uint32_t>(points.size());
        part.vertexCount = static_cast<uint32_t>(mesh.vertices.size());
        draws.push_back(part);
        points.insert(points.end(), mesh.vertices.begin(), mesh.vertices.end());
        for (auto index : mesh.indices) elements.push_back(index + part.firstVertex);
        objects += mesh.objectCount;
        triangles += part.indexCount / 3;
    }
    const VkBufferUsageFlags geometry = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    vertices.upload(gpu_, std::as_bytes(std::span(points)), geometry);
    indices.upload(gpu_, std::as_bytes(std::span(elements)), geometry | VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    materials.upload(gpu_, std::as_bytes(std::span(scene.materials)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    instances.create(gpu_, sizeof(ObjectData) * draws.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::upload);
    std::cout << "Scene: " << objects << " objects, " << triangles << " triangles, "
              << scene.materials.size() << " materials, " << draws.size() << " batches" << std::endl;
}

void World::update(const Scene& scene, float seconds) {
    for (size_t i = 0; i < draws.size(); ++i) {
        const auto& mesh = scene.meshes[i];
        draws[i].previous = draws[i].transform;
        draws[i].transform = glm::rotate(mesh.transform, seconds * mesh.spinRadiansPerSecond, glm::vec3(0, 1, 0));
    }
    instances.write(draws.data(), sizeof(ObjectData) * draws.size());
}

void World::uploadTextures(const Scene& scene) {
    const auto size = scene.textureSize;
    if (!std::has_single_bit(size)) throw std::logic_error("Textures must be power-of-two squares");
    const uint32_t layers = static_cast<uint32_t>(scene.texturePixels.size() / size / size);
    const uint32_t levels = std::bit_width(size);
    for (auto& m : scene.materials) {
        if (std::max({m.albedoMap, m.normalMap, m.surfaceMap}) >= layers)
            throw std::logic_error("Material texture layer out of bounds");
    }
    textures.uploadRgba({size, size}, std::as_bytes(std::span(scene.texturePixels)), layers, levels);

    auto info = vkInfo<VkSamplerCreateInfo>(VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO);
    info.magFilter = info.minFilter = VK_FILTER_LINEAR;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    info.maxLod = static_cast<float>(levels - 1);
    info.anisotropyEnable = gpu_.anisotropy;
    info.maxAnisotropy = std::min(8.f, gpu_.properties.limits.maxSamplerAnisotropy);
    VK_CHECK(vkCreateSampler(gpu_.device, &info, nullptr, &sampler));
    std::cout << "Textures: " << layers << " layers of " << size << "px, " << levels << " mip levels\n";
}
} // namespace tatara
