#include "world.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>

namespace tatara {
static_assert(sizeof(Vertex) == 64 && offsetof(Vertex, tangent) == 32);
static_assert(sizeof(Material) == 80 && offsetof(Material, albedoMap) == 32 && offsetof(Material, emission) == 48);
static_assert(sizeof(ObjectData) == 144);

struct SkinVertex {
    Vertex rest;
    glm::vec4 weights;
    uint32_t joints, firstJoint, outputVertex, padding{};
};
static_assert(sizeof(SkinVertex) == 96);

World::~World() {
    vkDestroySampler(gpu_.device, sampler, nullptr);
}

void World::load(Scene& scene) {
    uploadTextures(scene);
    scene.texturePixels = std::vector<uint32_t>{};
    uint32_t pointCount = 0, indexCount = 0;
    std::vector<SkinVertex> skin;
    for (const auto& mesh : scene.meshes) {
        MeshRange part;
        part.firstIndex = indexCount;
        part.masked = mesh.masked;
        part.firstVertex = pointCount;
        part.indexCount = static_cast<uint32_t>(mesh.indices.size());
        part.vertexCount = static_cast<uint32_t>(mesh.vertices.size());
        glm::vec3 lo(std::numeric_limits<float>::infinity()), hi(-std::numeric_limits<float>::infinity());
        for (const auto& v : mesh.vertices) {
            if (std::isfinite(v.position.x) && std::isfinite(v.position.y) && std::isfinite(v.position.z)) {
                lo = glm::min(lo, v.position);
                hi = glm::max(hi, v.position);
            }
        }
        if (std::isfinite(lo.x)) {
            part.minBounds = lo;
            part.maxBounds = hi;
        }
        if (!mesh.influences.empty()) {
            if (mesh.influences.size() != mesh.vertices.size() || scene.joints.empty())
                throw std::logic_error("Incomplete vertex skin");
            part.staticBefore = part.firstVertex - static_cast<uint32_t>(skin.size());
            for (uint32_t i = 0; i < part.vertexCount; ++i) {
                const auto& influence = mesh.influences[i];
                skin.push_back({mesh.vertices[i], influence.weights, influence.joints, mesh.firstJoint,
                                part.firstVertex + i});
            }
        }
        ranges.push_back(part);
        pointCount += part.vertexCount;
        indexCount += part.indexCount;
    }

    if (!skin.empty()) {
        skinCount = static_cast<uint32_t>(skin.size());
        bindPose.upload(gpu_, std::as_bytes(std::span(skin)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        previousPositions.create(gpu_, skin.size() * sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        palette.create(gpu_, scene.joints.size() * sizeof(glm::mat4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::upload);
    }

    // Upload each mesh once, however many placements refer to it.
    Buffer points, elements;
    points.create(gpu_, pointCount * sizeof(Vertex), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
    elements.create(gpu_, indexCount * sizeof(uint32_t), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
    for (size_t i = 0; i < ranges.size(); ++i) {
        auto& mesh = scene.meshes[i];
        auto& part = ranges[i];
        for (auto& index : mesh.indices) index += part.firstVertex;
        points.write(mesh.vertices.data(), part.vertexCount * sizeof(Vertex), part.firstVertex * sizeof(Vertex));
        elements.write(mesh.indices.data(), part.indexCount * sizeof(uint32_t), part.firstIndex * sizeof(uint32_t));
        mesh.vertices = std::vector<Vertex>{};
        mesh.indices = std::vector<uint32_t>{};
        mesh.influences = std::vector<Influences>{};
    }
    const VkBufferUsageFlags geometry = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    vertices.upload(gpu_, points, geometry);
    indices.upload(gpu_, elements, geometry | VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    materials.create(gpu_, sizeof(Material) * scene.materials.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::upload);
    if (scene.sky.empty()) {
        const glm::vec4 tint{1};
        auto bytes = std::as_bytes(std::span(&tint, 1));
        scene.sky.assign(bytes.begin(), bytes.end());
    }
    if (scene.sky.size() > gpu_.properties.limits.maxUniformBufferRange)
        throw std::logic_error("Invalid sky parameter size");
    sky.upload(gpu_, scene.sky, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
}

uint32_t World::update(const Scene& scene) {
    if (scene.objects.size() > 0xffffffu) throw std::runtime_error("Too many acceleration structure instances");
    draws.clear();
    objects = triangles = 0;
    for (const auto& object : scene.objects) {
        const auto& part = ranges.at(object.mesh);
        draws.push_back({object.transform, object.previous, part.firstIndex, part.indexCount, object.mesh, part.staticBefore});
        objects += scene.meshes[object.mesh].objectCount;
        triangles += part.indexCount / 3;
    }
    uint32_t capacity = 0;
    if (!instances.handle || instances.bytes < sizeof(ObjectData) * draws.size()) {
        capacity = std::bit_ceil(std::max(1u, static_cast<uint32_t>(draws.size())));
        instances.reset();
        instances.create(gpu_, sizeof(ObjectData) * capacity, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, Memory::upload);
        std::cout << "Scene: " << objects << " objects, " << triangles << " triangles, "
                  << scene.materials.size() << " materials, " << ranges.size() << " meshes, "
                  << draws.size() << " placements" << std::endl;
    }
    if (!draws.empty()) instances.write(draws.data(), sizeof(ObjectData) * draws.size());
    for (auto& m : scene.materials) {
        if (std::max({m.albedoMap, m.normalMap, m.surfaceMap}) >= textureCount ||
            (m.emissiveMap != noTexture && m.emissiveMap >= textureCount))
            throw std::logic_error("Material texture index out of bounds");
    }
    materials.write(scene.materials.data(), sizeof(Material) * scene.materials.size());
    if (skinCount) palette.write(scene.joints.data(), scene.joints.size() * sizeof(glm::mat4));
    return capacity;
}

void World::uploadTextures(Scene& scene) {
    if (!scene.textures.empty()) {
        textureCount = static_cast<uint32_t>(scene.textures.size());
        for (auto& texture : scene.textures) {
            auto image = std::make_unique<Image>(gpu_);
            image->uploadBlocks(texture);
            textures.push_back(std::move(image));
            compressedBytes += texture.blocks.size();
            texture.blocks = std::vector<std::byte>{};
        }
        std::cout << "Textures: " << textureCount << " BC5/BC7 images, " << compressedBytes << " bytes with mips\n";
    } else {
        const auto size = scene.textureSize;
        if (!std::has_single_bit(size)) throw std::logic_error("Textures must be power-of-two squares");
        textureCount = static_cast<uint32_t>(scene.texturePixels.size() / size / size);
        const uint32_t levels = std::bit_width(size);
        auto image = std::make_unique<Image>(gpu_);
        image->uploadRgba({size, size}, std::as_bytes(std::span(scene.texturePixels)), textureCount, levels);
        textures.push_back(std::move(image));
        std::cout << "Textures: " << textureCount << " layers of " << size << "px, " << levels << " mip levels\n";
    }

    auto info = vkInfo<VkSamplerCreateInfo>(VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO);
    info.magFilter = info.minFilter = VK_FILTER_LINEAR;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    info.maxLod = VK_LOD_CLAMP_NONE;
    info.anisotropyEnable = gpu_.anisotropy;
    info.maxAnisotropy = std::min(8.f, gpu_.properties.limits.maxSamplerAnisotropy);
    VK_CHECK(vkCreateSampler(gpu_.device, &info, nullptr, &sampler));
}
} // namespace tatara
