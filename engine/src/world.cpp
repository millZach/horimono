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
    textures.create({size, size}, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, layers, levels);
    Buffer staging;
    auto bytes = scene.texturePixels.size() * sizeof(uint32_t);
    staging.create(gpu_, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, Memory::upload);
    staging.write(scene.texturePixels.data(), bytes);
    auto cmd = gpu_.begin();
    auto transition = [&](uint32_t first, uint32_t count, VkImageLayout from, VkImageLayout to) {
        auto barrier = vkInfo<VkImageMemoryBarrier2>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2);
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = textures.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, first, count, 0, layers};
        barrier.oldLayout = from;
        barrier.newLayout = to;
        if (from != VK_IMAGE_LAYOUT_UNDEFINED) {
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        }
        if (to == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        } else {
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        }
        auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
        dep.imageMemoryBarrierCount = 1;
        dep.pImageMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
    };
    transition(0, levels, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
    copy.imageExtent = {size, size, 1};
    vkCmdCopyBufferToImage(cmd, staging.handle, textures.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    for (uint32_t i = 0; i < levels; ++i) {
        transition(i, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        if (i + 1 == levels) break;
        auto width = static_cast<int32_t>(size >> i);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i, 0, layers};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i + 1, 0, layers};
        blit.srcOffsets[1] = {width, width, 1};
        blit.dstOffsets[1] = {width / 2, width / 2, 1};
        vkCmdBlitImage(cmd, textures.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, textures.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
    }
    transition(0, levels, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    gpu_.finish();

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
