#include "cook.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <DirectXTex.h>
#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace cook {
namespace {
// glTF emissive textures are sRGB. Average the source texels in linear
// space even when the corresponding BC7 chain was already cached.
glm::vec3 meanColor(const uint8_t* pixels, size_t count) {
    static const auto linear = [] {
        std::array<double, 256> table{};
        for (size_t i = 0; i < table.size(); ++i) {
            double x = static_cast<double>(i) / 255.;
            table[i] = x <= .04045 ? x / 12.92 : std::pow((x + .055) / 1.055, 2.4);
        }
        return table;
    }();
    glm::dvec3 sum(0);
    for (size_t i = 0; i < count; ++i, pixels += 4)
        sum += glm::dvec3(linear[pixels[0]], linear[pixels[1]], linear[pixels[2]]);
    return glm::vec3(sum / static_cast<double>(count));
}

void normalizeMip(const DirectX::Image& image) {
    for (size_t y = 0; y < image.height; ++y) {
        auto pixel = image.pixels + y * image.rowPitch;
        for (size_t x = 0; x < image.width; ++x, pixel += 4) {
            glm::vec3 n = glm::vec3(pixel[0], pixel[1], pixel[2]) / 127.5f - 1.f;
            float len = glm::length(n);
            n = len > 1e-4f ? n / len : glm::vec3(0, 0, 1);
            for (int i = 0; i < 3; ++i)
                pixel[i] = static_cast<uint8_t>(std::clamp<long>(std::lround((n[i] + 1.f) * 127.5f), 0, 255));
        }
    }
}
} // namespace

TextureRef Cache::texture(Bytes png, TextureFormat format, glm::vec3* mean) {
    using namespace DirectX;
    require(png.size() > 24 && png.size() <= INT_MAX && png[24] == 8, "Texture must be an 8-bit PNG");
    int width{}, height{}, channels{};
    int length = static_cast<int>(png.size());
    require(stbi_info_from_memory(png.data(), length, &width, &height, &channels) != 0, "Invalid PNG texture");
    const auto side = static_cast<uint32_t>(width);
    require(width == height && std::has_single_bit(side), "Texture must be square and a power of two");
    require(side <= largest, "Texture exceeds largest_texture (" + std::to_string(largest) + ")");
    TextureRef ref{hash(png, static_cast<uint32_t>(format), textureVersion), format, side};
    std::lock_guard lock(textureLocks[ref.key.low % textureLocks.size()]);
    auto path = folder / (ref.key.hex() + ".bc");
    const bool cached = fs::exists(path) && fs::file_size(path) == textureBytes(side);
    if (cached && !mean) return ref;

    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load_from_memory(png.data(), length, &width, &height, &channels, 4), stbi_image_free);
    require(bool(pixels), "Cannot decode PNG texture");
    if (mean) *mean = meanColor(pixels.get(), side * side);
    if (cached) return ref;
    const bool color = format == TextureFormat::bc7Srgb;
    const bool normal = format == TextureFormat::bc5;
    const auto source = color ? DXGI_FORMAT_R8G8B8A8_UNORM_SRGB : DXGI_FORMAT_R8G8B8A8_UNORM;
    const auto target = color ? DXGI_FORMAT_BC7_UNORM_SRGB : normal ? DXGI_FORMAT_BC5_UNORM : DXGI_FORMAT_BC7_UNORM;
    Image base{side, side, source, side * 4u, side * side * 4u, pixels.get()};
    ScratchImage mips, compressed;
    // The sRGB source format makes the box filter average colour in linear light.
    // Use the same CPU implementation on Windows and Linux, without a WIC session.
    auto filter = static_cast<TEX_FILTER_FLAGS>(TEX_FILTER_BOX | TEX_FILTER_FORCE_NON_WIC);
    auto result = side == 1 ? mips.InitializeFromImage(base) : GenerateMipMaps(base, filter, 0, mips);
    require(SUCCEEDED(result), "Cannot generate mip chain");
    if (normal)
        for (size_t i = 1; i < mips.GetImageCount(); ++i) normalizeMip(mips.GetImages()[i]);
    auto flags = normal ? TEX_COMPRESS_DEFAULT : TEX_COMPRESS_BC7_QUICK;
    result = Compress(mips.GetImages(), mips.GetImageCount(), mips.GetMetadata(), target, flags,
                      TEX_THRESHOLD_DEFAULT, compressed);
    require(SUCCEEDED(result) && compressed.GetPixelsSize() == textureBytes(side),
            "Cannot compress full BC mip chain");
    save(path, {compressed.GetPixels(), compressed.GetPixelsSize()});
    ++newTextures;
    return ref;
}
} // namespace cook
