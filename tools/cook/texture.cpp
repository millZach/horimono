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

void scaleMaskMipCoverage(DirectX::ScratchImage& mips, float alphaRef) {
    if (mips.GetImageCount() <= 1) return;
    auto bilinearCoverage = [&](const DirectX::Image& img, float scale) {
        const size_t w = img.width, h = img.height;
        const int maskX = static_cast<int>(w - 1), maskY = static_cast<int>(h - 1);
        auto at = [&](int x, int y) {
            const size_t sx = static_cast<size_t>(x & maskX);
            const size_t sy = static_cast<size_t>(y & maskY);
            return static_cast<float>(img.pixels[sy * img.rowPitch + sx * 4 + 3]) / 255.f;
        };
        uint64_t pass = 0;
        const int sub = w >= 256 ? 2 : 4;
        const float invSub = 1.f / static_cast<float>(sub);
        for (size_t y = 0; y < h; ++y) {
            for (size_t x = 0; x < w; ++x) {
                for (int sy = 0; sy < sub; ++sy) {
                    const float fy = static_cast<float>(y) + (static_cast<float>(sy) + 0.5f) * invSub - 0.5f;
                    const int y0 = static_cast<int>(std::floor(fy));
                    const float ty = fy - static_cast<float>(y0);
                    for (int sx = 0; sx < sub; ++sx) {
                        const float fx = static_cast<float>(x) + (static_cast<float>(sx) + 0.5f) * invSub - 0.5f;
                        const int x0 = static_cast<int>(std::floor(fx));
                        const float tx = fx - static_cast<float>(x0);
                        const float a00 = at(x0, y0), a10 = at(x0 + 1, y0);
                        const float a01 = at(x0, y0 + 1), a11 = at(x0 + 1, y0 + 1);
                        const float a = (a00 * (1.f - tx) + a10 * tx) * (1.f - ty) +
                                        (a01 * (1.f - tx) + a11 * tx) * ty;
                        if (std::min(1.f, a * scale) >= alphaRef) ++pass;
                    }
                }
            }
        }
        return static_cast<double>(pass) / static_cast<double>(w * h * sub * sub);
    };
    const double target = bilinearCoverage(mips.GetImages()[0], 1.f);
    if (target <= 0.0 || target >= 1.0) return;
    for (size_t level = 1; level < mips.GetImageCount(); ++level) {
        const auto& img = mips.GetImages()[level];
        // Binary-search per-level alpha scale so bilinear alpha-test coverage matches mip 0.
        float lo = 0.f, hi = 8.f;
        for (int iter = 0; iter < 12; ++iter) {
            const float mid = 0.5f * (lo + hi);
            if (bilinearCoverage(img, mid) < target) lo = mid;
            else hi = mid;
        }
        const float scale = 0.5f * (lo + hi);
        for (size_t y = 0; y < img.height; ++y) {
            auto pixel = img.pixels + y * img.rowPitch;
            for (size_t x = 0; x < img.width; ++x, pixel += 4) {
                const float a = std::clamp((static_cast<float>(pixel[3]) / 255.f) * scale, 0.f, 1.f);
                pixel[3] = static_cast<uint8_t>(std::lround(a * 255.f));
            }
        }
    }
}

void buildHairCoverageMips(DirectX::ScratchImage& mips, float alphaRef) {
    if (mips.GetImageCount() <= 1) return;
    const auto& img0 = mips.GetImages()[0];
    const size_t side = img0.width;
    auto sampleAlpha = [&](float u, float v) {
        const float fx = u - 0.5f, fy = v - 0.5f;
        const int x0 = static_cast<int>(std::floor(fx));
        const int y0 = static_cast<int>(std::floor(fy));
        const float tx = fx - static_cast<float>(x0);
        const float ty = fy - static_cast<float>(y0);
        const int mask = static_cast<int>(side - 1);
        auto at = [&](int x, int y) {
            const size_t sx = static_cast<size_t>(x & mask);
            const size_t sy = static_cast<size_t>(y & mask);
            return static_cast<float>(img0.pixels[sy * img0.rowPitch + sx * 4 + 3]) / 255.f;
        };
        const float a00 = at(x0, y0), a10 = at(x0 + 1, y0);
        const float a01 = at(x0, y0 + 1), a11 = at(x0 + 1, y0 + 1);
        return (a00 * (1.f - tx) + a10 * tx) * (1.f - ty) + (a01 * (1.f - tx) + a11 * tx) * ty;
    };
    // Preserve exact mip-0 alpha for close-ups; store filtered sub-texel coverage
    // of the thresholded shape on mip levels 1..N-1.
    std::vector<float> cov(side * side);
    for (size_t y = 0; y < side; ++y) {
        for (size_t x = 0; x < side; ++x) {
            int pass = 0;
            for (int sy = 0; sy < 4; ++sy) {
                for (int sx = 0; sx < 4; ++sx) {
                    const float u = static_cast<float>(x) + (static_cast<float>(sx) + 0.5f) * 0.25f;
                    const float v = static_cast<float>(y) + (static_cast<float>(sy) + 0.5f) * 0.25f;
                    if (sampleAlpha(u, v) >= alphaRef) ++pass;
                }
            }
            cov[y * side + x] = static_cast<float>(pass) / 16.f;
        }
    }
    size_t prevW = side;
    for (size_t level = 1; level < mips.GetImageCount(); ++level) {
        const auto& img = mips.GetImages()[level];
        const size_t w = img.width;
        std::vector<float> next(w * w);
        for (size_t y = 0; y < w; ++y) {
            auto pixel = img.pixels + y * img.rowPitch;
            for (size_t x = 0; x < w; ++x, pixel += 4) {
                const float c = 0.25f * (cov[(2 * y) * prevW + 2 * x] + cov[(2 * y) * prevW + 2 * x + 1] +
                                         cov[(2 * y + 1) * prevW + 2 * x] + cov[(2 * y + 1) * prevW + 2 * x + 1]);
                next[y * w + x] = c;
                pixel[3] = static_cast<uint8_t>(std::lround(std::clamp(c, 0.f, 1.f) * 255.f));
            }
        }
        cov = std::move(next);
        prevW = w;
    }
}
} // namespace

AlphaImage decodeAlpha(Bytes png) {
    require(png.size() > 24 && png.size() <= INT_MAX, "Invalid PNG texture");
    int width{}, height{}, channels{};
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load_from_memory(png.data(), static_cast<int>(png.size()), &width, &height, &channels, 4),
        stbi_image_free);
    require(bool(pixels) && width > 0 && height > 0, "Cannot decode PNG texture");
    AlphaImage out{static_cast<uint32_t>(width), static_cast<uint32_t>(height),
                   std::vector<uint8_t>(static_cast<size_t>(width) * static_cast<size_t>(height))};
    const size_t n = out.alpha.size();
    for (size_t i = 0; i < n; ++i) out.alpha[i] = pixels.get()[i * 4 + 3];
    return out;
}

TextureRef Cache::texture(Bytes png, TextureFormat format, glm::vec3* mean, MipPolicy mipPolicy, float alphaRef) {
    using namespace DirectX;
    require(png.size() > 24 && png.size() <= INT_MAX && png[24] == 8, "Texture must be an 8-bit PNG");
    int width{}, height{}, channels{};
    int length = static_cast<int>(png.size());
    require(stbi_info_from_memory(png.data(), length, &width, &height, &channels) != 0, "Invalid PNG texture");
    const auto side = static_cast<uint32_t>(width);
    require(width == height && std::has_single_bit(side), "Texture must be square and a power of two");
    require(side <= largest, "Texture exceeds largest_texture (" + std::to_string(largest) + ")");
    uint32_t keyKind = static_cast<uint32_t>(format);
    const float clampedRef = std::clamp(alphaRef, 0.01f, 0.99f);
    if (mipPolicy != MipPolicy::standard) {
        const auto refByte = static_cast<uint32_t>(std::clamp<long>(std::lround(clampedRef * 255.f), 1, 254));
        keyKind |= (static_cast<uint32_t>(mipPolicy) << 8) | (refByte << 16);
    }
    if (format != TextureFormat::bc5 && quality != TextureQuality::quick)
        keyKind |= (static_cast<uint32_t>(quality) << 24);
    TextureRef ref{hash(png, keyKind, textureVersion), format, side};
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
    if (color && mipPolicy == MipPolicy::maskCoverage && mips.GetImageCount() > 1) {
        scaleMaskMipCoverage(mips, clampedRef);
    } else if (color && mipPolicy == MipPolicy::hairCoverage && mips.GetImageCount() > 1) {
        buildHairCoverageMips(mips, clampedRef);
    }
    TEX_COMPRESS_FLAGS flags = TEX_COMPRESS_DEFAULT;
    if (!normal) {
        if (quality == TextureQuality::quick) flags = TEX_COMPRESS_BC7_QUICK;
        else if (quality == TextureQuality::thorough) flags = TEX_COMPRESS_BC7_USE_3SUBSETS;
    }
    result = Compress(mips.GetImages(), mips.GetImageCount(), mips.GetMetadata(), target, flags,
                      TEX_THRESHOLD_DEFAULT, compressed);
    require(SUCCEEDED(result) && compressed.GetPixelsSize() == textureBytes(side),
            "Cannot compress full BC mip chain");
    save(path, {compressed.GetPixels(), compressed.GetPixelsSize()});
    ++newTextures;
    return ref;
}
} // namespace cook
