#include "renderer.hpp"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace tatara {
namespace {
size_t countNonFiniteHalf4(const uint16_t* data, size_t count) {
    size_t bad = 0;
    for (size_t i = 0; i < count; ++i) {
        const uint16_t* p = data + i * 4;
        if (((p[0] & 0x7c00u) == 0x7c00u) || ((p[1] & 0x7c00u) == 0x7c00u) ||
            ((p[2] & 0x7c00u) == 0x7c00u) || ((p[3] & 0x7c00u) == 0x7c00u))
            ++bad;
    }
    return bad;
}
} // namespace

void Renderer::save(const std::string& path, bool quiet) {
    std::ofstream file(path, std::ios::binary);
    auto write = [](void* context, void* data, int length) {
        static_cast<std::ofstream*>(context)->write(static_cast<const char*>(data), length);
    };
    auto size = outputSize;
    int ok = stbi_write_png_to_func(write, &file, static_cast<int>(size.width), static_cast<int>(size.height),
                                     4, pixels.read(), static_cast<int>(size.width) * 4);
    file.close();
    if (!file || !ok) throw std::runtime_error("Cannot write PNG: " + path);

    const size_t badHdr = countNonFiniteHdr();
    const size_t badIndirect = countNonFiniteHalf4(static_cast<const uint16_t*>(indirectPixels.read()),
                                                   size_t(indirectExtent.width) * indirectExtent.height);
    if (!quiet || badHdr || badIndirect)
        std::cout << "Non-finite pixels: HDR " << badHdr << ", Indirect " << badIndirect << '\n';
    if (badHdr || badIndirect)
        throw std::runtime_error("Non-finite pixels in capture: HDR " + std::to_string(badHdr) +
                                 ", Indirect " + std::to_string(badIndirect));
}

size_t Renderer::countNonFiniteHdr() {
    if (!hdrPixels.handle || hdrExtent.width == 0u || hdrExtent.height == 0u) return 0u;
    return countNonFiniteHalf4(static_cast<const uint16_t*>(hdrPixels.read()),
                               size_t(hdrExtent.width) * hdrExtent.height);
}
} // namespace tatara
