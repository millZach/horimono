#include "renderer.hpp"
#include <fstream>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

namespace tatara {
void Renderer::save(const std::string& path) {
    std::ofstream file(path, std::ios::binary);
    auto write = [](void* context, void* data, int length) {
        static_cast<std::ofstream*>(context)->write(static_cast<const char*>(data), length);
    };
    auto size = graph->size();
    int ok = stbi_write_png_to_func(write, &file, static_cast<int>(size.width), static_cast<int>(size.height),
                                     4, pixels.read(), static_cast<int>(size.width) * 4);
    file.close();
    if (!file || !ok) throw std::runtime_error("Cannot write PNG: " + path);
}
} // namespace tatara
