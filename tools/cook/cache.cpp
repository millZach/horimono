#include "cook.hpp"
#include <xxhash.h>
#include <algorithm>
#include <cstring>
#include <iostream>

namespace cook {
namespace {
struct Writer {
    std::vector<uint8_t> bytes;

    void append(const void* data, size_t n) {
        const auto offset = bytes.size();
        bytes.resize(offset + n);
        if (n) std::memcpy(bytes.data() + offset, data, n);
    }
    template<class T> void scalar(const T& value) {
        static_assert(std::is_trivially_copyable_v<T>);
        append(&value, sizeof(T));
    }
    void length(size_t count) {
        require(count <= UINT32_MAX, "Cooked array is too large");
        scalar(static_cast<uint32_t>(count));
    }
    template<class Container> void array(const Container& values) {
        using T = typename Container::value_type;
        static_assert(std::is_trivially_copyable_v<T>);
        length(values.size());
        append(values.data(), sizeof(T) * values.size());
    }
    template<class T, class F> void list(std::vector<T>& values, F item) {
        length(values.size());
        for (auto& value : values) item(value);
    }
};

std::vector<uint8_t> read(const fs::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    require(file && file.tellg() > 0, "Missing or empty file " + path.filename().string());
    std::vector<uint8_t> bytes(static_cast<size_t>(file.tellg()));
    file.seekg(0);
    require(bool(file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))),
            "Cannot read " + path.filename().string());
    return bytes;
}
} // namespace

Key Cache::hash(Bytes input, uint32_t kind) const {
    const auto digest = XXH3_128bits_withSeed(input.data(), input.size(), (uint64_t{version} << 32) | kind);
    return {digest.high64, digest.low64};
}

void Cache::save(const fs::path& path, Bytes bytes) const {
    auto temporary = path;
    temporary += ".tmp";
    std::ofstream file(temporary, std::ios::binary);
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    file.close();
    require(bool(file), "Cannot write " + temporary.string());
    fs::rename(temporary, path);
}

Key Cache::asset(const fs::path& path, Model& data) {
    auto source = read(path);
    Key key = hash(source, 10);
    auto file = folder / (key.hex() + ".mesh");
    if (fs::exists(file)) {
        try {
            Reader input(file);
            model(input, data);
            input.finish();
            if (std::ranges::all_of(data.textures, [&](const TextureRef& ref) {
                auto blocks = folder / (ref.key.hex() + ".bc");
                return fs::exists(blocks) && fs::file_size(blocks) == textureBytes(ref.size);
            })) return key;
        } catch (const std::runtime_error&) {
            // An incomplete cache can be regenerated from the original GLB.
        }
    }
    data = importModel(source);
    Writer output;
    model(output, data);
    save(file, output.bytes);
    ++newModels;
    return key;
}

void saveScene(const Cache& cache, const std::string& name, Manifest& data) {
    Writer output;
    manifest(output, data);
    const auto path = cache.folder / (name + ".scene");
    if (fs::exists(path) && fs::file_size(path) == output.bytes.size() && read(path) == output.bytes) return;
    cache.save(path, output.bytes);
    std::cout << "Wrote " << path.string() << '\n';
}
} // namespace cook
