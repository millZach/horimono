#include "rig.hpp"
#include <xxhash.h>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <set>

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

Key Cache::hash(Bytes input, uint32_t kind, uint32_t revision) const {
    const auto digest = XXH3_128bits_withSeed(input.data(), input.size(), (uint64_t{revision} << 32) | kind);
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
    Key key = hash(source, 10u + static_cast<uint32_t>(quality));
    std::lock_guard lock(modelLocks[key.low % modelLocks.size()]);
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
    data = importModel(source, path.filename().string());
    Writer output;
    model(output, data);
    save(file, output.bytes);
    ++newModels;
    return key;
}

static void saveChanged(const Cache& cache, const fs::path& path, const Writer& output) {
    if (fs::exists(path) && fs::file_size(path) == output.bytes.size() && read(path) == output.bytes) return;
    cache.save(path, output.bytes);
    std::cout << "Wrote " << path.string() << '\n';
}

void saveScene(const Cache& cache, const std::string& name, Manifest& data) {
    Writer output;
    manifest(output, data);
    saveChanged(cache, cache.folder / (name + ".scene"), output);
}

void Cache::character(const fs::path& path, const std::vector<fs::path>& clips) {
    const auto name = path.parent_path().filename().string();
    RigFiles files;
    Skeleton skeleton;
    largest = 4096;
    std::vector<fs::path> parts;
    const auto skeletonFile = path / "skeleton.glb";
    if (fs::is_regular_file(skeletonFile)) {
        try {
            auto source = read(skeletonFile);
            skeleton = bindPose(*parseGlb(source)).skeleton;
        } catch (const std::exception& error) {
            throw std::runtime_error(skeletonFile.string() + ": " + error.what());
        }
    }
    // Mirror scene cooking: an assembled <character>.glb takes precedence over
    // partial exports (such as a stage-1 base body) left in the same folder.
    const auto assembled = path / (name + ".glb");
    if (fs::is_regular_file(assembled)) {
        parts.push_back(assembled);
        std::vector<fs::path> ignored;
        for (const auto& entry : fs::directory_iterator(path)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".glb") continue;
            auto file = entry.path().filename();
            if (file != "skeleton.glb" && file != assembled.filename()) ignored.push_back(entry.path());
        }
        std::ranges::sort(ignored);
        for (const auto& extra : ignored)
            std::cout << name << ": ignoring " << extra.filename().string()
                      << " because " << assembled.filename().string() << " exists\n";
    } else {
        for (const auto& entry : fs::directory_iterator(path)) {
            if (!entry.is_regular_file() || entry.path().extension() != ".glb") continue;
            if (entry.path().filename() != "skeleton.glb") parts.push_back(entry.path());
        }
    }
    if (parts.empty()) return;
    std::ranges::sort(parts);
    for (const auto& part : parts) {
        try {
            Model data;
            files.models.push_back(asset(part, data));
            require(!data.skeleton.empty(), "Expected a skinned character with a root joint");
            if (skeleton.empty()) skeleton = std::move(data.skeleton);
            else match(skeleton, data.skeleton);
        } catch (const std::exception& error) {
            throw std::runtime_error(part.string() + ": " + error.what());
        }
    }

    const auto camerasFile = path / (name + ".cameras.json");
    if (fs::is_regular_file(camerasFile))
        files.cameras = loadRigCameras(camerasFile, skeleton);

    std::set<std::string> names;
    fs::create_directories(folder / name);
    for (const auto& pathToClip : clips) {
        try {
            auto id = pathToClip.stem().string();
            require(names.insert(id).second, "Duplicate clip name " + id);
            files.clips.push_back(id);
            auto source = read(pathToClip);
            auto key = hash(source, 11);
            // A changed bind pose must also invalidate unkeyed joints.
            key.high ^= files.models.front().high;
            key.low ^= files.models.front().low;
            auto file = folder / name / (id + ".clip");
            if (fs::exists(file)) {
                try {
                    Reader input(file);
                    Key previous;
                    Clip cached;
                    clip(input, previous, cached);
                    input.finish();
                    if (previous == key) continue;
                } catch (const std::runtime_error&) {
                    // A truncated clip is recoverable from source.
                }
            }
            auto data = importClip(source, skeleton);
            Writer output;
            clip(output, key, data);
            save(file, output.bytes);
            ++newClips;
        } catch (const std::exception& error) {
            throw std::runtime_error(pathToClip.string() + ": " + error.what());
        }
    }
    Writer output;
    rig(output, files);
    saveChanged(*this, folder / (name + ".rig"), output);
    std::cout << name << ": " << skeleton.size() << " joints, " << parts.size() << " meshes, "
              << clips.size() << " clips";
    if (!files.cameras.empty()) std::cout << ", " << files.cameras.size() << " cameras";
    std::cout << '\n';
}
} // namespace cook
