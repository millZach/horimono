#include "rig.hpp"
#include "sim_cook.hpp"
#include <xxhash.h>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <map>
#include <optional>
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
    const auto excludedGlbs = simExcludedGlbs(path, name);
    // Scan directory entries once so all filename checks use the exact,
    // case-sensitive on-disk names on both Linux and Windows (L4).
    std::map<std::string, fs::path> glbEntries;
    for (const auto& entry : fs::directory_iterator(path)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".glb") continue;
        glbEntries.emplace(entry.path().filename().string(), entry.path());
    }

    std::vector<fs::path> parts;
    if (const auto skelIt = glbEntries.find("skeleton.glb"); skelIt != glbEntries.end()) {
        try {
            auto source = read(skelIt->second);
            skeleton = bindPose(*parseGlb(source)).skeleton;
        } catch (const std::exception& error) {
            throw std::runtime_error(skelIt->second.string() + ": " + error.what());
        }
    }
    // Mirror scene cooking: an assembled <character>.glb takes precedence over
    // partial exports left in the same folder, while keeping a groom's named
    // fallback_part beside it and silently excluding simulation inputs.
    const std::string assembledName = name + ".glb";
    const auto assembledIt = glbEntries.find(assembledName);
    const bool hasAssembled = assembledIt != glbEntries.end();
    if (hasAssembled) {
        require(!excludedGlbs.contains(assembledName),
                assembledIt->second.string() + ": Assembled character GLB cannot also be a simulation input");
        parts.push_back(assembledIt->second);
        std::string keptFallback;
        if (const auto fb = groomFallbackPart(path, name);
            fb && *fb != "skeleton.glb" && *fb != assembledName && !excludedGlbs.contains(*fb)) {
            if (const auto fbIt = glbEntries.find(*fb); fbIt != glbEntries.end()) {
                parts.push_back(fbIt->second);
                keptFallback = fbIt->first;
            }
        }
        for (const auto& [filename, entryPath] : glbEntries) {
            (void)entryPath;
            if (filename == "skeleton.glb" || filename == assembledName ||
                filename == keptFallback || excludedGlbs.contains(filename)) {
                continue;
            }
            std::cout << name << ": ignoring " << filename
                      << " because " << assembledName << " exists\n";
        }
    } else {
        for (const auto& [filename, entryPath] : glbEntries) {
            if (filename != "skeleton.glb" && !excludedGlbs.contains(filename)) {
                parts.push_back(entryPath);
            }
        }
    }
    if (parts.empty()) return;
    std::ranges::sort(parts);

    const fs::path rigPath = folder / (name + ".rig");
    const fs::path cookedGroomPath = folder / (name + ".groom");
    const fs::path cookedClothPath = folder / (name + ".cloth");
    const bool hadCookedGroom = fs::exists(cookedGroomPath);
    std::vector<Key> prevRigModels;
    if (fs::is_regular_file(rigPath)) {
        try {
            Reader prevIn(rigPath);
            RigFiles prevRig;
            rig(prevIn, prevRig);
            prevIn.finish();
            prevRigModels = std::move(prevRig.models);
        } catch (const std::runtime_error&) {
            // Older or truncated rigs will be replaced cleanly.
        }
    }

    const auto autoSplitPrefix = hasAssembled ? groomAutoSplitPrefix(path, name) : std::optional<std::string>{};
    std::vector<std::pair<fs::path, std::vector<uint8_t>>> pendingMeshes;
    auto deriveSplitKey = [&](const Key& baseKey, HairCardFilter filter, std::string_view hairPrefix) {
        // Hash the 16-byte source digest with the prefix instead of copying the whole GLB (L7).
        std::vector<uint8_t> keyInput;
        keyInput.reserve(sizeof(uint64_t) * 2 + 1 + hairPrefix.size());
        auto appendU64 = [&](uint64_t v) {
            const auto* bytes = reinterpret_cast<const uint8_t*>(&v);
            keyInput.insert(keyInput.end(), bytes, bytes + sizeof(v));
        };
        appendU64(baseKey.high);
        appendU64(baseKey.low);
        keyInput.push_back(0);
        keyInput.insert(keyInput.end(), hairPrefix.begin(), hairPrefix.end());
        const uint32_t baseKind = (filter == HairCardFilter::excludeCards) ? 20u : 30u;
        return hash(keyInput, baseKind + static_cast<uint32_t>(quality));
    };
    auto loadOrBuildModel = [&](Bytes source, std::string_view label, const Key& key,
                                HairCardFilter filter, std::string_view hairPrefix, Model& data) {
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
        data = importModel(source, label, filter, hairPrefix);
        Writer output;
        model(output, data);
        pendingMeshes.emplace_back(std::move(file), std::move(output.bytes));
        return key;
    };

    std::vector<CharacterPartInfo> partInfos;
    uint32_t nextMeshIndex = 0;
    auto pushPartInfo = [&](const fs::path& partPath, std::string filename, bool isAssembledPart,
                            std::string splitPrefix, Model& data) {
        require(!data.skeleton.empty(), "Expected a skinned character with a root joint");
        if (skeleton.empty()) skeleton = std::move(data.skeleton);
        else match(skeleton, data.skeleton);
        CharacterPartInfo info{};
        info.filename = std::move(filename);
        info.path = partPath;
        info.isAssembled = isAssembledPart;
        info.splitHairPrefix = std::move(splitPrefix);
        if (!data.solid.indices.empty()) info.solidMeshIndex = nextMeshIndex++;
        if (!data.masked.indices.empty()) info.maskedMeshIndex = nextMeshIndex++;
        if (!data.clear.indices.empty()) info.clearMeshIndex = nextMeshIndex++;
        info.solidVertexCount = static_cast<uint32_t>(data.solid.vertices.size());
        info.maskedVertexCount = static_cast<uint32_t>(data.masked.vertices.size());
        info.clearVertexCount = static_cast<uint32_t>(data.clear.vertices.size());
        auto collectMeshMaterials = [&](const Mesh& mesh) {
            std::set<uint32_t> used;
            for (const auto& v : mesh.vertices) used.insert(v.material);
            std::vector<std::string> mats;
            mats.reserve(used.size());
            for (uint32_t idx : used) {
                if (idx < data.names.size()) mats.push_back(data.names[idx]);
            }
            return mats;
        };
        info.solidMaterialNames = collectMeshMaterials(data.solid);
        info.maskedMaterialNames = collectMeshMaterials(data.masked);
        info.clearMaterialNames = collectMeshMaterials(data.clear);
        partInfos.push_back(std::move(info));
    };

    for (const auto& part : parts) {
        try {
            const std::string filename = part.filename().string();
            const bool isAssembledPart = hasAssembled && filename == assembledName;
            const auto source = read(part);
            const Key baseKey = hash(source, 10u + static_cast<uint32_t>(quality));
            if (isAssembledPart && autoSplitPrefix) {
                const auto counts = inspectHairCardMeshes(source, *autoSplitPrefix);
                require(counts.mixedMeshes == 0 || counts.cardsMeshes == 0,
                        "glTF mesh '" + counts.firstMixedMesh + "' mixes hair-card material '" +
                        counts.firstMixedCardMat + "' with non-hair-card material '" +
                        counts.firstMixedOtherMat + "' (prefix '" + *autoSplitPrefix + "' from " +
                        name + "-groom.json) while separate cards-only glTF mesh '" +
                        counts.firstCardsMesh + "' also exists; split hair cards out of '" +
                        counts.firstMixedMesh + "' into their own glTF mesh or check fallback_material_prefix");
                if (counts.mixedMeshes == 0 && counts.cardsMeshes > 0 && counts.otherMeshes > 0) {
                    Model mainData;
                    const Key mainKey = deriveSplitKey(baseKey, HairCardFilter::excludeCards, *autoSplitPrefix);
                    files.models.push_back(loadOrBuildModel(source, filename, mainKey,
                                                            HairCardFilter::excludeCards, *autoSplitPrefix, mainData));
                    pushPartInfo(part, filename, true, *autoSplitPrefix, mainData);

                    Model hairData;
                    const Key hairKey = deriveSplitKey(baseKey, HairCardFilter::onlyCards, *autoSplitPrefix);
                    files.models.push_back(loadOrBuildModel(source, filename, hairKey,
                                                            HairCardFilter::onlyCards, *autoSplitPrefix, hairData));
                    pushPartInfo(part, "the hair-card meshes of " + filename, false, {}, hairData);
                    continue;
                }
            }
            Model data;
            files.models.push_back(loadOrBuildModel(source, filename, baseKey, HairCardFilter::all, {}, data));
            pushPartInfo(part, filename, isAssembledPart, {}, data);
        } catch (const std::exception& error) {
            throw std::runtime_error(part.string() + ": " + error.what());
        }
    }

    const auto camerasFile = path / (name + ".cameras.json");
    if (fs::is_regular_file(camerasFile))
        files.cameras = loadRigCameras(camerasFile, skeleton);

    // Cook groom and cloth before saving any named output so a refusal leaves no half-new rig/groom/cloth (L5).
    const fs::path collidersPath = path / (name + ".colliders.json");
    const fs::path groomPath = path / (name + "-groom.json");
    const fs::path clothPath = path / (name + "-cloth.json");
    const fs::path defaultSimCloth = path / (name + "-cloth.glb");
    require(!glbEntries.contains(name + "-cloth.glb") || fs::is_regular_file(clothPath),
            defaultSimCloth.string() + ": Missing " + clothPath.filename().string() + " beside simulation cloth GLB");

    std::vector<BodyCapsule> colliders;
    if (fs::is_regular_file(collidersPath)) {
        colliders = loadCharacterColliders(collidersPath, skeleton);
    }
    std::optional<Writer> outGroom;
    if (fs::is_regular_file(groomPath)) {
        auto cookedGroom = cookGroom(groomPath, name, skeleton, partInfos, colliders);
        Writer w;
        groom(w, cookedGroom);
        outGroom = std::move(w);
    }
    std::optional<Writer> outCloth;
    if (fs::is_regular_file(clothPath)) {
        auto cookedCloth = cookCloth(clothPath, skeleton, partInfos, colliders);
        Writer w;
        cloth(w, cookedCloth);
        outCloth = std::move(w);
    }

    std::set<std::string> names;
    std::vector<std::pair<fs::path, Writer>> pendingClips;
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
            pendingClips.emplace_back(std::move(file), std::move(output));
        } catch (const std::exception& error) {
            throw std::runtime_error(pathToClip.string() + ": " + error.what());
        }
    }

    fs::create_directories(folder / name);
    for (auto& [file, meshBytes] : pendingMeshes) {
        save(file, meshBytes);
        ++newModels;
    }
    for (auto& [file, clipOut] : pendingClips) {
        save(file, clipOut.bytes);
        ++newClips;
    }
    Writer output;
    rig(output, files);
    const bool rigWillChange = !fs::exists(rigPath) ||
                               fs::file_size(rigPath) != output.bytes.size() ||
                               read(rigPath) != output.bytes;
    if (rigWillChange) {
        // Remove previous .groom/.cloth before updating the rig so a write failure
        // between saving the rig and saving the sim assets never leaves a stale
        // fallbackMeshIndex or cloth meshIndex beside the new rig (L1).
        if (fs::exists(cookedGroomPath)) {
            std::error_code ec;
            fs::remove(cookedGroomPath, ec);
            require(!ec, "Cannot remove old " + cookedGroomPath.string() + ": " + ec.message());
            if (!outGroom) std::cout << "Removed stale " << cookedGroomPath.string() << '\n';
        }
        if (fs::exists(cookedClothPath)) {
            std::error_code ec;
            fs::remove(cookedClothPath, ec);
            require(!ec, "Cannot remove old " + cookedClothPath.string() + ": " + ec.message());
            if (!outCloth) std::cout << "Removed stale " << cookedClothPath.string() << '\n';
        }
    }
    saveChanged(*this, rigPath, output);
    auto removeStaleBestEffort = [](const fs::path& stalePath) {
        std::error_code ec;
        const bool removed = fs::remove(stalePath, ec);
        if (ec) {
            std::cerr << "Warning: could not remove stale " << stalePath.string() << ": " << ec.message() << '\n';
        } else if (removed) {
            std::cout << "Removed stale " << stalePath.string() << '\n';
        }
    };
    if (outGroom) {
        saveChanged(*this, cookedGroomPath, *outGroom);
    } else if (fs::exists(cookedGroomPath)) {
        removeStaleBestEffort(cookedGroomPath);
    }
    if (outCloth) {
        saveChanged(*this, cookedClothPath, *outCloth);
    } else if (fs::exists(cookedClothPath)) {
        removeStaleBestEffort(cookedClothPath);
    }

    // Remove meshes from this character's previous rig that are no longer referenced
    // by any .rig or .scene manifest only when a groom was written or existed before
    // this cook (M2), so characters without a groom preserve meshes across quality/art switches.
    if (outGroom.has_value() || hadCookedGroom) {
        std::set<Key> orphanedModels;
        for (const Key& prevKey : prevRigModels) {
            if (std::ranges::find(files.models, prevKey) == files.models.end()) {
                orphanedModels.insert(prevKey);
            }
        }
        if (!orphanedModels.empty()) {
            std::set<Key> referenced(files.models.begin(), files.models.end());
            for (const auto& entry : fs::directory_iterator(folder)) {
                if (!entry.is_regular_file()) continue;
                const auto ext = entry.path().extension();
                try {
                    if (ext == ".rig") {
                        Reader r(entry.path());
                        RigFiles rf;
                        rig(r, rf);
                        r.finish();
                        referenced.insert(rf.models.begin(), rf.models.end());
                    } else if (ext == ".scene") {
                        Reader r(entry.path());
                        Manifest m;
                        manifest(r, m);
                        r.finish();
                        referenced.insert(m.assets.begin(), m.assets.end());
                    }
                } catch (const std::runtime_error&) {
                    // Ignore unreadable manifests while scanning references.
                }
            }
            for (const Key& staleKey : orphanedModels) {
                if (referenced.contains(staleKey)) continue;
                const fs::path staleMesh = folder / (staleKey.hex() + ".mesh");
                if (fs::exists(staleMesh)) removeStaleBestEffort(staleMesh);
            }
        }
    }

    std::cout << name << ": " << skeleton.size() << " joints, " << files.models.size() << " meshes, "
              << clips.size() << " clips";
    if (!files.cameras.empty()) std::cout << ", " << files.cameras.size() << " cameras";
    std::cout << '\n';
}
} // namespace cook
