#include "cook.hpp"
#include <glm/gtc/matrix_transform.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <thread>

namespace cook {
namespace {
using Json = nlohmann::json;

Json document(const fs::path& file) {
    std::ifstream input(file);
    require(bool(input), "Missing " + file.filename().string());
    return Json::parse(input);
}

glm::vec3 vector3(const Json& v) {
    require(v.is_array() && v.size() == 3, "Expected a three-component vector");
    glm::vec3 r{v.at(0).get<float>(), v.at(1).get<float>(), v.at(2).get<float>()};
    require(std::isfinite(r.x) && std::isfinite(r.y) && std::isfinite(r.z), "Expected a finite three-component vector");
    return r;
}

glm::vec3 color(const Json& value) {
    auto c = vector3(value);
    require(glm::all(glm::greaterThanEqual(c, glm::vec3(0))) && std::isfinite(glm::dot(c, c)),
            "Expected a non-negative light color");
    return c;
}

glm::quat rotation(const Json& q) {
    require(q.is_array() && q.size() == 4, "Expected an xyzw quaternion");
    glm::quat value{q.at(3).get<float>(), q.at(0).get<float>(), q.at(1).get<float>(), q.at(2).get<float>()};
    require(std::abs(glm::length(value) - 1) < .01f, "Expected a unit quaternion");
    return glm::normalize(value);
}

Pose pose(const Json& p) {
    return {p.at("name").get<std::string>(), vector3(p.at("position")), rotation(p.at("rotation"))};
}
} // namespace

std::vector<RigCamera> loadRigCameras(const fs::path& file, const Skeleton& skeleton) {
    try {
        auto source = document(file);
        require(source.is_object(), "Expected a JSON object");
        std::map<std::string, size_t> jointIndex;
        for (size_t i = 0; i < skeleton.size(); ++i) jointIndex.emplace(skeleton[i].name, i);

        std::map<std::string, LocalPose> poses;
        if (source.contains("poses")) {
            const auto& table = source.at("poses");
            require(table.is_object(), "Expected poses to be an object");
            for (const auto& [poseName, joints] : table.items()) {
                require(!poseName.empty() && joints.is_object(), "Invalid pose " + poseName);
                LocalPose local;
                local.reserve(skeleton.size());
                for (const auto& joint : skeleton) local.push_back(joint.rest);
                for (const auto& [jointName, tr] : joints.items()) {
                    auto it = jointIndex.find(jointName);
                    require(it != jointIndex.end(), "Unknown pose joint " + jointName);
                    require(tr.is_object(), "Expected transform object for joint " + jointName);
                    auto& dst = local[it->second];
                    for (const auto& [field, val] : tr.items()) {
                        if (field == "translation") {
                            dst.translation = vector3(val);
                        } else if (field == "rotation") {
                            dst.rotation = rotation(val);
                        } else if (field == "scale") {
                            dst.scale = vector3(val);
                            require(dst.scale.x > 1e-6f && dst.scale.y > 1e-6f && dst.scale.z > 1e-6f,
                                    "Invalid joint scale for " + jointName);
                        } else {
                            require(false, "Unknown pose field " + field + " on joint " + jointName);
                        }
                    }
                }
                poses.emplace(poseName, std::move(local));
            }
        }

        const auto& list = source.at("cameras");
        require(list.is_array(), "Expected cameras array");
        std::vector<RigCamera> result;
        std::set<std::string> seen;
        for (const auto& item : list) {
            require(item.is_object(), "Expected camera object");
            for (const auto& [field, _] : item.items()) {
                require(field == "name" || field == "position" || field == "rotation" ||
                        field == "vertical_fov_degrees" || field == "pose" || field == "hour" ||
                        field == "light_azimuth_degrees" || field == "exposure_stops",
                        "Unknown camera field " + field);
            }
            RigCamera cam;
            cam.view.pose = pose(item);
            require(!cam.view.pose.name.empty(), "Empty camera name");
            require(seen.insert(cam.view.pose.name).second, "Duplicate camera name " + cam.view.pose.name);
            cam.view.verticalFov = item.at("vertical_fov_degrees").get<float>();
            require(std::isfinite(cam.view.verticalFov) && cam.view.verticalFov > 0 && cam.view.verticalFov < 180,
                    "Invalid camera field of view");
            if (item.contains("pose") && !item.at("pose").is_null()) {
                auto poseName = item.at("pose").get<std::string>();
                auto found = poses.find(poseName);
                require(found != poses.end(), "Unknown pose " + poseName + " on camera " + cam.view.pose.name);
                cam.pose = found->second;
            }
            if (item.contains("hour") && !item.at("hour").is_null()) {
                cam.hour = item.at("hour").get<float>();
                require(std::isfinite(cam.hour) && cam.hour >= 0 && cam.hour <= 24,
                        "Invalid camera hour on " + cam.view.pose.name);
            }
            if (item.contains("light_azimuth_degrees") && !item.at("light_azimuth_degrees").is_null()) {
                float deg = item.at("light_azimuth_degrees").get<float>();
                require(std::isfinite(deg) && deg >= -180.f && deg <= 180.f,
                        "Invalid light_azimuth_degrees on " + cam.view.pose.name);
                cam.alignLight = true;
                cam.lightAzimuth = glm::radians(deg);
            }
            if (item.contains("exposure_stops") && !item.at("exposure_stops").is_null()) {
                require(item.at("exposure_stops").is_number(),
                        "Invalid exposure_stops on " + cam.view.pose.name);
                float stops = item.at("exposure_stops").get<float>();
                require(std::isfinite(std::exp2(stops)) && std::exp2(stops) > 0,
                        "Invalid exposure_stops on " + cam.view.pose.name);
                cam.hasExposure = true;
                cam.exposureStops = stops;
            }
            result.push_back(std::move(cam));
        }
        return result;
    } catch (const std::exception& error) {
        throw std::runtime_error(file.string() + ": " + error.what());
    }
}

namespace {

struct Asset {
    std::string id;
    fs::path file;
    Key key;
    uint32_t triangles{};
    std::vector<TextureRef> textures;
    std::exception_ptr error;
};

// Each worker owns one GLB and its mip chains at a time. Keep just the
// manifest and budget data, so memory scales with jobs, not scene size.
void buildAssets(Cache& cache, std::vector<Asset>& assets) {
    std::atomic<size_t> next{};
    auto worker = [&] {
        for (;;) {
            size_t i = next++;
            if (i >= assets.size()) return;
            auto& item = assets[i];
            try {
                Model model;
                item.key = cache.asset(item.file, model);
                item.triangles = model.triangles();
                item.textures = std::move(model.textures);
            } catch (...) {
                item.error = std::current_exception();
            }
        }
    };
    std::vector<std::jthread> threads;
    for (size_t i = 1; i < std::min(cache.jobs, assets.size()); ++i) threads.emplace_back(worker);
    worker();
}
} // namespace

void Cache::scene(const fs::path& path) {
    const auto name = path.stem().stem().string();
    auto source = document(path);
    require(source.at("name") == name, "Scene name must match file name");
    auto budget = document(path.parent_path() / (name + ".budget.json"));
    const auto triangleLimit = budget.at("triangles").get<int64_t>();
    const auto textureLimit = budget.at("texture_megabytes").get<double>() * 1048576.;
    const auto limit = budget.at("largest_texture").get<int>();
    require(triangleLimit >= 0 && textureLimit >= 0 && limit > 0 && limit <= 4096, "Invalid scene budget");
    largest = static_cast<uint32_t>(limit);

    Manifest data;
    require(source.contains("markers"), "Missing player-start marker");
    for (const auto& marker : source.at("markers")) data.markers.push_back(pose(marker));
    require(std::ranges::find(data.markers, "player-start", &Pose::name) != data.markers.end(),
            "Missing player-start marker");
    for (const auto& camera : source.at("cameras")) {
        auto fov = camera.at("vertical_fov_degrees").get<float>();
        require(fov > 0 && fov < 180, "Invalid camera field of view");
        data.cameras.push_back({pose(camera), fov});
    }
    auto& sun = source.at("sun");
    data.sun = {sun.at("hour").get<float>(), vector3(sun.at("direction_to_sun"))};
    const float length = glm::length(data.sun.direction);
    require(data.sun.hour >= 0 && data.sun.hour <= 24 && length > 0 && std::isfinite(length),
            "Invalid sun hour or direction");
    if (sun.contains("color")) data.sun.color = color(sun.at("color"));
    if (sun.contains("strength")) {
        data.sun.strength = sun.at("strength").get<float>();
        require(std::isfinite(data.sun.strength) && data.sun.strength >= 0, "Invalid sun strength");
    }
    if (sun.contains("angle_degrees")) {
        data.sun.angleDegrees = sun.at("angle_degrees").get<float>();
        require(data.sun.angleDegrees >= 0 && data.sun.angleDegrees < 180, "Invalid sun angle_degrees");
    }
    auto validExposureStops = [](float stops) {
        const float gain = std::exp2(stops);
        return std::isfinite(stops) && std::isfinite(gain) && gain > 0.f;
    };
    data.exposureStops = source.value("exposure_stops", data.exposureStops);
    require(validExposureStops(data.exposureStops), "Invalid exposure_stops");
    if (source.contains("eye_adaptation")) {
        require(source.at("eye_adaptation").is_boolean(), "Invalid eye_adaptation, expected boolean");
        data.eyeAdaptation = source.at("eye_adaptation").get<bool>();
    }
    if (source.contains("eye_anchor_log2")) {
        require(source.at("eye_anchor_log2").is_number(), "Invalid eye_anchor_log2");
        data.eyeAnchorLog2 = source.at("eye_anchor_log2").get<float>();
        require(validExposureStops(data.eyeAnchorLog2), "Invalid eye_anchor_log2");
        data.hasEyeAnchor = true;
    }
    if (source.contains("exposure_range_stops")) {
        const auto& range = source.at("exposure_range_stops");
        require(range.is_array() && range.size() == 2 && range.at(0).is_number() && range.at(1).is_number(),
                "Invalid exposure_range_stops, expected [min, max]");
        const float lo = range.at(0).get<float>(), hi = range.at(1).get<float>();
        require(std::isfinite(lo) && std::isfinite(hi) && lo <= hi,
                "Invalid exposure_range_stops, expected finite min <= max");
        data.exposureRangeStops = {lo, hi};
    }
    require(validExposureStops(data.exposureStops + data.exposureRangeStops.x) &&
            validExposureStops(data.exposureStops + data.exposureRangeStops.y),
            "Invalid exposure_range_stops, combined exposure must stay finite and positive");
    if (source.contains("air")) {
        const auto& air = source.at("air");
        data.air.color = color(air.at("color"));
        const auto& stops = air.at("stops");
        require(stops.is_array() && !stops.empty(), "Missing air stops");
        for (const auto& stop : stops) {
            require(stop.is_array() && stop.size() == 2, "Expected air stop [distance, fraction]");
            float distance = stop.at(0).get<float>(), amount = stop.at(1).get<float>();
            require(std::isfinite(distance) && distance >= 0 && amount >= 0 && amount <= 1 &&
                    (data.air.stops.empty() || distance > data.air.stops.back().x),
                    "Invalid air stop, expected increasing metres and fraction in [0, 1]");
            data.air.stops.emplace_back(distance, amount);
        }
    }

    std::vector<Asset> assets;
    const auto root = fs::weakly_canonical(path.parent_path());
    for (const auto& [id, filename] : source.at("assets").items()) {
        auto input = fs::path(filename.get<std::string>());
        require(!input.has_root_path() && input.extension() == ".glb" &&
                std::ranges::find(input, "..") == input.end(), id + " must name a local GLB");
        auto relative = fs::weakly_canonical(root / input).lexically_relative(root);
        require(!relative.empty() && *relative.begin() != "..", id + " model leaves the export folder");
        auto& item = assets.emplace_back();
        item.id = id;
        item.file = root / input;
    }
    buildAssets(*this, assets);

    // Reduce in source order for deterministic indices, errors and budgets,
    // including cache hits and textures shared between concurrent imports.
    std::map<std::string, uint32_t> indices;
    std::set<Key> textures;
    size_t textureTotal = 0;
    for (const auto& item : assets) {
        try {
            if (item.error) std::rethrow_exception(item.error);
            require(item.triangles <= triangleLimit, "Asset exceeds triangle budget");
            for (auto& ref : item.textures) {
                require(ref.size <= largest, "Texture exceeds largest_texture (" + std::to_string(largest) + ")");
                if (textures.insert(ref.key).second) textureTotal += textureBytes(ref.size);
            }
            require(static_cast<double>(textureTotal) <= textureLimit,
                    "Cooked textures exceed texture_megabytes budget including mip chains");
            indices.emplace(item.id, static_cast<uint32_t>(data.assets.size()));
            data.assets.push_back(item.key);
        } catch (const std::exception& error) {
            throw std::runtime_error(item.id + " (" + item.file.filename().string() + "): " + error.what());
        }
    }
    int64_t total = 0;
    for (const auto& p : source.at("placements")) {
        auto id = p.at("asset").get<std::string>();
        require(indices.contains(id), "Unknown placement asset " + id);
        const auto index = indices.at(id);
        total += assets[index].triangles;
        require(total <= triangleLimit, id + " placement exceeds scene triangle budget");
        auto scale = vector3(p.at("scale"));
        require(scale.x && scale.y && scale.z && std::isfinite(scale.x * scale.y * scale.z) &&
                std::abs(scale.x * scale.y * scale.z) > 1e-12f, id + " has zero placement scale");
        const auto matrix = glm::translate(glm::mat4(1), vector3(p.at("position"))) *
                            glm::mat4_cast(rotation(p.at("rotation")));
        data.placements.push_back({index, glm::scale(matrix, scale)});
    }
    require(!data.placements.empty(), "Missing placements");
    saveScene(*this, name, data);
    std::cout << name << ": " << data.placements.size() << " placements, " << total << " triangles, "
              << textures.size() << " textures (" << textureTotal << " bytes including mips)\n";
}
namespace {
std::vector<fs::path> directories(const fs::path& folder) {
    std::vector<fs::path> result;
    if (fs::is_directory(folder)) {
        for (const auto& entry : fs::directory_iterator(folder))
            if (entry.is_directory()) result.push_back(entry.path());
        std::ranges::sort(result);
    }
    return result;
}
} // namespace

void Cache::folderTree(const fs::path& path) {
    std::vector<fs::path> scenes;
    auto findScenes = [&](const fs::path& dir) {
        // A place can also contain partial scene files for the artists'
        // individual groups. Only the assembled place is a playable scene.
        const auto assembled = dir / (dir.parent_path().filename().string() + ".scene.json");
        if (dir.filename() == "export" && fs::is_regular_file(assembled)) {
            scenes.push_back(assembled);
            return;
        }
        for (const auto& entry : fs::directory_iterator(dir))
            if (entry.is_regular_file() && entry.path().filename().string().ends_with(".scene.json"))
                scenes.push_back(entry.path());
    };
    findScenes(path);
    for (const auto& region : directories(path / "world"))
        for (const auto& place : directories(region))
            if (fs::is_directory(place / "export")) findScenes(place / "export");
    std::ranges::sort(scenes);
    std::set<std::string> seen;
    for (const auto& file : scenes) {
        try {
            require(seen.insert(file.filename().string()).second, "Duplicate scene name");
            scene(file);
        } catch (const std::exception& error) {
            throw std::runtime_error(file.string() + ": " + error.what());
        }
    }

    auto characters = directories(path / "characters");
    std::erase_if(characters, [](const auto& dir) { return !fs::is_directory(dir / "export"); });
    for (const auto& dir : characters) {
        std::vector<fs::path> clips;
        for (const auto& source : directories(path / "anim")) {
            if (characters.size() > 1 && source.filename() != dir.filename()) continue;
            for (const auto& entry : fs::directory_iterator(source))
                if (entry.is_regular_file() && entry.path().extension() == ".glb") clips.push_back(entry.path());
        }
        std::ranges::sort(clips);
        character(dir / "export", clips);
    }
    require(!scenes.empty() || !characters.empty(), "No .scene.json or character exports in " + path.string());
}
} // namespace cook

int main(int argc, char** argv) try {
    namespace fs = std::filesystem;
    size_t jobs = 4;
    cook::TextureQuality quality = cook::TextureQuality::quick;
    std::vector<fs::path> paths;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--quick") {
            quality = cook::TextureQuality::quick;
            continue;
        }
        if (arg == "--high") {
            quality = cook::TextureQuality::standard;
            continue;
        }
        if (arg == "--thorough") {
            quality = cook::TextureQuality::thorough;
            continue;
        }
        if (arg != "--jobs") {
            paths.emplace_back(argv[i]);
            continue;
        }
        cook::require(++i < argc, "--jobs needs a positive integer");
        const std::string_view value(argv[i]);
        const auto end = value.data() + value.size();
        auto [ptr, error] = std::from_chars(value.data(), end, jobs);
        cook::require(error == std::errc{} && ptr == end && jobs > 0, "--jobs needs a positive integer");
    }
    if (paths.size() != 2) {
        std::cerr << "Usage: tatara-cook [--jobs N] [--quick|--high|--thorough] <art-root-or-export-folder> <cooked-folder>\n";
        return 2;
    }
    cook::Cache cache{paths[1]};
    cache.jobs = jobs;
    cache.quality = quality;
    fs::create_directories(cache.folder);
    cache.folderTree(paths[0]);
    std::cout << "Built " << cache.newModels << " meshes, " << cache.newTextures << " textures, "
              << cache.newClips << " clips\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "tatara-cook: " << error.what() << '\n';
    return 1;
}
