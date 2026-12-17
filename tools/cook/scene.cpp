#include "cook.hpp"
#include <glm/gtc/matrix_transform.hpp>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <set>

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
    return {v.at(0).get<float>(), v.at(1).get<float>(), v.at(2).get<float>()};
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
    require(data.sun.hour >= 0 && data.sun.hour <= 24 && glm::length(data.sun.direction) > 0,
            "Invalid sun hour or direction");

    // Apply budgets even on cache hits. Count textures once by content and
    // triangles once for every placement, including repeated models.
    std::map<std::string, uint32_t> indices;
    std::vector<uint32_t> triangles;
    std::set<Key> textures;
    size_t textureTotal = 0;
    for (const auto& [id, filename] : source.at("assets").items()) {
        auto input = fs::path(filename.get<std::string>());
        require(input == input.filename() && input.extension() == ".glb", id + " must name a local GLB");
        try {
            Model model;
            auto key = asset(path.parent_path() / input, model);
            require(model.triangles() <= triangleLimit, "Asset exceeds triangle budget");
            for (auto& ref : model.textures) {
                require(ref.size <= largest, "Texture exceeds largest_texture (" + std::to_string(largest) + ")");
                if (textures.insert(ref.key).second) textureTotal += textureBytes(ref.size);
            }
            require(static_cast<double>(textureTotal) <= textureLimit,
                    "Cooked textures exceed texture_megabytes budget including mip chains");
            indices.emplace(id, static_cast<uint32_t>(data.assets.size()));
            triangles.push_back(model.triangles());
            data.assets.push_back(key);
        } catch (const std::exception& error) {
            throw std::runtime_error(id + " (" + input.string() + "): " + error.what());
        }
    }
    int64_t total = 0;
    for (const auto& p : source.at("placements")) {
        auto id = p.at("asset").get<std::string>();
        require(indices.contains(id), "Unknown placement asset " + id);
        const auto index = indices.at(id);
        total += triangles[index];
        require(total <= triangleLimit, id + " placement exceeds scene triangle budget");
        auto scale = vector3(p.at("scale"));
        require(scale.x && scale.y && scale.z, id + " has zero placement scale");
        const auto matrix = glm::translate(glm::mat4(1), vector3(p.at("position"))) *
                            glm::mat4_cast(rotation(p.at("rotation")));
        data.placements.push_back({index, glm::scale(matrix, scale)});
    }
    require(!data.placements.empty(), "Missing placements");
    saveScene(*this, name, data);
    std::cout << name << ": " << data.placements.size() << " placements, " << total << " triangles, "
              << textures.size() << " textures (" << textureTotal << " bytes including mips)\n";
}
} // namespace cook

int main(int argc, char** argv) try {
    namespace fs = std::filesystem;
    if (argc != 3) {
        std::cerr << "Usage: tatara-cook <export-folder> <cooked-folder>\n";
        return 2;
    }
    cook::Cache cache{fs::path(argv[2])};
    std::vector<fs::path> scenes;
    for (const auto& entry : fs::directory_iterator(argv[1]))
        if (entry.is_regular_file() && entry.path().filename().string().ends_with(".scene.json"))
            scenes.push_back(entry.path());
    cook::require(!scenes.empty(), "No .scene.json in " + std::string(argv[1]));
    fs::create_directories(cache.folder);
    std::ranges::sort(scenes);
    for (auto& path : scenes) {
        try {
            cache.scene(path);
        } catch (const std::exception& error) {
            throw std::runtime_error(path.filename().string() + ": " + error.what());
        }
    }
    std::cout << "Built " << cache.newModels << " meshes, " << cache.newTextures << " textures\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "tatara-cook: " << error.what() << '\n';
    return 1;
}
