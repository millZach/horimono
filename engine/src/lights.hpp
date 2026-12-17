#pragma once
#include <tatara/scene.hpp>
#include <array>

namespace tatara {
class LightPicker {
public:
    static constexpr size_t capacity = 12;
    struct Selected : Light { uint32_t instance = UINT32_MAX; };
    std::span<const Selected> select(const Scene& scene, const Camera& camera, float aspect, float day, float dt);

private:
    struct Source {
        Selected light{};
        float score{}, level{};
        bool wanted{};
    };
    std::vector<Source> pool;
    std::vector<size_t> order;
    std::array<Selected, capacity> output{};
    bool started{};
};
} // namespace tatara
