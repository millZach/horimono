#pragma once
#include <tatara/scene.hpp>
#include <string>

namespace yard {
tatara::Scene create(const std::string& camera);
void lightYard(tatara::Scene& scene);
} // namespace yard
