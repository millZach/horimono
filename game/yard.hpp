#pragma once
#include <tatara/application.hpp>
#include <string>

namespace yard {
tatara::Scene open(tatara::Options& options, std::filesystem::path art, std::string name, bool timeSet);
tatara::Scene create(const std::string& camera);
void lightYard(tatara::Scene& scene);
} // namespace yard
