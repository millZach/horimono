#pragma once
#include <string>

namespace tatara {
struct Options {
    std::string title;
    bool validate = false;
    bool testWindow = false;
};
void run(const Options& options);
} // namespace tatara
