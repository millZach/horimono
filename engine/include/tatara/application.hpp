#pragma once
#include <string>

namespace tatara {
struct Options {
    std::string title;
    bool validate = false;
    bool testWindow = false;
    std::string dumpGraph{};
};
void run(const Options& options);
} // namespace tatara
