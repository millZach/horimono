#include <tatara/application.hpp>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) try {
    tatara::Options options{"Horimono"};
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--version") {
            std::cout << "Horimono " << PROJECT_VERSION << " / Tatara\n";
            return 0;
        }
        if (arg == "--validate") options.validate = true;
        else if (arg == "--dump-graph" && i + 1 < argc) options.dumpGraph = argv[++i];
        else if (arg == "--selftest" && i + 1 < argc && std::string_view(argv[++i]) == "window")
            options.testWindow = true;
        else throw std::runtime_error("Unknown argument: " + std::string(arg));
    }
    tatara::run(options);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Horimono: " << e.what() << '\n';
    return 1;
}
