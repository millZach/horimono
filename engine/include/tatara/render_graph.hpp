#pragma once
#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace tatara {
// A graph name identifies one version of a resource. A read depends on
// its unique writer, regardless of the order passes were registered in.
enum class Access {
    undefined, sample, storage, color, depth, depthRead, copyFrom, copyTo, present,
    buffer, bufferWrite, build, query, readback, hostRead
};
bool writes(Access access);

struct Use {
    std::string resource;
    Access access;
};
struct Transition {
    std::string resource;
    Access before, after;
};
struct Pass {
    std::string name;
    std::vector<Use> uses;
};
struct Step {
    size_t pass;
    std::vector<Transition> transitions;
};
struct Plan {
    std::vector<Step> steps;
    std::vector<std::string> dropped;
};

class RenderGraph {
public:
    void input(std::string name, Access state);
    void add(std::string name, std::vector<Use> uses);
    Plan compile(const std::string& outputPass) const;
    const Pass& pass(size_t index) const { return passes.at(index); }

private:
    std::map<std::string, Access> inputs;
    std::vector<Pass> passes;
};
} // namespace tatara
