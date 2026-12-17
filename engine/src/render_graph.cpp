#include <tatara/render_graph.hpp>
#include <algorithm>
#include <set>
#include <stdexcept>
#include <utility>

namespace tatara {
bool writes(Access access) {
    return access == Access::storage || access == Access::color || access == Access::depth ||
           access == Access::copyTo || access == Access::build || access == Access::readback ||
           access == Access::bufferWrite;
}

void RenderGraph::input(std::string name, Access state) {
    if (!inputs.emplace(name, state).second) throw std::logic_error("Duplicate input: " + name);
}

void RenderGraph::add(std::string name, std::vector<Use> uses) {
    if (std::any_of(passes.begin(), passes.end(), [&](const auto& p) { return p.name == name; }))
        throw std::logic_error("Duplicate pass: " + name);
    std::set<std::string> unique;
    for (const auto& use : uses) {
        if (use.access == Access::undefined || !unique.insert(use.resource).second)
            throw std::logic_error("Invalid use of " + use.resource + " in " + name);
    }
    passes.push_back({std::move(name), std::move(uses)});
}

Plan RenderGraph::compile(const std::string& outputPass) const {
    Plan plan;
    std::map<std::string, size_t> writer;
    size_t root = passes.size();
    for (size_t i = 0; i < passes.size(); ++i) {
        if (passes[i].name == outputPass) root = i;
        for (const auto& use : passes[i].uses) {
            if (writes(use.access) && (inputs.contains(use.resource) || !writer.emplace(use.resource, i).second))
                throw std::logic_error("Multiple writers for " + use.resource);
        }
    }
    if (root == passes.size()) throw std::logic_error("Unknown output pass: " + outputPass);

    enum class Mark { fresh, visiting, done };
    std::vector<Mark> marks(passes.size());
    auto state = inputs;
    auto visit = [&](auto& self, size_t i) -> void {
        if (marks[i] == Mark::done) return;
        const Pass& p = passes[i];
        if (marks[i] == Mark::visiting) throw std::logic_error("Cycle through pass " + p.name);
        marks[i] = Mark::visiting;
        for (const auto& use : p.uses) {
            if (writes(use.access) || inputs.contains(use.resource)) continue;
            auto producer = writer.find(use.resource);
            if (producer == writer.end()) throw std::logic_error(p.name + " reads unbound " + use.resource);
            self(self, producer->second);
        }
        Step next{i, {}};
        for (const auto& use : p.uses) {
            auto& previous = state[use.resource];
            if (previous != use.access) next.transitions.push_back({use.resource, previous, use.access});
            previous = use.access;
        }
        marks[i] = Mark::done;
        plan.steps.push_back(std::move(next));
    };
    visit(visit, root);
    for (size_t i = 0; i < passes.size(); ++i)
        if (marks[i] == Mark::fresh) plan.dropped.push_back(passes[i].name);
    return plan;
}
} // namespace tatara
