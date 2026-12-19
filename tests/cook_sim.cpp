#include <tatara/assets.hpp>
#include <tatara/sim.hpp>
#include "cooked.hpp"
#include <doctest/doctest.h>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace tatara;
namespace fs = std::filesystem;

namespace {
struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& name) : path(fs::current_path() / ("cook_sim_tmp_" + name)) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string quoteArg(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
}

struct CmdResult {
    int code{};
    std::string stdoutText;
    std::string stderrText;
};

std::string slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

CmdResult runCmd(const std::vector<std::string>& args, const fs::path& workDir) {
    const fs::path outPath = workDir / "cmd_stdout.txt";
    const fs::path errPath = workDir / "cmd_stderr.txt";
    std::string cmd;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i) cmd += ' ';
        cmd += quoteArg(args[i]);
    }
    cmd += " > " + quoteArg(outPath.string()) + " 2> " + quoteArg(errPath.string());
#ifdef _WIN32
    cmd = "\"" + cmd + "\"";
#endif
    const int rc = std::system(cmd.c_str());
    return {rc, slurp(outPath), slurp(errPath)};
}

fs::path findRepoRoot() {
    fs::path p = fs::path(__FILE__).parent_path().parent_path();
    if (fs::is_regular_file(p / "tools" / "make_sim_sources.py")) return p;
    fs::path cur = fs::current_path();
    for (int i = 0; i < 6; ++i) {
        if (fs::is_regular_file(cur / "tools" / "make_sim_sources.py")) return cur;
        if (!cur.has_parent_path() || cur.parent_path() == cur) break;
        cur = cur.parent_path();
    }
    throw std::runtime_error("Cannot locate tools/make_sim_sources.py");
}

fs::path findCooker() {
#ifdef _WIN32
    const char* exe = "tatara-cook.exe";
#else
    const char* exe = "tatara-cook";
#endif
    fs::path p = fs::current_path() / exe;
    REQUIRE(fs::is_regular_file(p));
    return p;
}

std::string pythonExe() {
#ifdef _WIN32
    return "python";
#else
    return "python3";
#endif
}

std::map<std::string, uint32_t> readSummary(const fs::path& path) {
    std::map<std::string, uint32_t> out;
    std::ifstream f(path);
    REQUIRE(bool(f));
    std::string line;
    while (std::getline(f, line)) {
        auto pos = line.find('=');
        if (pos == std::string::npos) continue;
        out[line.substr(0, pos)] = static_cast<uint32_t>(std::stoul(line.substr(pos + 1)));
    }
    return out;
}

std::vector<glm::vec3> readVec3File(const fs::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    REQUIRE(bool(f));
    const size_t bytes = static_cast<size_t>(f.tellg());
    REQUIRE(bytes % sizeof(glm::vec3) == 0);
    std::vector<glm::vec3> out(bytes / sizeof(glm::vec3));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes));
    return out;
}

std::vector<uint8_t> readRawBytes(const fs::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    REQUIRE(bool(f));
    const size_t n = static_cast<size_t>(f.tellg());
    std::vector<uint8_t> out(n);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n));
    return out;
}

glm::vec3 quatRotate(glm::vec4 q, glm::vec3 v) {
    glm::vec3 qv{q.x, q.y, q.z};
    glm::vec3 t = 2.f * glm::cross(qv, v);
    return v + q.w * t + glm::cross(qv, t);
}

glm::vec3 quatInvRotate(glm::vec4 q, glm::vec3 v) {
    return quatRotate({-q.x, -q.y, -q.z, q.w}, v);
}

glm::mat3 basisFromQuat(glm::vec4 q) {
    return glm::mat3(
        quatRotate(q, {1.f, 0.f, 0.f}),
        quatRotate(q, {0.f, 1.f, 0.f}),
        quatRotate(q, {0.f, 0.f, 1.f}));
}

float signedDihedralRest(glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d) {
    glm::vec3 e = b - a;
    glm::vec3 t = glm::normalize(e);
    glm::vec3 nc = glm::normalize(glm::cross(e, c - a));
    glm::vec3 nd = glm::normalize(glm::cross(d - a, e));
    return std::atan2(glm::dot(t, glm::cross(nc, nd)), std::clamp(glm::dot(nc, nd), -1.f, 1.f));
}

glm::mat3 triFrame(glm::vec3 x0, glm::vec3 x1, glm::vec3 x2) {
    glm::vec3 T = glm::normalize(x1 - x0);
    glm::vec3 N = glm::normalize(glm::cross(x1 - x0, x2 - x0));
    glm::vec3 Bi = glm::cross(N, T);
    return glm::mat3(T, Bi, N);
}

glm::mat3 edgeFrame(glm::vec3 x0, glm::vec3 x1, glm::vec3 x2, uint32_t localEdge) {
    glm::vec3 eA = localEdge == 0u ? x0 : (localEdge == 1u ? x1 : x2);
    glm::vec3 eB = localEdge == 0u ? x1 : (localEdge == 1u ? x2 : x0);
    glm::vec3 T = glm::normalize(eB - eA);
    glm::vec3 N = glm::normalize(glm::cross(x1 - x0, x2 - x0));
    glm::vec3 Bi = glm::cross(N, T);
    return glm::mat3(T, Bi, N);
}

glm::vec3 evalClothTransfer(const ClothAsset& cloth, const ClothRenderBinding& rb,
                            const std::vector<glm::vec3>& positions) {
    const auto& tri = cloth.triangles[rb.simIndex];
    const glm::vec3 x0 = positions[tri.indices[0]];
    const glm::vec3 x1 = positions[tri.indices[1]];
    const glm::vec3 x2 = positions[tri.indices[2]];
    if (rb.flags & clothBindHemEdge) {
        const uint32_t le = (rb.flags & clothHemEdgeMask) >> clothHemEdgeShift;
        const glm::vec3 eA = le == 0u ? x0 : (le == 1u ? x1 : x2);
        const glm::vec3 eB = le == 0u ? x1 : (le == 1u ? x2 : x0);
        const glm::vec3 B = glm::mix(eA, eB, rb.bary.x);
        const glm::mat3 Q = edgeFrame(x0, x1, x2, le);
        return B + Q * rb.restMidOffset;
    }
    const float b0 = 1.f - rb.bary.x - rb.bary.y;
    const glm::vec3 B = b0 * x0 + rb.bary.x * x1 + rb.bary.y * x2;
    const glm::mat3 Q = triFrame(x0, x1, x2);
    return B + Q * (rb.restMidOffset + rb.thicknessSign * rb.restHalfThickness);
}
} // namespace

TEST_CASE("cooked groom satisfies guide rebuild, orthonormal frames, follower rest rebuild, stratified prefixes and proxy bounds") {
    TempDir tmp("groom_full");
    const fs::path srcDir = tmp.path / "src";
    const fs::path outDir = tmp.path / "cooked";
    const fs::path genScript = findRepoRoot() / "tools" / "make_sim_sources.py";
    const fs::path cooker = findCooker();

    // Generate full 50,000-strand groom so prefixes at 20,000, 35,000 and 50,000 are verified directly.
    auto genRes = runCmd({pythonExe(), genScript.string(), "--out", srcDir.string(),
                          "--guides", "600", "--guide-points", "16", "--strands", "50000", "--strand-points", "16",
                          "--cloth-preset", "small"}, tmp.path);
    INFO(genRes.stderrText);
    REQUIRE(genRes.code == 0);

    auto cookRes = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO(cookRes.stderrText);
    REQUIRE(cookRes.code == 0);

    const fs::path groomPath = outDir / "simtest.groom";
    const fs::path rigPath = outDir / "simtest.rig";
    REQUIRE(fs::is_regular_file(groomPath));
    REQUIRE(fs::is_regular_file(rigPath));

    Scene scene;
    Rig rig = loadRig(scene, rigPath);
    GroomAsset g;
    {
        cooked::Reader r(groomPath);
        cooked::groom(r, g);
        r.finish();
    }

    const auto summary = readSummary(srcDir / "expected_summary.txt");
    CHECK(g.skeletonKey == skeletonCompatibilityKey(rig.skeleton));
    CHECK(g.rootJoint == 5u); // head
    CHECK(g.tieJoint == 5u);  // rigid in head frame
    CHECK(g.fallbackMeshIndex != UINT32_MAX);
    REQUIRE(g.guides.size() == summary.at("guides"));
    REQUIRE(g.strands.size() == 50000u);
    CHECK(g.colliders.size() == 6u);
    for (const auto& c : g.colliders) {
        CHECK((c.layers & colliderHair) != 0u);
        CHECK(c.joint < rig.skeleton.size());
    }

    // 1. Guide rest rebuild within 0.001 mm (1e-6 m) and orthonormal Bishop frames.
    float maxGuideErr = 0.f;
    for (const auto& gs : g.guides) {
        REQUIRE(gs.pointCount == 16u);
        const auto* pts = &g.guidePoints[gs.firstPoint];
        glm::vec3 rebuilt = pts[0].restPosition;
        glm::vec3 tPrev{};
        for (uint32_t k = 0; k < gs.pointCount; ++k) {
            const glm::vec4 q = pts[k].restFrame;
            CHECK(glm::length(q) == doctest::Approx(1.f).epsilon(1e-5f));
            if (k > 0u) CHECK(glm::dot(q, pts[k - 1u].restFrame) >= -1e-6f);
            const glm::mat3 M = basisFromQuat(q);
            const glm::mat3 MtM = glm::transpose(M) * M;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    CHECK(MtM[c][r] == doctest::Approx(r == c ? 1.f : 0.f).epsilon(1e-4f));
            CHECK(glm::determinant(M) == doctest::Approx(1.f).epsilon(1e-4f));

            if (k == 0u) {
                tPrev = M[2];
            } else {
                if (k < gs.pointCount - 1u) {
                    const glm::mat3 Mprev = basisFromQuat(pts[k - 1u].restFrame);
                    tPrev = tPrev + Mprev * pts[k].restBend;
                }
                maxGuideErr = std::max(maxGuideErr, glm::distance(rebuilt, pts[k].restPosition));
            }
            if (k + 1u < gs.pointCount) {
                CHECK(pts[k].restLength >= 1e-5f);
                rebuilt += pts[k].restLength * tPrev;
            }
        }
        // Check sibling neighbors stay inside the same clump.
        for (uint32_t nb : gs.neighbors) {
            if (nb != UINT32_MAX) {
                REQUIRE(nb < g.guides.size());
                CHECK(g.guides[nb].clumpId == gs.clumpId);
            }
        }
    }
    CHECK(maxGuideErr < 1e-6f);

    // 2. Render strand rest rebuild within 0.001 mm (1e-6 m) and clump/tie compatibility.
    float maxStrandErr = 0.f;
    for (const auto& rs : g.strands) {
        REQUIRE(rs.pointCount == 16u);
        float wSum = 0.f;
        for (int j = 0; j < 3; ++j) {
            if (rs.guides[j] != UINT32_MAX) {
                REQUIRE(rs.guides[j] < g.guides.size());
                CHECK(g.guides[rs.guides[j]].clumpId == rs.clumpId);
                CHECK((g.guides[rs.guides[j]].flags & (groomPinnedAtTie | groomBrushTail)) ==
                      (rs.flags & (groomPinnedAtTie | groomBrushTail)));
                wSum += rs.weights[j];
            }
        }
        CHECK(wSum == doctest::Approx(1.f).epsilon(1e-5f));

        for (uint32_t k = 0; k < rs.pointCount; ++k) {
            const auto& rp = g.strandPoints[rs.firstPoint + k];
            glm::vec3 outPos(0.f);
            float wAcc = 0.f;
            for (int j = 0; j < 3; ++j) {
                const uint32_t gid = rs.guides[j];
                const float w = rs.weights[j];
                if (w <= 0.f || gid == UINT32_MAX) continue;
                const auto& gs = g.guides[gid];
                const float gf = rp.arcS * static_cast<float>(gs.pointCount - 1u);
                const uint32_t gi = std::min(gs.pointCount - 2u, static_cast<uint32_t>(gf));
                const float ft = gf - static_cast<float>(gi);
                const auto& p0 = g.guidePoints[gs.firstPoint + gi];
                const auto& p1 = g.guidePoints[gs.firstPoint + gi + 1u];
                const glm::vec3 gr = glm::mix(p0.restPosition, p1.restPosition, ft);
                const glm::vec4 qRest = glm::normalize(glm::mix(p0.restFrame, p1.restFrame, ft));
                const glm::vec3 localOff = quatInvRotate(qRest, rp.restPosition - gr);
                outPos += w * (gr + quatRotate(qRest, localOff));
                wAcc += w;
            }
            outPos /= wAcc;
            maxStrandErr = std::max(maxStrandErr, glm::distance(outPos, rp.restPosition));
        }
    }
    CHECK(maxStrandErr < 1e-6f);

    // 3. Stratified nested prefixes at 20,000, 35,000 and 50,000 strands hold each region within 1% of total share.
    const double totalN = static_cast<double>(g.strands.size());
    const std::array<uint32_t, 3> regions{groomPinnedAtTie, groomBrushTail, groomHeroWisp};
    std::array<double, 3> fullShares{};
    for (size_t r = 0; r < regions.size(); ++r) {
        size_t cnt = 0;
        for (const auto& s : g.strands) if (s.flags == regions[r]) ++cnt;
        fullShares[r] = static_cast<double>(cnt) / totalN;
        CHECK(fullShares[r] > 0.10);
    }
    for (uint32_t prefix : {20000u, 35000u, 50000u}) {
        for (size_t r = 0; r < regions.size(); ++r) {
            size_t cnt = 0;
            for (uint32_t i = 0; i < prefix; ++i) if (g.strands[i].flags == regions[r]) ++cnt;
            const double share = static_cast<double>(cnt) / static_cast<double>(prefix);
            CHECK(std::abs(share - fullShares[r]) < 0.01);
        }
    }

    // 4. Auto-generated ray-query proxy within 8,192 triangles and every vertex bound.
    const size_t proxyTris = (g.proxyOpaque.indices.size() + g.proxyMasked.indices.size()) / 3;
    CHECK(proxyTris > 0);
    CHECK(proxyTris <= 8192);
    REQUIRE(g.proxyBindings.size() == g.proxyOpaque.vertices.size() + g.proxyMasked.vertices.size());
    for (size_t i = 0; i < g.proxyBindings.size(); ++i) {
        const auto& pb = g.proxyBindings[i];
        float wSum = 0.f;
        glm::vec3 anchor(0.f);
        for (int j = 0; j < 3; ++j) {
            if (pb.guides[j] != UINT32_MAX) {
                REQUIRE(pb.guides[j] < g.guides.size());
                const auto& gs = g.guides[pb.guides[j]];
                const float gf = pb.arcS * static_cast<float>(gs.pointCount - 1u);
                const uint32_t gi = std::min(gs.pointCount - 2u, static_cast<uint32_t>(gf));
                const float ft = gf - static_cast<float>(gi);
                const glm::vec3 gp = glm::mix(g.guidePoints[gs.firstPoint + gi].restPosition,
                                              g.guidePoints[gs.firstPoint + gi + 1u].restPosition, ft);
                anchor += pb.weights[j] * gp;
                wSum += pb.weights[j];
            }
        }
        CHECK(wSum == doctest::Approx(1.f).epsilon(1e-5f));
        const glm::vec3 vPos = i < g.proxyOpaque.vertices.size()
            ? g.proxyOpaque.vertices[i].position
            : g.proxyMasked.vertices[i - g.proxyOpaque.vertices.size()].position;
        CHECK(glm::distance(anchor + pb.restOffset, vPos) < 1e-5f);
    }

    // 5. Verify auto-bind + custom proxy GLB path too.
    TempDir tmpCustom("groom_custom");
    auto genCustom = runCmd({pythonExe(), genScript.string(), "--out", (tmpCustom.path / "src").string(),
                             "--guides", "120", "--strands", "600", "--cloth-preset", "small",
                             "--auto-bind", "--with-proxy"}, tmpCustom.path);
    REQUIRE(genCustom.code == 0);
    auto cookCustom = runCmd({cooker.string(), (tmpCustom.path / "src").string(), (tmpCustom.path / "out").string()},
                             tmpCustom.path);
    INFO(cookCustom.stderrText);
    REQUIRE(cookCustom.code == 0);
    GroomAsset gc;
    {
        cooked::Reader r(tmpCustom.path / "out" / "simtest.groom");
        cooked::groom(r, gc);
        r.finish();
    }
    CHECK(gc.strands.size() == 600u);
    CHECK((gc.proxyOpaque.indices.size() + gc.proxyMasked.indices.size()) / 3 == 8192u);
    CHECK(gc.proxyBindings.size() == gc.proxyOpaque.vertices.size() + gc.proxyMasked.vertices.size());
}

TEST_CASE("cooked cloth satisfies Dm^-1 rest edges, signed dihedral pleats, exact creases, valid colors, paired/hem transfer and stability") {
    TempDir tmp("cloth_full");
    const fs::path srcDir = tmp.path / "src";
    const fs::path outA = tmp.path / "cookedA";
    const fs::path outB = tmp.path / "cookedB";
    const fs::path genScript = findRepoRoot() / "tools" / "make_sim_sources.py";
    const fs::path cooker = findCooker();

    auto genRes = runCmd({pythonExe(), genScript.string(), "--out", srcDir.string(),
                          "--guides", "120", "--strands", "600", "--cloth-preset", "standard"}, tmp.path);
    INFO(genRes.stderrText);
    REQUIRE(genRes.code == 0);

    auto cookA = runCmd({cooker.string(), srcDir.string(), outA.string()}, tmp.path);
    INFO(cookA.stderrText);
    REQUIRE(cookA.code == 0);

    // Stable output: cooking the exact same source twice produces identical bytes for both .groom and .cloth.
    auto cookB = runCmd({cooker.string(), srcDir.string(), outB.string()}, tmp.path);
    INFO(cookB.stderrText);
    REQUIRE(cookB.code == 0);
    CHECK(readRawBytes(outA / "simtest.groom") == readRawBytes(outB / "simtest.groom"));
    CHECK(readRawBytes(outA / "simtest.cloth") == readRawBytes(outB / "simtest.cloth"));

    // Existing non-sim character cooks with no .groom / .cloth files.
    CHECK_FALSE(fs::exists("fixtures/figure.groom"));
    CHECK_FALSE(fs::exists("fixtures/figure.cloth"));

    Scene scene;
    Rig rig = loadRig(scene, outA / "simtest.rig");
    ClothAsset c;
    {
        cooked::Reader r(outA / "simtest.cloth");
        cooked::cloth(r, c);
        r.finish();
    }

    const auto summary = readSummary(srcDir / "expected_summary.txt");
    const auto expectedRenderVerts = readVec3File(srcDir / "expected_render_verts.bin");

    CHECK(c.skeletonKey == skeletonCompatibilityKey(rig.skeleton));
    REQUIRE(c.particles.size() == summary.at("particles"));
    REQUIRE(c.triangles.size() == summary.at("triangles"));
    REQUIRE(c.hinges.size() == summary.at("hinges"));
    REQUIRE(c.renderBindings.size() == summary.at("render_verts"));
    REQUIRE(c.renderBindings.size() == expectedRenderVerts.size());
    CHECK(c.colliders.size() == 11u);
    for (const auto& cap : c.colliders) {
        CHECK((cap.layers & colliderCloth) != 0u);
        CHECK(cap.joint < rig.skeleton.size());
    }

    // 1. Each triangle's Dm^-1 gives back its exact rest edges and orthonormal rest grain frame [f1, f2].
    float maxEdgeErr = 0.f;
    for (const auto& tri : c.triangles) {
        const glm::vec3 p0 = c.particles[tri.indices[0]].restPosition;
        const glm::vec3 p1 = c.particles[tri.indices[1]].restPosition;
        const glm::vec3 p2 = c.particles[tri.indices[2]].restPosition;
        const glm::vec3 e1 = p1 - p0;
        const glm::vec3 e2 = p2 - p0;

        const glm::vec3 f1 = tri.dmInvCol0.x * e1 + tri.dmInvCol0.y * e2;
        const glm::vec3 f2 = tri.dmInvCol1.x * e1 + tri.dmInvCol1.y * e2;
        CHECK(glm::length(f1) == doctest::Approx(1.f).epsilon(1e-4f));
        CHECK(glm::length(f2) == doctest::Approx(1.f).epsilon(1e-4f));
        CHECK(glm::dot(f1, f2) == doctest::Approx(0.f).epsilon(1e-4f));

        const glm::mat2 dmInv(tri.dmInvCol0, tri.dmInvCol1);
        const glm::mat2 dm = glm::inverse(dmInv);
        const glm::vec3 e1Rebuilt = dm[0][0] * f1 + dm[0][1] * f2;
        const glm::vec3 e2Rebuilt = dm[1][0] * f1 + dm[1][1] * f2;
        maxEdgeErr = std::max(maxEdgeErr, glm::distance(e1Rebuilt, e1));
        maxEdgeErr = std::max(maxEdgeErr, glm::distance(e2Rebuilt, e2));
    }
    CHECK(maxEdgeErr < 1e-6f);

    // 2. Signed dihedral rest angles match measured mesh angles (mountain > 0, valley < 0) and exact pressed crease count.
    uint32_t pressedCount = 0u;
    uint32_t mountainCount = 0u;
    uint32_t valleyCount = 0u;
    float maxAngleErr = 0.f;
    for (const auto& h : c.hinges) {
        const float measured = signedDihedralRest(c.particles[h.a].restPosition, c.particles[h.b].restPosition,
                                                  c.particles[h.c].restPosition, c.particles[h.d].restPosition);
        maxAngleErr = std::max(maxAngleErr, std::abs(h.restAngle - measured));
        if (h.flags & clothPressedCrease) {
            ++pressedCount;
            if (h.restAngle > 0.05f) ++mountainCount;
            if (h.restAngle < -0.05f) ++valleyCount;
        }
    }
    CHECK(maxAngleErr < 1e-5f);
    CHECK(pressedCount == summary.at("pressed_creases"));
    CHECK(mountainCount > 100u);
    CHECK(valleyCount > 100u);

    // 3. Constraint colors are strictly vertex-disjoint within every batch.
    REQUIRE(c.triangleColorOffsets.size() >= 2);
    CHECK(c.triangleColorOffsets.front() == 0u);
    CHECK(c.triangleColorOffsets.back() == c.triangles.size());
    for (uint32_t col = 0; col + 1u < c.triangleColorOffsets.size(); ++col) {
        std::set<uint32_t> used;
        for (uint32_t i = c.triangleColorOffsets[col]; i < c.triangleColorOffsets[col + 1u]; ++i) {
            CHECK(c.triangles[i].color == col);
            for (uint32_t v : c.triangles[i].indices) CHECK(used.insert(v).second);
        }
    }
    REQUIRE(c.hingeColorOffsets.size() >= 2);
    CHECK(c.hingeColorOffsets.front() == 0u);
    CHECK(c.hingeColorOffsets.back() == c.hinges.size());
    for (uint32_t col = 0; col + 1u < c.hingeColorOffsets.size(); ++col) {
        std::set<uint32_t> used;
        for (uint32_t i = c.hingeColorOffsets[col]; i < c.hingeColorOffsets[col + 1u]; ++i) {
            CHECK(c.hinges[i].color == col);
            for (uint32_t v : {c.hinges[i].a, c.hinges[i].b, c.hinges[i].c, c.hinges[i].d}) {
                CHECK(used.insert(v).second);
            }
        }
    }

    // 4. Every render vertex is bound, outer/lining paired on same triangle, rolled hems bound to edges,
    //    rest transfer matches within 0.001 mm (1e-6 m), and rigid rotation equivariance holds.
    std::vector<glm::vec3> restPos(c.particles.size());
    for (size_t i = 0; i < c.particles.size(); ++i) restPos[i] = c.particles[i].restPosition;

    const glm::mat4 rigid = glm::translate(glm::mat4(1.f), {0.4f, -0.15f, 0.25f}) *
                            glm::rotate(glm::mat4(1.f), 0.92f, glm::normalize(glm::vec3(0.3f, 0.9f, -0.2f)));
    std::vector<glm::vec3> rotPos(c.particles.size());
    for (size_t i = 0; i < c.particles.size(); ++i) rotPos[i] = glm::vec3(rigid * glm::vec4(restPos[i], 1.f));

    uint32_t rangeTotal = 0u;
    for (const auto& rr : c.renderRanges) rangeTotal += rr.renderVertexCount;
    CHECK(rangeTotal == c.renderBindings.size());

    std::map<uint32_t, std::pair<bool, bool>> pairedTriSides; // simIndex -> (hasOuter, hasLining)
    uint32_t hemCount = 0u;
    float maxRestErr = 0.f;
    float maxRotErr = 0.f;
    std::set<uint32_t> seenRenderVerts;
    for (const auto& rb : c.renderBindings) {
        CHECK(seenRenderVerts.insert(rb.renderVertex).second);
        REQUIRE(rb.renderVertex < expectedRenderVerts.size());
        const glm::vec3 expected = expectedRenderVerts[rb.renderVertex];
        const glm::vec3 rebuiltRest = evalClothTransfer(c, rb, restPos);
        maxRestErr = std::max(maxRestErr, glm::distance(rebuiltRest, expected));

        const glm::vec3 rebuiltRot = evalClothTransfer(c, rb, rotPos);
        const glm::vec3 expectedRot = glm::vec3(rigid * glm::vec4(expected, 1.f));
        maxRotErr = std::max(maxRotErr, glm::distance(rebuiltRot, expectedRot));

        if (rb.flags & clothBindHemEdge) {
            ++hemCount;
            CHECK(rb.thicknessSign == 0.f);
            CHECK(((rb.flags & clothHemEdgeMask) >> clothHemEdgeShift) < 3u);
        } else {
            if (rb.thicknessSign > 0.f) pairedTriSides[rb.simIndex].first = true;
            if (rb.thicknessSign < 0.f) pairedTriSides[rb.simIndex].second = true;
        }
    }
    CHECK(maxRestErr < 1e-6f);
    CHECK(maxRotErr < 1e-5f);
    CHECK(hemCount == summary.at("hem_verts"));
    size_t sharedOuterLiningTris = 0;
    for (const auto& [triIdx, sides] : pairedTriSides) {
        (void)triIdx;
        if (sides.first && sides.second) ++sharedOuterLiningTris;
    }
    CHECK(sharedOuterLiningTris > 100u);

    // 5. Layer proxy contacts exist between outer and inner garments.
    CHECK(!c.proxyContacts.empty());
    for (const auto& pc : c.proxyContacts) {
        REQUIRE(pc.particleIndex < c.particles.size());
        REQUIRE(pc.targetTriangle < c.triangles.size());
        CHECK(pc.targetLayer < c.particles[pc.particleIndex].layer);
        CHECK(pc.clearance > 0.f);
    }
}

TEST_CASE("cooker refuses every required bad simulation input naming file and element") {
    const fs::path genScript = findRepoRoot() / "tools" / "make_sim_sources.py";
    const fs::path cooker = findCooker();

    struct RefusalCase {
        const char* mode;
        const char* expectFile;
        const char* expectElement;
    };
    const std::array<RefusalCase, 17> cases{{
        {"guide_zero_seg",        "simtest-groom.bin",       "Zero-length guide segment"},
        {"guide_nan",             "simtest-groom.bin",       "Non-finite position"},
        {"strand_zero_seg",       "simtest-groom.bin",       "Zero-length render strand segment"},
        {"strand_nan",            "simtest-groom.bin",       "Non-finite position"},
        {"strand_cross_clump",    "simtest-groom.bin",       "Bound across clumps"},
        {"strand_cross_tie",      "simtest-groom.bin",       "Bound across the tie"},
        {"guide_short_pin",       "simtest-groom.bin",       "cannot reach"},
        {"cloth_nonmanifold",     "simtest-cloth.glb",       "Non-manifold edge"},
        {"cloth_zero_area",       "simtest-cloth.glb",       "Zero-area triangle"},
        {"cloth_bad_uv",          "simtest-cloth.glb",       "no grain direction"},
        {"cloth_crease_branch",   "simtest-cloth.glb",       "not a chain"},
        {"cloth_crease_isolated", "simtest-cloth.glb",       "not a chain"},
        {"cloth_unbound_render",  "simtest-clothes.glb",     "cannot be driven"},
        {"collider_bad_joint",    "simtest.colliders.json",  "Unknown skeleton joint"},
        {"cloth_bad_skeleton",    "simtest-cloth.glb",       "Skeleton does not match"},
        {"groom_bad_skeleton",    "simtest-groom.json",      "skeleton does not match"},
        {"groom_moving_tie",      "simtest-groom.json",      "tie_joint"},
    }};

    for (const auto& tc : cases) {
        CAPTURE(tc.mode);
        TempDir tmp(std::string("refuse_") + tc.mode);
        const fs::path srcDir = tmp.path / "src";
        const fs::path outDir = tmp.path / "cooked";
        auto genRes = runCmd({pythonExe(), genScript.string(), "--out", srcDir.string(),
                              "--guides", "40", "--strands", "120", "--cloth-preset", "small",
                              "--break", tc.mode}, tmp.path);
        INFO(genRes.stderrText);
        REQUIRE(genRes.code == 0);

        auto cookRes = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
        INFO("stderr: " << cookRes.stderrText);
        CHECK(cookRes.code != 0);
        CHECK(cookRes.stderrText.find(tc.expectFile) != std::string::npos);
        CHECK(cookRes.stderrText.find(tc.expectElement) != std::string::npos);
    }
}

TEST_CASE("assembled character binds cloth past clear eyes and loadRig matches fallbackMeshIndex") {
    const fs::path genScript = findRepoRoot() / "tools" / "make_sim_sources.py";
    const fs::path cooker = findCooker();
    TempDir tmp("assembled_clear_cloth_and_fallback");
    const fs::path srcDir = tmp.path / "src";
    const fs::path outDir = tmp.path / "cooked";

    auto genRes = runCmd({pythonExe(), genScript.string(), "--out", srcDir.string(),
                          "--guides", "40", "--strands", "120", "--cloth-preset", "small",
                          "--with-proxy", "--layout", "assembled"}, tmp.path);
    INFO(genRes.stderrText);
    REQUIRE(genRes.code == 0);

    auto cookRes = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO("stdout: " << cookRes.stdoutText << "\nstderr: " << cookRes.stderrText);
    REQUIRE(cookRes.code == 0);
    // Simulation inputs beside assembled simtest.glb must never be reported as ignored.
    CHECK(cookRes.stdoutText.find("simtest-hair-proxy.glb") == std::string::npos);
    CHECK(cookRes.stdoutText.find("simtest-cloth.glb") == std::string::npos);

    Scene scene;
    Rig rig = loadRig(scene, outDir / "simtest.rig");
    GroomAsset g;
    {
        cooked::Reader r(outDir / "simtest.groom");
        cooked::groom(r, g);
        r.finish();
    }
    ClothAsset c;
    {
        cooked::Reader r(outDir / "simtest.cloth");
        cooked::cloth(r, c);
        r.finish();
    }

    // 1. Engine loadRig object at fallbackMeshIndex must be the hair-card mesh, with a clear eye mesh sorting before it.
    REQUIRE(g.fallbackMeshIndex < rig.objectCount);
    bool clearBeforeFallback = false;
    for (uint32_t i = 0; i < g.fallbackMeshIndex; ++i) {
        const Mesh& m = scene.meshes[scene.objects[rig.firstObject + i].mesh];
        if (m.clear) clearBeforeFallback = true;
    }
    CHECK(clearBeforeFallback);
    const Mesh& fbMesh = scene.meshes[scene.objects[rig.firstObject + g.fallbackMeshIndex].mesh];
    CHECK(fbMesh.masked);
    REQUIRE(!fbMesh.vertices.empty());
    for (const auto& v : fbMesh.vertices) {
        REQUIRE(v.material < scene.materialNames.size());
        CHECK(scene.materialNames[v.material] == "m.hair-scalp");
    }

    // 2. S1: Every cloth renderRange & renderBinding must point to the exact cooked solid vertex past the clear eye layer.
    std::vector<glm::vec3> restPos(c.particles.size());
    for (size_t i = 0; i < c.particles.size(); ++i) restPos[i] = c.particles[i].restPosition;
    REQUIRE(!c.renderRanges.empty());
    REQUIRE(!c.renderBindings.empty());
    float maxMeshErr = 0.f;
    size_t bindOffset = 0u;
    for (const auto& rr : c.renderRanges) {
        REQUIRE(rr.meshIndex < rig.objectCount);
        const Mesh& clothMesh = scene.meshes[scene.objects[rig.firstObject + rr.meshIndex].mesh];
        CHECK_FALSE(clothMesh.clear);
        CHECK(rr.firstRenderVertex + rr.renderVertexCount <= clothMesh.vertices.size());
        for (uint32_t k = 0; k < rr.renderVertexCount; ++k) {
            REQUIRE(bindOffset < c.renderBindings.size());
            const auto& rb = c.renderBindings[bindOffset++];
            REQUIRE(rb.renderVertex == rr.firstRenderVertex + k);
            REQUIRE(rb.renderVertex < clothMesh.vertices.size());
            const auto& v = clothMesh.vertices[rb.renderVertex];
            REQUIRE(v.material < scene.materialNames.size());
            CHECK(scene.materialNames[v.material] == "m.cloth-linen");
            const glm::vec3 rebuilt = evalClothTransfer(c, rb, restPos);
            maxMeshErr = std::max(maxMeshErr, glm::distance(rebuilt, v.position));
        }
    }
    CHECK(bindOffset == c.renderBindings.size());
    CHECK(maxMeshErr < 1e-6f);
}

TEST_CASE("separate character parts resolve fallbackMeshIndex via loadRig skipping brows and clear eyes") {
    const fs::path genScript = findRepoRoot() / "tools" / "make_sim_sources.py";
    const fs::path cooker = findCooker();
    TempDir tmp("separate_parts_loadrig_fallback");
    const fs::path srcDir = tmp.path / "src";
    const fs::path outDir = tmp.path / "cooked";

    auto genRes = runCmd({pythonExe(), genScript.string(), "--out", srcDir.string(),
                          "--guides", "40", "--strands", "120", "--cloth-preset", "small",
                          "--layout", "separate"}, tmp.path);
    INFO(genRes.stderrText);
    REQUIRE(genRes.code == 0);

    auto cookRes = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO("stdout: " << cookRes.stdoutText << "\nstderr: " << cookRes.stderrText);
    REQUIRE(cookRes.code == 0);

    Scene scene;
    Rig rig = loadRig(scene, outDir / "simtest.rig");
    GroomAsset g;
    {
        cooked::Reader r(outDir / "simtest.groom");
        cooked::groom(r, g);
        r.finish();
    }

    // clothes (solid=0), face (solid=1, masked brows=2, clear eye=3), hair (solid tie=4, masked scalp=5).
    CHECK(g.fallbackMeshIndex == 5u);
    REQUIRE(g.fallbackMeshIndex < rig.objectCount);
    const Mesh& fbMesh = scene.meshes[scene.objects[rig.firstObject + g.fallbackMeshIndex].mesh];
    CHECK(fbMesh.masked);
    REQUIRE(!fbMesh.vertices.empty());
    for (const auto& v : fbMesh.vertices) {
        REQUIRE(v.material < scene.materialNames.size());
        CHECK(scene.materialNames[v.material] == "m.hair-scalp");
    }
}

TEST_CASE("S1 cloth vertex-count guard refuses cooked mesh disagreement") {
    const fs::path genScript = findRepoRoot() / "tools" / "make_sim_sources.py";
    const fs::path cooker = findCooker();
    TempDir tmp("s1_cloth_count_guard");
    const fs::path srcDir = tmp.path / "src";
    const fs::path outDir = tmp.path / "cooked";

    auto genRes = runCmd({pythonExe(), genScript.string(), "--out", srcDir.string(),
                          "--guides", "40", "--strands", "120", "--cloth-preset", "small",
                          "--layout", "assembled"}, tmp.path);
    INFO(genRes.stderrText);
    REQUIRE(genRes.code == 0);

    auto cook1 = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO(cook1.stderrText);
    REQUIRE(cook1.code == 0);

    // Deliberately shift the cached solid vertex count in simtest.glb's cooked .mesh so the
    // mesh cooker (warm cache) and cloth cooker (.glb parse) disagree by 3 solid vertices.
    cooked::RigFiles rf;
    {
        cooked::Reader r(outDir / "simtest.rig");
        cooked::rig(r, rf);
        r.finish();
    }
    REQUIRE(rf.models.size() == 2u);
    fs::path assembledMeshPath;
    cooked::Model mdl;
    for (const auto& key : rf.models) {
        const fs::path p = outDir / (key.hex() + ".mesh");
        cooked::Model cur;
        cooked::Reader r(p);
        cooked::model(r, cur);
        r.finish();
        if (!cur.solid.vertices.empty()) {
            assembledMeshPath = p;
            mdl = std::move(cur);
            break;
        }
    }
    REQUIRE(!assembledMeshPath.empty());
    const uint32_t base = static_cast<uint32_t>(mdl.solid.vertices.size());
    for (uint32_t k = 0; k < 3u; ++k) {
        mdl.solid.vertices.push_back(mdl.solid.vertices.front());
        mdl.solid.influences.push_back(mdl.solid.influences.front());
        mdl.solid.indices.push_back(base + k);
    }
    {
        cooked::Writer w(assembledMeshPath);
        cooked::model(w, mdl);
        w.finish();
    }

    auto cook2 = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO("stdout: " << cook2.stdoutText << "\nstderr: " << cook2.stderrText);
    CHECK(cook2.code != 0);
    CHECK(cook2.stderrText.find("Cloth solid vertex count") != std::string::npos);
    CHECK(cook2.stderrText.find("disagrees with cooked mesh") != std::string::npos);
}

TEST_CASE("refused cloth preserves outputs, deleted cloth removes stale .cloth, and sim_glb checks exact case") {
    const fs::path genScript = findRepoRoot() / "tools" / "make_sim_sources.py";
    const fs::path cooker = findCooker();
    TempDir tmp("cloth_l3_l4_l5");
    const fs::path srcDir = tmp.path / "src";
    const fs::path outDir = tmp.path / "cooked";
    const fs::path expDir = srcDir / "characters" / "simtest" / "export";

    auto genRes = runCmd({pythonExe(), genScript.string(), "--out", srcDir.string(),
                          "--guides", "40", "--strands", "120", "--cloth-preset", "small",
                          "--layout", "assembled"}, tmp.path);
    INFO(genRes.stderrText);
    REQUIRE(genRes.code == 0);

    auto cook1 = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO(cook1.stderrText);
    REQUIRE(cook1.code == 0);
    const auto rigBefore = readRawBytes(outDir / "simtest.rig");
    const auto groomBefore = readRawBytes(outDir / "simtest.groom");
    const auto clothBefore = readRawBytes(outDir / "simtest.cloth");

    // 1. Refused cloth (while simtest.cameras.json changes .rig!) must leave .rig, .groom, and .cloth untouched.
    const fs::path clothJsonPath = expDir / "simtest-cloth.json";
    const std::string validClothJson = slurp(clothJsonPath);
    {
        std::ofstream cam(expDir / "simtest.cameras.json");
        cam << R"({"cameras":[{"name":"ref-check","position":[0,1.5,1.0],"rotation":[0,0,0,1],"vertical_fov_degrees":25.0}]})";
    }
    {
        std::string broken = validClothJson;
        auto pos = broken.find("sim.trousers");
        REQUIRE(pos != std::string::npos);
        broken.replace(pos, 12, "sim.missing_garment");
        std::ofstream out(clothJsonPath);
        out << broken;
    }
    auto cookRefuse = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO("stderr: " << cookRefuse.stderrText);
    CHECK(cookRefuse.code != 0);
    CHECK(readRawBytes(outDir / "simtest.rig") == rigBefore);
    CHECK(readRawBytes(outDir / "simtest.groom") == groomBefore);
    CHECK(readRawBytes(outDir / "simtest.cloth") == clothBefore);

    // 2. Wrong-case sim_glb ("Simtest-Cloth.glb" when "simtest-cloth.glb" exists) refuses citing exact case (L4).
    {
        std::string badCase = validClothJson;
        auto pos = badCase.find("simtest-cloth.glb");
        REQUIRE(pos != std::string::npos);
        badCase.replace(pos, 17, "Simtest-Cloth.glb");
        std::ofstream out(clothJsonPath);
        out << badCase;
    }
    auto cookCase = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO("stderr: " << cookCase.stderrText);
    CHECK(cookCase.code != 0);
    CHECK(cookCase.stderrText.find("Simtest-Cloth.glb") != std::string::npos);
    CHECK(cookCase.stderrText.find("case") != std::string::npos);

    // 3. Removing cloth source deletes stale simtest.cloth after saving simtest.rig and logs it (L3).
    fs::remove(clothJsonPath);
    fs::remove(expDir / "simtest-cloth.glb");
    auto cookRemoved = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO("stdout: " << cookRemoved.stdoutText << "\nstderr: " << cookRemoved.stderrText);
    REQUIRE(cookRemoved.code == 0);
    CHECK_FALSE(fs::exists(outDir / "simtest.cloth"));
    CHECK(cookRemoved.stdoutText.find("Removed stale") != std::string::npos);
    CHECK(cookRemoved.stdoutText.find("simtest.cloth") != std::string::npos);
    CHECK(readRawBytes(outDir / "simtest.rig") != rigBefore); // camera update saved cleanly
}

TEST_CASE("groom cooker refuses a part holding hair-card materials in both solid and masked meshes") {
    const fs::path genScript = findRepoRoot() / "tools" / "make_sim_sources.py";
    const fs::path cooker = findCooker();
    TempDir tmp("solid_and_masked_hair_cards");
    const fs::path srcDir = tmp.path / "src";
    const fs::path outDir = tmp.path / "cooked";
    const fs::path expDir = srcDir / "characters" / "simtest" / "export";

    auto genRes = runCmd({pythonExe(), genScript.string(), "--out", srcDir.string(),
                          "--guides", "40", "--strands", "120", "--cloth-preset", "small",
                          "--layout", "separate"}, tmp.path);
    INFO(genRes.stderrText);
    REQUIRE(genRes.code == 0);

    // Rename the solid tie material ("m.hair-tie", 10 bytes) in simtest-hair.glb to "m.hair-cap" (10 bytes)
    // so the same part now holds hair-card materials in BOTH its solid mesh and its masked mesh.
    const fs::path hairGlb = expDir / "simtest-hair.glb";
    std::string raw = slurp(hairGlb);
    const auto pos = raw.find("m.hair-tie");
    REQUIRE(pos != std::string::npos);
    raw.replace(pos, 10, "m.hair-cap");
    {
        std::ofstream out(hairGlb, std::ios::binary | std::ios::trunc);
        out.write(raw.data(), static_cast<std::streamsize>(raw.size()));
    }

    auto cookAuto = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO("stdout: " << cookAuto.stdoutText << "\nstderr: " << cookAuto.stderrText);
    CHECK(cookAuto.code != 0);
    CHECK(cookAuto.stderrText.find("both its solid mesh and its masked mesh") != std::string::npos);

    // Also verify explicit fallback_part refuses the exact same dual-mesh card part.
    const fs::path groomJson = expDir / "simtest-groom.json";
    std::string gtxt = slurp(groomJson);
    const auto fbPos = gtxt.find("\"fallback_part\": null");
    REQUIRE(fbPos != std::string::npos);
    gtxt.replace(fbPos, 21, "\"fallback_part\": \"simtest-hair.glb\"");
    {
        std::ofstream out(groomJson, std::ios::trunc);
        out << gtxt;
    }
    auto cookExplicit = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO("stdout: " << cookExplicit.stdoutText << "\nstderr: " << cookExplicit.stderrText);
    CHECK(cookExplicit.code != 0);
    CHECK(cookExplicit.stderrText.find("both its solid mesh and its masked mesh") != std::string::npos);
}

TEST_CASE("assembled character splits cards-only glTF mesh apart from brows and tie") {
    const fs::path genScript = findRepoRoot() / "tools" / "make_sim_sources.py";
    const fs::path cooker = findCooker();
    TempDir tmp("assembled_split_cards");
    const fs::path srcDir = tmp.path / "src";
    const fs::path outDir = tmp.path / "cooked";

    auto genRes = runCmd({pythonExe(), genScript.string(), "--out", srcDir.string(),
                          "--guides", "40", "--strands", "120", "--cloth-preset", "small",
                          "--layout", "assembled_cards"}, tmp.path);
    INFO(genRes.stderrText);
    REQUIRE(genRes.code == 0);

    auto cookRes = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO("stdout: " << cookRes.stdoutText << "\nstderr: " << cookRes.stderrText);
    REQUIRE(cookRes.code == 0);

    Scene scene;
    Rig rig = loadRig(scene, outDir / "simtest.rig");
    GroomAsset g;
    {
        cooked::Reader r(outDir / "simtest.groom");
        cooked::groom(r, g);
        r.finish();
    }
    ClothAsset c;
    {
        cooked::Reader r(outDir / "simtest.cloth");
        cooked::cloth(r, c);
        r.finish();
    }

    // 1. Hair cards are split into their own cooked mesh named by fallbackMeshIndex (object 3:
    //    main solid=0, main masked brows=1, main clear eyes=2, split hair cards=3).
    CHECK(rig.objectCount == 4u);
    CHECK(g.fallbackMeshIndex == 3u);
    REQUIRE(g.fallbackMeshIndex < rig.objectCount);

    const Mesh& hairMesh = scene.meshes[scene.objects[rig.firstObject + g.fallbackMeshIndex].mesh];
    CHECK(hairMesh.masked);
    REQUIRE(!hairMesh.vertices.empty());
    for (const auto& v : hairMesh.vertices) {
        REQUIRE(v.material < scene.materialNames.size());
        CHECK(scene.materialNames[v.material] == "m.hair-scalp");
    }

    // 2. Brows stay in the main masked mesh (object 1) and solid tie stays in the main solid mesh (object 0),
    //    with exact vertex and index counts preserved against an unsplit no-groom cook of the same GLB.
    const Mesh& browsMesh = scene.meshes[scene.objects[rig.firstObject + 1u].mesh];
    CHECK(browsMesh.masked);
    CHECK(browsMesh.vertices.size() == 4u);
    CHECK(browsMesh.indices.size() == 6u);
    for (const auto& v : browsMesh.vertices) {
        REQUIRE(v.material < scene.materialNames.size());
        CHECK(scene.materialNames[v.material] == "m.hair-brow");
    }
    CHECK(hairMesh.vertices.size() == 4u);
    CHECK(hairMesh.indices.size() == 6u);

    const Mesh& solidMesh = scene.meshes[scene.objects[rig.firstObject + 0u].mesh];
    CHECK_FALSE(solidMesh.masked);
    CHECK_FALSE(solidMesh.clear);
    size_t tieVerts = 0u;
    size_t tieIndices = 0u;
    for (const auto& v : solidMesh.vertices) {
        REQUIRE(v.material < scene.materialNames.size());
        if (scene.materialNames[v.material] == "m.hair-tie") ++tieVerts;
    }
    for (uint32_t idx : solidMesh.indices) {
        REQUIRE(idx < solidMesh.vertices.size());
        if (scene.materialNames[solidMesh.vertices[idx].material] == "m.hair-tie") ++tieIndices;
    }
    CHECK(tieVerts == 4u);
    CHECK(tieIndices == 6u);

    const Mesh& clearMesh = scene.meshes[scene.objects[rig.firstObject + 2u].mesh];
    CHECK(clearMesh.clear);
    CHECK(clearMesh.vertices.size() == 8u);
    CHECK(clearMesh.indices.size() == 12u);

    // Compare against cooking the exact same simtest.glb without a groom: totals must match exactly.
    {
        const fs::path noGroomSrc = tmp.path / "src_nogroom";
        const fs::path noGroomOut = tmp.path / "cooked_nogroom";
        fs::copy(srcDir, noGroomSrc, fs::copy_options::recursive);
        const fs::path ngExp = noGroomSrc / "characters" / "simtest" / "export";
        fs::remove(ngExp / "simtest-groom.json");
        fs::remove(ngExp / "simtest-groom.bin");
        auto ngCook = runCmd({cooker.string(), noGroomSrc.string(), noGroomOut.string()}, tmp.path);
        INFO("stderr: " << ngCook.stderrText);
        REQUIRE(ngCook.code == 0);
        Scene ngScene;
        Rig ngRig = loadRig(ngScene, noGroomOut / "simtest.rig");
        REQUIRE(ngRig.objectCount == 3u);
        const Mesh& ngSolid = ngScene.meshes[ngScene.objects[ngRig.firstObject + 0u].mesh];
        const Mesh& ngMasked = ngScene.meshes[ngScene.objects[ngRig.firstObject + 1u].mesh];
        const Mesh& ngClear = ngScene.meshes[ngScene.objects[ngRig.firstObject + 2u].mesh];
        CHECK(solidMesh.vertices.size() == ngSolid.vertices.size());
        CHECK(solidMesh.indices.size() == ngSolid.indices.size());
        CHECK(browsMesh.vertices.size() + hairMesh.vertices.size() == ngMasked.vertices.size());
        CHECK(browsMesh.indices.size() + hairMesh.indices.size() == ngMasked.indices.size());
        CHECK(clearMesh.vertices.size() == ngClear.vertices.size());
        CHECK(clearMesh.indices.size() == ngClear.indices.size());
    }

    // 3. Cloth still binds to the exact solid vertices of the main mesh even with HairCards split out.
    std::vector<glm::vec3> restPos(c.particles.size());
    for (size_t i = 0; i < c.particles.size(); ++i) restPos[i] = c.particles[i].restPosition;
    REQUIRE(!c.renderRanges.empty());
    float maxMeshErr = 0.f;
    size_t bindOffset = 0u;
    for (const auto& rr : c.renderRanges) {
        REQUIRE(rr.meshIndex == 0u);
        for (uint32_t k = 0; k < rr.renderVertexCount; ++k) {
            const auto& rb = c.renderBindings[bindOffset++];
            REQUIRE(rb.renderVertex < solidMesh.vertices.size());
            const auto& v = solidMesh.vertices[rb.renderVertex];
            CHECK(scene.materialNames[v.material] == "m.cloth-linen");
            maxMeshErr = std::max(maxMeshErr, glm::distance(evalClothTransfer(c, rb, restPos), v.position));
        }
    }
    CHECK(bindOffset == c.renderBindings.size());
    CHECK(maxMeshErr < 1e-6f);
}

TEST_CASE("blocked cloth write removes old cloth before rig update and blocked stale cloth removal fails") {
    const fs::path genScript = findRepoRoot() / "tools" / "make_sim_sources.py";
    const fs::path cooker = findCooker();
    TempDir tmp("cloth_r8_l4_l6");
    const fs::path srcDir = tmp.path / "src";
    const fs::path outDir = tmp.path / "cooked";
    const fs::path expDir = srcDir / "characters" / "simtest" / "export";

    auto genRes = runCmd({pythonExe(), genScript.string(), "--out", srcDir.string(),
                          "--guides", "40", "--strands", "120", "--cloth-preset", "small",
                          "--layout", "assembled_cards"}, tmp.path);
    INFO(genRes.stderrText);
    REQUIRE(genRes.code == 0);

    auto cook1 = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO(cook1.stderrText);
    REQUIRE(cook1.code == 0);
    const auto rigBefore = readRawBytes(outDir / "simtest.rig");
    REQUIRE(fs::is_regular_file(outDir / "simtest.cloth"));

    // 1. Change rig (remove groom so rig drops from 2 models to 1) while blocking simtest.cloth write:
    //    cook fails, new rig is saved, and old simtest.cloth was removed before renaming rig into place.
    fs::remove(expDir / "simtest-groom.json");
    fs::remove(expDir / "simtest-groom.bin");
    const fs::path clothTmpBlocker = outDir / "simtest.cloth.tmp";
    fs::create_directory(clothTmpBlocker);
    auto cookBlocked = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO("stdout: " << cookBlocked.stdoutText << "\nstderr: " << cookBlocked.stderrText);
    CHECK(cookBlocked.code != 0);
    CHECK(cookBlocked.stderrText.find("Cannot write") != std::string::npos);
    CHECK(cookBlocked.stderrText.find("simtest.cloth.tmp") != std::string::npos);
    CHECK(readRawBytes(outDir / "simtest.rig") != rigBefore);
    CHECK_FALSE(fs::exists(outDir / "simtest.cloth"));
    fs::remove(clothTmpBlocker);

    // 2. Recover cleanly, then delete cloth source (rig does NOT change) and block stale simtest.cloth removal:
    //    must fail the cook with "Cannot remove old" (L4).
    auto cookRecover = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO(cookRecover.stderrText);
    REQUIRE(cookRecover.code == 0);
    REQUIRE(fs::is_regular_file(outDir / "simtest.cloth"));

    fs::remove(expDir / "simtest-cloth.json");
    fs::remove(expDir / "simtest-cloth.glb");
    const fs::path clothPath = outDir / "simtest.cloth";
    fs::remove(clothPath);
    fs::create_directory(clothPath);
    { std::ofstream f(clothPath / "lock"); f << "x"; }
    auto cookStaleBlocked = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO("stdout: " << cookStaleBlocked.stdoutText << "\nstderr: " << cookStaleBlocked.stderrText);
    CHECK(cookStaleBlocked.code != 0);
    CHECK(cookStaleBlocked.stderrText.find("Cannot remove old") != std::string::npos);
    CHECK(cookStaleBlocked.stderrText.find("simtest.cloth") != std::string::npos);
    fs::remove_all(clothPath);

    // 3. Also verify blocked removal of old simtest.cloth when rig WOULD change fails BEFORE overwriting rig (L3/L6).
    auto gen2 = runCmd({pythonExe(), genScript.string(), "--out", srcDir.string(),
                        "--guides", "40", "--strands", "120", "--cloth-preset", "small",
                        "--layout", "assembled_cards"}, tmp.path);
    REQUIRE(gen2.code == 0);
    auto cookSplit = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    REQUIRE(cookSplit.code == 0);
    const auto rigSplit = readRawBytes(outDir / "simtest.rig");
    fs::remove(expDir / "simtest-groom.json");
    fs::remove(expDir / "simtest-groom.bin");
    fs::remove(clothPath);
    fs::create_directory(clothPath);
    { std::ofstream f(clothPath / "lock"); f << "x"; }
    auto cookPreRigFail = runCmd({cooker.string(), srcDir.string(), outDir.string()}, tmp.path);
    INFO("stderr: " << cookPreRigFail.stderrText);
    CHECK(cookPreRigFail.code != 0);
    CHECK(cookPreRigFail.stderrText.find("Cannot remove old") != std::string::npos);
    CHECK(cookPreRigFail.stderrText.find("simtest.cloth") != std::string::npos);
    CHECK(readRawBytes(outDir / "simtest.rig") == rigSplit);
    fs::remove_all(clothPath);
}
