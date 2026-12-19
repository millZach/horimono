#include "hair_render.hpp"
#include "cooked.hpp"
#include <tatara/assets.hpp>
#include <tatara/camera.hpp>
#include <tatara/sim.hpp>
#include <doctest/doctest.h>
#include <glm/gtc/matrix_transform.hpp>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace tatara;
namespace fs = std::filesystem;

namespace {
struct HairTestTempDir {
    fs::path path;
    explicit HairTestTempDir(const std::string& name) : path(fs::current_path() / ("hair_render_tmp_" + name)) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }
    ~HairTestTempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string quoteShellArg(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else out += c;
    }
    out += "\"";
    return out;
}

int runSubprocess(const std::vector<std::string>& args, const fs::path& workDir, std::string& errOut) {
    const fs::path outPath = workDir / "stdout.txt";
    const fs::path errPath = workDir / "stderr.txt";
    std::string cmd;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i) cmd += ' ';
        cmd += quoteShellArg(args[i]);
    }
    cmd += " > " + quoteShellArg(outPath.string()) + " 2> " + quoteShellArg(errPath.string());
#ifdef _WIN32
    cmd = "\"" + cmd + "\"";
#endif
    const int rc = std::system(cmd.c_str());
    std::ifstream ef(errPath, std::ios::binary);
    std::ostringstream ss;
    if (ef) ss << ef.rdbuf();
    errOut = ss.str();
    return rc;
}

fs::path findRepoRootForHairTest() {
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

fs::path findCookerForHairTest() {
#ifdef _WIN32
    const char* exe = "tatara-cook.exe";
#else
    const char* exe = "tatara-cook";
#endif
    const fs::path p = fs::current_path() / exe;
    REQUIRE(fs::is_regular_file(p));
    return p;
}

std::string pythonCmdForHairTest() {
#ifdef _WIN32
    return "python";
#else
    return "python3";
#endif
}
} // namespace

// Unit tests for CPU policy helpers and CPU reference formulas in engine/src/hair_render.cpp.
// Note: resolveHairCoverage / hairDomBinIndex / hairDomStrandOpticalDepth /
// hairDomSegmentStepOpticalDepth / hairDomTransmittance are C++ reference implementations
// of the ADR 0014 / HLSL formulas, not the compiled shaders themselves. Live GPU checks in
// tools/sim_bench/strip_hair_render.cpp validate layouts, non-finite recovery, crop bounds,
// temporal age across scale steps, and odd-column wisp indirect hits, not numeric parity
// against these C++ copies.

TEST_CASE("hair_render: coverage weighting reference prevents thin bright wisp 40x over-weighting") {
    // ADR 0014 / C6: an 80 um wisp at 4.0 m covers 0.024 px in front of a dense dark lock (tau = 4.0).
    // Naive normalization (frontColor * A) gives ~0.98 (over 22x-40x too bright).
    const glm::vec3 brightWisp{1.0f, 0.90f, 0.80f};
    const glm::vec3 darkBulk{0.02f, 0.018f, 0.018f};
    const float wispCov = 0.024f;
    const float totalTau = 4.0f;
    const float expectedA = 1.0f - std::exp(-totalTau);

    std::array<HairCoverageSample, 1> samples{{
        {brightWisp, wispCov, 0.85f, true},
    }};
    const HairCoverageResult res = resolveHairCoverage(samples, totalTau, darkBulk);

    CHECK(res.alpha == doctest::Approx(expectedA).epsilon(1e-5));
    CHECK(res.frontWeight == doctest::Approx(wispCov).epsilon(1e-5));
    CHECK(res.residualWeight == doctest::Approx(expectedA - wispCov).epsilon(1e-5));
    CHECK(res.tauRest > 3.9f);

    const glm::vec3 exact = wispCov * brightWisp + (expectedA - wispCov) * darkBulk;
    CHECK(res.premulColor.r == doctest::Approx(exact.r).epsilon(1e-4));
    CHECK(res.premulColor.g == doctest::Approx(exact.g).epsilon(1e-4));
    CHECK(res.premulColor.b == doctest::Approx(exact.b).epsilon(1e-4));
    // Verify it is at least 15x darker than the naive brightWisp * A error (~0.98).
    CHECK(res.premulColor.r < 0.06f);
}

TEST_CASE("hair_render: isolated wisp over sky keeps full physical coverage and zero bulk bleed") {
    const glm::vec3 wispCol{0.6f, 0.45f, 0.35f};
    const float cov = 0.024f;
    const float tau = -std::log(1.0f - cov);
    std::array<HairCoverageSample, 1> samples{{
        {wispCol, cov, 0.7f, true},
    }};
    const HairCoverageResult res = resolveHairCoverage(samples, tau, {0.01f, 0.01f, 0.01f});
    CHECK(res.alpha == doctest::Approx(cov).epsilon(1e-5));
    CHECK(res.frontWeight == doctest::Approx(cov).epsilon(1e-5));
    CHECK(res.residualWeight == doctest::Approx(0.0f).epsilon(1e-5));
    CHECK(res.premulColor.r == doctest::Approx(cov * wispCol.r).epsilon(1e-5));
}

TEST_CASE("hair_render: front-to-back ordering is invariant to sample permutation and rejects NaNs") {
    const HairCoverageSample nearBright{{1.0f, 0.2f, 0.1f}, 0.25f, 0.90f, true};
    const HairCoverageSample farDark{{0.05f, 0.05f, 0.05f}, 0.30f, 0.60f, false};
    const std::array<HairCoverageSample, 2> orderA{nearBright, farDark};
    const std::array<HairCoverageSample, 2> orderB{farDark, nearBright};
    const glm::vec3 bulk{0.02f, 0.02f, 0.02f};

    const auto a = resolveHairCoverage(orderA, 2.5f, bulk);
    const auto b = resolveHairCoverage(orderB, 2.5f, bulk);
    CHECK(a.premulColor.r == doctest::Approx(b.premulColor.r).epsilon(1e-5));
    CHECK(a.premulColor.g == doctest::Approx(b.premulColor.g).epsilon(1e-5));
    CHECK(a.premulColor.b == doctest::Approx(b.premulColor.b).epsilon(1e-5));
    CHECK(a.frontWeight == doctest::Approx(1.0f - (1.0f - 0.25f) * (1.0f - 0.30f)).epsilon(1e-5));

    // Poisoned NaN / Inf inputs must stay finite and zero-safe.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::array<HairCoverageSample, 2> badSamples{{
        {{qnan, inf, 1.0f}, 0.5f, 0.8f, false},
        {{0.1f, 0.1f, 0.1f}, qnan, 0.7f, false},
    }};
    const auto safeRes = resolveHairCoverage(badSamples, qnan, {qnan, -inf, 0.0f});
    CHECK(std::isfinite(safeRes.alpha));
    CHECK(std::isfinite(safeRes.premulColor.r));
    CHECK(std::isfinite(safeRes.premulColor.g));
    CHECK(std::isfinite(safeRes.premulColor.b));
    CHECK(safeRes.alpha == 0.0f);
    CHECK(safeRes.premulColor == glm::vec3(0.0f));
}

TEST_CASE("hair_render: DOM interval choice and unbiased post-log weighting") {
    // 4 front-relative intervals: 2 mm, 8 mm, 32 mm, 500 mm (ADR 0014).
    CHECK(hairDomBinIndex(-0.01f) == 0u);
    CHECK(hairDomBinIndex(0.0f) == 0u);
    CHECK(hairDomBinIndex(0.00199f) == 0u);
    CHECK(hairDomBinIndex(0.002f) == 1u);
    CHECK(hairDomBinIndex(0.00799f) == 1u);
    CHECK(hairDomBinIndex(0.008f) == 2u);
    CHECK(hairDomBinIndex(0.03199f) == 2u);
    CHECK(hairDomBinIndex(0.032f) == 3u);
    CHECK(hairDomBinIndex(0.499f) == 3u);
    CHECK(hairDomBinIndex(2.0f) == 3u);
    CHECK(hairDomBinIndex(std::numeric_limits<float>::quiet_NaN()) == 0u);

    // Unbiased post-log weighting avoids the +46%..+53% pre-log bias of scaling alpha before -ln(1 - alpha).
    const float alphaOne = 0.08f;
    const uint32_t stride = 8u;
    const float expectedDenseTau = 8.0f * (-std::log(1.0f - alphaOne));
    const float biasedPreLogTau = -std::log(1.0f - std::min(0.99f, 8.0f * alphaOne));
    const float denseTau = hairDomStrandOpticalDepth(alphaOne, stride, false);
    const float wispTau = hairDomStrandOpticalDepth(alphaOne, stride, true);

    CHECK(denseTau == doctest::Approx(expectedDenseTau).epsilon(1e-5));
    CHECK(biasedPreLogTau > denseTau * 1.45f); // Confirms the >45% pre-log bias is avoided.
    // Hero wisps stay at unit weight 1.0 regardless of dense strand stride.
    CHECK(wispTau == doctest::Approx(-std::log(1.0f - alphaOne)).epsilon(1e-5));
    CHECK(hairDomStrandOpticalDepth(std::numeric_limits<float>::quiet_NaN(), 8u, false) == 0.0f);

    // Current hair_dom.hlsl half-open midpoint arc-length weighting reference:
    // total integrated optical depth across a segment's projected footprint (steps * tauStep * texelArea)
    // stays close across DOM 512 (texel 1.25 mm) vs DOM 256 (texel 2.50 mm) without double-counting joints.
    const float diamM = 90e-6f;
    const float segWorldM = 0.015f;
    const float texel512 = 0.00125f;
    const float texel256 = 0.00250f;
    uint32_t steps512 = 0u, steps256 = 0u;
    const float tauStep512 = hairDomSegmentStepOpticalDepth(diamM, segWorldM / texel512, texel512, 8u, false, &steps512);
    const float tauStep256 = hairDomSegmentStepOpticalDepth(diamM, segWorldM / texel256, texel256, 8u, false, &steps256);
    CHECK(steps512 == 12u);
    CHECK(steps256 == 6u);
    const float integrated512 = static_cast<float>(steps512) * tauStep512 * (texel512 * texel512);
    const float integrated256 = static_cast<float>(steps256) * tauStep256 * (texel256 * texel256);
    CHECK(integrated256 == doctest::Approx(integrated512).epsilon(0.05));

    // Piecewise-linear continuous transmittance across bin boundaries.
    const std::array<float, 4> bins{0.2f, 0.4f, 0.8f, 1.6f};
    CHECK(hairDomTransmittance(0.0f, bins) == doctest::Approx(1.0f));
    CHECK(hairDomTransmittance(0.001f, bins) == doctest::Approx(std::exp(-0.1f)).epsilon(1e-5));
    CHECK(hairDomTransmittance(0.002f, bins) == doctest::Approx(std::exp(-0.2f)).epsilon(1e-5));
    CHECK(hairDomTransmittance(0.008f, bins) == doctest::Approx(std::exp(-0.6f)).epsilon(1e-5));
    CHECK(hairDomTransmittance(0.032f, bins) == doctest::Approx(std::exp(-1.4f)).epsilon(1e-5));
    CHECK(hairDomTransmittance(0.500f, bins) == doctest::Approx(std::exp(-3.0f)).epsilon(1e-5));
    CHECK(hairDomTransmittance(1.500f, bins) == doctest::Approx(std::exp(-3.0f)).epsilon(1e-5));
}

TEST_CASE("hair_render: strand-count prefix, width compensation, and DOM ladder") {
    const auto full = resolveHairLod({50000u, UINT32_MAX, 512u, 8u});
    CHECK(full.activeStrands == 50000u);
    CHECK(full.denseWidthScale == doctest::Approx(1.0f));
    CHECK(full.domSize == 512u);
    CHECK(full.domStride == 8u);

    const auto mid = resolveHairLod({50000u, 35000u, 512u, 8u});
    CHECK(mid.activeStrands == 35000u);
    CHECK(mid.denseWidthScale == doctest::Approx(50000.0f / 35000.0f).epsilon(1e-4));

    const auto follow = resolveHairLod({50000u, 20000u, 256u, 8u});
    CHECK(follow.activeStrands == 20000u);
    CHECK(follow.denseWidthScale == doctest::Approx(1.8f)); // Capped at 1.8x
    CHECK(follow.domSize == 256u);

    const auto farLod = resolveHairLod({50000u, 10000u, 0u, 0u});
    CHECK(farLod.activeStrands == 10000u);
    CHECK(farLod.denseWidthScale == doctest::Approx(1.8f));
    CHECK(farLod.domSize == 0u);
    CHECK(farLod.domStride == 1u);

    const auto empty = resolveHairLod({50000u, 0u, 512u, 8u});
    CHECK(empty.activeStrands == 0u);
    CHECK(empty.denseWidthScale == doctest::Approx(1.0f));
}

TEST_CASE("hair_render: proxy BLAS rebuild tracker follows ADR 0014 1.5x 3-frame rule") {
    ProxyRebuildTracker t{};
    // Initial frame always triggers a full build.
    CHECK(t.shouldRebuild(2.0f, 100u) == true);
    CHECK(t.baselineArea == doctest::Approx(2.0f));

    // Normal refit stays below 1.5x -> no rebuild.
    CHECK(t.shouldRebuild(2.8f, 100u) == false);
    CHECK(t.shouldRebuild(3.0f, 100u) == false);

    // 2-frame spike above 1.5x followed by recovery does not rebuild.
    CHECK(t.shouldRebuild(3.2f, 100u) == false);
    CHECK(t.shouldRebuild(3.3f, 100u) == false);
    CHECK(t.shouldRebuild(2.5f, 100u) == false);
    CHECK(t.inflatedFrames == 0u);

    // 3 consecutive frames above 1.5x triggers full rebuild and updates baseline.
    CHECK(t.shouldRebuild(3.1f, 100u) == false);
    CHECK(t.shouldRebuild(3.2f, 100u) == false);
    CHECK(t.shouldRebuild(3.4f, 100u) == true);
    CHECK(t.baselineArea == doctest::Approx(3.4f));
    CHECK(t.inflatedFrames == 0u);

    // Topology change triggers immediate rebuild.
    CHECK(t.shouldRebuild(3.4f, 101u) == true);

    // Non-finite area is ignored safely.
    CHECK(t.shouldRebuild(std::numeric_limits<float>::quiet_NaN(), 101u) == false);
}

TEST_CASE("hair_render: screen crop is 8x8 aligned, tighter at follow distance, empty off-screen") {
    const glm::mat4 head = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 1.655f, 0.0f));
    const glm::vec3 lo{-0.20f, -0.28f, -0.20f};
    const glm::vec3 hi{0.20f, 0.18f, 0.20f};

    Camera camClose;
    camClose.eye = {0.0f, 1.63f, 0.70f};
    camClose.verticalFov = 37.0f;
    camClose.aimAt({0.0f, 1.62f, 0.0f});
    const auto cClose = computeHairScreenCrop(camClose.viewProjection(16.0f / 9.0f), head, lo, hi, 1920u, 1080u);
    CHECK(cClose.z > 0u);
    CHECK(cClose.w > 0u);
    CHECK((cClose.x % 8u) == 0u);
    CHECK((cClose.y % 8u) == 0u);
    CHECK(cClose.x + cClose.z <= 1920u);
    CHECK(cClose.y + cClose.w <= 1080u);

    Camera camFollow;
    camFollow.eye = {0.0f, 1.63f, 4.00f};
    camFollow.verticalFov = 48.0f;
    camFollow.aimAt({0.0f, 1.62f, 0.0f});
    const auto cFollow = computeHairScreenCrop(camFollow.viewProjection(16.0f / 9.0f), head, lo, hi, 1920u, 1080u);
    CHECK(cFollow.z > 0u);
    CHECK(cFollow.w > 0u);
    CHECK(cFollow.z * cFollow.w < cClose.z * cClose.w / 4u);

    // Camera looking away -> empty crop (behind camera).
    Camera camAway;
    camAway.eye = {0.0f, 1.63f, 4.00f};
    camAway.verticalFov = 48.0f;
    camAway.aimAt({0.0f, 1.63f, 10.0f});
    const auto cAway = computeHairScreenCrop(camAway.viewProjection(16.0f / 9.0f), head, lo, hi, 1920u, 1080u);
    CHECK(cAway.z == 0u);
    CHECK(cAway.w == 0u);

    // Off each of the four screen edges (left, right, top, bottom) while still in front of the camera -> empty crop.
    const glm::mat4 vpFollow = camFollow.viewProjection(16.0f / 9.0f);
    const glm::mat4 headOffLeft = glm::translate(glm::mat4(1.0f), glm::vec3(-6.0f, 1.655f, 0.0f));
    const glm::mat4 headOffRight = glm::translate(glm::mat4(1.0f), glm::vec3(6.0f, 1.655f, 0.0f));
    const glm::mat4 headOffTop = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 5.5f, 0.0f));
    const glm::mat4 headOffBottom = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -2.5f, 0.0f));

    const auto cLeft = computeHairScreenCrop(vpFollow, headOffLeft, lo, hi, 1920u, 1080u);
    const auto cRight = computeHairScreenCrop(vpFollow, headOffRight, lo, hi, 1920u, 1080u);
    const auto cTop = computeHairScreenCrop(vpFollow, headOffTop, lo, hi, 1920u, 1080u);
    const auto cBottom = computeHairScreenCrop(vpFollow, headOffBottom, lo, hi, 1920u, 1080u);
    CHECK(cLeft == glm::uvec4(0u, 0u, 0u, 0u));
    CHECK(cRight == glm::uvec4(0u, 0u, 0u, 0u));
    CHECK(cTop == glm::uvec4(0u, 0u, 0u, 0u));
    CHECK(cBottom == glm::uvec4(0u, 0u, 0u, 0u));
}

TEST_CASE("hair_render: DOM radius quantization steps cleanly with shrink hysteresis") {
    // Initial quantization rounds up to fixed 4 cm steps.
    const float r0 = quantizeHairDomRadius(0.31f, 0.0f);
    CHECK(r0 == doctest::Approx(0.32f));

    // Small wind/bounds fluctuations within [r0 - 0.055, r0] keep the exact same radius (0 texel-size swim).
    CHECK(quantizeHairDomRadius(0.319f, r0) == doctest::Approx(r0));
    CHECK(quantizeHairDomRadius(0.295f, r0) == doctest::Approx(r0));
    CHECK(quantizeHairDomRadius(0.270f, r0) == doctest::Approx(r0)); // 0.32 - 0.27 = 0.050 < 0.055

    // Exceeding current step grows immediately to the next 4 cm step.
    const float r1 = quantizeHairDomRadius(0.33f, r0);
    CHECK(r1 == doctest::Approx(0.36f));

    // Oscillating 3 cm down and back up stays locked at r1.
    CHECK(quantizeHairDomRadius(0.31f, r1) == doctest::Approx(r1));
    CHECK(quantizeHairDomRadius(0.35f, r1) == doctest::Approx(r1));

    // Shrinking past step + hysteresis (0.36 - 0.055 = 0.305) steps back down cleanly.
    const float r2 = quantizeHairDomRadius(0.29f, r1);
    CHECK(r2 == doctest::Approx(0.32f));

    // Non-finite input stays safe and clamped.
    CHECK(std::isfinite(quantizeHairDomRadius(std::numeric_limits<float>::quiet_NaN(), r2)));
}

TEST_CASE("hair_render: resolveHairLod prefix preserves cooked groom region mix across LOD counts") {
    // Run resolveHairLod against a real cooked groom produced by tatara-cook so this test
    // exercises the actual cooker stratification order rather than synthetic modulo indices.
    HairTestTempDir tmp("prefix_lod");
    const fs::path srcDir = tmp.path / "src";
    const fs::path outDir = tmp.path / "cooked";
    const fs::path genScript = findRepoRootForHairTest() / "tools" / "make_sim_sources.py";
    const fs::path cooker = findCookerForHairTest();

    std::string errText;
    const int genRc = runSubprocess({pythonCmdForHairTest(), genScript.string(), "--out", srcDir.string(),
                                     "--guides", "300", "--guide-points", "16", "--strands", "10000",
                                     "--strand-points", "16", "--cloth-preset", "small"}, tmp.path, errText);
    INFO(errText);
    REQUIRE(genRc == 0);

    const int cookRc = runSubprocess({cooker.string(), srcDir.string(), outDir.string()}, tmp.path, errText);
    INFO(errText);
    REQUIRE(cookRc == 0);

    const fs::path groomPath = outDir / "simtest.groom";
    REQUIRE(fs::is_regular_file(groomPath));

    GroomAsset g;
    {
        cooked::Reader r(groomPath);
        cooked::groom(r, g);
        r.finish();
    }
    const uint32_t total = static_cast<uint32_t>(g.strands.size());
    REQUIRE(total == 10000u);

    const std::array<uint32_t, 3> regions{groomPinnedAtTie, groomBrushTail, groomHeroWisp};
    std::array<double, 3> fullShares{};
    for (size_t r = 0; r < regions.size(); ++r) {
        size_t cnt = 0;
        for (const auto& s : g.strands) if (s.flags == regions[r]) ++cnt;
        fullShares[r] = static_cast<double>(cnt) / static_cast<double>(total);
        CHECK(fullShares[r] > 0.10);
    }

    for (uint32_t target : {7000u, 4000u, 2000u}) {
        const auto lod = resolveHairLod({total, target, 256u, 8u});
        REQUIRE(lod.activeStrands == target);
        for (size_t r = 0; r < regions.size(); ++r) {
            size_t cnt = 0;
            for (uint32_t i = 0; i < lod.activeStrands; ++i) {
                if (g.strands[i].flags == regions[r]) ++cnt;
            }
            const double share = static_cast<double>(cnt) / static_cast<double>(lod.activeStrands);
            CHECK(std::abs(share - fullShares[r]) < 0.01);
        }
    }
}

TEST_CASE("hair_render: loadGroom resolves exclusive fallbackMeshIndex separate from brows and tie") {
    HairTestTempDir tmp("fallback_mesh");
    const fs::path srcDir = tmp.path / "src";
    const fs::path outDir = tmp.path / "cooked";
    const fs::path genScript = findRepoRootForHairTest() / "tools" / "make_sim_sources.py";
    const fs::path cooker = findCookerForHairTest();

    std::string errText;
    const int genRc = runSubprocess({pythonCmdForHairTest(), genScript.string(), "--out", srcDir.string(),
                                     "--layout", "separate", "--guides", "100", "--guide-points", "16",
                                     "--strands", "1000", "--strand-points", "16", "--cloth-preset", "small"},
                                    tmp.path, errText);
    INFO(errText);
    REQUIRE(genRc == 0);

    const int cookRc = runSubprocess({cooker.string(), srcDir.string(), outDir.string()}, tmp.path, errText);
    INFO(errText);
    REQUIRE(cookRc == 0);

    const fs::path rigPath = outDir / "simtest.rig";
    const fs::path groomPath = outDir / "simtest.groom";
    REQUIRE(fs::is_regular_file(rigPath));
    REQUIRE(fs::is_regular_file(groomPath));

    Scene scene;
    const Rig rig = loadRig(scene, rigPath);
    const GroomAsset groom = loadGroom(groomPath);
    CHECK(groom.skeletonKey == skeletonCompatibilityKey(rig.skeleton));
    REQUIRE(groom.fallbackMeshIndex != UINT32_MAX);
    REQUIRE(groom.fallbackMeshIndex < rig.objectCount);

    const size_t fallbackObj = rig.firstObject + groom.fallbackMeshIndex;
    const uint32_t fallbackMeshIdx = scene.objects.at(fallbackObj).mesh;
    const auto& fallbackMesh = scene.meshes.at(fallbackMeshIdx);
    REQUIRE(!fallbackMesh.vertices.empty());
    bool sawCardMat = false;
    for (const auto& v : fallbackMesh.vertices) {
        const std::string& mname = scene.materialNames.at(v.material);
        CHECK(mname == "m.hair-scalp");
        if (mname == "m.hair-scalp") sawCardMat = true;
    }
    CHECK(sawCardMat);

    // Brows and tie cord must live on separate rig objects that are never suppressed.
    bool sawBrowSeparate = false, sawTieSeparate = false;
    for (size_t k = 0; k < rig.objectCount; ++k) {
        if (k == groom.fallbackMeshIndex) continue;
        const auto& mesh = scene.meshes.at(scene.objects.at(rig.firstObject + k).mesh);
        for (const auto& v : mesh.vertices) {
            const std::string& mname = scene.materialNames.at(v.material);
            if (mname == "m.hair-brow") sawBrowSeparate = true;
            if (mname == "m.hair-tie") sawTieSeparate = true;
            CHECK(mname != "m.hair-scalp");
        }
    }
    CHECK(sawBrowSeparate);
    CHECK(sawTieSeparate);
}

TEST_CASE("hair_render: resolveHairDistanceTier FOV normalization and 5 percent hysteresis") {
    // Initial selection (no previous tier) at 45 deg reference FOV.
    auto d0 = resolveHairDistanceTier(1.49f, 45.f);
    CHECK(d0.tier == HairDistanceTier::close);
    CHECK(d0.activeStrandCount == 35000u);
    CHECK(d0.domSize == 512u);
    CHECK(d0.visible);

    auto d1 = resolveHairDistanceTier(1.51f, 45.f);
    CHECK(d1.tier == HairDistanceTier::follow);
    CHECK(d1.activeStrandCount == 20000u);
    CHECK(d1.domSize == 256u);
    CHECK(d1.visible);

    auto d2 = resolveHairDistanceTier(8.01f, 45.f);
    CHECK(d2.tier == HairDistanceTier::far);
    CHECK(d2.activeStrandCount == 10000u);
    CHECK(d2.domSize == 0u);
    CHECK(d2.visible);

    auto d3 = resolveHairDistanceTier(12.01f, 45.f);
    CHECK(d3.tier == HairDistanceTier::cards);
    CHECK(d3.activeStrandCount == 0u);
    CHECK(d3.domSize == 0u);
    CHECK(!d3.visible);

    // FOV normalization: 37 deg close camera extends close tier to ~1.86 m;
    // 55 deg wide camera triggers cards at ~9.5 m.
    CHECK(resolveHairDistanceTier(1.80f, 37.f).tier == HairDistanceTier::close);
    CHECK(resolveHairDistanceTier(1.90f, 37.f).tier == HairDistanceTier::follow);
    CHECK(resolveHairDistanceTier(9.40f, 55.f).tier == HairDistanceTier::far);
    CHECK(resolveHairDistanceTier(9.65f, 55.f).tier == HairDistanceTier::cards);

    // +/-5% hysteresis around 1.5 m (leave close > 1.575, re-enter close < 1.425).
    CHECK(resolveHairDistanceTier(1.57f, 45.f, HairDistanceTier::close, true).tier == HairDistanceTier::close);
    CHECK(resolveHairDistanceTier(1.58f, 45.f, HairDistanceTier::close, true).tier == HairDistanceTier::follow);
    CHECK(resolveHairDistanceTier(1.43f, 45.f, HairDistanceTier::follow, true).tier == HairDistanceTier::follow);
    CHECK(resolveHairDistanceTier(1.42f, 45.f, HairDistanceTier::follow, true).tier == HairDistanceTier::close);

    // +/-5% hysteresis around 8.0 m (leave follow > 8.40, re-enter follow < 7.60).
    CHECK(resolveHairDistanceTier(8.39f, 45.f, HairDistanceTier::follow, true).tier == HairDistanceTier::follow);
    CHECK(resolveHairDistanceTier(8.41f, 45.f, HairDistanceTier::follow, true).tier == HairDistanceTier::far);
    CHECK(resolveHairDistanceTier(7.61f, 45.f, HairDistanceTier::far, true).tier == HairDistanceTier::far);
    CHECK(resolveHairDistanceTier(7.59f, 45.f, HairDistanceTier::far, true).tier == HairDistanceTier::follow);

    // +/-5% hysteresis around 12.0 m (leave far > 12.60, re-enter strands < 11.40).
    CHECK(resolveHairDistanceTier(12.59f, 45.f, HairDistanceTier::far, true).tier == HairDistanceTier::far);
    CHECK(resolveHairDistanceTier(12.61f, 45.f, HairDistanceTier::far, true).tier == HairDistanceTier::cards);
    CHECK(resolveHairDistanceTier(11.41f, 45.f, HairDistanceTier::cards, true).tier == HairDistanceTier::cards);
    CHECK(resolveHairDistanceTier(11.39f, 45.f, HairDistanceTier::cards, true).tier == HairDistanceTier::far);

    // Multi-tier jumps land directly on the target tier in one call.
    CHECK(resolveHairDistanceTier(15.0f, 45.f, HairDistanceTier::close, true).tier == HairDistanceTier::cards);
    CHECK(resolveHairDistanceTier(1.0f, 45.f, HairDistanceTier::cards, true).tier == HairDistanceTier::close);
}
