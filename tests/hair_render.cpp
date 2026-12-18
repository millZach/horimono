#include "hair_render.hpp"
#include <tatara/camera.hpp>
#include <doctest/doctest.h>
#include <glm/gtc/matrix_transform.hpp>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

using namespace tatara;

// Unit tests for CPU policy helpers and CPU reference formulas in engine/src/hair_render.cpp.
// Note: resolveHairCoverage / hairDomBinIndex / hairDomStrandOpticalDepth / hairDomTransmittance
// are C++ reference implementations of the ADR 0014 math; live HLSL shader behavior is checked via
// GPU readback tests in tools/sim_bench/strip_hair_render.cpp.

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

    // Camera looking away -> empty crop.
    Camera camAway;
    camAway.eye = {0.0f, 1.63f, 4.00f};
    camAway.verticalFov = 48.0f;
    camAway.aimAt({0.0f, 1.63f, 10.0f});
    const auto cAway = computeHairScreenCrop(camAway.viewProjection(16.0f / 9.0f), head, lo, hi, 1920u, 1080u);
    CHECK(cAway.z == 0u);
    CHECK(cAway.w == 0u);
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

TEST_CASE("hair_render: stratified strand prefix preserves region mix across LOD counts") {
    // Verify that when dense strands are interleaved across regions (as required by ADR 0014),
    // any active prefix resolved by resolveHairLod preserves every region's share within 1%.
    constexpr uint32_t kTotal = 50000u;
    constexpr uint32_t kRegions = 5u;
    std::vector<uint32_t> regionOf(kTotal);
    for (uint32_t i = 0; i < kTotal; ++i) regionOf[i] = i % kRegions;

    for (uint32_t target : {35000u, 20000u, 10000u}) {
        const auto lod = resolveHairLod({kTotal, target, 256u, 8u});
        std::array<uint32_t, kRegions> counts{};
        for (uint32_t i = 0; i < lod.activeStrands; ++i) ++counts[regionOf[i]];
        const double expected = static_cast<double>(lod.activeStrands) / static_cast<double>(kRegions);
        for (uint32_t c : counts) {
            CHECK(std::abs(static_cast<double>(c) - expected) <= 1.0);
        }
    }
}
