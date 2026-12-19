#include <doctest/doctest.h>
#include <tatara/eye_adapt.h>
#include <cmath>

using namespace tatara;

TEST_CASE("eye adaptation anchored partial compensation and range clamping") {
    const float base = 0.9f;
    const float fallback = eyeDefaultAnchorLog2(base);
    CHECK(fallback == doctest::Approx(std::log2(0.18f) - 0.9f));

    // At the anchor, adapted target matches the scene's authored exposure exactly.
    CHECK(eyeTargetStops(base, fallback, fallback, eyeMinOffsetStops, eyeMaxOffsetStops) == doctest::Approx(base));

    // Four stops darker than anchor lifts by adaptStrength * 4 stops, leaving shade darker than sun.
    CHECK(eyeTargetStops(base, -3.0f, -7.0f, eyeMinOffsetStops, eyeMaxOffsetStops)
          == doctest::Approx(base + eyeAdaptStrength * 4.0f));

    // Clamps cleanly to [base + minOff, base + maxOff], including pinned [0, 0].
    CHECK(eyeTargetStops(base, 0.0f, -10.0f, eyeMinOffsetStops, eyeMaxOffsetStops)
          == doctest::Approx(base + eyeMaxOffsetStops));
    CHECK(eyeTargetStops(base, -2.0f, 4.0f, eyeMinOffsetStops, eyeMaxOffsetStops)
          == doctest::Approx(base + eyeMinOffsetStops));
    CHECK(eyeTargetStops(base, -2.0f, -9.0f, 0.0f, 0.0f) == doctest::Approx(base));
}

TEST_CASE("eye adaptation smoothing is asymmetric, deterministic and snaps on cuts") {
    const float dt = 1.f / 60.f;
    // Cut snap reaches target on the exact same frame.
    CHECK(eyeSmoothStops(4.0f, 0.9f, dt, true) == doctest::Approx(0.9f));

    // Darkening (shade -> sun) moves faster per step than brightening (sun -> shade).
    const float darkened = eyeSmoothStops(3.0f, 1.0f, dt, false);
    const float brightened = eyeSmoothStops(1.0f, 3.0f, dt, false);
    CHECK(3.0f - darkened > brightened - 1.0f);
    CHECK(darkened == doctest::Approx(1.0f + 2.0f * std::exp(-dt / eyeTauDarken)));
    CHECK(brightened == doctest::Approx(3.0f - 2.0f * std::exp(-dt / eyeTauBrighten)));

    // Histogram bin centers span [eyeMinLogLum, eyeMaxLogLum].
    CHECK(eyeBinLog2(0u) == doctest::Approx(eyeMinLogLum));
    CHECK(eyeBinLog2(eyeHistogramBins - 1u) == doctest::Approx(eyeMaxLogLum));
}
