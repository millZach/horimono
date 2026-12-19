#pragma once
// Single-exposure log-luminance eye adaptation (Draft ADR 0022).
// All constants below are first values for look review, not final tuned numbers.
#ifdef __cplusplus
#include <algorithm>
#include <cmath>
namespace tatara {
#endif

static const unsigned int eyeHistogramBins = 256u;
static const unsigned int eyeMeterStride = 8u;   // Eighth-res metering stride (32,400 samples at 1080p, <= 0.05 ms)
static const float eyeKeyGrey = 0.18f;           // Fallback mid-grey anchor when eye_anchor_log2 is omitted
static const float eyeAdaptStrength = 0.65f;     // Partial compensation so shade/night read as shade/night
static const float eyeMinLogLum = -10.0f;        // Histogram minimum log2(luminance) (~0.00098 linear)
static const float eyeMaxLogLum = 4.0f;          // Histogram maximum log2(luminance) (16.0 linear)
static const float eyeLowPercent = 0.10f;        // Bottom weighted mass trimmed before averaging
static const float eyeHighPercent = 0.90f;       // Upper bound of kept weighted mass (top 10% trimmed)
static const float eyeSkyWeight = 0.05f;         // Metering weight of sky pixels (depth == 0)
static const float eyeMinOffsetStops = -1.5f;    // Default minimum relative stop offset around exposure_stops
static const float eyeMaxOffsetStops = 4.0f;     // Default maximum relative stop offset around exposure_stops
static const float eyeTauDarken = 0.25f;         // Exponential time constant (s) moving darker (shade -> sun)
static const float eyeTauBrighten = 1.20f;       // Exponential time constant (s) moving brighter (sun -> shade)

struct EyeExposure {
    float exposure;      // exp2(adaptedStops)
    float adaptedStops;  // Current smoothed stops
    float meanLog2;      // Metered trimmed weighted mean log2(Y)
    float targetStops;   // Current clamped target stops
};

#ifdef __cplusplus
inline float eyeClampF(float x, float lo, float hi) { return std::clamp(x, lo, hi); }
inline float eyeExpF(float x) { return std::exp(x); }
inline float eyeLog2F(float x) { return std::log2(x); }
inline float eyeMaxF(float a, float b) { return std::max(a, b); }
#else
float eyeClampF(float x, float lo, float hi) { return clamp(x, lo, hi); }
float eyeExpF(float x) { return exp(x); }
float eyeLog2F(float x) { return log2(x); }
float eyeMaxF(float a, float b) { return max(a, b); }
#endif

inline float eyeDefaultAnchorLog2(float baseStops) {
    return eyeLog2F(eyeKeyGrey) - baseStops;
}

inline float eyeBinLog2(unsigned int bin) {
    return eyeMinLogLum + (float(bin) / float(eyeHistogramBins - 1u)) * (eyeMaxLogLum - eyeMinLogLum);
}

inline float eyeTargetStops(float baseStops, float anchorLog2, float meanLog2, float minOff, float maxOff) {
    return eyeClampF(baseStops + eyeAdaptStrength * (anchorLog2 - meanLog2),
                     baseStops + minOff, baseStops + maxOff);
}

inline float eyeSmoothStops(float prevStops, float targetStops, float dt, bool snap) {
    if (snap) return targetStops;
    const float tau = targetStops < prevStops ? eyeTauDarken : eyeTauBrighten;
    const float k = eyeExpF(-dt / eyeMaxF(tau, 1e-4f));
    return targetStops + (prevStops - targetStops) * k;
}

#ifdef __cplusplus
} // namespace tatara
#endif
