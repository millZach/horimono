#include "skin_lut.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace tatara {
namespace {
double burleyH(double x, double d) {
    if (d <= 0.0) return x > 0.0 ? 0.0 : 0.5;
    if (x <= 0.0) return 0.5;
    constexpr int angles = 256;
    constexpr double step = (0.5 * std::numbers::pi) / angles;
    double sum = 0.0;
    for (int i = 0; i < angles; ++i) {
        const double theta = (static_cast<double>(i) + 0.5) * step;
        const double u = (x / std::cos(theta)) / d;
        if (u < 80.0) sum += 0.25 * (std::exp(-u) + 3.0 * std::exp(-u / 3.0));
    }
    return sum * step / std::numbers::pi;
}

// Integrate the F0-linear basis (A, B) of height-correlated Smith GGX over the hemisphere:
//   F(vh) = f0 * (1 - k5) + k5, where k5 = (1 - vh)^5.
std::pair<float, float> ggxBasis(double muV, double r) {
    const double alpha = std::max(0.003, r * r);
    const double a2 = alpha * alpha;
    const double nv = std::max(1e-4, muV);
    const double sinV = std::sqrt(std::max(0.0, 1.0 - nv * nv));
    constexpr int nTheta = 36;
    constexpr int nPhi = 48;
    constexpr double dMu = 1.0 / nTheta;
    constexpr double dPhi = std::numbers::pi / nPhi;
    double sumA = 0.0, sumB = 0.0;
    for (int it = 0; it < nTheta; ++it) {
        const double nl = (static_cast<double>(it) + 0.5) * dMu;
        const double sinL = std::sqrt(std::max(0.0, 1.0 - nl * nl));
        const double vDenom = nl * std::sqrt(nv * nv * (1.0 - a2) + a2) +
                              nv * std::sqrt(nl * nl * (1.0 - a2) + a2);
        const double vis = 0.5 / std::max(1e-7, vDenom);
        double rowA = 0.0, rowB = 0.0;
        for (int ip = 0; ip < nPhi; ++ip) {
            const double phi = (static_cast<double>(ip) + 0.5) * dPhi;
            const double hx = sinV + sinL * std::cos(phi);
            const double hy = sinL * std::sin(phi);
            const double hz = nv + nl;
            const double invH = 1.0 / std::sqrt(hx * hx + hy * hy + hz * hz);
            const double nh = hz * invH;
            const double vh = std::clamp((sinV * hx + nv * hz) * invH, 0.0, 1.0);
            const double q = nh * nh * (a2 - 1.0) + 1.0;
            const double D = a2 / (std::numbers::pi * q * q);
            const double w = D * vis * nl;
            const double k = 1.0 - vh;
            const double k2 = k * k;
            const double k5 = k2 * k2 * k;
            rowA += w * (1.0 - k5);
            rowB += w * k5;
        }
        sumA += 2.0 * rowA * dPhi * dMu;
        sumB += 2.0 * rowB * dPhi * dMu;
    }
    return {static_cast<float>(sumA), static_cast<float>(sumB)};
}
} // namespace

std::vector<glm::vec4> buildSkinLut() {
    std::vector<glm::vec4> out;
    out.reserve(514 + 64 * 64 + 64 + 514);

    auto appendBurleyTable = [&](const std::array<double, 7>& edges, double maxD) {
        for (int i = 0; i <= 256; ++i) {
            const double d = maxD * static_cast<double>(i) / 256.0;
            if (i == 0) {
                out.emplace_back(1.f, 0.f, 0.f, 0.f);
                out.emplace_back(0.f, 0.f, 0.f, 0.f);
                continue;
            }
            std::array<double, 7> h{};
            for (size_t k = 0; k < edges.size(); ++k) h[k] = burleyH(edges[k], d);
            const double invNorm = 1.0 / std::max(1e-7, 1.0 - 2.0 * h.back());
            const float w0 = static_cast<float>((1.0 - 2.0 * h[0]) * invNorm);
            const float w1 = static_cast<float>((h[0] - h[1]) * invNorm);
            const float w2 = static_cast<float>((h[1] - h[2]) * invNorm);
            const float w3 = static_cast<float>((h[2] - h[3]) * invNorm);
            const float w4 = static_cast<float>((h[3] - h[4]) * invNorm);
            const float w5 = static_cast<float>((h[4] - h[5]) * invNorm);
            const float w6 = static_cast<float>((h[5] - h[6]) * invNorm);
            out.emplace_back(w0, w1, w2, w3);
            out.emplace_back(w4, w5, w6, 0.f);
        }
    };

    // 1. 257-row standard Burley 1D marginal kernel table for dpx in [0, 4], offsets +/-[1,2,3,5,8,12].
    appendBurleyTable({0.5, 1.5, 2.5, 4.0, 6.5, 10.0, 14.5}, 4.0);

    // 2. 64x64 dual-lobe directional albedo basis (A1, B1, A2, B2) and 64-entry cosine average.
    std::array<glm::vec4, 64> avg{};
    for (int ir = 0; ir < 64; ++ir) {
        const double r = static_cast<double>(ir) / 63.0;
        const double r1 = std::max(0.26, 0.90 * r);
        const double r2 = std::min(1.0, std::sqrt(r * r + 0.24));
        double sumA = 0.0, sumB = 0.0, sumW = 0.0;
        for (int im = 0; im < 64; ++im) {
            const double mu = static_cast<double>(im) / 63.0;
            const auto [a1, b1] = ggxBasis(mu, r1);
            const auto [a2, b2] = ggxBasis(mu, r2);
            out.emplace_back(a1, b1, a2, b2);
            const double trap = (im == 0 || im == 63) ? 0.5 : 1.0;
            const double w = 2.0 * mu * trap / 63.0;
            sumA += w * (0.65 * a1 + 0.35 * a2);
            sumB += w * (0.65 * b1 + 0.35 * b2);
            sumW += w;
        }
        avg[static_cast<size_t>(ir)] = {static_cast<float>(sumA / sumW), static_cast<float>(sumB / sumW), 0.f, 0.f};
    }
    for (const auto& row : avg) out.push_back(row);

    // 3. 257-row close-up wide Burley 1D marginal kernel table for dpx in [0, 12], offsets +/-[1,3,6,11,19,33].
    appendBurleyTable({0.5, 2.0, 4.5, 8.5, 15.0, 26.0, 40.0}, 12.0);
    return out;
}
} // namespace tatara
