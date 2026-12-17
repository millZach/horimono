#pragma once
#include <glm/vec4.hpp>
#include <vector>

namespace tatara {
// Builds the packed skin LUT uploaded to Binding::skinLut:
//   [0 .. 513]     : 257 rows x 2 float4s of 7-tap 1D marginal Christensen-Burley
//                    diffusion weights for d_px in [0, 4] (offsets 0, +-1, +-2, +-3, +-5, +-8, +-12).
//   [514 .. 4609]  : 64x64 table of dual-lobe height-correlated Smith GGX directional
//                    albedo basis (A1, B1, A2, B2) over r in [0,1], mu in [0,1]
//                    such that e_i(mu, r, f0) = f0 * A_i + B_i.
//   [4610 .. 4673] : 64-entry cosine-averaged (Abar, Bbar, 0, 0) over r in [0,1]
//                    such that ebar(r, f0) = f0 * Abar + Bbar.
std::vector<glm::vec4> buildSkinLut();
} // namespace tatara
