#include "bench_vk.hpp"
#include <cmath>
#include <random>

namespace bench {
namespace {
struct SimParams {
    glm::mat4 rotCurrToPrev;
    glm::mat4 headCurrInv;
    glm::vec4 headAccel;      // xyz, dt
    glm::vec4 headAngVel;     // xyz, substeps
    glm::vec4 windAndGravity; // xyz, g
    glm::vec4 bindGravity;    // xyz, zeta
    uint32_t guideCount;
    uint32_t pointsPerGuide;
    uint32_t capsuleCount;
    uint32_t strandCount;
    uint32_t pointsPerStrand;
    uint32_t enableVolume;
    float accelCap;
    float velCap;
};

glm::vec4 quatFromBasis(glm::vec3 x, glm::vec3 y, glm::vec3 z) {
    glm::mat3 m(x, y, z);
    glm::quat q = glm::normalize(glm::quat_cast(m));
    return {q.x, q.y, q.z, q.w};
}

GroomAsset makeSyntheticGroom(uint32_t numGuides, uint32_t ptsPerGuide, uint32_t numStrands, uint32_t ptsPerStrand) {
    std::mt19937 rng(20261217u ^ (numGuides * 7919u) ^ (ptsPerGuide * 101u));
    auto uni = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };

    GroomAsset g;
    g.rootJoint = 5;
    g.tieJoint = 4;
    g.bindGravity = {0.f, -9.81f, 0.f};

    // 6 head/neck/shoulder capsules in head-local coordinates (head center = origin).
    g.colliders = {
        {{0.f, 0.00f, 0.005f}, 0.094f, {0.f, -0.040f, 0.015f}, 0.082f, 5, colliderHair, 0.30f},
        {{0.f, -0.090f, 0.032f}, 0.062f, {0.f, -0.110f, 0.042f}, 0.048f, 5, colliderHair, 0.30f},
        {{0.f, -0.185f, -0.010f}, 0.060f, {0.f, -0.090f, 0.000f}, 0.056f, 4, colliderHair, 0.32f},
        {{0.f, -0.415f, 0.000f}, 0.145f, {0.f, -0.225f, -0.005f}, 0.160f, 3, colliderHair, 0.35f},
        {{0.095f, -0.220f, -0.010f}, 0.072f, {0.195f, -0.245f, -0.015f}, 0.058f, 6, colliderHair, 0.35f},
        {{-0.095f, -0.220f, -0.010f}, 0.072f, {-0.195f, -0.245f, -0.015f}, 0.058f, 7, colliderHair, 0.35f},
    };

    constexpr float headR = 0.098f;
    const glm::vec3 tiePos{0.f, -0.090f, -0.092f};
    constexpr uint32_t numClumps = 64;
    std::vector<std::vector<uint32_t>> clumpMembers(numClumps);
    std::vector<std::vector<glm::vec3>> guideXyz(numGuides);
    std::vector<std::vector<glm::vec3>> guideU(numGuides), guideV(numGuides);

    g.guides.reserve(numGuides);
    g.guidePoints.reserve(size_t(numGuides) * ptsPerGuide);

    for (uint32_t gi = 0; gi < numGuides; ++gi) {
        const float uReg = static_cast<float>(gi) / static_cast<float>(std::max(1u, numGuides));
        const uint32_t clump = (uReg < 0.62f) ? (gi % 40u) : (uReg < 0.80f ? 40u + (gi % 12u) : 52u + (gi % 12u));
        std::vector<glm::vec3> pts(ptsPerGuide);
        uint32_t flags = 0;
        float omega = 0.f, beta = 0.f, bendComp = 0.f;

        if (uReg < 0.62f) {
            float az = uni(-3.0f, 3.0f);
            float el = uni(0.22f, 1.38f);
            glm::vec3 root{headR * std::cos(el) * std::sin(az), headR * std::sin(el) + 0.005f,
                           headR * std::cos(el) * std::cos(az)};
            float phase = static_cast<float>(clump) * 0.61f + uni(-0.3f, 0.3f);
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1);
                glm::vec3 lin = glm::mix(root, tiePos, s);
                glm::vec3 dir = glm::normalize(lin);
                float loft = 0.008f + 0.016f * std::sin(3.14159265f * s) + 0.005f * std::sin(9.42478f * s + phase);
                pts[k] = dir * std::max(glm::length(lin), headR + loft);
                pts[k].x += 0.004f * std::cos(4.f * s + phase) * std::sin(3.14159265f * s);
            }
            flags = groomPinnedAtTie;
            omega = 6.2831853f * uni(7.f, 11.f);
            beta = uni(0.18f, 0.35f);
            bendComp = 1.5e-4f;
        } else if (uReg < 0.80f) {
            float ang = uni(0.f, 6.2831853f);
            float rad = uni(0.003f, 0.012f);
            glm::vec3 root{tiePos.x + rad * std::cos(ang), tiePos.y + rad * std::sin(ang) * 0.6f, tiePos.z - 0.004f};
            float tLen = uni(0.11f, 0.16f);
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1);
                pts[k] = {root.x + rad * std::cos(ang) * (1.4f * s) + 0.006f * std::sin(5.f * s + ang),
                          root.y - tLen * s,
                          root.z - 0.025f * s - 0.010f * std::sin(3.14159265f * s)};
            }
            flags = groomBrushTail;
            omega = 6.2831853f * uni(3.5f, 8.5f);
            beta = uni(0.55f, 0.78f);
            bendComp = 3.5e-4f;
        } else {
            float side = (gi & 1u) ? 1.f : -1.f;
            float az = side * uni(0.08f, 1.25f);
            float el = uni(0.30f, 0.95f);
            glm::vec3 root{headR * std::cos(el) * std::sin(az), headR * std::sin(el),
                           headR * std::cos(el) * std::cos(az)};
            float cLen = uni(0.10f, 0.18f);
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1);
                glm::vec3 p{root.x + side * (0.025f * std::sin(3.14159265f * s) + 0.008f * std::sin(6.f * s)),
                            root.y - cLen * s,
                            root.z + 0.022f * std::sin(3.14159265f * s) - 0.015f * s * s};
                if (glm::length(p) < headR + 0.006f) p = glm::normalize(p) * (headR + 0.006f);
                pts[k] = p;
            }
            flags = groomHeroWisp;
            omega = 6.2831853f * uni(3.5f, 6.5f);
            beta = uni(0.45f, 0.80f);
            bendComp = 4.0e-4f;
        }

        std::vector<glm::vec3> tang(ptsPerGuide), fu(ptsPerGuide), fv(ptsPerGuide);
        std::vector<float> segLen(ptsPerGuide, 0.f);
        for (uint32_t k = 0; k + 1 < ptsPerGuide; ++k) {
            glm::vec3 d = pts[k + 1] - pts[k];
            segLen[k] = std::max(1e-5f, glm::length(d));
            tang[k] = d / segLen[k];
        }
        tang.back() = tang[ptsPerGuide - 2];

        glm::vec3 ref = std::abs(tang[0].x) < 0.85f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0);
        fu[0] = glm::normalize(glm::cross(ref, tang[0]));
        fv[0] = glm::cross(tang[0], fu[0]);
        for (uint32_t k = 1; k < ptsPerGuide; ++k) {
            glm::vec3 axis = glm::cross(tang[k - 1], tang[k]);
            float sinA = glm::length(axis);
            float cosA = std::clamp(glm::dot(tang[k - 1], tang[k]), -1.f, 1.f);
            glm::vec3 u = fu[k - 1];
            if (sinA > 1e-5f) {
                glm::vec3 ax = axis / sinA;
                u = u * cosA + glm::cross(ax, u) * sinA + ax * (glm::dot(ax, u) * (1.f - cosA));
            }
            u = glm::normalize(u - tang[k] * glm::dot(u, tang[k]));
            fu[k] = u;
            fv[k] = glm::cross(tang[k], u);
        }

        const uint32_t firstPt = static_cast<uint32_t>(g.guidePoints.size());
        for (uint32_t k = 0; k < ptsPerGuide; ++k) {
            float s = static_cast<float>(k) / static_cast<float>(ptsPerGuide - 1);
            glm::vec3 bend{0.f};
            if (k > 0 && k + 1 < ptsPerGuide) {
                glm::vec3 dt = tang[k] - tang[k - 1];
                bend = {glm::dot(fu[k - 1], dt), glm::dot(fv[k - 1], dt), glm::dot(tang[k - 1], dt)};
            }
            float invM = (k == 0 || ((flags & groomPinnedAtTie) && k + 1 == ptsPerGuide)) ? 0.f : 1.f;
            g.guidePoints.push_back({pts[k], invM, bend, segLen[k], quatFromBasis(fu[k], fv[k], tang[k]),
                                     omega * (1.f - 0.55f * s), bendComp, beta, 4e-5f * (1.f - 0.65f * s)});
        }
        g.guides.push_back({firstPt, ptsPerGuide, clump, flags, {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX}});
        clumpMembers[clump].push_back(gi);
        guideXyz[gi] = std::move(pts);
        guideU[gi] = std::move(fu);
        guideV[gi] = std::move(fv);
    }

    for (auto& members : clumpMembers) {
        size_t m = members.size();
        for (size_t i = 0; i < m; ++i) {
            uint32_t gid = members[i];
            int offs[4]{1, -1, 2, -2};
            for (int k = 0; k < 4 && m > 1; ++k) {
                size_t j = (i + m + static_cast<size_t>(offs[k] + static_cast<int>(m))) % m;
                if (members[j] != gid) g.guides[gid].neighbors[k] = members[j];
            }
        }
    }

    if (numStrands > 0) {
        g.strands.reserve(numStrands);
        g.strandPoints.reserve(size_t(numStrands) * ptsPerStrand);
        std::normal_distribution<float> normDist(0.f, 0.0055f);
        for (uint32_t st = 0; st < numStrands; ++st) {
            uint32_t g0 = st % numGuides;
            uint32_t clump = g.guides[g0].clumpId;
            uint32_t flags = g.guides[g0].flags;
            const auto& cm = clumpMembers[clump];
            GroomRenderStrand rs{};
            rs.firstPoint = static_cast<uint32_t>(g.strandPoints.size());
            rs.pointCount = ptsPerStrand;
            rs.clumpId = clump;
            rs.flags = flags;
            rs.colorSeed = st * 2654435761u;
            if ((flags & groomHeroWisp) || cm.size() < 3) {
                rs.guides[0] = g0;
                rs.weights[0] = 1.f;
            } else {
                size_t pos = st / numGuides;
                rs.guides[0] = g0;
                rs.guides[1] = cm[(pos + 1) % cm.size()];
                rs.guides[2] = cm[(pos + 2) % cm.size()];
                rs.weights[0] = 0.65f;
                rs.weights[1] = 0.22f;
                rs.weights[2] = 0.13f;
            }
            float ou = normDist(rng), ov = normDist(rng);
            for (uint32_t k = 0; k < ptsPerStrand; ++k) {
                float s = static_cast<float>(k) / static_cast<float>(ptsPerStrand - 1);
                float gf = s * static_cast<float>(ptsPerGuide - 1);
                uint32_t gi = std::min(ptsPerGuide - 2, static_cast<uint32_t>(gf));
                float ft = gf - static_cast<float>(gi);
                glm::vec3 bp = glm::mix(guideXyz[g0][gi], guideXyz[g0][gi + 1], ft);
                float spread = 0.6f + 0.8f * s;
                glm::vec3 p = bp + guideU[g0][gi] * (ou * spread) + guideV[g0][gi] * (ov * spread);
                g.strandPoints.push_back({p, s});
            }
            g.strands.push_back(rs);
        }
    }
    return g;
}

nlohmann::json runOneStrandCase(Gpu& gpu, const GroomAsset& g, uint32_t ptsPerGuide, uint32_t substeps,
                                uint32_t warmup, uint32_t frames, bool verifyInvariants) {
    const uint32_t numGuides = static_cast<uint32_t>(g.guides.size());
    const uint32_t numGuidePts = static_cast<uint32_t>(g.guidePoints.size());
    const uint32_t numStrands = static_cast<uint32_t>(g.strands.size());
    const uint32_t numStrandPts = static_cast<uint32_t>(g.strandPoints.size());
    const uint32_t ptsPerStrand = numStrands ? g.strands[0].pointCount : 16u;

    Buffer paramBuf, guideBuf, restBuf, posBuf, prevPosBuf, velBuf, capBuf, rStrandBuf, rRestBuf, rPosBuf, frameBuf;
    paramBuf.create(gpu, sizeof(SimParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Memory::upload);
    guideBuf.upload(gpu, std::as_bytes(std::span(g.guides)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    restBuf.upload(gpu, std::as_bytes(std::span(g.guidePoints)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    std::vector<glm::vec4> initPos(numGuidePts), initVel(numGuidePts, glm::vec4(0.f));
    for (uint32_t i = 0; i < numGuidePts; ++i)
        initPos[i] = {g.guidePoints[i].restPosition, g.guidePoints[i].invMass};
    posBuf.upload(gpu, std::as_bytes(std::span(initPos)),
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    prevPosBuf.upload(gpu, std::as_bytes(std::span(initPos)),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    velBuf.upload(gpu, std::as_bytes(std::span(initVel)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    std::vector<WorldCapsule> wCaps(g.colliders.size());
    std::vector<glm::mat4> idJoints(12, glm::mat4(1.f));
    evaluateColliders(g.colliders, idJoints, glm::mat4(1.f), wCaps, true);
    capBuf.upload(gpu, std::as_bytes(std::span(wCaps)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    frameBuf.create(gpu, size_t(numGuidePts) * sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    // Dummy 1-element buffers when numStrands == 0 so descriptors stay valid.
    GroomRenderStrand dummyRS{};
    GroomRenderPoint dummyRP{};
    if (numStrands > 0) {
        rStrandBuf.upload(gpu, std::as_bytes(std::span(g.strands)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        rRestBuf.upload(gpu, std::as_bytes(std::span(g.strandPoints)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        rPosBuf.create(gpu, size_t(numStrandPts) * sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    } else {
        rStrandBuf.upload(gpu, std::as_bytes(std::span(&dummyRS, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        rRestBuf.upload(gpu, std::as_bytes(std::span(&dummyRP, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        rPosBuf.create(gpu, sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }

    DescriptorPack pack(gpu);
    constexpr VkDescriptorType S = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pack.init(std::array{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, S, S, S, S, S, S, S, S, S, S});
    pack.bindBuffer(0, paramBuf);
    pack.bindBuffer(1, guideBuf);
    pack.bindBuffer(2, restBuf);
    pack.bindBuffer(3, posBuf);
    pack.bindBuffer(4, velBuf);
    pack.bindBuffer(5, capBuf);
    pack.bindBuffer(6, rStrandBuf);
    pack.bindBuffer(7, rRestBuf);
    pack.bindBuffer(8, rPosBuf);
    pack.bindBuffer(9, frameBuf);
    pack.bindBuffer(10, prevPosBuf);

    VkPipeline solvePipe = pack.compute("strandSolveCS");
    VkPipeline expandPipe = pack.compute("strandExpandCS");
    BenchCmd runner(gpu);
    TimerPool timers(gpu, 4);
    const std::string caseLabel = "strand_solve " + std::to_string(numGuides) + "x" + std::to_string(ptsPerGuide) +
                                  " (" + std::to_string(substeps) + " sub)";

    std::vector<double> solveMs, expandMs;
    solveMs.reserve(frames);
    expandMs.reserve(frames);

    const float dt = 1.f / 60.f;
    float yawPrev = 0.f;
    for (uint32_t f = 0; f < warmup + frames; ++f) {
        // Oscillating head turn reaching ~720 deg/s peak during timed frames (and calm rest if verifyInvariants & f<20).
        float t = static_cast<float>(f) * dt;
        float yaw = (verifyInvariants && f < 20) ? 0.f : 0.7f * std::sin(t * 10.0f);
        float yawVel = (yaw - yawPrev) / dt;
        float stepAng = yaw - yawPrev;
        yawPrev = yaw;

        SimParams sp{};
        glm::mat4 rCurr = glm::rotate(glm::mat4(1.f), yaw, {0.f, 1.f, 0.f});
        sp.rotCurrToPrev = glm::rotate(glm::mat4(1.f), -stepAng / static_cast<float>(substeps), {0.f, 1.f, 0.f});
        sp.headCurrInv = glm::inverse(rCurr);
        sp.headAccel = {0.f, 0.f, 0.f, dt};
        sp.headAngVel = {0.f, yawVel, 0.f, static_cast<float>(substeps)};
        sp.windAndGravity = {(verifyInvariants && f < 20) ? 0.f : 2.5f * std::sin(t * 2.1f), 0.f, 0.f, 9.81f};
        sp.bindGravity = {g.bindGravity.x, g.bindGravity.y, g.bindGravity.z, 0.30f};
        sp.guideCount = numGuides;
        sp.pointsPerGuide = ptsPerGuide;
        sp.capsuleCount = static_cast<uint32_t>(wCaps.size());
        sp.strandCount = numStrands;
        sp.pointsPerStrand = ptsPerStrand;
        sp.enableVolume = 1u;
        sp.accelCap = 90.f;
        sp.velCap = 1.0f;
        paramBuf.write(&sp, sizeof(sp));

        auto cmd = runner.begin();
        // Copy previous tick positions into immutable read-only buffer so cross-workgroup clump volume reads never race.
        VkBufferCopy prevCopy{0, 0, posBuf.bytes};
        vkCmdCopyBuffer(cmd, posBuf.handle, prevPosBuf.handle, 1, &prevCopy);
        computeBarrier(cmd, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        timers.reset(cmd);
        timers.mark(cmd, 0);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, solvePipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
        vkCmdDispatch(cmd, (numGuidePts + 63u) / 64u, 1, 1);
        timers.mark(cmd, 1);
        if (numStrands > 0) {
            computeBarrier(cmd);
            timers.mark(cmd, 2);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, expandPipe);
            vkCmdDispatch(cmd, (numStrandPts + 63u) / 64u, 1, 1);
            timers.mark(cmd, 3);
        }
        runner.finish(caseLabel);

        if (f >= warmup) {
            auto ts = timers.read(numStrands > 0 ? 4u : 2u, caseLabel);
            solveMs.push_back(timers.deltaMs(ts, 0, 1));
            if (numStrands > 0) expandMs.push_back(timers.deltaMs(ts, 2, 3));
        }
    }

    double maxStrain = 0.0;
    uint32_t nanCount = 0;
    if (verifyInvariants) {
        Buffer readback;
        readback.create(gpu, posBuf.bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
        auto cmd = runner.begin();
        VkBufferCopy cp{0, 0, posBuf.bytes};
        vkCmdCopyBuffer(cmd, posBuf.handle, readback.handle, 1, &cp);
        runner.finish(caseLabel + " readback");
        const auto* out = static_cast<const glm::vec4*>(readback.read());
        for (uint32_t gi = 0; gi < numGuides; ++gi) {
            uint32_t base = g.guides[gi].firstPoint;
            for (uint32_t k = 0; k < ptsPerGuide; ++k) {
                glm::vec3 p = glm::vec3(out[base + k]);
                if (!std::isfinite(p.x + p.y + p.z)) ++nanCount;
                if (k + 1 < ptsPerGuide) {
                    float lRest = g.guidePoints[base + k].restLength;
                    float lNow = glm::length(glm::vec3(out[base + k + 1]) - p);
                    double strain = std::abs(static_cast<double>(lNow - lRest)) / std::max(1e-5, static_cast<double>(lRest));
                    maxStrain = std::max(maxStrain, strain);
                }
            }
        }
    }

    Stats ss = summarize(solveMs);
    std::string label = "strand_solve " + std::to_string(numGuides) + "x" + std::to_string(ptsPerGuide) +
                        " (" + std::to_string(substeps) + " sub)";
    std::string extra = verifyInvariants
        ? ("maxStrain=" + std::to_string(maxStrain) + " nans=" + std::to_string(nanCount))
        : "";
    printRow(label, ss, extra);

    nlohmann::json row{
        {"guides", numGuides},
        {"points_per_guide", ptsPerGuide},
        {"substeps", substeps},
        {"capsules", wCaps.size()},
        {"solve", statsJson(ss)},
    };
    if (verifyInvariants) {
        row["max_edge_strain"] = maxStrain;
        row["nan_count"] = nanCount;
    }
    if (numStrands > 0) {
        Stats es = summarize(expandMs);
        printRow("strand_expand " + std::to_string(numStrands) + "x" + std::to_string(ptsPerStrand), es,
                 "outMB=" + std::to_string((double(numStrandPts) * 16.0) / 1048576.0));
        row["expand_strands"] = numStrands;
        row["expand_points_per_strand"] = ptsPerStrand;
        row["expand"] = statsJson(es);
    }
    return row;
}
} // namespace

nlohmann::json runStrandSolveBench(Gpu& gpu, const BenchOptions& opt) {
    std::cout << "\n=== 1. Strand Solving (GPU Compute, C1 Hybrid XPBD + DFTL) ===\n";
    nlohmann::json results = nlohmann::json::array();

    // First verify loading our cooked fixture from tools/make_sim_fixtures.py if present.
    fs::path cookedGroom = opt.fixturesDir / "test_groom.groom";
    if (fs::exists(cookedGroom)) {
        GroomAsset loaded;
        cooked::Reader r(cookedGroom);
        cooked::groom(r, loaded);
        r.finish();
        std::cout << "Loaded cooked fixture " << cookedGroom << ": " << loaded.guides.size()
                  << " guides, " << loaded.strands.size() << " strands\n";
        results.push_back(runOneStrandCase(gpu, loaded, loaded.guides[0].pointCount, 4, opt.warmup, opt.frames, true));
    }

    // Matrix: {1000, 3000, 10000} guides x {16, 32} points at 4 substeps (1/240 s).
    for (uint32_t guides : {1000u, 3000u, 10000u}) {
        for (uint32_t pts : {16u, 32u}) {
            uint32_t expandStrands = (guides == 3000u && pts == 16u) ? 50000u
                                   : (guides == 10000u && pts == 16u) ? 100000u
                                   : (guides == 1000u && pts == 16u) ? 20000u : 0u;
            auto g = makeSyntheticGroom(guides, pts, expandStrands, 16u);
            results.push_back(runOneStrandCase(gpu, g, pts, 4, opt.warmup, opt.frames, guides == 3000u && pts == 16u));
        }
    }

    // Substep sweep {2, 6} on 3000 x 16.
    {
        auto g = makeSyntheticGroom(3000u, 16u, 0u, 16u);
        for (uint32_t subs : {2u, 6u}) {
            results.push_back(runOneStrandCase(gpu, g, 16u, subs, opt.warmup, opt.frames, false));
        }
    }
    return results;
}
} // namespace bench
