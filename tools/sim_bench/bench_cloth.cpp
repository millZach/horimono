#include "bench_vk.hpp"
#include <cmath>

namespace bench {
namespace {
struct ClothParams {
    glm::vec4 windAndGravity;
    float h;
    float damping;
    uint32_t particleCount;
    uint32_t triangleCount;
    uint32_t hingeCount;
    uint32_t renderVertCount;
    uint32_t capsuleCount;
    uint32_t batchOffset;
    uint32_t batchCount;
    float jacobiOmega;
    float timeSeconds;
    uint32_t flags; // bit 0: 1 = hybrid (GS for pressed creases only + Jacobi for ordinary bends)
};

nlohmann::json runOneClothConfig(Gpu& gpu, const ClothAsset& cloth, const std::string& presetName,
                                 uint32_t substeps, bool hybridMode, uint32_t warmup, uint32_t frames,
                                 bool verifyInvariants) {
    const uint32_t pCount = static_cast<uint32_t>(cloth.particles.size());
    const uint32_t tCount = static_cast<uint32_t>(cloth.triangles.size());
    const uint32_t hCount = static_cast<uint32_t>(cloth.hinges.size());
    const uint32_t rCount = static_cast<uint32_t>(cloth.renderBindings.size());
    const uint32_t numTriColors = cloth.triangleColorOffsets.size() > 1
        ? static_cast<uint32_t>(cloth.triangleColorOffsets.size() - 1) : 0u;
    const uint32_t numHingeColors = cloth.hingeColorOffsets.size() > 1
        ? static_cast<uint32_t>(cloth.hingeColorOffsets.size() - 1) : 0u;

    // Locally greedy-color pressed knife-pleat creases into minimal vertex-disjoint batches (typically 2-3 colors!).
    std::vector<ClothHinge> pressedHinges;
    std::vector<uint32_t> pressedOffsets{0u};
    if (hybridMode) {
        std::vector<std::vector<ClothHinge>> buckets;
        std::vector<uint64_t> usedMask(pCount, 0);
        for (const auto& hng : cloth.hinges) {
            if ((hng.flags & clothPressedCrease) == 0u) continue;
            uint64_t forb = usedMask[hng.a] | usedMask[hng.b] | usedMask[hng.c] | usedMask[hng.d];
            uint32_t c = 0;
            while (c < 63 && ((forb >> c) & 1ULL)) ++c;
            if (buckets.size() <= c) buckets.resize(c + 1);
            buckets[c].push_back(hng);
            uint64_t bit = 1ULL << c;
            usedMask[hng.a] |= bit; usedMask[hng.b] |= bit;
            usedMask[hng.c] |= bit; usedMask[hng.d] |= bit;
        }
        for (const auto& b : buckets) {
            if (b.empty()) continue;
            pressedHinges.insert(pressedHinges.end(), b.begin(), b.end());
            pressedOffsets.push_back(static_cast<uint32_t>(pressedHinges.size()));
        }
    }

    // Upload per-batch uniform buffer slots (avoid overwriting UBO mid-command-buffer!).
    const uint32_t maxDispatchesPerSub = 4 + numTriColors + numHingeColors;
    const uint32_t totalParamSlots = substeps * maxDispatchesPerSub + 4;
    const VkDeviceSize uboAlign = std::max<VkDeviceSize>(256, gpu.properties.limits.minUniformBufferOffsetAlignment);
    const VkDeviceSize slotStride = (sizeof(ClothParams) + uboAlign - 1) & ~(uboAlign - 1);

    Buffer paramRing, partBuf, triBuf, hingeBuf, pressedBuf, bindBuf, capBuf;
    Buffer posCurrBuf, posPredBuf, velBuf, jacAccumBuf, renderOutBuf;
    paramRing.create(gpu, slotStride * totalParamSlots, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Memory::upload);
    partBuf.upload(gpu, std::as_bytes(std::span(cloth.particles)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    triBuf.upload(gpu, std::as_bytes(std::span(cloth.triangles)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    hingeBuf.upload(gpu, std::as_bytes(std::span(cloth.hinges)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    if (!pressedHinges.empty())
        pressedBuf.upload(gpu, std::as_bytes(std::span(pressedHinges)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    else {
        ClothHinge dummy{};
        pressedBuf.upload(gpu, std::as_bytes(std::span(&dummy, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    }
    bindBuf.upload(gpu, std::as_bytes(std::span(cloth.renderBindings)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    std::vector<WorldCapsule> wCaps(cloth.colliders.size());
    std::vector<glm::mat4> idJoints(12, glm::mat4(1.f));
    evaluateColliders(cloth.colliders, idJoints, glm::mat4(1.f), wCaps, true);
    capBuf.upload(gpu, std::as_bytes(std::span(wCaps)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    std::vector<glm::vec4> initPos(pCount), initVel(pCount, glm::vec4(0.f));
    for (uint32_t i = 0; i < pCount; ++i) initPos[i] = {cloth.particles[i].restPosition, cloth.particles[i].invMass};
    posCurrBuf.upload(gpu, std::as_bytes(std::span(initPos)),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    posPredBuf.upload(gpu, std::as_bytes(std::span(initPos)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    velBuf.upload(gpu, std::as_bytes(std::span(initVel)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    jacAccumBuf.create(gpu, size_t(pCount) * 3 * sizeof(int32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    renderOutBuf.create(gpu, size_t(rCount) * 2 * sizeof(glm::vec4), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

    // Dynamic UBO binding at slot 0 so each batch dispatch reads its own batchOffset/batchCount cleanly!
    VkDescriptorSetLayout dsl{};
    VkDescriptorPool dpool{};
    VkDescriptorSet dset{};
    VkDescriptorSet dsetPressed{};
    VkPipelineLayout pl{};
    std::vector<VkPipeline> pipes;

    constexpr VkDescriptorType SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    std::array<VkDescriptorType, 11> slotTypes{
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, SB, SB, SB, SB, SB, SB, SB, SB, SB, SB};
    std::vector<VkDescriptorSetLayoutBinding> lbs;
    for (uint32_t i = 0; i < slotTypes.size(); ++i) lbs.push_back({i, slotTypes[i], 1, VK_SHADER_STAGE_ALL, nullptr});
    auto lInfo = vkInfo<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    lInfo.bindingCount = static_cast<uint32_t>(lbs.size());
    lInfo.pBindings = lbs.data();
    VK_CHECK(vkCreateDescriptorSetLayout(gpu.device, &lInfo, nullptr, &dsl));

    VkDescriptorPoolSize psizes[]{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2}, {SB, 20}};
    auto pInfo = vkInfo<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    pInfo.maxSets = 2;
    pInfo.poolSizeCount = 2;
    pInfo.pPoolSizes = psizes;
    VK_CHECK(vkCreateDescriptorPool(gpu.device, &pInfo, nullptr, &dpool));

    VkDescriptorSetLayout layouts[2]{dsl, dsl};
    auto aInfo = vkInfo<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
    aInfo.descriptorPool = dpool;
    aInfo.descriptorSetCount = 2;
    aInfo.pSetLayouts = layouts;
    VkDescriptorSet sets[2]{};
    VK_CHECK(vkAllocateDescriptorSets(gpu.device, &aInfo, sets));
    dset = sets[0];
    dsetPressed = sets[1];

    auto writeSet = [&](VkDescriptorSet target, const Buffer& hingeBuffer) {
        const Buffer* bufs[11]{&paramRing, &partBuf, &triBuf, &hingeBuffer, &bindBuf, &capBuf,
                               &posCurrBuf, &posPredBuf, &velBuf, &jacAccumBuf, &renderOutBuf};
        VkDescriptorBufferInfo bis[11]{};
        VkWriteDescriptorSet ws[11]{};
        for (uint32_t i = 0; i < 11; ++i) {
            bis[i] = {bufs[i]->handle, 0, i == 0 ? sizeof(ClothParams) : bufs[i]->bytes};
            ws[i] = vkInfo<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            ws[i].dstSet = target;
            ws[i].dstBinding = i;
            ws[i].descriptorCount = 1;
            ws[i].descriptorType = slotTypes[i];
            ws[i].pBufferInfo = &bis[i];
        }
        vkUpdateDescriptorSets(gpu.device, 11, ws, 0, nullptr);
    };
    writeSet(dset, hingeBuf);
    writeSet(dsetPressed, pressedBuf);

    auto plInfo = vkInfo<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    plInfo.setLayoutCount = 1;
    plInfo.pSetLayouts = &dsl;
    VK_CHECK(vkCreatePipelineLayout(gpu.device, &plInfo, nullptr, &pl));

    auto makeComp = [&](const char* entry) {
        ShaderMod mod(gpu, VK_SHADER_STAGE_COMPUTE_BIT, entry);
        auto ci = vkInfo<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
        ci.stage = mod.stage;
        ci.layout = pl;
        VkPipeline p{};
        VK_CHECK(vkCreateComputePipelines(gpu.device, {}, 1, &ci, nullptr, &p));
        pipes.push_back(p);
        return p;
    };
    VkPipeline predictPipe = makeComp("clothPredictCS");
    VkPipeline strainPipe = makeComp("clothStrainGSCS");
    VkPipeline hingeGsPipe = makeComp("clothHingeGSCS");
    VkPipeline hingeJacPipe = makeComp("clothHingeJacobiCS");
    VkPipeline jacApplyPipe = makeComp("clothJacobiApplyCS");
    VkPipeline collidePipe = makeComp("clothCollideCS");
    VkPipeline transferPipe = makeComp("clothTransferCS");

    BenchCmd runner(gpu);
    TimerPool timers(gpu, 4);
    const std::string caseLabel = "cloth " + presetName + " " + std::to_string(pCount) + "p " +
                                  (hybridMode ? "hybrid " : "fullGS ") + std::to_string(substeps) + "x1";
    std::vector<double> simMs, xferMs, totMs;
    const float h = (1.f / 60.f) / static_cast<float>(substeps);
    uint32_t dispatchesPerTick = 0;

    for (uint32_t f = 0; f < warmup + frames; ++f) {
        uint32_t slot = 0;
        auto pushParams = [&](uint32_t bOff, uint32_t bCnt, uint32_t flags, float tSec) -> uint32_t {
            ClothParams cp{};
            cp.windAndGravity = {2.2f * std::sin(tSec * 1.9f), 0.f, 0.8f, 9.81f};
            cp.h = h;
            cp.damping = 1.8f;
            cp.particleCount = pCount;
            cp.triangleCount = tCount;
            cp.hingeCount = hCount;
            cp.renderVertCount = rCount;
            cp.capsuleCount = static_cast<uint32_t>(wCaps.size());
            cp.batchOffset = bOff;
            cp.batchCount = bCnt;
            cp.jacobiOmega = 0.8f;
            cp.timeSeconds = tSec;
            cp.flags = flags;
            uint32_t dynOff = static_cast<uint32_t>(slot * slotStride);
            paramRing.write(&cp, sizeof(cp), dynOff);
            ++slot;
            return dynOff;
        };

        auto cmd = runner.begin();
        timers.reset(cmd);
        timers.mark(cmd, 0);
        uint32_t dispCount = 0;

        for (uint32_t s = 0; s < substeps; ++s) {
            float tSec = (static_cast<float>(f) + static_cast<float>(s + 1) / static_cast<float>(substeps)) / 60.f;
            uint32_t dOff = pushParams(0, pCount, hybridMode ? 1u : 0u, tSec);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 1, &dOff);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, predictPipe);
            vkCmdDispatch(cmd, (pCount + 63u) / 64u, 1, 1);
            ++dispCount;
            computeBarrier(cmd);

            // Membrane anisotropic strain (colored GS)
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, strainPipe);
            for (uint32_t c = 0; c < numTriColors; ++c) {
                uint32_t bOff = cloth.triangleColorOffsets[c];
                uint32_t bCnt = cloth.triangleColorOffsets[c + 1] - bOff;
                if (!bCnt) continue;
                uint32_t o = pushParams(bOff, bCnt, 0u, tSec);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 1, &o);
                vkCmdDispatch(cmd, (bCnt + 63u) / 64u, 1, 1);
                ++dispCount;
                computeBarrier(cmd);
            }

            if (hybridMode) {
                // Hybrid: Colored GS on pressed knife-pleat creases only (usually 2-3 colors!),
                // plus 2-dispatch Damped Jacobi on all ordinary non-crease bends!
                uint32_t pColors = pressedOffsets.size() > 1 ? static_cast<uint32_t>(pressedOffsets.size() - 1) : 0u;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hingeGsPipe);
                for (uint32_t c = 0; c < pColors; ++c) {
                    uint32_t bOff = pressedOffsets[c];
                    uint32_t bCnt = pressedOffsets[c + 1] - bOff;
                    uint32_t o = pushParams(bOff, bCnt, 1u, tSec);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dsetPressed, 1, &o);
                    vkCmdDispatch(cmd, (bCnt + 63u) / 64u, 1, 1);
                    ++dispCount;
                    computeBarrier(cmd);
                }
                uint32_t oJ = pushParams(0, hCount, 1u, tSec);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 1, &oJ);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hingeJacPipe);
                vkCmdDispatch(cmd, (hCount + 63u) / 64u, 1, 1);
                ++dispCount;
                computeBarrier(cmd);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, jacApplyPipe);
                vkCmdDispatch(cmd, (pCount + 63u) / 64u, 1, 1);
                ++dispCount;
                computeBarrier(cmd);
            } else {
                // Full colored GS across all hinge colors.
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, hingeGsPipe);
                for (uint32_t c = 0; c < numHingeColors; ++c) {
                    uint32_t bOff = cloth.hingeColorOffsets[c];
                    uint32_t bCnt = cloth.hingeColorOffsets[c + 1] - bOff;
                    if (!bCnt) continue;
                    uint32_t o = pushParams(bOff, bCnt, 0u, tSec);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 1, &o);
                    vkCmdDispatch(cmd, (bCnt + 63u) / 64u, 1, 1);
                    ++dispCount;
                    computeBarrier(cmd);
                }
            }

            // Swept/tapered capsule collision + tethers + backstops + velocity update.
            uint32_t oC = pushParams(0, pCount, hybridMode ? 1u : 0u, tSec);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 1, &oC);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, collidePipe);
            vkCmdDispatch(cmd, (pCount + 63u) / 64u, 1, 1);
            ++dispCount;
            computeBarrier(cmd);
        }
        timers.mark(cmd, 1);

        // Paired-thickness watertight render-mesh transfer (once per displayed frame!).
        uint32_t oT = pushParams(0, rCount, 0u, static_cast<float>(f) / 60.f);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &dset, 1, &oT);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, transferPipe);
        vkCmdDispatch(cmd, (rCount + 63u) / 64u, 1, 1);
        timers.mark(cmd, 2);
        runner.finish(caseLabel);

        dispatchesPerTick = dispCount;
        if (f >= warmup) {
            auto ts = timers.read(3u, caseLabel);
            simMs.push_back(timers.deltaMs(ts, 0, 1));
            xferMs.push_back(timers.deltaMs(ts, 1, 2));
            totMs.push_back(timers.deltaMs(ts, 0, 2));
        }
    }

    uint32_t nanCount = 0;
    if (verifyInvariants) {
        Buffer rb;
        rb.create(gpu, posCurrBuf.bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, Memory::readback);
        auto cmd = runner.begin();
        VkBufferCopy cp{0, 0, posCurrBuf.bytes};
        vkCmdCopyBuffer(cmd, posCurrBuf.handle, rb.handle, 1, &cp);
        runner.finish(caseLabel + " readback");
        const auto* out = static_cast<const glm::vec4*>(rb.read());
        for (uint32_t i = 0; i < pCount; ++i)
            if (!std::isfinite(out[i].x + out[i].y + out[i].z)) ++nanCount;
    }

    for (auto p : pipes) vkDestroyPipeline(gpu.device, p, nullptr);
    vkDestroyPipelineLayout(gpu.device, pl, nullptr);
    vkDestroyDescriptorPool(gpu.device, dpool, nullptr);
    vkDestroyDescriptorSetLayout(gpu.device, dsl, nullptr);

    Stats sSim = summarize(simMs), sXf = summarize(xferMs), sTot = summarize(totMs);
    std::string label = "cloth " + presetName + " " + std::to_string(pCount) + "p " +
                        (hybridMode ? "hybrid " : "fullGS ") + std::to_string(substeps) + "x1";
    printRow(label, sTot, "sim=" + std::to_string(sSim.mean).substr(0, 5) +
             " xfer=" + std::to_string(sXf.mean).substr(0, 5) +
             " dispatches=" + std::to_string(dispatchesPerTick) +
             (verifyInvariants ? " nans=" + std::to_string(nanCount) : ""));
    return {
        {"preset", presetName}, {"particles", pCount}, {"triangles", tCount}, {"hinges", hCount},
        {"render_verts", rCount}, {"substeps", substeps},
        {"schedule", hybridMode ? "hybrid_gs_jacobi" : "full_colored_gs"},
        {"dispatches_per_tick", dispatchesPerTick},
        {"sim", statsJson(sSim)}, {"transfer", statsJson(sXf)}, {"total", statsJson(sTot)},
        {"nan_count", nanCount},
    };
}
} // namespace

nlohmann::json runClothSolveBench(Gpu& gpu, const BenchOptions& opt) {
    std::cout << "\n=== 4. Cloth Solving (GPU Compute, C2 Layered Pleated Hakama + Gi + Obi Tail) ===\n";
    nlohmann::json results = nlohmann::json::array();

    const std::array<std::pair<std::string, fs::path>, 3> presets{{
        {"small", opt.fixturesDir / "cloth_small.cloth"},
        {"standard", opt.fixturesDir / "test_cloth.cloth"},
        {"large", opt.fixturesDir / "cloth_large.cloth"},
    }};

    for (const auto& [name, path] : presets) {
        if (!fs::exists(path)) continue;
        ClothAsset cloth;
        cooked::Reader r(path);
        cooked::cloth(r, cloth);
        r.finish();
        if (name == "standard") {
            for (uint32_t subs : {3u, 4u, 6u}) {
                results.push_back(runOneClothConfig(gpu, cloth, name, subs, false, opt.warmup, opt.frames, subs == 4u));
                results.push_back(runOneClothConfig(gpu, cloth, name, subs, true,  opt.warmup, opt.frames, subs == 4u));
            }
        } else {
            results.push_back(runOneClothConfig(gpu, cloth, name, 4u, false, opt.warmup, opt.frames, false));
            results.push_back(runOneClothConfig(gpu, cloth, name, 4u, true,  opt.warmup, opt.frames, false));
        }
    }
    return results;
}
} // namespace bench
