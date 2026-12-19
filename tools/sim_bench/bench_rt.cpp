#include "bench_vk.hpp"
#include <cmath>
#include <random>

namespace bench {
namespace {
struct RtParams {
    glm::mat4 inverseVP;
    glm::vec4 eye;      // xyz, seconds
    glm::vec4 sunDir;   // xyz, angular radius
    uint32_t width;
    uint32_t height;
    uint32_t hairVertCount;
    uint32_t maskStartTri;
    uint32_t frameNum;
    uint32_t rayMask;
    uint32_t pad0;
    uint32_t pad1;
};

struct RtVertex {
    glm::vec3 pos;
    float u;
    glm::vec3 normal;
    float v;
};

struct RtMesh {
    std::vector<RtVertex> verts;
    std::vector<uint32_t> indices;
    uint32_t opaqueTriCount{};
    uint32_t maskedTriCount{};
};

void appendBox(RtMesh& m, glm::vec3 c, glm::vec3 h) {
    const glm::vec3 corners[8]{
        {c.x - h.x, c.y - h.y, c.z - h.z}, {c.x + h.x, c.y - h.y, c.z - h.z},
        {c.x + h.x, c.y + h.y, c.z - h.z}, {c.x - h.x, c.y + h.y, c.z - h.z},
        {c.x - h.x, c.y - h.y, c.z + h.z}, {c.x + h.x, c.y - h.y, c.z + h.z},
        {c.x + h.x, c.y + h.y, c.z + h.z}, {c.x - h.x, c.y + h.y, c.z + h.z},
    };
    const uint32_t faces[6][4]{{0,1,2,3},{5,4,7,6},{4,0,3,7},{1,5,6,2},{3,2,6,7},{4,5,1,0}};
    const glm::vec3 norms[6]{{0,0,-1},{0,0,1},{-1,0,0},{1,0,0},{0,1,0},{0,-1,0}};
    for (int f = 0; f < 6; ++f) {
        uint32_t base = static_cast<uint32_t>(m.verts.size());
        for (int k = 0; k < 4; ++k)
            m.verts.push_back({corners[faces[f][k]], k == 1 || k == 2 ? 1.f : 0.f, norms[f], k >= 2 ? 1.f : 0.f});
        m.indices.insert(m.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        m.opaqueTriCount += 2;
    }
}

RtMesh makeStaticYardStub() {
    RtMesh m;
    // Ground court (20x20 m) + back plaster wall + opaque character head/torso stand-in.
    appendBox(m, {0.f, -0.05f, 0.f}, {10.f, 0.05f, 10.f});
    appendBox(m, {0.f, 1.5f, -4.0f}, {8.f, 1.5f, 0.15f});
    appendBox(m, {0.f, 1.15f, 0.f}, {0.16f, 0.32f, 0.11f}); // Torso
    appendBox(m, {0.f, 1.65f, 0.f}, {0.092f, 0.105f, 0.095f}); // Head
    return m;
}

// Generate dynamic hair geometry for RT BLAS comparison:
//  - "proxy_8k":   6,144 opaque lock tris + 2,048 MASK wisp ribbon tris (8,192 total; C4 recommendation D)
//  - "ribbons_32k": 2,048 guide ribbons x 8 segs x 2 tris = 32,768 MASK tris (C4 alternative A)
//  - "cards_35k":   35,000 MASK card tris (synthetic comparison mesh)
RtMesh makeHairRtGeometry(const std::string& mode) {
    RtMesh m;
    std::mt19937 rng(20261217u);
    auto uni = [&](float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); };
    const glm::vec3 headCenter{0.f, 1.65f, 0.f};
    constexpr float headR = 0.098f;

    auto addRibbon = [&](uint32_t segs, float halfW, bool masked) {
        float az = uni(-3.0f, 3.0f);
        float el = uni(0.15f, 1.35f);
        glm::vec3 root = headCenter + glm::vec3(headR * std::cos(el) * std::sin(az),
                                                headR * std::sin(el),
                                                headR * std::cos(el) * std::cos(az));
        glm::vec3 sideVec = glm::normalize(glm::cross(glm::vec3(0, 1, 0), root - headCenter + glm::vec3(1e-4f, 0, 0)));
        uint32_t base = static_cast<uint32_t>(m.verts.size());
        for (uint32_t k = 0; k <= segs; ++k) {
            float s = static_cast<float>(k) / static_cast<float>(segs);
            glm::vec3 c = root + glm::vec3(0.02f * std::sin(4.f * s + az), -0.18f * s, -0.04f * s);
            glm::vec3 off = sideVec * (halfW * (1.f - 0.5f * s));
            glm::vec3 n = glm::normalize(c - headCenter);
            m.verts.push_back({c - off, 0.f, n, s});
            m.verts.push_back({c + off, 1.f, n, s});
        }
        for (uint32_t k = 0; k < segs; ++k) {
            uint32_t r0 = base + k * 2, r1 = r0 + 2;
            m.indices.insert(m.indices.end(), {r0, r1, r1 + 1, r0, r1 + 1, r0 + 1});
            if (masked) m.maskedTriCount += 2; else m.opaqueTriCount += 2;
        }
    };

    if (mode == "proxy_8k") {
        // 64 tapered 4-sided locks x 12 segs x 4 sides x 2 tris = 6,144 opaque tris
        for (uint32_t l = 0; l < 64; ++l) {
            float az = uni(-3.0f, 3.0f);
            float el = uni(0.20f, 1.35f);
            glm::vec3 root = headCenter + glm::vec3(headR * std::cos(el) * std::sin(az),
                                                    headR * std::sin(el),
                                                    headR * std::cos(el) * std::cos(az));
            glm::vec3 u = glm::normalize(glm::cross(glm::vec3(0, 1, 0), root - headCenter + glm::vec3(1e-4f, 0, 0)));
            glm::vec3 v = glm::normalize(root - headCenter);
            uint32_t base = static_cast<uint32_t>(m.verts.size());
            for (uint32_t k = 0; k <= 12; ++k) {
                float s = static_cast<float>(k) / 12.f;
                glm::vec3 c = root + glm::vec3(0.015f * std::sin(4.f * s + az), -0.16f * s, -0.05f * s);
                float r = 0.009f * (1.f - 0.65f * s);
                for (int side = 0; side < 4; ++side) {
                    float a = static_cast<float>(side) * 1.5707963f;
                    glm::vec3 off = u * (r * std::cos(a)) + v * (r * std::sin(a));
                    m.verts.push_back({c + off, side * 0.25f, glm::normalize(off), s});
                }
            }
            for (uint32_t k = 0; k < 12; ++k) {
                uint32_t r0 = base + k * 4, r1 = r0 + 4;
                for (uint32_t s = 0; s < 4; ++s) {
                    uint32_t sn = (s + 1) % 4;
                    m.indices.insert(m.indices.end(), {r0 + s, r1 + s, r1 + sn, r0 + s, r1 + sn, r0 + sn});
                    m.opaqueTriCount += 2;
                }
            }
        }
        // 128 MASK wisp ribbons x 8 segs x 2 tris = 2,048 MASK tris
        for (uint32_t r = 0; r < 128; ++r) addRibbon(8, 0.006f, true);
    } else if (mode == "ribbons_32k") {
        for (uint32_t r = 0; r < 2048; ++r) addRibbon(8, 0.0025f, true);
    } else if (mode == "cards_35k") {
        // 1,750 hair cards x 10 segs x 2 tris = 35,000 MASK tris
        for (uint32_t r = 0; r < 1750; ++r) addRibbon(10, 0.007f, true);
    }
    return m;
}

struct BlasObj {
    Gpu* gpu{};
    VkAccelerationStructureKHR handle{};
    VkDeviceAddress address{};
    Buffer storage;
    VkDeviceSize scratchBytes{};
    std::vector<VkAccelerationStructureGeometryKHR> geoms;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    std::vector<uint32_t> primCounts;
    VkAccelerationStructureBuildGeometryInfoKHR build{};

    ~BlasObj() { reset(); }
    void reset() {
        if (gpu && handle) vkDestroyAccelerationStructureKHR(gpu->device, handle, nullptr);
        handle = {};
        address = 0;
        storage.reset();
        geoms.clear();
        ranges.clear();
        primCounts.clear();
        gpu = nullptr;
    }

    void initTriangles(Gpu& g, const Buffer& vBuf, uint32_t vertCount, const Buffer& iBuf,
                       uint32_t opaqueTris, uint32_t maskedTris, bool allowUpdate) {
        reset();
        gpu = &g;
        auto addGeom = [&](uint32_t firstTri, uint32_t triCount, bool opaque) {
            if (!triCount) return;
            auto geo = vkInfo<VkAccelerationStructureGeometryKHR>(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR);
            geo.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
            geo.flags = opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;
            auto& tr = geo.geometry.triangles;
            tr.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
            tr.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
            tr.vertexData.deviceAddress = vBuf.address();
            tr.vertexStride = sizeof(RtVertex);
            tr.maxVertex = vertCount - 1;
            tr.indexType = VK_INDEX_TYPE_UINT32;
            tr.indexData.deviceAddress = iBuf.address() + VkDeviceSize(firstTri) * 3 * sizeof(uint32_t);
            geoms.push_back(geo);
            VkAccelerationStructureBuildRangeInfoKHR rng{};
            rng.primitiveCount = triCount;
            ranges.push_back(rng);
            primCounts.push_back(triCount);
        };
        addGeom(0, opaqueTris, true);
        addGeom(opaqueTris, maskedTris, false);

        build = vkInfo<VkAccelerationStructureBuildGeometryInfoKHR>(
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR);
        build.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        build.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        if (allowUpdate) build.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
        build.geometryCount = static_cast<uint32_t>(geoms.size());
        build.pGeometries = geoms.data();

        auto sizes = vkInfo<VkAccelerationStructureBuildSizesInfoKHR>(
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
        vkGetAccelerationStructureBuildSizesKHR(g.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                &build, primCounts.data(), &sizes);
        storage.create(g, sizes.accelerationStructureSize,
                       VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        auto ci = vkInfo<VkAccelerationStructureCreateInfoKHR>(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR);
        ci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        ci.buffer = storage.handle;
        ci.size = storage.bytes;
        VK_CHECK(vkCreateAccelerationStructureKHR(g.device, &ci, nullptr, &handle));
        build.dstAccelerationStructure = handle;
        scratchBytes = std::max(sizes.buildScratchSize, sizes.updateScratchSize);

        auto ai = vkInfo<VkAccelerationStructureDeviceAddressInfoKHR>(
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR);
        ai.accelerationStructure = handle;
        address = vkGetAccelerationStructureDeviceAddressKHR(g.device, &ai);
    }

    void record(VkCommandBuffer cmd, VkDeviceAddress scratchAddr, bool refit) {
        build.mode = refit ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        build.srcAccelerationStructure = refit ? handle : VK_NULL_HANDLE;
        build.scratchData.deviceAddress = scratchAddr;
        const auto* rPtr = ranges.data();
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build, &rPtr);
    }
};

void asBarrier(VkCommandBuffer cmd) {
    auto b = vkInfo<VkMemoryBarrier2>(VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
    b.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    b.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    b.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    b.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    auto dep = vkInfo<VkDependencyInfo>(VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &dep);
}
} // namespace

nlohmann::json runHairRtBench(Gpu& gpu, const BenchOptions& opt) {
    std::cout << "\n=== 3. Hair in Ray Queries (BLAS Update/Build + Shadow 2 rpp + Reflection 1 rpp) ===\n";
    nlohmann::json results = nlohmann::json::array();

    auto asLimits = vkInfo<VkPhysicalDeviceAccelerationStructurePropertiesKHR>(
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR);
    auto props2 = vkInfo<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
    props2.pNext = &asLimits;
    vkGetPhysicalDeviceProperties2(gpu.physical, &props2);
    const VkDeviceSize align = asLimits.minAccelerationStructureScratchOffsetAlignment;
    auto alignedAddr = [&](const Buffer& b) { return (b.address() + align - 1) & ~(align - 1); };

    const VkBufferUsageFlags rtGeomFlags = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;

    // Build static scene BLAS once.
    const auto staticMesh = makeStaticYardStub();
    Buffer staticVBuf, staticIBuf;
    staticVBuf.upload(gpu, std::as_bytes(std::span(staticMesh.verts)), rtGeomFlags);
    staticIBuf.upload(gpu, std::as_bytes(std::span(staticMesh.indices)), rtGeomFlags);
    BlasObj staticBlas;
    staticBlas.initTriangles(gpu, staticVBuf, static_cast<uint32_t>(staticMesh.verts.size()),
                             staticIBuf, staticMesh.opaqueTriCount, 0, false);
    {
        Buffer initScratch;
        initScratch.create(gpu, staticBlas.scratchBytes + align,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
        auto cmd = gpu.begin();
        staticBlas.record(cmd, alignedAddr(initScratch), false);
        gpu.finish();
    }

    // Reserve TLAS for up to 2 instances (static scene 0x01 + optional moving hair 0x02).
    Buffer instBuf;
    instBuf.create(gpu, 2 * sizeof(VkAccelerationStructureInstanceKHR),
                   VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                   Memory::upload);
    auto tlasGeo = vkInfo<VkAccelerationStructureGeometryKHR>(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR);
    tlasGeo.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tlasGeo.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    tlasGeo.geometry.instances.data.deviceAddress = instBuf.address();
    auto tlasBuild = vkInfo<VkAccelerationStructureBuildGeometryInfoKHR>(
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR);
    tlasBuild.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    tlasBuild.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    tlasBuild.geometryCount = 1;
    tlasBuild.pGeometries = &tlasGeo;
    uint32_t maxInst = 2;
    auto tlasSizes = vkInfo<VkAccelerationStructureBuildSizesInfoKHR>(
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR);
    vkGetAccelerationStructureBuildSizesKHR(gpu.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &tlasBuild, &maxInst, &tlasSizes);
    Buffer tlasStorage;
    tlasStorage.create(gpu, tlasSizes.accelerationStructureSize,
                       VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);
    VkAccelerationStructureKHR tlasHandle{};
    {
        auto ci = vkInfo<VkAccelerationStructureCreateInfoKHR>(VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR);
        ci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        ci.buffer = tlasStorage.handle;
        ci.size = tlasStorage.bytes;
        VK_CHECK(vkCreateAccelerationStructureKHR(gpu.device, &ci, nullptr, &tlasHandle));
        tlasBuild.dstAccelerationStructure = tlasHandle;
    }

    struct ModeSpec { const char* name; const char* geom; bool rebuildEveryFrame; };
    const std::array modes{
        ModeSpec{"none_control",      "",            false},
        ModeSpec{"proxy_8k_refit",    "proxy_8k",    false},
        ModeSpec{"proxy_8k_rebuild",  "proxy_8k",    true},
        ModeSpec{"ribbons_32k_refit", "ribbons_32k", false},
        ModeSpec{"cards_35k_refit",   "cards_35k",   false},
    };
    struct ViewSpec { uint32_t w, h; float dist, fov; const char* tag; };
    const std::array views{
        ViewSpec{1920, 1080, 0.7f, 37.f, "1080p_close_0.7m"},
        ViewSpec{1920, 1080, 4.0f, 48.f, "1080p_follow_4.0m"},
        ViewSpec{2560, 1600, 0.7f, 37.f, "1600p_close_0.7m"},
        ViewSpec{2560, 1600, 4.0f, 48.f, "1600p_follow_4.0m"},
    };

    Buffer paramBuf;
    paramBuf.create(gpu, sizeof(RtParams), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, Memory::upload);
    BenchCmd runner(gpu);
    TimerPool timers(gpu, 6);

    for (const auto& m : modes) {
        const bool hasHair = m.geom[0] != '\0';
        RtMesh hairMesh = hasHair ? makeHairRtGeometry(m.geom) : RtMesh{};
        RtVertex dummyV{};
        uint32_t dummyI = 0;

        Buffer hairRestBuf, hairLiveBuf, hairIdxBuf, scratch;
        BlasObj hairBlas;
        VkDeviceSize scratchNeed = std::max(tlasSizes.buildScratchSize, tlasSizes.updateScratchSize);
        if (hasHair) {
            hairRestBuf.upload(gpu, std::as_bytes(std::span(hairMesh.verts)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            hairLiveBuf.upload(gpu, std::as_bytes(std::span(hairMesh.verts)), rtGeomFlags);
            hairIdxBuf.upload(gpu, std::as_bytes(std::span(hairMesh.indices)), rtGeomFlags);
            hairBlas.initTriangles(gpu, hairLiveBuf, static_cast<uint32_t>(hairMesh.verts.size()),
                                   hairIdxBuf, hairMesh.opaqueTriCount, hairMesh.maskedTriCount, true);
            scratchNeed = std::max(scratchNeed, hairBlas.scratchBytes);
        } else {
            hairRestBuf.upload(gpu, std::as_bytes(std::span(&dummyV, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            hairLiveBuf.upload(gpu, std::as_bytes(std::span(&dummyV, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
            hairIdxBuf.upload(gpu, std::as_bytes(std::span(&dummyI, 1)), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
        }
        scratch.create(gpu, scratchNeed + align,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);

        // Initial BLAS + TLAS build.
        std::vector<VkAccelerationStructureInstanceKHR> insts;
        auto makeInst = [](uint32_t id, uint32_t mask, VkDeviceAddress addr) {
            VkAccelerationStructureInstanceKHR ins{};
            ins.transform.matrix[0][0] = ins.transform.matrix[1][1] = ins.transform.matrix[2][2] = 1.f;
            ins.instanceCustomIndex = id;
            ins.mask = mask;
            ins.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            ins.accelerationStructureReference = addr;
            return ins;
        };
        insts.push_back(makeInst(0, 0x01, staticBlas.address));
        if (hasHair) insts.push_back(makeInst(1, 0x02, hairBlas.address));
        instBuf.write(insts.data(), insts.size() * sizeof(insts[0]));

        {
            auto cmd = runner.begin();
            if (hasHair) {
                hairBlas.record(cmd, alignedAddr(scratch), false);
                asBarrier(cmd);
            }
            tlasBuild.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
            tlasBuild.srcAccelerationStructure = VK_NULL_HANDLE;
            tlasBuild.scratchData.deviceAddress = alignedAddr(scratch);
            VkAccelerationStructureBuildRangeInfoKHR trng{};
            trng.primitiveCount = static_cast<uint32_t>(insts.size());
            const auto* rPtr = &trng;
            vkCmdBuildAccelerationStructuresKHR(cmd, 1, &tlasBuild, &rPtr);
            runner.finish(std::string("rt init ") + m.name);
        }

        for (const auto& vw : views) {
            BenchImage shadowImg, reflectImg;
            shadowImg.create(gpu, {vw.w, vw.h}, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
            reflectImg.create(gpu, {vw.w, vw.h}, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);

            {
                auto cmd = runner.begin();
                imageBarrier(cmd, shadowImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                             0, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                imageBarrier(cmd, reflectImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                             0, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                runner.finish(std::string("rt image init ") + m.name);
            }

            DescriptorPack pack(gpu);
            constexpr VkDescriptorType SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            constexpr VkDescriptorType ST = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            pack.init(std::array{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                                 SB, SB, SB, ST, ST});
            pack.bindBuffer(0, paramBuf);
            pack.bindAccel(1, tlasHandle);
            pack.bindBuffer(2, hairRestBuf);
            pack.bindBuffer(3, hairLiveBuf);
            pack.bindBuffer(4, hairIdxBuf);
            pack.bindImage(5, shadowImg.view, VK_IMAGE_LAYOUT_GENERAL);
            pack.bindImage(6, reflectImg.view, VK_IMAGE_LAYOUT_GENERAL);

            VkPipeline deformPipe = pack.compute("proxyDeformCS");
            VkPipeline shadowPipe = pack.compute("rtShadowCS");
            VkPipeline reflectPipe = pack.compute("rtReflectCS");

            Camera cam;
            cam.eye = {0.15f * vw.dist, vw.dist < 1.5f ? 1.65f : 1.50f, vw.dist};
            cam.verticalFov = vw.fov;
            cam.aimAt({0.f, vw.dist < 1.5f ? 1.62f : 1.15f, 0.f});
            glm::mat4 invVP = glm::inverse(cam.viewProjection(float(vw.w) / float(vw.h)));

            std::string rtLabel = std::string("rt ") + m.name + " " + vw.tag;
            std::vector<double> asMs, shadMs, reflMs, totMs;
            for (uint32_t f = 0; f < opt.warmup + opt.frames; ++f) {
                RtParams rp{};
                rp.inverseVP = invVP;
                rp.eye = {cam.eye, static_cast<float>(f) / 60.f};
                rp.sunDir = {glm::normalize(glm::vec3(0.55f, 0.52f, 0.65f)), 0.0085f};
                rp.width = vw.w;
                rp.height = vw.h;
                rp.hairVertCount = static_cast<uint32_t>(hairMesh.verts.size());
                rp.maskStartTri = hairMesh.opaqueTriCount;
                rp.frameNum = f;
                rp.rayMask = hasHair ? 0x03u : 0x01u;
                paramBuf.write(&rp, sizeof(rp));

                auto cmd = runner.begin();
                timers.reset(cmd);
                timers.mark(cmd, 0);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pack.pipeLayout, 0, 1, &pack.set, 0, nullptr);
                if (hasHair) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, deformPipe);
                    vkCmdDispatch(cmd, (rp.hairVertCount + 63u) / 64u, 1, 1);
                    computeBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                   VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT);
                    hairBlas.record(cmd, alignedAddr(scratch), !m.rebuildEveryFrame);
                    asBarrier(cmd);
                }
                tlasBuild.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
                tlasBuild.srcAccelerationStructure = tlasHandle;
                tlasBuild.scratchData.deviceAddress = alignedAddr(scratch);
                VkAccelerationStructureBuildRangeInfoKHR trng{};
                trng.primitiveCount = static_cast<uint32_t>(insts.size());
                const auto* rPtr = &trng;
                vkCmdBuildAccelerationStructuresKHR(cmd, 1, &tlasBuild, &rPtr);
                asBarrier(cmd);
                timers.mark(cmd, 1);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, shadowPipe);
                vkCmdDispatch(cmd, (vw.w + 7u) / 8u, (vw.h + 7u) / 8u, 1);
                timers.mark(cmd, 2);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, reflectPipe);
                vkCmdDispatch(cmd, (vw.w + 7u) / 8u, (vw.h + 7u) / 8u, 1);
                timers.mark(cmd, 3);
                runner.finish(rtLabel);

                if (f >= opt.warmup) {
                    auto ts = timers.read(4u, rtLabel);
                    asMs.push_back(timers.deltaMs(ts, 0, 1));
                    shadMs.push_back(timers.deltaMs(ts, 1, 2));
                    reflMs.push_back(timers.deltaMs(ts, 2, 3));
                    totMs.push_back(timers.deltaMs(ts, 0, 3));
                }
            }
            Stats asS = summarize(asMs), shS = summarize(shadMs), rfS = summarize(reflMs), toS = summarize(totMs);
            printRow(std::string("rt ") + m.name + " " + vw.tag, toS,
                     "AS=" + std::to_string(asS.mean).substr(0, 5) +
                     " sh=" + std::to_string(shS.mean).substr(0, 5) +
                     " rf=" + std::to_string(rfS.mean).substr(0, 5));
            results.push_back({
                {"mode", m.name}, {"view", vw.tag},
                {"opaque_tris", hairMesh.opaqueTriCount}, {"masked_tris", hairMesh.maskedTriCount},
                {"blas_bytes", hasHair ? hairBlas.storage.bytes : 0},
                {"as_update", statsJson(asS)}, {"shadow", statsJson(shS)},
                {"reflection", statsJson(rfS)}, {"total", statsJson(toS)},
            });
        }
    }

    vkDestroyAccelerationStructureKHR(gpu.device, tlasHandle, nullptr);
    return results;
}
} // namespace bench
