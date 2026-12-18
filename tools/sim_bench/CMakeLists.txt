set(BENCH_SHADER_DIR "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders/sim_bench")
set(BENCH_SHADERS)

function(sim_bench_shader source entry profile)
    set(out "${BENCH_SHADER_DIR}/${entry}.spv")
    add_custom_command(OUTPUT "${out}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${BENCH_SHADER_DIR}"
        COMMAND "${DIRECTX_DXC_TOOL}" -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout
                -T "${profile}_6_6" -E "${entry}" -O3 -Ges -WX -Fo "${out}"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${source}.hlsl"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${source}.hlsl" "${DIRECTX_DXC_TOOL}"
        VERBATIM)
    set(BENCH_SHADERS ${BENCH_SHADERS} "${out}" PARENT_SCOPE)
endfunction()

sim_bench_shader(strand_solve strandSolveCS cs)
sim_bench_shader(strand_solve strandExpandCS cs)

sim_bench_shader(strand_draw opaqueVS vs)
sim_bench_shader(strand_draw opaquePS ps)
sim_bench_shader(strand_draw visClearCS cs)
sim_bench_shader(strand_draw visRasterCS cs)
sim_bench_shader(strand_draw visResolveCS cs)
sim_bench_shader(strand_draw msaaStrandVS vs)
sim_bench_shader(strand_draw msaaStrandPS ps)
sim_bench_shader(strand_draw msaaOptDepthVS vs)
sim_bench_shader(strand_draw msaaOptDepthPS ps)
sim_bench_shader(strand_draw msaaResolveCS cs)
sim_bench_shader(strand_draw domClearCS cs)
sim_bench_shader(strand_draw domFrontCS cs)
sim_bench_shader(strand_draw domAccumCS cs)

sim_bench_shader(hair_rt proxyDeformCS cs)
sim_bench_shader(hair_rt rtShadowCS cs)
sim_bench_shader(hair_rt rtReflectCS cs)

sim_bench_shader(cloth_solve clothPredictCS cs)
sim_bench_shader(cloth_solve clothStrainGSCS cs)
sim_bench_shader(cloth_solve clothHingeGSCS cs)
sim_bench_shader(cloth_solve clothHingeJacobiCS cs)
sim_bench_shader(cloth_solve clothJacobiApplyCS cs)
sim_bench_shader(cloth_solve clothCollideCS cs)
sim_bench_shader(cloth_solve clothTransferCS cs)

add_custom_target(sim_bench_shaders DEPENDS ${BENCH_SHADERS})

add_executable(sim_bench
    main.cpp
    bench_strand.cpp
    bench_draw.cpp
    bench_rt.cpp
    bench_cloth.cpp)
target_sources(sim_bench PRIVATE strip_hair.cpp)
target_sources(sim_bench PRIVATE strip_hair_render.cpp)
target_include_directories(sim_bench PRIVATE "${PROJECT_SOURCE_DIR}/engine/src")
target_include_directories(sim_bench SYSTEM PRIVATE ${Stb_INCLUDE_DIR})
target_compile_definitions(sim_bench PRIVATE VMA_STATIC_VULKAN_FUNCTIONS=0 VMA_DYNAMIC_VULKAN_FUNCTIONS=1)
target_link_libraries(sim_bench PRIVATE tatara volk::volk Vulkan::Headers GPUOpen::VulkanMemoryAllocator nlohmann_json::nlohmann_json)
add_dependencies(sim_bench sim_bench_shaders)
