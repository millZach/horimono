find_package(Jolt CONFIG REQUIRED)
# Keep Jolt's CPU-specific compile flags local to its adapter.
add_library(tatara_physics OBJECT src/physics.cpp)
target_include_directories(tatara_physics PRIVATE include)
target_compile_definitions(tatara_physics PRIVATE GLM_FORCE_DEPTH_ZERO_TO_ONE GLM_FORCE_RADIANS)
target_link_libraries(tatara_physics PRIVATE Jolt::Jolt glm::glm-header-only)

add_library(tatara STATIC
    src/assets.cpp src/animation.cpp src/allocator.cpp src/application.cpp src/camera.cpp src/device.cpp src/gpu.cpp src/swapchain.cpp
    src/frame_graph.cpp src/render_graph.cpp src/image.cpp src/buffer.cpp src/programs.cpp src/world.cpp src/lights.cpp
    src/acceleration.cpp src/renderer.cpp src/resolution.cpp src/png.cpp src/flight.cpp src/timings.cpp src/overlay.cpp src/skin_lut.cpp
    src/sim.cpp)
target_compile_definitions(tatara PRIVATE VMA_STATIC_VULKAN_FUNCTIONS=0 VMA_DYNAMIC_VULKAN_FUNCTIONS=1)
target_include_directories(tatara PUBLIC include)
target_include_directories(tatara SYSTEM PRIVATE ${Stb_INCLUDE_DIR})
target_compile_definitions(tatara PUBLIC GLM_FORCE_DEPTH_ZERO_TO_ONE GLM_FORCE_RADIANS)
target_link_libraries(tatara
    PUBLIC glm::glm-header-only
    PRIVATE SDL3::SDL3 volk::volk Vulkan::Headers GPUOpen::VulkanMemoryAllocator
            imgui::imgui nlohmann_json::nlohmann_json tatara_physics)
target_sources(tatara PRIVATE src/hair_sim.cpp)

function(tatara_shader source entry profile)
    set(out "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${shader_dir}/${entry}.spv")
    set(code "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/shaders")
    add_custom_command(OUTPUT "${out}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/${shader_dir}"
        COMMAND "${DIRECTX_DXC_TOOL}" -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout
                ${defines} -T "${profile}_6_6" -E "${entry}" -O3 -Ges -WX -Fo "${out}"
                -I "${sky_dir}" -I "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/include" "${code}/${source}.hlsl"
        DEPENDS "${code}/${source}.hlsl" "${code}/scene.hlsli"
                "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/include/tatara/controls.h"
                "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/include/tatara/wind.h" ${ARGN} "${DIRECTX_DXC_TOOL}"
        VERBATIM)
    set(outputs ${outputs} "${out}" PARENT_SCOPE)
endfunction()

function(tatara_shader_set shader_dir)
    set(outputs)
    set(defines ${ARGN})
    set(code "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/shaders")
    set(rays "${code}/ray.hlsli")
    set(filter "${code}/filter.hlsli")
    set(light ${rays} "${code}/hair.hlsli" "${code}/light.hlsli" "${sky_dir}/sky_data.h" "${sky_dir}/sky.hlsli")
    set(indirect ${light} "${code}/indirect.hlsli")
    set(skin "${code}/skin.hlsli")
    tatara_shader(surface surfaceVS vs)
    tatara_shader(surface surfacePS ps)
    tatara_shader(wind windCS cs)
    if(defines)
        tatara_shader(skin skinCS cs)
        tatara_shader(surface maskedPS ps)
        tatara_shader(skin_light skinLightCS cs ${indirect} ${filter} ${skin})
        tatara_shader(skin_sss skinBlurXCS cs ${skin})
        tatara_shader(eye_optics eyeVS vs ${indirect})
        tatara_shader(eye_optics eyePS ps ${indirect})
    endif()
    set(shadow_common "${code}/shadow_common.hlsli")
    tatara_shader(shadow shadowCS cs ${rays} ${shadow_common})
    tatara_shader(shadow_resolve shadowResolveCS cs ${shadow_common})
    tatara_shader(shadow_filter shadowFilterCS cs ${shadow_common})
    tatara_shader(shadow_ref shadowRefCS cs ${rays})
    tatara_shader(indirect indirectCS cs ${indirect})
    tatara_shader(reconstruct reconstructCS cs ${rays})
    tatara_shader(reflection reflectionCS cs ${indirect})
    tatara_shader(lighting lightingCS cs ${indirect} ${filter} ${skin})
    tatara_shader(temporal temporalCS cs)
    tatara_shader(bloom bloomCS cs)
    tatara_shader(display displayVS vs ${filter} "${code}/neutral.h")
    tatara_shader(display displayPS ps ${filter} "${code}/neutral.h")
    tatara_shader(scale scalePS ps)
    tatara_shader(overlay overlayVS vs)
    tatara_shader(overlay overlayPS ps)
    tatara_shader(hair_sim strandSolveCS cs)
    tatara_shader(hair_sim guideInterpCS cs)
    tatara_shader(hair_sim strandExpandCS cs)
    tatara_shader(hair_sim proxyDeformCS cs)
    install(FILES ${outputs} DESTINATION "${shader_dir}")
    set(shader_outputs ${shader_outputs} ${outputs} PARENT_SCOPE)
endfunction()

# An application may replace the sky shared by primary and reflected rays.
function(tatara_shaders target)
    set(sky_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/shaders/default")
    if(ARGC GREATER 1)
        set(sky_dir "${ARGV1}")
    endif()
    # Keep the procedural array path free of descriptor indexing and alpha queries.
    set(shader_outputs)
    tatara_shader_set(shaders)
    tatara_shader_set(shaders/cooked -DTATARA_COOKED=1)
    add_custom_target(shaders DEPENDS ${shader_outputs})
    add_dependencies(${target} shaders)
endfunction()

target_sources(tatara PRIVATE src/cloth_sim.cpp)
set(CLOTH_SIM_SHADERS)
foreach(entry clothTickSetupCS clothPredictCS clothPdTriCS clothPdRhsCS clothPdFwdCS clothPdBackCS clothStrainCS clothStrainFusedCS clothHingeCS clothHingeFusedCS clothCollideCS clothProxyCS clothIntegrateCS clothTransferPosCS clothNormalTangentCS)
    set(out "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders/${entry}.spv")
    add_custom_command(OUTPUT "${out}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders"
        COMMAND "${DIRECTX_DXC_TOOL}" -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout
                -T cs_6_6 -E "${entry}" -O3 -Ges -WX -Fo "${out}"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cloth_sim.hlsl"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/cloth_sim.hlsl" "${DIRECTX_DXC_TOOL}"
        VERBATIM)
    list(APPEND CLOTH_SIM_SHADERS "${out}")
endforeach()
add_custom_target(cloth_sim_shaders DEPENDS ${CLOTH_SIM_SHADERS})
add_dependencies(tatara cloth_sim_shaders)
install(FILES ${CLOTH_SIM_SHADERS} DESTINATION shaders)
