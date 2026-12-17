add_library(tatara STATIC
    src/allocator.cpp src/application.cpp src/camera.cpp src/device.cpp src/gpu.cpp src/swapchain.cpp
    src/frame_graph.cpp src/render_graph.cpp src/image.cpp src/buffer.cpp src/programs.cpp src/world.cpp
    src/acceleration.cpp src/renderer.cpp src/resolution.cpp src/png.cpp src/flight.cpp src/timings.cpp src/overlay.cpp)
target_compile_definitions(tatara PRIVATE VMA_STATIC_VULKAN_FUNCTIONS=0 VMA_DYNAMIC_VULKAN_FUNCTIONS=1)
target_include_directories(tatara PUBLIC include)
target_include_directories(tatara SYSTEM PRIVATE ${Stb_INCLUDE_DIR})
target_compile_definitions(tatara PUBLIC GLM_FORCE_DEPTH_ZERO_TO_ONE GLM_FORCE_RADIANS)
target_link_libraries(tatara
    PUBLIC glm::glm-header-only
    PRIVATE SDL3::SDL3 volk::volk Vulkan::Headers GPUOpen::VulkanMemoryAllocator
            imgui::imgui nlohmann_json::nlohmann_json)

function(shader source entry profile)
    set(out "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders/${entry}.spv")
    add_custom_command(OUTPUT "${out}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/shaders"
        COMMAND "${DIRECTX_DXC_TOOL}" -spirv -fspv-target-env=vulkan1.3 -fvk-use-dx-layout
                -T "${profile}_6_6" -E "${entry}" -O3 -Ges -WX -Fo "${out}"
                "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${source}.hlsl"
        DEPENDS "shaders/${source}.hlsl" ${ARGN} "${DIRECTX_DXC_TOOL}"
        VERBATIM)
    set(outputs ${outputs} "${out}" PARENT_SCOPE)
endfunction()

shader(surface surfaceVS vs shaders/scene.hlsli)
shader(surface surfacePS ps shaders/scene.hlsli)
shader(shadow shadowCS cs shaders/scene.hlsli shaders/ray.hlsli)
shader(ambient ambientCS cs shaders/scene.hlsli shaders/ray.hlsli)
shader(reflection reflectionCS cs shaders/scene.hlsli shaders/light.hlsli shaders/sky.hlsli shaders/ray.hlsli)
shader(lighting lightingCS cs shaders/scene.hlsli shaders/light.hlsli shaders/sky.hlsli shaders/ray.hlsli shaders/filter.hlsli)
shader(temporal temporalCS cs shaders/scene.hlsli)
shader(bloom bloomCS cs shaders/scene.hlsli)
shader(display displayVS vs shaders/scene.hlsli shaders/filter.hlsli)
shader(display displayPS ps shaders/scene.hlsli shaders/filter.hlsli)
shader(scale scalePS ps shaders/scene.hlsli)
shader(overlay overlayVS vs shaders/scene.hlsli)
shader(overlay overlayPS ps shaders/scene.hlsli)
add_custom_target(shaders DEPENDS ${outputs})
add_dependencies(tatara shaders)
install(FILES ${outputs} DESTINATION shaders)
