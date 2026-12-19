# Always ask the cooker to check content hashes, including on a warm build.
set(fixtures "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/fixtures")
add_custom_target(cook_fixtures ALL
    COMMAND tatara-cook "${CMAKE_CURRENT_SOURCE_DIR}/assets" "${fixtures}"
    DEPENDS tatara-cook VERBATIM)
install(DIRECTORY "${fixtures}" DESTINATION .)

add_executable(tatara_tests tests.cpp device.cpp graph.cpp flight.cpp resolution.cpp eye_adapt.cpp scene.cpp assets.cpp
    animation.cpp physics.cpp lighting.cpp sim.cpp)
target_sources(tatara_tests PRIVATE cook_sim.cpp)
target_sources(tatara_tests PRIVATE hair_sim.cpp)
target_sources(tatara_tests PRIVATE hair_render.cpp)
target_include_directories(tatara_tests PRIVATE ../engine/src)
target_link_libraries(tatara_tests PRIVATE tatara doctest::doctest Vulkan::Headers SDL3::SDL3)
if(TARGET player)
    target_sources(tatara_tests PRIVATE player.cpp)
    target_link_libraries(tatara_tests PRIVATE player)
endif()
add_dependencies(tatara_tests cook_fixtures)
add_test(NAME tatara_tests COMMAND tatara_tests WORKING_DIRECTORY "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")

find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME cooker_tests COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/test_cook.py"
    "$<TARGET_FILE:tatara-cook>" "${CMAKE_CURRENT_SOURCE_DIR}/assets")
add_test(NAME side_by_side_tests COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/test_side_by_side.py")
add_test(NAME build_guard_tests COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/tools/test_build.py")

add_executable(compare_frames compare.cpp)
target_include_directories(compare_frames SYSTEM PRIVATE ${Stb_INCLUDE_DIR})
