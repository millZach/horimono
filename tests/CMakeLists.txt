add_executable(tatara_tests tests.cpp device.cpp graph.cpp flight.cpp resolution.cpp scene.cpp)
target_include_directories(tatara_tests PRIVATE ../engine/src)
target_link_libraries(tatara_tests PRIVATE tatara doctest::doctest Vulkan::Headers SDL3::SDL3)
add_test(NAME tatara_tests COMMAND tatara_tests)

add_executable(compare_frames compare.cpp)
target_include_directories(compare_frames SYSTEM PRIVATE ${Stb_INCLUDE_DIR})
