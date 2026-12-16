add_executable(tatara_tests tests.cpp device.cpp graph.cpp)
target_link_libraries(tatara_tests PRIVATE tatara doctest::doctest Vulkan::Headers)
add_test(NAME tatara_tests COMMAND tatara_tests)
