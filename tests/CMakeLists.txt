add_executable(tatara_tests tests.cpp)
target_link_libraries(tatara_tests PRIVATE tatara doctest::doctest)
add_test(NAME tatara_tests COMMAND tatara_tests)
