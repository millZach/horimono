add_executable(horimono main.cpp geometry.cpp materials.cpp yard.cpp garden.cpp foliage.cpp props.cpp)
target_link_libraries(horimono PRIVATE tatara)
target_compile_definitions(horimono PRIVATE PROJECT_VERSION="${PROJECT_VERSION}")
install(TARGETS horimono RUNTIME DESTINATION .)
