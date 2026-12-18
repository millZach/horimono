add_library(player STATIC player.cpp script.cpp rig_view.cpp)
target_include_directories(player PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(player PUBLIC tatara PRIVATE nlohmann_json::nlohmann_json)

add_executable(horimono main.cpp scene.cpp geometry.cpp materials.cpp yard.cpp garden.cpp foliage.cpp props.cpp sky.cpp)
tatara_shaders(horimono "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
target_link_libraries(horimono PRIVATE player)
target_compile_definitions(horimono PRIVATE PROJECT_VERSION="${PROJECT_VERSION}")
install(TARGETS horimono RUNTIME DESTINATION .)
