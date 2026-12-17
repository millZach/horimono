find_path(CGLTF_INCLUDE_DIRS "cgltf.h" REQUIRED)
find_package(directxtex CONFIG REQUIRED)
find_package(xxHash CONFIG REQUIRED)

add_executable(tatara-cook scene.cpp cache.cpp gltf.cpp rig.cpp texture.cpp)
target_include_directories(tatara-cook PRIVATE ../../engine/src)
target_include_directories(tatara-cook SYSTEM PRIVATE ${CGLTF_INCLUDE_DIRS} ${Stb_INCLUDE_DIR})
target_link_libraries(tatara-cook PRIVATE tatara Microsoft::DirectXTex xxHash::xxhash nlohmann_json::nlohmann_json)
install(TARGETS tatara-cook RUNTIME DESTINATION .)
