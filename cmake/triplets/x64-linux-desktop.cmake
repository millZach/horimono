set(VCPKG_TARGET_ARCHITECTURE x64)
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE static)
set(VCPKG_CMAKE_SYSTEM_NAME Linux)

# SDL needs XInput2 to provide relative mouse motion on X11. The pinned
# port disables auto-detected extensions unless explicitly overridden.
if(PORT STREQUAL "sdl3")
    list(APPEND VCPKG_CMAKE_CONFIGURE_OPTIONS "-DSDL_X11_XINPUT=ON")
endif()
