cmake_minimum_required(VERSION 3.24)
project(FrameWarpVulkan LANGUAGES C CXX)

if(NOT WIN32 OR NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "Frame Warp Vulkan requires x64 Windows and MSVC.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(FRAMEWARP_DEPS "${CMAKE_CURRENT_SOURCE_DIR}/../../deps" CACHE PATH "Source dependencies for Frame Warp")
find_package(Vulkan 1.4.309 REQUIRED COMPONENTS glslangValidator)

set(reshade "${FRAMEWARP_DEPS}/reshade/include")
set(streamline "${FRAMEWARP_DEPS}/streamline-vulkan/include")
set(ngx "${FRAMEWARP_DEPS}/ngx-vulkan/external/ngx-sdk/include")
set(minhook "${FRAMEWARP_DEPS}/minhook")
set(imgui "${FRAMEWARP_DEPS}/imgui")
foreach(header IN ITEMS "${reshade}/reshade.hpp" "${streamline}/sl.h" "${ngx}/nvsdk_ngx_helpers_vk.h" "${minhook}/include/MinHook.h" "${imgui}/imgui.h")
    if(NOT EXISTS "${header}")
        message(FATAL_ERROR "Missing ${header}. Run scripts/fetch-vulkan-deps.ps1 first.")
    endif()
endforeach()

add_subdirectory("${minhook}" "${CMAKE_CURRENT_BINARY_DIR}/minhook" EXCLUDE_FROM_ALL)
set(shader "${CMAKE_CURRENT_BINARY_DIR}/game-worker-shader.hpp")
add_custom_command(
    OUTPUT "${shader}"
    COMMAND Vulkan::glslangValidator -V --vn gameWorkerShader -o "${shader}" "${CMAKE_CURRENT_SOURCE_DIR}/game-worker-capture.comp"
    DEPENDS game-worker-capture.comp
    VERBATIM
)

add_library(FrameWarpVulkan SHARED game-observer.cpp "${shader}")
target_include_directories(FrameWarpVulkan PRIVATE "${reshade}" "${streamline}" "${imgui}" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(FrameWarpVulkan PRIVATE Vulkan::Vulkan minhook user32)
target_compile_definitions(FrameWarpVulkan PRIVATE _CRT_SECURE_NO_WARNINGS)
set_target_properties(FrameWarpVulkan PROPERTIES SUFFIX ".addon64")

add_library(FrameWarpDeviceBridge SHARED vulkan-device-bridge.cpp)
target_link_libraries(FrameWarpDeviceBridge PRIVATE Vulkan::Headers)
target_link_options(FrameWarpDeviceBridge PRIVATE "/EXPORT:vkNegotiateLoaderLayerInterfaceVersion=frameWarpNegotiate")

add_executable(LatewarpWorker latewarp-worker.cpp)
target_include_directories(LatewarpWorker PRIVATE "${ngx}")
target_link_libraries(LatewarpWorker PRIVATE Vulkan::Vulkan user32)
target_compile_definitions(LatewarpWorker PRIVATE _CRT_SECURE_NO_WARNINGS)
