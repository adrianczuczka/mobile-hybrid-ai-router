cmake_minimum_required(VERSION 3.22.1)
project(llama_offline_jni LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Resolve pinned llama.cpp directory:
# 1) Explicit -DLLAMA_CPP_DIR=...
# 2) Environment variable LLAMA_CPP_DIR
# 3) Repo-local pinned checkout at android/third_party/llama.cpp
if(NOT DEFINED LLAMA_CPP_DIR OR "${LLAMA_CPP_DIR}" STREQUAL "")
    if(DEFINED ENV{LLAMA_CPP_DIR} AND NOT "$ENV{LLAMA_CPP_DIR}" STREQUAL "")
        set(LLAMA_CPP_DIR "$ENV{LLAMA_CPP_DIR}")
    else()
        get_filename_component(
            DEFAULT_LLAMA_CPP_DIR
            "${CMAKE_CURRENT_LIST_DIR}/../../../../third_party/llama.cpp"
            ABSOLUTE
        )
        set(LLAMA_CPP_DIR "${DEFAULT_LLAMA_CPP_DIR}")
    endif()
endif()

if(NOT EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "LLAMA_CPP_DIR (${LLAMA_CPP_DIR}) does not point to a llama.cpp checkout. "
        "Run ./scripts/setup_llama_cpp.sh or pass -PLLAMA_CPP_DIR=/path/to/llama.cpp.")
endif()

option(ENABLE_LLAMA_VULKAN "Enable Vulkan GPU backend in llama.cpp" OFF)

# Lean, Android-safe llama.cpp build flags (pinned against llama.cpp b13465)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_HTTPLIB OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_RPC OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)

if(ANDROID)
    # Cross-compiling for Android ARM64/x86_64: disable host-native CPU probing and
    # enable ARMv8.2 fp16+dotprod + Arm KleidiAI runtime-dispatched microkernels on arm64-v8a.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    if(ANDROID_ABI STREQUAL "arm64-v8a")
        set(GGML_CPU_ARM_ARCH "armv8.2-a+fp16+dotprod" CACHE STRING "" FORCE)
        set(GGML_CPU_KLEIDIAI ON CACHE BOOL "" FORCE)
    else()
        set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)
    endif()
endif()

# Enable Vulkan GPU offload on Android arm64-v8a (skip x86_64 emulator ABI to keep CI fast & lean).
if(ENABLE_LLAMA_VULKAN AND (NOT ANDROID OR ANDROID_ABI STREQUAL "arm64-v8a"))
    if(ANDROID AND DEFINED VULKAN_HEADERS_INCLUDE_DIR AND EXISTS "${VULKAN_HEADERS_INCLUDE_DIR}/vulkan/vulkan.hpp")
        set(Vulkan_INCLUDE_DIR "${VULKAN_HEADERS_INCLUDE_DIR}" CACHE PATH "" FORCE)
        find_library(ANDROID_VULKAN_LIB vulkan)
        if(ANDROID_VULKAN_LIB)
            set(Vulkan_LIBRARY "${ANDROID_VULKAN_LIB}" CACHE FILEPATH "" FORCE)
        endif()
    endif()
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
else()
    set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
endif()

add_subdirectory("${LLAMA_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp")

add_library(llama_offline_jni SHARED llama_jni_bridge.cpp)

target_include_directories(llama_offline_jni PRIVATE
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/ggml/include"
    "${LLAMA_CPP_DIR}/common"
    "${LLAMA_CPP_DIR}/vendor"
)

if(TARGET llama-common)
    set(LLAMA_COMMON_TARGET llama-common)
else()
    set(LLAMA_COMMON_TARGET common)
endif()

if(ANDROID)
    find_library(log-lib log)
    target_link_libraries(llama_offline_jni PRIVATE llama ${LLAMA_COMMON_TARGET} ${log-lib} dl)
    if(GGML_VULKAN)
        target_compile_definitions(llama_offline_jni PRIVATE GGML_USE_VULKAN)
        if(DEFINED Vulkan_INCLUDE_DIR)
            target_include_directories(llama_offline_jni PRIVATE "${Vulkan_INCLUDE_DIR}")
        endif()
    endif()
else()
    # Host JVM build (Linux/macOS) for automated native JNI verification
    find_package(JNI REQUIRED)
    target_include_directories(llama_offline_jni PRIVATE ${JNI_INCLUDE_DIRS})
    target_link_libraries(llama_offline_jni PRIVATE llama ${LLAMA_COMMON_TARGET})
endif()
