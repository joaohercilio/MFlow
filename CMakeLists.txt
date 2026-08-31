cmake_minimum_required(VERSION 3.21)

if (EXISTS /dev/kfd)
    set(GPU_LANG HIP)
else ()
    set(GPU_LANG CUDA)
endif ()

# Ubuntu/Debian package ROCm under multiarch paths instead of /opt/rocm.
if (GPU_LANG STREQUAL HIP AND NOT EXISTS /opt/rocm)
    file(GLOB _hip /usr/lib/*/cmake/hip-lang)
    file(GLOB _bc /usr/lib/llvm-*/lib/clang/*/amdgcn/bitcode)
    string(REGEX REPLACE "/cmake/hip-lang$" "" _hip "${_hip}")
    string(REGEX MATCH "llvm-([0-9]+)" _ "${_bc}")

    set(CMAKE_HIP_COMPILER /usr/bin/clang++-${CMAKE_MATCH_1})
    set(CMAKE_HIP_COMPILER_ROCM_ROOT /usr)
    set(CMAKE_HIP_COMPILER_ROCM_LIB ${_hip})
    set(CMAKE_HIP_FLAGS_INIT "--rocm-path=/usr --rocm-device-lib-path=${_bc}")
endif ()

project(mflow LANGUAGES CXX ${GPU_LANG})

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif ()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_${GPU_LANG}_STANDARD 20)
set(CMAKE_${GPU_LANG}_STANDARD_REQUIRED ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/bin)

include_directories(${CMAKE_SOURCE_DIR})
include_directories(${CMAKE_SOURCE_DIR}/include)

set_source_files_properties(src/main.cpp PROPERTIES LANGUAGE ${GPU_LANG})

add_executable(mflow src/main.cpp)

set_target_properties(mflow PROPERTIES ${GPU_LANG}_ARCHITECTURES native)

target_compile_options(mflow PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:-ffast-math$<SEMICOLON>-fno-finite-math-only>
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
)
