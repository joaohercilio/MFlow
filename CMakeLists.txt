cmake_minimum_required(VERSION 3.24)   # CUDA_ARCHITECTURES native

if (EXISTS /dev/kfd)
    set(GPU_LANG HIP)
    set(CMAKE_HIP_COMPILER /opt/rocm/lib/llvm/bin/clang++)
else ()
    set(GPU_LANG CUDA)
endif ()

project(mflow LANGUAGES CXX ${GPU_LANG})

if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif ()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_${GPU_LANG}_STANDARD 20)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/bin)

include_directories(${CMAKE_SOURCE_DIR}/include)

# the HIP headers: Arch installs them under /usr/include, the ROCm apt
# repository under /opt/rocm/include on both AMD and NVIDIA machines
if (EXISTS /opt/rocm/include)
    include_directories(/opt/rocm/include)
endif ()
set_source_files_properties(src/main.cpp PROPERTIES LANGUAGE ${GPU_LANG})

add_executable(mflow src/main.cpp)
set_target_properties(mflow PROPERTIES ${GPU_LANG}_ARCHITECTURES native)

target_compile_options(mflow PRIVATE
        $<$<COMPILE_LANGUAGE:HIP>:-ffast-math$<SEMICOLON>-fno-finite-math-only>
        $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>
)

if (GPU_LANG STREQUAL HIP)
    target_link_options(mflow PRIVATE -L/opt/rocm/lib)
    find_package(hipfft REQUIRED)
    target_link_libraries(mflow PRIVATE hip::hipfft)
else ()
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(mflow PRIVATE CUDA::cufft)
endif ()
