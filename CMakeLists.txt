cmake_minimum_required(VERSION 3.20)
project(voxelsim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options($<$<CONFIG:Release>:-O3> $<$<CONFIG:Release>:-DNDEBUG>)

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(VOXEL_CUDA_SOURCES src/cuda_backend.cu)
  set(VOXEL_HAVE_CUDA ON)
  message(STATUS "CUDA toolkit found: building with GPU backend (${CMAKE_CUDA_COMPILER})")
else()
  set(VOXEL_CUDA_SOURCES "")
  set(VOXEL_HAVE_CUDA OFF)
  message(STATUS "CUDA toolkit NOT found: building CPU-only (CUDA backend compiles when nvcc is available)")
endif()

add_executable(voxelsim
  src/main.cpp
  src/world.cpp
  src/mesh.cpp
  src/cpu_backend.cpp
  src/agents.cpp
  src/render.cpp
  src/pool.cpp
  ${VOXEL_CUDA_SOURCES}
)
target_include_directories(voxelsim PRIVATE src)
target_compile_options(voxelsim PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-march=native -ffast-math -fno-plt>
  $<$<CXX_COMPILER_ID:MSVC>:/arch:AVX2 /fp:fast>
)
target_link_libraries(voxelsim PRIVATE Threads::Threads)
find_package(Threads REQUIRED)

if(VOXEL_HAVE_CUDA)
  target_compile_definitions(voxelsim PRIVATE VOXEL_WITH_CUDA=1)
  set_target_properties(voxelsim PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
endif()

# Syntax-check the CUDA translation unit with the host compiler even when
# nvcc is absent: __global__/__device__/launch syntax is macro-guarded.
add_custom_target(cuda_syntax_check
  COMMAND ${CMAKE_CXX_COMPILER} -std=c++20 -fsyntax-only -x c++
          -D__global__= -D__device__= -D__host__= -D__shared__= -D__constant__=
          -I${CMAKE_CURRENT_SOURCE_DIR}/src
          ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda_backend.cu
  COMMENT "Host-compiler syntax check of cuda_backend.cu"
  VERBATIM
)
