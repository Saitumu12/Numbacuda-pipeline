cmake_minimum_required(VERSION 3.26)

project(numba_cuda VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "70;80;86;89;90")
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development.SABIModule)
find_package(CUDAToolkit REQUIRED)

Python_add_library(cuda_interop MODULE USE_SABI 3.9 WITH_SOABI
    numba_cuda/cuda_interop.cu
)

target_link_libraries(cuda_interop
    PRIVATE
        CUDA::cudart
        CUDA::cuda_driver
)

target_compile_features(cuda_interop PRIVATE cxx_std_17)

set_target_properties(cuda_interop PROPERTIES
    CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

install(TARGETS cuda_interop DESTINATION numba_cuda)
