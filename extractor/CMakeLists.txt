cmake_minimum_required(VERSION 3.28)
project(sass-bench-extractor LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD 17)

find_package(CUDAToolkit REQUIRED)

# GPU architecture
set(NVBIT_ARCH "120" CACHE STRING "CUDA SM architecture number")

# Path to NVBit core
set(NVBIT_PATH "${CMAKE_SOURCE_DIR}/../nvbit/core" CACHE PATH "Path to NVBit core directory")

# Imported static library for libnvbit.a
add_library(nvbit STATIC IMPORTED)
set_target_properties(nvbit PROPERTIES
    IMPORTED_LOCATION "${NVBIT_PATH}/libnvbit.a"
    INTERFACE_INCLUDE_DIRECTORIES "${NVBIT_PATH}"
)

# --- Regular sources (device-code separate compilation) ---
add_library(extractor_objs OBJECT extractor.cu)
set_target_properties(extractor_objs PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
    CUDA_ARCHITECTURES ${NVBIT_ARCH}
)
target_include_directories(extractor_objs PRIVATE "${NVBIT_PATH}")
target_compile_options(extractor_objs PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas -cloning=no -Xcompiler -Wall>
)

# --- Inject sources (NVBit instrumentation flags + nvbit_reg_rw.h) ---
add_library(extractor_inject OBJECT inject_funcs.cu)
set_target_properties(extractor_inject PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
    CUDA_ARCHITECTURES ${NVBIT_ARCH}
)
target_include_directories(extractor_inject PRIVATE "${NVBIT_PATH}")
target_compile_options(extractor_inject PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        -Xptxas -astoolspatch
        --keep-device-functions
        -Xcompiler -Wall
    >
)

# --- Link into shared library ---
add_library(extractor SHARED)
set_target_properties(extractor PROPERTIES
    CUDA_ARCHITECTURES ${NVBIT_ARCH}
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    PREFIX ""
    OUTPUT_NAME extractor
)
target_link_libraries(extractor PRIVATE extractor_objs extractor_inject nvbit CUDA::cuda_driver CUDA::cudart_static)
