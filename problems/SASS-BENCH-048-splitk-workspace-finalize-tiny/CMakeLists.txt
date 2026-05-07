cmake_minimum_required(VERSION 3.28)
project(SASS-BENCH-048-splitk-workspace-finalize-tiny LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(KERNEL_ARCH "120" CACHE STRING "CUDA SM architecture")

add_executable(kernel kernel.cu)
set_target_properties(kernel PROPERTIES CUDA_ARCHITECTURES ${KERNEL_ARCH})
