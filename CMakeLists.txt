cmake_minimum_required(VERSION 3.24)
project(aragorn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ARAGORN_BACKEND "openmp" CACHE STRING "Kokkos backend: openmp, cuda, hip, threads, serial")

if(ARAGORN_BACKEND STREQUAL "openmp")
  set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "" FORCE)
elseif(ARAGORN_BACKEND STREQUAL "cuda")
  set(Kokkos_ENABLE_CUDA ON CACHE BOOL "" FORCE)
  set(Kokkos_ENABLE_CUDA_LAMBDA ON CACHE BOOL "nvcc by default turns off GPU Lambda expressions, so this turns them on" FORCE)
elseif(ARAGORN_BACKEND STREQUAL "hip")
  set(Kokkos_ENABLE_HIP ON CACHE BOOL "For AMD hardware" FORCE)
elseif(ARAGORN_BACKEND STREQUAL "threads")
  set(Kokkos_ENABLE_THREADS ON CACHE BOOL "uses the Standard C++ std::threads in case you don't have `libomp`" FORCE)
endif()

if(ARAGORN_GPU_ARCH)
  set(Kokkos_ARCH_${ARAGORN_GPU_ARCH} ON CACHE BOOL "Tell Kokkos the target GPU architecture explicitly" FORCE)
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE ON CACHE BOOL "" FORCE) # A dynamic library gets loaded at an arbitrary memory address in RAM when you `import` it, so its machine code must use relative offsets (position-independent code). Because the static Kokkos (.a) gets linked inside our dynamic `_mc.so`, Kokkos also needs `-fPIC` or the linker rejects it.

include(FetchContent)
FetchContent_Declare(
  kokkos
  URL https://github.com/kokkos/kokkos/archive/refs/tags/4.7.01.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(kokkos)

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_mc cpp/bindings.cpp cpp/mc_highenergy.cpp)
target_link_libraries(_mc PRIVATE Kokkos::kokkos)
target_compile_options(_mc PRIVATE -Wall -Wextra)

install(TARGETS _mc LIBRARY DESTINATION aragorn)
