# pkgsStatic musl smoke test — CMake project definition.
# Built via mkStaticCpuEngine (pkgs.pkgsStatic.stdenv + host cmake/ninja),
# which enforces -DBUILD_SHARED_LIBS=OFF and -DCMAKE_EXE_LINKER_FLAGS=-static
# and gates the result with `verify-elf --class fully-static`.
cmake_minimum_required(VERSION 3.16)
project(pkgsstatic_smoke LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(smoke main.cpp)

# Exercises static pthread linking (musl libpthread stub) on top of static
# libstdc++ via std::thread.
find_package(Threads REQUIRED)
target_link_libraries(smoke PRIVATE Threads::Threads)