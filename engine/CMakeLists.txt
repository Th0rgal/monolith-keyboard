cmake_minimum_required(VERSION 3.22.1)
project(monolith_ime LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(MONOLITH_ENABLE_LLAMA "Link llama.cpp for on-device bilingual Transformer reranking" ON)
option(MONOLITH_BUILD_TESTS "Build standalone host unit tests" OFF)

set(MONOLITH_CORE_SRCS
    src/spatial_model.cpp
    src/lexicon.cpp
    src/llama_reranker.cpp
    src/autocorrect_engine.cpp
)

set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp")
if(MONOLITH_ENABLE_LLAMA AND EXISTS "${LLAMA_DIR}/CMakeLists.txt")
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
    set(GGML_CUDA OFF CACHE BOOL "" FORCE)
    set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
    set(GGML_METAL OFF CACHE BOOL "" FORCE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    if(ANDROID)
        # Snapdragon 8 Elite (Razr 60 Ultra) supports ARMv8.2+ dotprod/i8mm/fp16
        set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)
    endif()
    add_subdirectory("${LLAMA_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)
    set(HAVE_LLAMA ON)
else()
    set(HAVE_LLAMA OFF)
endif()

add_library(monolith_core STATIC ${MONOLITH_CORE_SRCS})
if(ANDROID)
    target_link_libraries(monolith_core PUBLIC icu)
else()
    find_package(ICU REQUIRED COMPONENTS uc)
    target_link_libraries(monolith_core PUBLIC ICU::uc)
endif()
target_include_directories(monolith_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
if(HAVE_LLAMA)
    target_compile_definitions(monolith_core PUBLIC MONOLITH_WITH_LLAMA=1)
    target_link_libraries(monolith_core PUBLIC llama)
endif()
if(NOT MSVC)
    target_compile_options(monolith_core PRIVATE -O3 -Wall -Wextra)
endif()

if(ANDROID)
    add_library(monolith_ime SHARED src/jni_bridge.cpp)
    target_link_libraries(monolith_ime PRIVATE monolith_core log)
    target_compile_options(monolith_ime PRIVATE -O3 -fvisibility=hidden)
endif()

if(MONOLITH_BUILD_TESTS)
    add_executable(monolith_engine_test tests/engine_test.cpp)
    target_link_libraries(monolith_engine_test PRIVATE monolith_core)
endif()
