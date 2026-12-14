cmake_minimum_required(VERSION 3.22.1)
project(monolith_ime LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(MONOLITH_BUILD_TESTS "Build standalone host unit tests" OFF)

set(MONOLITH_CORE_SRCS
    src/spatial_model.cpp
    src/lexicon.cpp
    src/linfer_tokenizer.cpp
    src/linfer_scorer.cpp
    src/candidate_ranker.cpp
    src/autocorrect_engine.cpp
    src/local_personalizer.cpp
    src/hexagon_probe.cpp
)

add_library(monolith_core STATIC ${MONOLITH_CORE_SRCS})
if(NOT MSVC)
    set_source_files_properties(src/candidate_ranker.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
if(ANDROID)
    target_link_libraries(monolith_core PUBLIC icu dl)
else()
    find_package(Threads REQUIRED)
    find_package(ICU REQUIRED COMPONENTS uc)
    target_link_libraries(monolith_core PUBLIC ICU::uc Threads::Threads ${CMAKE_DL_LIBS})
endif()
target_include_directories(monolith_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
if(NOT MSVC)
    target_compile_options(monolith_core PRIVATE -O3 -Wall -Wextra)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)")
        target_compile_options(monolith_core PRIVATE -march=armv8.2-a+dotprod)
    endif()
endif()

if(ANDROID)
    add_library(monolith_ime SHARED src/jni_bridge.cpp)
    target_link_libraries(monolith_ime PRIVATE monolith_core log)
    target_compile_options(monolith_ime PRIVATE -O3 -fvisibility=hidden)
endif()

if(MONOLITH_BUILD_TESTS)
    add_executable(monolith_engine_test tests/engine_test.cpp)
    target_link_libraries(monolith_engine_test PRIVATE monolith_core)

    add_executable(monolith_linfer_parity_test tests/linfer_parity_test.cpp)
    target_link_libraries(monolith_linfer_parity_test PRIVATE monolith_core)

    add_executable(monolith_ranker_parity_test tests/ranker_parity_test.cpp)
    target_link_libraries(monolith_ranker_parity_test PRIVATE monolith_core)

    add_executable(monolith_personalization_test tests/personalization_test.cpp)
    target_link_libraries(monolith_personalization_test PRIVATE monolith_core)

    add_executable(monolith_c6_backend_test tests/c6_backend_test.cpp)
    target_link_libraries(monolith_c6_backend_test PRIVATE monolith_core)

    add_executable(monolith_c2_c3_runner ../tools/c2_c3_runner.cpp)
    target_link_libraries(monolith_c2_c3_runner PRIVATE monolith_core)

    add_executable(monolith_train_c3_fast ../tools/train_c3_fast.cpp)
endif()
