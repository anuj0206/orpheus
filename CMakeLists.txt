cmake_minimum_required(VERSION 3.25)
project(orpheus LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)
include(CTest)
option(ORPHEUS_BUILD_BENCHMARKS "Build standalone GPU benchmarks" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

find_package(nlohmann_json 3.12 QUIET)
if(NOT nlohmann_json_FOUND)
    include(FetchContent)
    FetchContent_Declare(json
        URL https://codeload.github.com/nlohmann/json/tar.gz/refs/tags/v3.12.0
        URL_HASH SHA256=4b92eb0c06d10683f7447ce9406cb97cd4b453be18d7279320f7b2f025c10187)
    FetchContent_MakeAvailable(json)
endif()

include(FetchContent)
FetchContent_Declare(miniaudio
    URL https://raw.githubusercontent.com/mackron/miniaudio/0.11.23/miniaudio.h
    URL_HASH SHA256=7e4f3f13c8fe66df2080ac3dd12a89193e3c2463cb7f067c798abd7331cd8ee6
    DOWNLOAD_NO_EXTRACT TRUE)
FetchContent_MakeAvailable(miniaudio)

add_library(orpheus-format STATIC
    src/model/safetensors.cpp
    src/model/schema.cpp
    src/model/convert.cpp)
target_include_directories(orpheus-format PUBLIC src)
target_link_libraries(orpheus-format PRIVATE nlohmann_json::nlohmann_json)

add_executable(orpheus-convert tools/convert.cpp)
target_link_libraries(orpheus-convert PRIVATE orpheus-format)
add_executable(orpheus-inspect tools/inspect.cpp)
target_link_libraries(orpheus-inspect PRIVATE orpheus-format)

add_library(orpheus STATIC
    src/runtime/device.cpp
    src/model/model.cpp
    src/ops/linear.cpp
    src/ops/audio.cpp
    src/ops/encoder.cpp
    src/ops/encoder_gemm.cpp
    src/cuda/kernels/encoder.cu
    src/cuda/kernels/frontend.cu
    src/inference/policy.cpp
    src/inference/decoder.cpp
    src/inference/window.cpp
    src/inference/live.cpp
    src/session/live.cpp
    src/session/session.cpp
    src/session/timeline.cpp
    src/session/midi.cpp
    src/audio/capture.cpp
    src/audio/input.cpp
    src/audio/miniaudio.cpp
    src/audio/wav.cpp
    src/cuda/kernels/select.cu
    src/cuda/kernels/attention.cu
    src/cuda/kernels/tiled.cu
    src/cuda/kernels/pointwise.cu
    src/cuda/kernels/projection.cu)
target_include_directories(orpheus PUBLIC include PRIVATE src ${miniaudio_SOURCE_DIR})
target_compile_features(orpheus PUBLIC cxx_std_20)
target_link_libraries(orpheus PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cufft orpheus-format)

function(orpheus_program target source)
    add_executable(${target} ${source})
    target_include_directories(${target} PRIVATE src)
    target_link_libraries(${target} PRIVATE orpheus CUDA::cudart)
endfunction()

add_executable(orpheus-window tools/window.cpp)
target_link_libraries(orpheus-window PRIVATE orpheus nlohmann_json::nlohmann_json)
add_executable(orpheus-cli tools/transcribe.cpp tools/live.cpp)
target_include_directories(orpheus-cli PRIVATE src)
set_target_properties(orpheus-cli PROPERTIES OUTPUT_NAME orpheus)
target_link_libraries(orpheus-cli PRIVATE orpheus nlohmann_json::nlohmann_json)
if(MSVC)
    target_compile_options(orpheus-cli PRIVATE /utf-8)
endif()

if(BUILD_TESTING OR ORPHEUS_BUILD_BENCHMARKS)
    orpheus_program(orpheus-encoder-review benchmarks/native/encoder_review.cpp)
    orpheus_program(orpheus-audio-check benchmarks/native/audio.cpp)
    target_link_libraries(orpheus-audio-check PRIVATE nlohmann_json::nlohmann_json)
    orpheus_program(orpheus-decoder benchmarks/native/decoder.cpp)
    orpheus_program(orpheus-graphs benchmarks/native/graphs.cpp)
    orpheus_program(orpheus-attention benchmarks/native/attention.cpp)
    target_link_libraries(orpheus-attention PRIVATE nlohmann_json::nlohmann_json)
    orpheus_program(orpheus-selection benchmarks/native/selection.cpp)
    target_link_libraries(orpheus-selection PRIVATE nlohmann_json::nlohmann_json)
    target_link_libraries(orpheus-graphs PRIVATE nlohmann_json::nlohmann_json)
    target_link_libraries(orpheus-decoder PRIVATE nlohmann_json::nlohmann_json)
    option(ORPHEUS_PROFILE_DECODER "Enable warmed Nsight capture in decoder and pipeline benchmarks" OFF)
    if(ORPHEUS_PROFILE_DECODER)
        find_path(ORPHEUS_PROFILER_INCLUDE cuda_profiler_api.h HINTS ${CUDAToolkit_INCLUDE_DIRS} REQUIRED)
        find_path(ORPHEUS_NVTX_INCLUDE nvtx3/nvToolsExt.h HINTS ${CUDAToolkit_INCLUDE_DIRS} REQUIRED)
        target_include_directories(orpheus-decoder PRIVATE ${ORPHEUS_PROFILER_INCLUDE} ${ORPHEUS_NVTX_INCLUDE})
        target_compile_definitions(orpheus-decoder PRIVATE ORPHEUS_PROFILE_DECODER)
    endif()
    add_library(orpheus-op-checks STATIC benchmarks/native/ops.cpp)
    target_include_directories(orpheus-op-checks PRIVATE src)
    target_link_libraries(orpheus-op-checks PRIVATE orpheus CUDA::cudart)
endif()

if(BUILD_TESTING)
    function(orpheus_test name source label)
        if(label STREQUAL "cpu")
            add_executable(test_${name} ${source})
            target_link_libraries(test_${name} PRIVATE orpheus-format)
        else()
            orpheus_program(test_${name} ${source})
        endif()
        add_test(NAME ${name} COMMAND test_${name})
        set_tests_properties(${name} PROPERTIES LABELS ${label} TIMEOUT 60)
        if(label STREQUAL "gpu")
            set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu)
        endif()
    endfunction()

    orpheus_test(smoke tests/smoke.cu gpu)
    orpheus_test(tensor tests/unit/tensor.cpp cpu)
    orpheus_test(format tests/unit/format.cpp cpu)
    orpheus_test(runtime tests/runtime.cu gpu)
    orpheus_test(ops tests/ops.cpp gpu)
    orpheus_test(attention tests/attention.cpp gpu)
    orpheus_test(policy tests/policy.cpp gpu)
    orpheus_program(test_input tests/input.cpp)
    orpheus_program(test_capture tests/capture.cpp)
    orpheus_program(test_live tests/live.cpp)
    if(MSVC)
        target_compile_options(test_live PRIVATE /utf-8)
    endif()
    add_test(NAME live COMMAND test_live)
    add_test(NAME live_help COMMAND orpheus-cli live --help)
    set_tests_properties(live_help PROPERTIES LABELS "cpu" PASS_REGULAR_EXPRESSION "--list-devices")
    set_tests_properties(live PROPERTIES LABELS "cpu")
    add_test(NAME capture COMMAND test_capture)
    set_tests_properties(capture PROPERTIES LABELS "cpu" TIMEOUT 15)
    orpheus_program(test_session tests/session.cpp)
    add_test(NAME session COMMAND test_session)
    set_tests_properties(session PROPERTIES LABELS cpu)
    add_test(NAME audio_input COMMAND test_input)
    set_tests_properties(audio_input PROPERTIES LABELS cpu)
    target_link_libraries(test_ops PRIVATE orpheus-op-checks)
    target_link_libraries(test_smoke PRIVATE CUDA::cublas CUDA::cufft)

    set(ORPHEUS_ATTENTION_FIXTURE "" CACHE FILEPATH "Step attention inputs from tests/reference/attention.py")
    if(ORPHEUS_ATTENTION_FIXTURE)
        add_test(NAME attention_reference COMMAND test_attention "${ORPHEUS_ATTENTION_FIXTURE}")
        set_tests_properties(attention_reference PROPERTIES LABELS "gpu;reference" RESOURCE_LOCK gpu TIMEOUT 120)
    endif()
    set(ORPHEUS_DECODER_FIXTURES "" CACHE PATH "Trace directory from tests/reference/decoder.py")
    set(ORPHEUS_AUDIO_FIXTURES "" CACHE PATH "Native audio references from tests/reference/m6_audio.py")
    set(ORPHEUS_LIVE_FIXTURE "" CACHE FILEPATH "Optional recording for live CLI replay (at least one second)")
    if(ORPHEUS_LIVE_FIXTURE AND ORPHEUS_INT8_MODEL)
        add_test(NAME live_replay COMMAND ${CMAKE_COMMAND}
            "-DCLI=$<TARGET_FILE:orpheus-cli>" "-DMODEL=${ORPHEUS_INT8_MODEL}"
            "-DINPUT=${ORPHEUS_LIVE_FIXTURE}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/live_cli.cmake")
        set_tests_properties(live_replay PROPERTIES LABELS "gpu;reference" RESOURCE_LOCK gpu TIMEOUT 120)
    endif()
    orpheus_program(test_audio tests/audio.cpp)
    orpheus_program(test_window tests/window.cpp)
    target_include_directories(test_window PRIVATE benchmarks/native)
    add_test(NAME window_contract COMMAND test_window)
    set_tests_properties(window_contract PROPERTIES LABELS "cpu")
    target_include_directories(test_audio PRIVATE benchmarks/native)
    if(ORPHEUS_AUDIO_FIXTURES AND ORPHEUS_INT8_MODEL)
        add_test(NAME audio_reference COMMAND test_audio "${ORPHEUS_AUDIO_FIXTURES}" "${ORPHEUS_INT8_MODEL}")
        set_tests_properties(audio_reference PROPERTIES LABELS "gpu;reference" RESOURCE_LOCK gpu TIMEOUT 180)
    endif()
    orpheus_program(test_model tests/model.cpp)
    orpheus_program(test_preview tests/preview.cpp)
    target_include_directories(test_preview PRIVATE benchmarks/native)
    foreach(mode IN ITEMS int8 bf16)
        string(TOUPPER "${mode}" upper)
        set(path_var "ORPHEUS_${upper}_MODEL")
        set(${path_var} "" CACHE FILEPATH "Prepared ${mode} model for GPU round-trip test")
        if(${path_var})
            if(ORPHEUS_DECODER_FIXTURES)
                if(ORPHEUS_AUDIO_FIXTURES)
                    add_test(NAME window_${mode} COMMAND test_window "${${path_var}}" "${ORPHEUS_AUDIO_FIXTURES}"
                             "${ORPHEUS_DECODER_FIXTURES}" "${mode}")
                    set_tests_properties(window_${mode} PROPERTIES LABELS "gpu;reference" RESOURCE_LOCK gpu TIMEOUT 300)
                endif()
                add_test(NAME decoder_${mode} COMMAND orpheus-decoder --verify
                         "${${path_var}}" "${ORPHEUS_DECODER_FIXTURES}")
                add_test(NAME graphs_${mode} COMMAND orpheus-graphs --verify
                         "${${path_var}}" "${ORPHEUS_DECODER_FIXTURES}")
                add_test(NAME replay_${mode} COMMAND orpheus-graphs --verify-replay
                         "${${path_var}}" "${ORPHEUS_DECODER_FIXTURES}")
                add_test(NAME preview_${mode} COMMAND test_preview
                         "${${path_var}}" "${ORPHEUS_DECODER_FIXTURES}/${mode}-short-0.safetensors")
                set_tests_properties(decoder_${mode} graphs_${mode} replay_${mode} preview_${mode}
                                     PROPERTIES LABELS "gpu;reference"
                                     RESOURCE_LOCK gpu TIMEOUT 300)
            endif()
            add_test(NAME model_${mode} COMMAND test_model "${${path_var}}" ${mode})
            set_tests_properties(model_${mode} PROPERTIES LABELS "gpu;model" RESOURCE_LOCK gpu TIMEOUT 120)
        endif()
    endforeach()
    set(ORPHEUS_OP_FIXTURE "" CACHE FILEPATH "PyTorch reference fixture from tests/reference/ops.py")
    if(ORPHEUS_OP_FIXTURE)
        if(NOT ORPHEUS_INT8_MODEL OR NOT ORPHEUS_BF16_MODEL)
            message(FATAL_ERROR "Operation checks require both prepared model paths")
        endif()
        add_test(NAME ops_reference COMMAND test_ops "${ORPHEUS_INT8_MODEL}"
                 "${ORPHEUS_BF16_MODEL}" "${ORPHEUS_OP_FIXTURE}")
        set_tests_properties(ops_reference PROPERTIES LABELS "gpu;reference" RESOURCE_LOCK gpu TIMEOUT 180)
    endif()
endif()

if(ORPHEUS_BUILD_BENCHMARKS)
    orpheus_program(orpheus-tiled benchmarks/native/tiled.cpp)
    target_link_libraries(orpheus-tiled PRIVATE nlohmann_json::nlohmann_json)
    orpheus_program(orpheus-gemm benchmarks/native/gemm.cpp)
    target_link_libraries(orpheus-gemm PRIVATE CUDA::cublasLt nlohmann_json::nlohmann_json)
    set(ORPHEUS_CUTLASS_INCLUDE "" CACHE PATH "Optional CUTLASS include directory for the encoder GEMM benchmark")
    if(ORPHEUS_CUTLASS_INCLUDE)
        target_sources(orpheus-gemm PRIVATE benchmarks/native/gemm_cutlass.cu)
        target_include_directories(orpheus-gemm PRIVATE "${ORPHEUS_CUTLASS_INCLUDE}")
        target_compile_definitions(orpheus-gemm PRIVATE ORPHEUS_BENCH_CUTLASS)
        target_compile_options(orpheus-gemm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
        if(MSVC)
            target_compile_options(orpheus-gemm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
        endif()
    endif()
    orpheus_program(orpheus-pipeline benchmarks/native/pipeline.cpp)
    target_link_libraries(orpheus-pipeline PRIVATE nlohmann_json::nlohmann_json)
    if(ORPHEUS_PROFILE_DECODER)
        target_include_directories(orpheus-pipeline PRIVATE ${ORPHEUS_PROFILER_INCLUDE} ${ORPHEUS_NVTX_INCLUDE})
        target_compile_definitions(orpheus-pipeline PRIVATE ORPHEUS_PROFILE_DECODER)
    endif()
    orpheus_program(orpheus-files benchmarks/native/files.cpp)
    target_link_libraries(orpheus-files PRIVATE nlohmann_json::nlohmann_json)
    orpheus_program(orpheus-recovery benchmarks/native/recovery.cpp)
    target_link_libraries(orpheus-recovery PRIVATE nlohmann_json::nlohmann_json)
    orpheus_program(orpheus-bench benchmarks/native/main.cpp)
    target_link_libraries(orpheus-bench PRIVATE orpheus-op-checks)
    target_sources(orpheus-bench PRIVATE benchmarks/native/load.cpp)
endif()
