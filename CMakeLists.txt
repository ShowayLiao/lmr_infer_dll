cmake_minimum_required(VERSION 3.10)
project(lmr_infer_dll LANGUAGES CUDA CXX)

if(MSVC)
    add_compile_options(
        $<$<COMPILE_LANGUAGE:CXX>:/std:c++17>
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
    )
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 用户按本机环境设置：cmake -DTRT_DIR=...（或在 CMakeCache 中改）
set(TRT_DIR "C:/deps/TensorRT-11.1.0.106" CACHE PATH "TensorRT installation root")

find_package(CUDA REQUIRED)
include_directories(${CUDA_INCLUDE_DIRS})
enable_language(CUDA)

include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${TRT_DIR}/include)
link_directories(${TRT_DIR}/lib)

add_library(lmr_infer SHARED
    src/limr/lmr_infer_shim.cpp
    src/engine/trt_engine.cpp
    src/kernels/preprocess.cu
    src/kernels/postprocess_mask.cu
)
target_compile_definitions(lmr_infer PRIVATE LMR_INFER_EXPORTS)
target_link_libraries(lmr_infer nvinfer_11 nvonnxparser_11 cudart nppc nppig)

add_executable(test_limr_dll test/test_limr_dll.cpp)
target_link_libraries(test_limr_dll lmr_infer)
add_custom_command(TARGET test_limr_dll POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:lmr_infer>" "$<TARGET_FILE_DIR:test_limr_dll>")

# ---------------------------------------------------------------------------
# 20261014 Aux Streams 对照实验的两个辅助工具。
#
# 它们都不是发布物：lmr_infer 目标（DLL）的源码、导出符号与对外 ABI 完全没变，
# 下面只是多编译出两个实验用 EXE。
#
#   limr_aux_builder  离线建 A0–A3 引擎。直接编译 src/engine/trt_engine.cpp，
#                     因此与 DLL 运行时构建共用同一份构建代码（含 setMaxAuxStreams）。
#   limr_aux_bench    测量与数值比对。链 lmr_infer 的导入库，走真实 DLL 导出接口；
#                     纯引擎计时/原始张量比对则直连 TensorRT。
# ---------------------------------------------------------------------------

add_executable(limr_aux_builder
    tools/limr_aux_builder.cpp
    src/engine/trt_engine.cpp
)
target_link_libraries(limr_aux_builder nvinfer_11 nvonnxparser_11 cudart)
if(WIN32)
    target_link_libraries(limr_aux_builder bcrypt)
endif()

add_executable(limr_aux_bench tools/limr_aux_bench.cpp)
target_link_libraries(limr_aux_bench lmr_infer nvinfer_11 cudart)
add_custom_command(TARGET limr_aux_bench POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:lmr_infer>" "$<TARGET_FILE_DIR:limr_aux_bench>")
