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

# P2 A5.4 (2026-12-06): preprocessing-contract self test for the BGR -> RGB layout
# kernel behind lmr_preprocess_debug(). Pure addition; the lmr_infer target above
# is untouched.
add_executable(test_preprocess_contract test/test_preprocess_contract.cpp)
target_link_libraries(test_preprocess_contract lmr_infer)
add_custom_command(TARGET test_preprocess_contract POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:lmr_infer>" "$<TARGET_FILE_DIR:test_preprocess_contract>")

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

# ---------------------------------------------------------------------------
# 20261112 H009 模块耗时实验的计时工具（纯增量，不影响上面的 DLL/辅助工具）。
#   limr_layer_profile  直连 TensorRT 测量「设备输入 -> 模型输出」边界的逐迭代/逐层耗时，
#                       支持 IProfiler 开关与输出张量 dump；见 tools/limr_layer_profile.cpp。
# ---------------------------------------------------------------------------
add_executable(limr_layer_profile tools/limr_layer_profile.cpp)
target_link_libraries(limr_layer_profile nvinfer_11 cudart)

# ---------------------------------------------------------------------------
# 20261128 Auto Tiling P1–P3：CPU 切片规划 + 融合前处理 / 融合拼接 Kernel。
#
# 纯增量：上面的 lmr_infer 生产 DLL 源码、导出符号与链接库完全未变；本段只额外
# 编译一个静态库 lmr_tiling 与三个独立测试 EXE，供 P1–P3 验收使用。
# 测试 EXE 直接跑在真机 GPU 上，覆盖 P1 规划表、P2/P3 与 CPU reference 的误差比对。
# ---------------------------------------------------------------------------
add_library(lmr_tiling STATIC
    src/limr/auto_tiling.cpp
    src/kernels/tile_preprocess.cu
    src/kernels/tile_stitch.cu
)
target_include_directories(lmr_tiling PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(lmr_tiling PUBLIC cudart)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.18)
    # 与生产机 RTX 3060 (sm_86) 对齐；显式指定避免继承默认架构导致 JIT 或不被支持。
    set_target_properties(lmr_tiling PROPERTIES CUDA_ARCHITECTURES 86)
endif()
if(MSVC)
    # 中文 Windows 下 nvcc 默认按代码页 936 解析源文件：UTF-8 中文注释末尾字节会被
    # 误当作 GBK 双字节前导码吞掉换行，导致紧随其后的 struct 声明被并进注释。
    # 工程顶层 /utf-8 只作用于 cl.exe 宿主编译，这里给 CUDA 编译的 host 阶段显式补上。
    target_compile_options(lmr_tiling PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler "/utf-8">)
endif()

foreach(_tile_test IN ITEMS test_tile_planner test_tile_preprocess test_tile_stitch)
    add_executable(${_tile_test} test/${_tile_test}.cpp)
    target_link_libraries(${_tile_test} PRIVATE lmr_tiling)
endforeach()

# ---------------------------------------------------------------------------
# P3.1 (2026-12-06) preprocessing parity harness.
#
# Operator-level A/B tool for the resize stage: NPP variants (uint8 and float32)
# versus the torchvision-aligned kernel in src/kernels/preprocess.cu. Pure
# addition: it compiles preprocess.cu a second time into a standalone EXE and
# the lmr_infer target above is untouched.
# ---------------------------------------------------------------------------
add_executable(test_preprocess_parity
    test/test_preprocess_parity.cu
    src/kernels/preprocess.cu
)
target_link_libraries(test_preprocess_parity cudart nppc nppig)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.18)
    set_target_properties(test_preprocess_parity PROPERTIES CUDA_ARCHITECTURES 86)
endif()

# ---------------------------------------------------------------------------
# P3.3 (2026-12-07) unified performance measurement harness.
#
# Pure addition: compiles the production stage sequence (TrtEngine plus the
# exact preprocess/postprocess kernels) into a standalone measurement EXE.
# The lmr_infer DLL target above and its sources/symbols are untouched.
# ---------------------------------------------------------------------------
add_executable(p3_perf_components
    tools/p3_perf_components.cpp
    src/engine/trt_engine.cpp
    src/kernels/preprocess.cu
    src/kernels/postprocess_mask.cu
)
# Uses the production TrtEngine directly so that the measured stage sequence
# matches lmr_infer.dll; the tool never links or rebuilds the DLL.
target_link_libraries(p3_perf_components nvinfer_11 nvonnxparser_11 cudart nppc nppig psapi)
if(WIN32)
    target_link_libraries(p3_perf_components bcrypt)
endif()
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.18)
    set_target_properties(p3_perf_components PROPERTIES CUDA_ARCHITECTURES 86)
endif()
if(MSVC)
    target_compile_options(p3_perf_components PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:SHELL:-Xcompiler "/utf-8">)
endif()

# ---------------------------------------------------------------------------
# P3.4b (2026-12-07) deployment delivery-contract guard test.
#
# Pure addition: compiles src/engine/trt_engine.cpp into a standalone EXE that
# asserts the engine-cache identity (ONNX content hash / shape / requested
# precision / TF32 policy / schema version), the explicit rejection of raw-only
# engines, and the shape-mismatch / corrupt-engine error paths. It performs no
# inference and does not touch the lmr_infer DLL target above.
# ---------------------------------------------------------------------------
add_executable(test_engine_contract
    test/test_engine_contract.cpp
    src/engine/trt_engine.cpp
)
target_link_libraries(test_engine_contract nvinfer_11 nvonnxparser_11 cudart)

# ---------------------------------------------------------------------------
# P4 (2026-12-07) deployment-guard self test.
#
# Pure addition: validates the lmr_create() argument / engine-contract guards,
# the LMR_NPP_RESIZE / LMR_PREPROCESS_BACKEND grammar and the checked CUDA
# launch path through the real DLL exports. The lmr_infer target above is
# untouched.
# ---------------------------------------------------------------------------
add_executable(test_deploy_guard test/test_deploy_guard.cpp)
target_link_libraries(test_deploy_guard lmr_infer)
add_custom_command(TARGET test_deploy_guard POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:lmr_infer>" "$<TARGET_FILE_DIR:test_deploy_guard>")
