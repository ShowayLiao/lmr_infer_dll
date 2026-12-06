#pragma once

#include <string>
#include <vector>
#include <map>
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <filesystem>
#include "engine/InputShape.h"

namespace trt {

enum class Precision {
    FP32,
    FP16,
    INT8
};

struct Binding {
    int index = -1;
    std::string name;
    size_t size = 0;      // Bytes required by the active execution-context shape.
    size_t capacity = 0;  // Bytes allocated at buffer; may exceed size after a shape shrink.
    nvinfer1::Dims dims{};
    nvinfer1::DataType type = nvinfer1::DataType::kFLOAT;
    bool isInput = false;
    void* buffer = nullptr;
};

class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cout << "[TensorRT] " << msg << std::endl;
        }
    }
};

class TrtEngine {
public:
    TrtEngine();
    ~TrtEngine();

    bool load(const std::string& modelPath, Precision precision = Precision::FP16,
              int dynamic_input_height = minSupportedSpatialSize(),
              int dynamic_input_width = minSupportedSpatialSize());

    // Configure the active NCHW input size for a dynamic engine before creating a pipeline.
    bool setInputShape(int height, int width);
    bool isInputSpatialDynamic() const;
    static bool calculateTensorBytes(const nvinfer1::Dims& dims,
                                     nvinfer1::DataType type,
                                     size_t& bytes);
    static std::filesystem::path getEngineCachePath(const std::filesystem::path& onnxPath,
                                                    Precision precision,
                                                    int profileHeight,
                                                    int profileWidth);

    // 20261014 Aux Streams 对照实验：离线把 ONNX 构建成引擎文件。
    //
    // 该入口只在“构建期”使用，供 tools/limr_aux_builder.cpp 生成 A0–A3 对照组引擎；
    // 构建参数与 load() 走到的 buildFromOnnx() 完全共用同一段代码，唯一差别是
    // 多传入一个 maxAuxStreams，因此 A0–A3 之间不可能出现精度/Profile 漂移。
    // 运行时推理路径（load/infer）不受影响，也不改动 DLL 的对外 C ABI。
    struct BuildStats {
        int requested_max_aux_streams = -1;  // -1 = 不设置，沿用 TensorRT 默认启发式
        int actual_aux_streams = -1;         // 构建完成后 engine->getNbAuxStreams()
        size_t engine_bytes = 0;             // 序列化引擎字节数
        double build_seconds = 0.0;          // 构建耗时（含解析与 tactic 选择）
    };

    // 20261015 精度审计：ProfilingVerbosity 必须在**构建期**写入引擎，事后无法补。
    // 生产引擎是 kLAYER_NAMES_ONLY，只有层名、没有 dtype/tactic，所以精度审计必须
    // 从同一份 ONNX 另建 kDETAILED 的分析引擎（不改动任何其它构建参数）。
    // 传 -1 表示不设置（保持生产引擎的构建行为）。
    enum class ProfilingVerbosity {
        Unset = -1,
        LayerNamesOnly = static_cast<int>(nvinfer1::ProfilingVerbosity::kLAYER_NAMES_ONLY),
        Detailed = static_cast<int>(nvinfer1::ProfilingVerbosity::kDETAILED),
    };

    // maxAuxStreams < 0 表示不改动 TensorRT 的默认启发式；>= 0 时对应
    // IBuilderConfig::setMaxAuxStreams()。失败返回 false 并打印诊断。
    bool buildEngineFile(const std::string& onnxPath,
                         const std::string& outputEnginePath,
                         Precision precision,
                         int dynamic_input_height,
                         int dynamic_input_width,
                         int maxAuxStreams = -1,
                         BuildStats* stats = nullptr,
                         ProfilingVerbosity profiling_verbosity = ProfilingVerbosity::Unset);

    // 引擎实际使用的辅助流数量（<= 构建时的 maxAuxStreams）。未加载引擎时返回 -1。
    int getNbAuxStreams() const;

    void infer(void* inputData, int batchSize = 1, cudaStream_t stream = nullptr);

    void* getBuffer(const std::string& name);
    const Binding* getTensorInfo(const std::string& name) const;

    nvinfer1::ICudaEngine* getEngine() const;
    nvinfer1::IExecutionContext* getContext() const;
    cudaStream_t getStream() const;

    const std::map<std::string, Binding>& getBindings() const;
    int getNbBindings() const;
    const char* getBindingName(int index) const;
    bool isOutput(int index) const;

    size_t getInputSize() const;
    size_t getOutputSize() const;
    nvinfer1::Dims getInputShape() const;
    nvinfer1::Dims getOutputShape() const;

    // P2 A5.2 (2026-12-06): device pointer of the active input tensor buffer.
    // Exposed for the preprocessing-contract debug entry point only; it does not
    // change inference semantics (the buffer is still filled by updateBindingBuffers
    // and handed to enqueueV3 by infer()).
    void* inputDevicePtr() const;

private:
    bool loadFromPlan(const std::string& enginePath);
    bool buildFromOnnx(const std::string& onnxPath, const std::string& enginePath,
                       Precision precision, int dynamic_input_height, int dynamic_input_width,
                       int maxAuxStreams);
    // 解析 ONNX 并序列化引擎，只做“构建”这一半；调用方决定落到哪个路径。
    static std::unique_ptr<nvinfer1::IHostMemory>
    buildSerializedNetwork(const std::string& onnxPath, Precision precision,
                           int dynamic_input_height, int dynamic_input_width,
                           int maxAuxStreams, Logger& logger,
                           ProfilingVerbosity profiling_verbosity = ProfilingVerbosity::Unset);
    bool saveEngine(const std::string& enginePath, const void* data, size_t size);
    std::vector<char> readBinaryFile(const std::string& path);
    bool allocateBuffers(int maxBatchSize);
    bool updateBindingBuffers();
    void clearLoadedEngine();
    void freeBuffers();
    static size_t getElementSize(nvinfer1::DataType type);

    Logger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    cudaStream_t stream_;

    std::map<std::string, Binding> bindings_;
    std::string input_name_;
    bool input_spatial_dynamic_ = false;
    int max_batch_size_;
    bool initialized_;
};

} // namespace trt
