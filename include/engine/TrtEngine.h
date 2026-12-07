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

// ---------------------------------------------------------------------------
// P3.4b (2026-12-07) deployment delivery contract + cache identity.
//
// The DLL only serves "deploy" engines: input "input" + outputs pred_score,
// pred_label, anomaly_map and pred_mask. Engines built from "raw" ONNX expose
// only pred_score + anomaly_map; they are a research artifact and must never be
// handed to lmr_create()/TrtEngine::load(). load() rejects them explicitly
// instead of failing later inside lmr_infer().
// ---------------------------------------------------------------------------
enum class EngineRole {
    Deploy,
    Raw,
    Unknown,
};

struct EngineContract {
    EngineRole role = EngineRole::Unknown;
    std::string input_name;
    int input_height = 0;
    int input_width = 0;
    int output_height = 0;
    int output_width = 0;
    std::string detail;
};

// Cache identity schema version. Bump when the meaning of any field encoded in
// getEngineCachePath() changes; engines cached under an older schema are simply
// not reused (they are derived artifacts, never model deliverables).
// P4 (2026-12-07): bumped to 3 because the derived identity now also encodes the
// provenance sidecar contract version (kDeliveryContractVersion).
inline constexpr int kEngineCacheSchemaVersion = 3;

// P4 (2026-12-07) provenance sidecar contract version. The converter writes
// <model>.meta.json next to the engine; load() verifies the sidecar (engine
// SHA256, contract version, precision/TF32 policy, IO) before trusting a
// delivery artifact. Legacy sidecars without contract_version are accepted as
// contract v1 with a WARNING unless LMR_STRICT_SIDECAR=1 is set.
// See docs/model_delivery_contract.md (v1.1).
inline constexpr int kDeliveryContractVersion = 2;

// Everything that must be distinguished before an ONNX-derived engine cache can
// be trusted: the source ONNX content hash (encoded from the ONNX bytes), the
// input shape, the requested precision, the TF32 policy and the schema version.
struct EngineCacheKey {
    Precision requested_precision = Precision::FP32;
    int profile_height = 0;
    int profile_width = 0;
    bool tf32_disabled = true;
    // P4: provenance contract version the cache was produced under.
    int contract_version = kDeliveryContractVersion;
    int schema_version = kEngineCacheSchemaVersion;
};

// P4 provenance sidecar (converter <model>.meta.json) records. Shapes/dtypes are
// kept as recorded in the JSON so they can be compared with the actual engine IO
// at load time instead of being guessed from the file name.
struct SidecarTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::string dtype;
};

struct SidecarProvenance {
    bool found = false;        // false = no sidecar (legacy artifact)
    std::string path;          // resolved sidecar path
    int contract_version = 0;  // 0 = legacy sidecar without contract_version
    std::string model_sha256;  // SHA256 recomputed from the model bytes
    std::string input_name;
    std::vector<int64_t> input_shape;
    std::string input_dtype;
    std::vector<SidecarTensor> outputs;
};

// P4: what load() asks of a sidecar. height/width are the requested static
// profile size (0 = unknown); they are only enforced for ONNX source sidecars,
// whose recorded input shape must match the requested build profile.
struct SidecarRequest {
    Precision requested_precision = Precision::FP32;
    bool tf32_off = true;
    int height = 0;
    int width = 0;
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

    // P4: tf32_off is the deployment policy request (default true). It is
    // cross-checked against the provenance sidecar and encoded in the cache
    // identity; TensorRT itself is only asked to clear kTF32 when a new engine
    // is built from ONNX.
    bool load(const std::string& modelPath, Precision precision = Precision::FP16,
              int dynamic_input_height = minSupportedSpatialSize(),
              int dynamic_input_width = minSupportedSpatialSize(),
              bool tf32_off = true);

    // Configure the active NCHW input size for a dynamic engine before creating a pipeline.
    bool setInputShape(int height, int width);
    bool isInputSpatialDynamic() const;
    static bool calculateTensorBytes(const nvinfer1::Dims& dims,
                                     nvinfer1::DataType type,
                                     size_t& bytes);
    // P3.4b: deterministic cache name that distinguishes the source ONNX content
    // hash, the input shape, the requested precision, the TF32 policy and the
    // cache schema version. The name is only an identity; the precision the
    // engine really runs at is never inferred from it (TensorRT 11 is strongly
    // typed and follows the ONNX tensor dtypes).
    static std::filesystem::path getEngineCachePath(const std::filesystem::path& onnxPath,
                                                    const EngineCacheKey& key);

    // P4: sidecar path resolution. Primary naming removes the ".engine"
    // extension and appends ".meta.json" (x.engine -> x.meta.json), matching the
    // converter default. Legacy naming (x.engine + ".meta.json", i.e.
    // x.engine.meta.json) is still honoured but reported as a WARNING.
    static std::filesystem::path getEngineSidecarPath(const std::filesystem::path& enginePath);
    static std::vector<std::filesystem::path>
    getEngineSidecarCandidates(const std::filesystem::path& enginePath);

    // P4: validate the provenance sidecar before an engine/ONNX is trusted.
    // Returns false on a hard provenance failure (bad engine SHA256, contract
    // version, precision/TF32 mismatch or IO mismatch). When no sidecar exists
    // it returns true (legacy artifact) unless LMR_STRICT_SIDECAR=1 is set.
    static bool validateSourceSidecar(const std::string& sourcePath,
                                      const SidecarRequest& request,
                                      SidecarProvenance& provenance,
                                      std::string& error);

    // P4: lowercase SHA256 of a model file (provenance only, not security).
    static std::string sha256FileHex(const std::string& path);

    // Provenance of the most recent successful load() (found=false when the
    // artifact was loaded as a legacy engine without a sidecar).
    const SidecarProvenance& lastSidecar() const;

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

    // P3.4b: contract classified during the last successful load(); role Deploy
    // only. getEngineContract() is empty until an engine has been validated.
    const EngineContract& getEngineContract() const;
    // Human-readable reason for the most recent load()/build failure. Cleared at
    // the beginning of every load() call.
    const std::string& lastError() const;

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
                       int maxAuxStreams, bool disable_tf32 = true);
    // P3.4b: classify the loaded engine against the delivery contract; fills
    // contract_/last_error_ and rejects raw-only or malformed engines.
    bool validateLoadedContract(Precision requested_precision);
    // P4: cross-check the loaded engine IO against the provenance sidecar.
    bool validateSidecarIo(const SidecarProvenance& provenance);
    // 解析 ONNX 并序列化引擎，只做“构建”这一半；调用方决定落到哪个路径。
    static std::unique_ptr<nvinfer1::IHostMemory>
    buildSerializedNetwork(const std::string& onnxPath, Precision precision,
                           int dynamic_input_height, int dynamic_input_width,
                           int maxAuxStreams, Logger& logger,
                           ProfilingVerbosity profiling_verbosity = ProfilingVerbosity::Unset,
                           bool disable_tf32 = true);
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
    EngineContract contract_;
    SidecarProvenance sidecar_;
    std::string last_error_;
};

} // namespace trt
