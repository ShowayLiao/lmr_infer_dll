#include "engine/TrtEngine.h"
#include <NvOnnxParser.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iterator>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace trt {

namespace {

const char* precisionTag(Precision precision) {
    switch (precision) {
        case Precision::FP32: return "fp32";
        case Precision::FP16: return "fp16";
        case Precision::INT8: return "int8";
    }
    return "unknown";
}

std::string fileIdentityToken(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Failed to open model while computing cache identity: " + path.string());
    }

    // FNV-1a is used as a deterministic cache identity, not as a security primitive.
    // Hashing the contents avoids accepting a stale engine when timestamps are copied
    // or preserved by deployment/package tools.
    uint64_t hash = UINT64_C(14695981039346656037);
    constexpr uint64_t prime = UINT64_C(1099511628211);
    // Keep the buffer comfortably below the default Windows thread stack limit.
    std::array<char, 64 * 1024> block{};
    while (input) {
        input.read(block.data(), static_cast<std::streamsize>(block.size()));
        const std::streamsize count = input.gcount();
        for (std::streamsize i = 0; i < count; ++i) {
            hash ^= static_cast<unsigned char>(block[static_cast<size_t>(i)]);
            hash *= prime;
        }
    }
    if (!input.eof()) {
        throw std::runtime_error("Failed to read model while computing cache identity: " + path.string());
    }

    std::ostringstream token;
    token << std::hex << std::setfill('0') << std::setw(16) << hash;
    return token.str();
}

const char* dataTypeName(nvinfer1::DataType type) {
    switch (type) {
        case nvinfer1::DataType::kFLOAT: return "fp32";
        case nvinfer1::DataType::kHALF: return "fp16";
        case nvinfer1::DataType::kINT8: return "int8";
        case nvinfer1::DataType::kINT32: return "int32";
        case nvinfer1::DataType::kINT64: return "int64";
        case nvinfer1::DataType::kBOOL: return "bool";
        case nvinfer1::DataType::kUINT8: return "uint8";
        case nvinfer1::DataType::kFP8: return "fp8";
        case nvinfer1::DataType::kBF16: return "bf16";
        case nvinfer1::DataType::kINT4: return "int4";
        default: return "unknown";
    }
}

std::string dimsToString(const nvinfer1::Dims& dims) {
    std::ostringstream out;
    out << "[";
    for (int i = 0; i < dims.nbDims; ++i) {
        if (i) out << ",";
        out << dims.d[i];
    }
    out << "]";
    return out.str();
}

// Parse (H, W) from an anomaly_map/pred_mask tensor whose dims are [1,1,H,W] or
// [1,H,W]. Mirrors the same helper in src/limr/lmr_infer_shim.cpp so the engine
// guard and the runtime consumer agree on the accepted output contract.
bool parseAnomalyMapDims(const nvinfer1::Dims& dims, int& out_h, int& out_w) {
    int h = 0, w = 0;
    if (dims.nbDims == 4) {
        if (dims.d[0] != 1 || dims.d[1] != 1) return false;
        h = static_cast<int>(dims.d[2]);
        w = static_cast<int>(dims.d[3]);
    } else if (dims.nbDims == 3) {
        if (dims.d[0] != 1) return false;
        h = static_cast<int>(dims.d[1]);
        w = static_cast<int>(dims.d[2]);
    } else {
        return false;
    }
    if (h <= 0 || w <= 0) return false;
    out_h = h;
    out_w = w;
    return true;
}

const char* roleName(EngineRole role) {
    switch (role) {
        case EngineRole::Deploy: return "deploy";
        case EngineRole::Raw: return "raw";
        case EngineRole::Unknown: return "unknown";
    }
    return "unknown";
}

// 20261014 Phase 3.2：把引擎的“运行时事实”打印全，供 Aux Streams 实验核对。
// 关键点是把构建期请求的上限与引擎实际启用的辅助流数量分开记录：TensorRT 可能用到
// 比 maxAuxStreams 更少的辅助流（网络并行度不足或它判断加速无收益），把构建参数
// 当成实际用量会直接得出错误结论。
void logEngineRuntimeFacts(const nvinfer1::ICudaEngine& engine, const std::string& enginePath) {
    std::cout << "[INFO] Engine path: " << enginePath << std::endl;
    std::cout << "[INFO] TensorRT " << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR << "."
              << NV_TENSORRT_PATCH << " (build " << NV_TENSORRT_BUILD << "), CUDA runtime "
              << CUDART_VERSION << std::endl;
    std::cout << "[INFO] Engine actual aux streams: " << engine.getNbAuxStreams()
              << " (getNbAuxStreams)" << std::endl;
    std::cout << "[INFO] Engine device memory (upper bound): "
              << (engine.getDeviceMemorySizeV2() / 1048576.0) << " MiB" << std::endl;
    for (int i = 0; i < engine.getNbIOTensors(); ++i) {
        const char* name = engine.getIOTensorName(i);
        std::cout << "[INFO]   "
                  << (engine.getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT ? "IN  " : "OUT ")
                  << name << " " << dimsToString(engine.getTensorShape(name))
                  << " " << dataTypeName(engine.getTensorDataType(name)) << std::endl;
    }
}

// ---------------------------------------------------------------------------
// P4 (2026-12-07) provenance sidecar support.
//
// The converter writes <model>.meta.json next to the engine it produced. A
// delivery artifact is only trusted after its sidecar proves the file SHA256,
// contract version, precision/TF32 policy and IO contract. A missing sidecar is
// tolerated as a legacy artifact (WARNING) unless LMR_STRICT_SIDECAR=1 is set.
//
// A minimal JSON reader is embedded on purpose: it keeps the DLL free of a
// third-party JSON dependency and only accepts the meta format the converter
// emits (objects/arrays/strings/numbers/bools/null).
// ---------------------------------------------------------------------------
struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string text;
    std::vector<JsonValue> items;
    std::map<std::string, JsonValue> fields;

    const JsonValue* find(const std::string& key) const {
        if (type != Type::Object) return nullptr;
        const auto it = fields.find(key);
        return it == fields.end() ? nullptr : &it->second;
    }

    bool stringField(const std::string& key, std::string& out) const {
        const JsonValue* value = find(key);
        if (!value || value->type != Type::String) return false;
        out = value->text;
        return true;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& text) : text_(text) {}

    JsonValue parse() {
        JsonValue value = parseValue();
        skipWhitespace();
        if (pos_ != text_.size()) {
            throwError("unexpected trailing characters");
        }
        return value;
    }

private:
    [[noreturn]] void throwError(const std::string& what) const {
        throw std::runtime_error("JSON parse error at offset " + std::to_string(pos_) + ": " + what);
    }

    void skipWhitespace() {
        while (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const {
        if (pos_ >= text_.size()) throwError("unexpected end of input");
        return text_[pos_];
    }

    char take() {
        const char c = peek();
        ++pos_;
        return c;
    }

    void expect(char expected) {
        const char actual = take();
        if (actual != expected) {
            throwError(std::string("expected '") + expected + "', got '" + actual + "'");
        }
    }

    static int hexValue(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    JsonValue parseValue() {
        skipWhitespace();
        const char c = peek();
        if (c == '{') return parseObject();
        if (c == '[') return parseArray();
        if (c == '"') {
            JsonValue value;
            value.type = JsonValue::Type::String;
            value.text = parseString();
            return value;
        }
        if (text_.compare(pos_, 4, "true") == 0) {
            pos_ += 4;
            JsonValue value;
            value.type = JsonValue::Type::Bool;
            value.boolean = true;
            return value;
        }
        if (text_.compare(pos_, 5, "false") == 0) {
            pos_ += 5;
            JsonValue value;
            value.type = JsonValue::Type::Bool;
            value.boolean = false;
            return value;
        }
        if (text_.compare(pos_, 4, "null") == 0) {
            pos_ += 4;
            return JsonValue{};
        }
        return parseNumber();
    }

    std::string parseString() {
        expect('"');
        std::string out;
        while (true) {
            const char c = take();
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            const char escaped = take();
            switch (escaped) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    // The converter meta is ASCII only; keep the record parseable
                    // for non-ASCII payloads without decoding code points.
                    for (int i = 0; i < 4; ++i) {
                        if (hexValue(take()) < 0) throwError("invalid \\u escape");
                    }
                    out.push_back('?');
                    break;
                }
                default: throwError("invalid string escape");
            }
        }
    }

    JsonValue parseNumber() {
        const size_t start = pos_;
        if (peek() == '-') ++pos_;
        bool digits = false;
        while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) {
            ++pos_;
            digits = true;
        }
        if (pos_ < text_.size() && text_[pos_] == '.') {
            ++pos_;
            while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) ++pos_;
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) ++pos_;
            while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_]))) ++pos_;
        }
        if (!digits) throwError("expected a JSON value");
        JsonValue value;
        value.type = JsonValue::Type::Number;
        value.number = std::strtod(text_.substr(start, pos_ - start).c_str(), nullptr);
        return value;
    }

    JsonValue parseObject() {
        JsonValue value;
        value.type = JsonValue::Type::Object;
        expect('{');
        skipWhitespace();
        if (peek() == '}') {
            ++pos_;
            return value;
        }
        while (true) {
            skipWhitespace();
            std::string key = parseString();
            skipWhitespace();
            expect(':');
            value.fields.emplace(std::move(key), parseValue());
            skipWhitespace();
            const char c = take();
            if (c == '}') return value;
            if (c != ',') throwError("expected ',' or '}'");
        }
    }

    JsonValue parseArray() {
        JsonValue value;
        value.type = JsonValue::Type::Array;
        expect('[');
        skipWhitespace();
        if (peek() == ']') {
            ++pos_;
            return value;
        }
        while (true) {
            value.items.push_back(parseValue());
            skipWhitespace();
            const char c = take();
            if (c == ']') return value;
            if (c != ',') throwError("expected ',' or ']'");
        }
    }

    const std::string& text_;
    size_t pos_ = 0;
};

std::string readTextFile(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Failed to open provenance sidecar: " + path.string());
    }
    std::ostringstream buffer;
    buffer << input.rdbuf();
    if (input.bad()) {
        throw std::runtime_error("Failed to read provenance sidecar: " + path.string());
    }
    return buffer.str();
}

bool parseJsonFile(const std::filesystem::path& path, JsonValue& value, std::string& error) {
    try {
        value = JsonParser(readTextFile(path)).parse();
        return true;
    } catch (const std::exception& e) {
        error = "Failed to parse provenance sidecar '" + path.string() + "': " + e.what();
        return false;
    }
}

bool jsonInteger(const JsonValue* value, long long& out) {
    if (!value || value->type != JsonValue::Type::Number) return false;
    const double rounded = std::floor(value->number + 0.5);
    if (std::fabs(value->number - rounded) > 1e-6) return false;
    out = static_cast<long long>(rounded);
    return true;
}

bool jsonShape(const JsonValue* value, std::vector<int64_t>& shape) {
    if (!value || value->type != JsonValue::Type::Array) return false;
    shape.clear();
    for (const JsonValue& item : value->items) {
        if (item.type != JsonValue::Type::Number) return false;
        shape.push_back(static_cast<int64_t>(std::llround(item.number)));
    }
    return !shape.empty();
}

std::string normalizeDtypeTag(const std::string& raw) {
    std::string lower = raw;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "float32" || lower == "fp32" || lower == "float" || lower == "f32") return "fp32";
    if (lower == "float16" || lower == "fp16" || lower == "half" || lower == "f16") return "fp16";
    if (lower == "bool" || lower == "boolean" || lower == "b1") return "bool";
    if (lower == "int8" || lower == "i8") return "int8";
    return lower;
}

bool envFlagEnabled(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw || !*raw) return false;
    std::string value(raw);
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return value == "1" || value == "true" || value == "on" || value == "yes";
}

bool dimsMatchShape(const nvinfer1::Dims& dims, const std::vector<int64_t>& shape,
                    std::string& detail) {
    if (static_cast<int>(shape.size()) != dims.nbDims) {
        detail = "rank mismatch (sidecar " + std::to_string(shape.size()) + " vs engine " +
                 std::to_string(dims.nbDims) + ")";
        return false;
    }
    for (int i = 0; i < dims.nbDims; ++i) {
        // Sidecar -1 entries describe dynamic axes and match any engine extent.
        if (shape[static_cast<size_t>(i)] >= 0 && shape[static_cast<size_t>(i)] != dims.d[i]) {
            detail = "axis " + std::to_string(i) + " mismatch (sidecar " +
                     std::to_string(shape[static_cast<size_t>(i)]) + " vs engine " +
                     std::to_string(dims.d[i]) + ")";
            return false;
        }
    }
    return true;
}

std::vector<std::filesystem::path> onnxSidecarCandidates(const std::filesystem::path& onnxPath) {
    std::vector<std::filesystem::path> candidates;
    const std::filesystem::path dir = onnxPath.parent_path();
    candidates.push_back(std::filesystem::path(onnxPath.string() + ".meta.json"));  // x.onnx.meta.json
    const std::string stem = onnxPath.stem().string();
    if (!stem.empty()) {
        candidates.push_back(dir / (stem + ".meta.json"));  // converter-style stem sidecar
        candidates.push_back(dir / (stem + "_benchmark_onnx_export.json"));
    }
    candidates.push_back(dir / "benchmark_onnx_export.json");
    if (dir.has_parent_path()) {
        candidates.push_back(dir.parent_path() / "benchmark_onnx_export.json");
    }
    return candidates;
}

#ifdef _WIN32
std::string sha256HexOfFileImpl(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Failed to open model for SHA256 verification: " + path.string());
    }
    std::vector<unsigned char> data((std::istreambuf_iterator<char>(input)),
                                    std::istreambuf_iterator<char>());
    if (input.bad()) {
        throw std::runtime_error("Failed to read model for SHA256 verification: " + path.string());
    }

    using BcryptOpenAlgorithmProviderFn = LONG(WINAPI*)(void**, const wchar_t*, const wchar_t*,
                                                        unsigned long);
    using BcryptHashFn = LONG(WINAPI*)(void*, unsigned char*, unsigned long, unsigned char*,
                                       unsigned long, unsigned char*, unsigned long);
    using BcryptCloseAlgorithmProviderFn = LONG(WINAPI*)(void*);

    HMODULE module = LoadLibraryW(L"bcrypt.dll");
    if (!module) {
        throw std::runtime_error("Failed to load bcrypt.dll for SHA256 verification");
    }
    const auto openAlgorithm = reinterpret_cast<BcryptOpenAlgorithmProviderFn>(
        GetProcAddress(module, "BCryptOpenAlgorithmProvider"));
    const auto hashFn = reinterpret_cast<BcryptHashFn>(GetProcAddress(module, "BCryptHash"));
    const auto closeAlgorithm = reinterpret_cast<BcryptCloseAlgorithmProviderFn>(
        GetProcAddress(module, "BCryptCloseAlgorithmProvider"));
    if (!openAlgorithm || !hashFn || !closeAlgorithm) {
        FreeLibrary(module);
        throw std::runtime_error("bcrypt.dll does not expose the required SHA256 entry points");
    }

    void* algorithm = nullptr;
    if (openAlgorithm(&algorithm, L"SHA256", nullptr, 0) < 0) {
        FreeLibrary(module);
        throw std::runtime_error("Failed to open the SHA256 algorithm");
    }
    unsigned char digest[32] = {};
    const LONG status = hashFn(algorithm, nullptr, 0, data.data(),
                               static_cast<unsigned long>(data.size()), digest, 32);
    closeAlgorithm(algorithm);
    FreeLibrary(module);
    if (status < 0) {
        throw std::runtime_error("Failed to compute SHA256 for: " + path.string());
    }
    std::ostringstream hex;
    for (unsigned char byte : digest) {
        hex << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(byte);
    }
    return hex.str();
}
#endif

} // namespace

std::string TrtEngine::sha256FileHex(const std::string& path) {
#ifdef _WIN32
    return sha256HexOfFileImpl(path);
#else
    (void)path;
    throw std::runtime_error("SHA256 sidecar verification is only implemented on Windows");
#endif
}

TrtEngine::TrtEngine()
    : runtime_(nullptr),
      engine_(nullptr),
      context_(nullptr),
      stream_(nullptr),
      max_batch_size_(1),
      initialized_(false) {
    
    const cudaError_t streamStatus = cudaStreamCreate(&stream_);
    if (streamStatus != cudaSuccess) {
        throw std::runtime_error(std::string("Failed to create TensorRT CUDA stream: ") +
                                 cudaGetErrorString(streamStatus));
    }
}

TrtEngine::~TrtEngine() {
    freeBuffers();
    
    if (context_) {
        context_.reset();
    }
    
    if (engine_) {
        engine_.reset();
    }
    
    if (runtime_) {
        runtime_.reset();
    }
    
    if (stream_) {
        cudaStreamDestroy(stream_);
    }
}

bool TrtEngine::load(const std::string& modelPath, Precision precision,
                     int dynamic_input_height, int dynamic_input_width, bool tf32_off) {
    last_error_.clear();
    contract_ = EngineContract{};
    sidecar_ = SidecarProvenance{};
    try {
        if (dynamic_input_height <= 0 || dynamic_input_width <= 0) {
            throw std::invalid_argument("TensorRT profile dimensions must be positive");
        }
        const std::filesystem::path path(modelPath);
        const std::string extension = path.extension().string();

        // P4: provenance sidecar check happens before a delivery artifact is
        // deserialized/trusted. See docs/model_delivery_contract.md (v1.1).
        SidecarRequest sidecar_request;
        sidecar_request.requested_precision = precision;
        sidecar_request.tf32_off = tf32_off;
        sidecar_request.height = dynamic_input_height;
        sidecar_request.width = dynamic_input_width;
        SidecarProvenance sidecar;
        std::string sidecar_error;
        if (!validateSourceSidecar(modelPath, sidecar_request, sidecar, sidecar_error)) {
            last_error_ = sidecar_error;
            std::cerr << "[ERROR] " << sidecar_error << std::endl;
            return false;
        }

        if (extension == ".engine") {
            // P3.4b: a prebuilt engine is a delivery artifact. Validate its I/O
            // contract before it can reach lmr_infer(); raw-only engines (no
            // pred_label/pred_mask) are rejected explicitly here instead of
            // failing later inside the inference call.
            if (!loadFromPlan(modelPath)) {
                if (last_error_.empty()) last_error_ = "Failed to load engine: " + modelPath;
                return false;
            }
            if (isInputSpatialDynamic()) {
                if (!setInputShape(dynamic_input_height, dynamic_input_width)) {
                    last_error_ = "Engine input shape mismatch: dynamic engine does not support the requested " +
                                  std::to_string(dynamic_input_width) + "x" + std::to_string(dynamic_input_height) +
                                  " input";
                    clearLoadedEngine();
                    return false;
                }
            } else {
                const nvinfer1::Dims input_dims = getInputShape();
                if (input_dims.nbDims != 4 || input_dims.d[2] != dynamic_input_height ||
                    input_dims.d[3] != dynamic_input_width) {
                    last_error_ = "Engine input shape mismatch: engine " + dimsToString(input_dims) +
                                  " does not match requested [1,3," + std::to_string(dynamic_input_height) + "," +
                                  std::to_string(dynamic_input_width) + "]";
                    clearLoadedEngine();
                    return false;
                }
            }
            if (!validateLoadedContract(precision)) {
                clearLoadedEngine();
                return false;
            }
            if (!validateSidecarIo(sidecar)) {
                clearLoadedEngine();
                return false;
            }
            sidecar_ = sidecar;
            return true;
        }

        if (extension == ".onnx") {
            EngineCacheKey key;
            key.requested_precision = precision;
            key.profile_height = dynamic_input_height;
            key.profile_width = dynamic_input_width;
            // Deployment rebuilds never re-enable TF32; the legacy default stays
            // true. The provenance contract version is part of the identity so a
            // sidecar/cache mismatch can never be silently reused.
            key.tf32_disabled = tf32_off;
            key.contract_version = sidecar.found ? sidecar.contract_version
                                                 : kDeliveryContractVersion;
            const std::filesystem::path enginePath = getEngineCachePath(path, key);
            const bool cacheExists = std::filesystem::exists(enginePath);

            if (cacheExists) {
                // The ONNX content hash is part of the cache name, so a fresh
                // cache for this exact ONNX cannot be content-stale; only an
                // older timestamp (e.g. ONNX re-exported with identical bytes)
                // triggers a rebuild.
                const bool cacheIsFresh =
                    std::filesystem::last_write_time(enginePath) >= std::filesystem::last_write_time(path);
                if (!cacheIsFresh) {
                    std::cout << "[INFO] Engine cache is older than the ONNX; rebuilding: "
                              << enginePath.string() << std::endl;
                } else {
                    std::cout << "[INFO] Reusing engine cache: " << enginePath.string() << std::endl;
                    if (loadFromPlan(enginePath.string())) {
                        const bool shapeOk = !isInputSpatialDynamic() ||
                            setInputShape(dynamic_input_height, dynamic_input_width);
                        if (shapeOk && validateLoadedContract(precision) &&
                            validateSidecarIo(sidecar)) {
                            sidecar_ = sidecar;
                            return true;
                        }
                    }
                    // A cache that exists under the exact current key but does
                    // not satisfy the contract is an operator error: refuse to
                    // silently overwrite/rebuild it. Deleting or re-exporting
                    // is an explicit action (see the delivery contract).
                    last_error_ = "Cached engine '" + enginePath.string() +
                                  "' does not satisfy the delivery contract: " + last_error_ +
                                  ". Refusing to silently rebuild; delete the cache file or rebuild it explicitly.";
                    clearLoadedEngine();
                    return false;
                }
            }

            // maxAuxStreams = -1：运行时自动建缓存引擎时保持 TensorRT 的默认
            // 启发式，与本次 Aux Streams 实验之前的行为逐位一致。
            if (!buildFromOnnx(modelPath, enginePath.string(), precision, dynamic_input_height,
                               dynamic_input_width, -1, /*disable_tf32=*/true)) {
                if (last_error_.empty()) last_error_ = "Failed to build engine from ONNX: " + modelPath;
                return false;
            }

            // A static ONNX whose real input shape differs from the requested
            // one must never be cached under a lying key. Dynamic ONNX inputs
            // are legitimately -1 on the spatial axes; buildFromOnnx() already
            // applied the requested profile shape for those, so only static
            // engines are cross-checked here.
            if (!isInputSpatialDynamic()) {
                const nvinfer1::Dims built = getInputShape();
                if (built.nbDims != 4 || built.d[2] != dynamic_input_height ||
                    built.d[3] != dynamic_input_width) {
                    last_error_ = "ONNX input shape " + dimsToString(built) +
                                  " does not match requested [" + std::to_string(dynamic_input_height) + "," +
                                  std::to_string(dynamic_input_width) + "]; engine cache was not kept";
                    clearLoadedEngine();
                    std::error_code ec;
                    std::filesystem::remove(enginePath, ec);
                    return false;
                }
            }
            if (!validateLoadedContract(precision)) {
                clearLoadedEngine();
                return false;
            }
            return true;
        }

        throw std::runtime_error("Unsupported model format: " + extension);
    } catch (const std::exception& e) {
        last_error_ = e.what();
        std::cerr << "Failed to load model: " << e.what() << std::endl;
        return false;
    }
}

bool TrtEngine::loadFromPlan(const std::string& planPath) {
    try {
        clearLoadedEngine();
        std::vector<char> modelData = readBinaryFile(planPath);
        if (modelData.empty()) {
            throw std::runtime_error("Failed to read plan file: " + planPath);
        }
        
        runtime_ = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(logger_));
        if (!runtime_) {
            throw std::runtime_error("Failed to create TensorRT runtime");
        }
        
        engine_ = std::unique_ptr<nvinfer1::ICudaEngine>(
            runtime_->deserializeCudaEngine(modelData.data(), modelData.size())
        );
        
        if (!engine_) {
            throw std::runtime_error("Failed to deserialize engine");
        }
        
        context_ = std::unique_ptr<nvinfer1::IExecutionContext>(engine_->createExecutionContext());
        if (!context_) {
            throw std::runtime_error("Failed to create execution context");
        }
        
        if (!allocateBuffers(max_batch_size_)) {
            throw std::runtime_error("Failed to allocate TensorRT binding buffers");
        }
        nvinfer1::Dims inputDims = engine_->getTensorShape(input_name_.c_str());
        input_spatial_dynamic_ = inputDims.nbDims == 4 && (inputDims.d[2] == -1 || inputDims.d[3] == -1);
        if (!input_spatial_dynamic_ && !updateBindingBuffers()) {
            throw std::runtime_error("Failed to resolve TensorRT binding shapes");
        }
        initialized_ = true;

        logEngineRuntimeFacts(*engine_, planPath);
        std::cout << "[INFO] Engine loaded from: " << planPath << std::endl;
        return true;
    } catch (const std::exception& e) {
        last_error_ = e.what();
        clearLoadedEngine();
        std::cerr << "Failed to load plan: " << e.what() << std::endl;
        return false;
    }
}

// 20261014 Aux Streams 对照实验：把“构建”这一半单独抽出来，构建参数一字未改，
// 只多一个 maxAuxStreams 开关。这样 tools/limr_aux_builder.cpp 可以在不建推理上下文、
// 不占 GPU 缓冲的前提下离线建引擎，而 A0–A3 与运行时构建走的是同一段代码，
// 精度/Profile/workspace 不可能在对照组之间漂移。
std::unique_ptr<nvinfer1::IHostMemory>
TrtEngine::buildSerializedNetwork(const std::string& onnxPath, Precision precision,
                                  int dynamic_input_height, int dynamic_input_width,
                                  int maxAuxStreams, Logger& logger,
                                  ProfilingVerbosity profiling_verbosity, bool disable_tf32) {
    auto builder = std::unique_ptr<nvinfer1::IBuilder>(nvinfer1::createInferBuilder(logger));
    if (!builder) {
        throw std::runtime_error("Failed to create builder");
    }

    auto network = std::unique_ptr<nvinfer1::INetworkDefinition>(builder->createNetworkV2(0));
    if (!network) {
        throw std::runtime_error("Failed to create network");
    }

    auto config = std::unique_ptr<nvinfer1::IBuilderConfig>(builder->createBuilderConfig());
    if (!config) {
        throw std::runtime_error("Failed to create builder config");
    }

    auto parser = std::unique_ptr<nvonnxparser::IParser>(nvonnxparser::createParser(*network, logger));
    if (!parser) {
        throw std::runtime_error("Failed to create ONNX parser");
    }

    if (!parser->parseFromFile(onnxPath.c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kINFO))) {
        throw std::runtime_error("Failed to parse ONNX file: " + onnxPath);
    }

    // Apply the requested precision explicitly. The builder defaults to FP32,
    // so without this flag a runtime ONNX build would silently produce a
    // lower-performance FP32 engine even though load()/lmr_create() pass FP16.
    //
    // 20261014: BuilderFlag::kFP16 / kINT8 were removed in TensorRT 11, where the
    // network is always strongly typed and the precision comes from the ONNX
    // tensor types instead of a builder flag (see NetworkDefinitionCreationFlag).
    // The flags are therefore only set on the older builders they exist in; on
    // TensorRT >= 11 the ONNX-build path keeps whatever types the ONNX declares.
    // The deployed engines are prebuilt and go through load(), so this only
    // affects a rebuild from ONNX.
#if NV_TENSORRT_MAJOR < 11
    if (precision == Precision::FP16) {
        config->setFlag(nvinfer1::BuilderFlag::kFP16);
    } else if (precision == Precision::INT8) {
        // INT8 needs a calibrator to be meaningful; the flag alone only opts
        // into non-calibrated INT8. Kept for completeness, not used by lmr_create().
        config->setFlag(nvinfer1::BuilderFlag::kINT8);
    }
#endif
    // Precision::FP32 -> keep the builder default (no flag).

    // P3.4b: TF32 policy. TensorRT >= 11 enables kTF32 by default for FP32
    // tensors, which silently lowers the arithmetic precision of "fp32"
    // engines. Delivery/rebuild paths disable it explicitly so that the engine
    // really computes in IEEE FP32; only the A-arm research builders may keep
    // TF32 on. The policy is part of EngineCacheKey and of the delivery
    // contract (docs/model_delivery_contract.md).
#if NV_TENSORRT_MAJOR >= 11
    if (disable_tf32) {
        config->clearFlag(nvinfer1::BuilderFlag::kTF32);
    } else {
        config->setFlag(nvinfer1::BuilderFlag::kTF32);
    }
    const bool tf32_effective = config->getFlag(nvinfer1::BuilderFlag::kTF32);
    if (tf32_effective == disable_tf32) {
        throw std::runtime_error("Failed to apply the requested TF32 policy");
    }
    std::cout << "[INFO] Builder TF32: " << (tf32_effective ? "enabled" : "disabled") << std::endl;
#endif

    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1U << 30);

    // 20261014 Aux Streams 对照实验的唯一变量。maxAuxStreams < 0 时完全不碰这个
    // 字段，TensorRT 沿用自带的启发式（与本次实验之前的构建行为逐位一致）；
    // 0 强制单流，>=1 才允许 TensorRT 用辅助流跑可并行的 kernel。
    if (maxAuxStreams >= 0) {
        if (!config->setMaxAuxStreams(maxAuxStreams)) {
            throw std::runtime_error("Failed to set maxAuxStreams=" + std::to_string(maxAuxStreams));
        }
        std::cout << "[INFO] Builder maxAuxStreams set to " << maxAuxStreams << std::endl;
    }

    // 20261015 精度审计：ProfilingVerbosity 是构建期元数据，只有 kDETAILED 的引擎
    // 才能从 IEngineInspector 读出逐层的 dtype 与 tactic。它不改变算子、精度或调度，
    // 只多存一份诊断信息。Unset 时完全不碰该字段，与生产引擎的构建路径一致。
    if (profiling_verbosity != ProfilingVerbosity::Unset) {
        config->setProfilingVerbosity(
            static_cast<nvinfer1::ProfilingVerbosity>(profiling_verbosity));
        std::cout << "[INFO] Builder profilingVerbosity set to "
                  << (profiling_verbosity == ProfilingVerbosity::Detailed ? "kDETAILED"
                                                                           : "kLAYER_NAMES_ONLY")
                  << std::endl;
    }

    auto profile = builder->createOptimizationProfile();
    if (!profile) {
        throw std::runtime_error("Failed to create optimization profile");
    }

    auto input = network->getInput(0);
    if (!input) {
        throw std::runtime_error("Failed to get input tensor");
    }

    auto input_dims = input->getDimensions();

    if (input_dims.nbDims == 4) {
        int64_t min_batch = 1, opt_batch = 1, max_batch = 1;
        int64_t min_c = input_dims.d[1], opt_c = input_dims.d[1], max_c = input_dims.d[1];
        int64_t min_h = input_dims.d[2], opt_h = input_dims.d[2], max_h = input_dims.d[2];
        int64_t min_w = input_dims.d[3], opt_w = input_dims.d[3], max_w = input_dims.d[3];

        if (input_dims.d[0] == -1) {
            min_batch = 1;
            opt_batch = 1;
            max_batch = 1;
        }
        if (input_dims.d[1] == -1) {
            min_c = 3;
            opt_c = 3;
            max_c = 3;
        }
        if (input_dims.d[2] == -1) {
            min_h = minSupportedSpatialSize();
            opt_h = dynamic_input_height;
            max_h = maxSupportedSpatialSize();
        }
        if (input_dims.d[3] == -1) {
            min_w = minSupportedSpatialSize();
            opt_w = dynamic_input_width;
            max_w = maxSupportedSpatialSize();
        }

        const bool minSet = profile->setDimensions(
            input->getName(), nvinfer1::OptProfileSelector::kMIN,
            nvinfer1::Dims4{min_batch, min_c, min_h, min_w});
        const bool optSet = profile->setDimensions(
            input->getName(), nvinfer1::OptProfileSelector::kOPT,
            nvinfer1::Dims4{opt_batch, opt_c, opt_h, opt_w});
        const bool maxSet = profile->setDimensions(
            input->getName(), nvinfer1::OptProfileSelector::kMAX,
            nvinfer1::Dims4{max_batch, max_c, max_h, max_w});
        if (!minSet || !optSet || !maxSet || config->addOptimizationProfile(profile) < 0) {
            throw std::runtime_error("Failed to configure TensorRT optimization profile");
        }
        std::cout << "[INFO] Optimization profile configured" << std::endl;
    }

    auto plan = std::unique_ptr<nvinfer1::IHostMemory>(builder->buildSerializedNetwork(*network, *config));
    if (!plan) {
        throw std::runtime_error("Failed to build serialized network");
    }
    return plan;
}

bool TrtEngine::buildFromOnnx(const std::string& onnxPath, const std::string& enginePath,
                              Precision precision, int dynamic_input_height, int dynamic_input_width,
                              int maxAuxStreams, bool disable_tf32) {
    try {
        clearLoadedEngine();
        auto plan = buildSerializedNetwork(onnxPath, precision, dynamic_input_height, dynamic_input_width,
                                           maxAuxStreams, logger_, ProfilingVerbosity::Unset, disable_tf32);
        if (!plan) {
            throw std::runtime_error("Failed to build serialized network");
        }

        if (!saveEngine(enginePath, plan->data(), plan->size())) {
            throw std::runtime_error("Failed to save engine to: " + enginePath);
        }

        runtime_ = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(logger_));
        if (!runtime_) {
            throw std::runtime_error("Failed to create TensorRT runtime");
        }
        
        engine_ = std::unique_ptr<nvinfer1::ICudaEngine>(
            runtime_->deserializeCudaEngine(plan->data(), plan->size())
        );
        
        if (!engine_) {
            throw std::runtime_error("Failed to deserialize engine");
        }
        
        context_ = std::unique_ptr<nvinfer1::IExecutionContext>(engine_->createExecutionContext());
        if (!context_) {
            throw std::runtime_error("Failed to create execution context");
        }
        
        if (!allocateBuffers(max_batch_size_)) {
            throw std::runtime_error("Failed to allocate TensorRT binding buffers");
        }
        nvinfer1::Dims parsedInputDims = engine_->getTensorShape(input_name_.c_str());
        input_spatial_dynamic_ = parsedInputDims.nbDims == 4 &&
            (parsedInputDims.d[2] == -1 || parsedInputDims.d[3] == -1);
        if (input_spatial_dynamic_ && !setInputShape(dynamic_input_height, dynamic_input_width)) {
            throw std::runtime_error("Failed to configure dynamic ONNX input shape");
        }
        if (!input_spatial_dynamic_ && !updateBindingBuffers()) {
            throw std::runtime_error("Failed to resolve TensorRT binding shapes");
        }
        initialized_ = true;

        logEngineRuntimeFacts(*engine_, enginePath);
        std::cout << "[INFO] Engine built from ONNX and saved to: " << enginePath << std::endl;
        return true;
    } catch (const std::exception& e) {
        last_error_ = e.what();
        clearLoadedEngine();
        std::cerr << "Failed to build engine from ONNX: " << e.what() << std::endl;
        return false;
    }
}

bool TrtEngine::saveEngine(const std::string& planPath, const void* data, size_t size) {
    try {
        if (!data || size == 0 || size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
            throw std::runtime_error("Invalid serialized engine buffer size");
        }
        std::ofstream file(planPath, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Failed to open file for writing: " + planPath);
        }
        
        file.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        if (!file.good()) {
            throw std::runtime_error("Failed while writing engine file: " + planPath);
        }
        file.close();
        
        std::cout << "[INFO] Engine saved to: " << planPath << " (" << size << " bytes)" << std::endl;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Failed to save engine: " << e.what() << std::endl;
        return false;
    }
}

std::vector<char> TrtEngine::readBinaryFile(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        return {};
    }
    
    const std::streampos endPosition = file.tellg();
    if (endPosition <= 0 || endPosition > std::numeric_limits<std::streamsize>::max()) return {};
    const size_t size = static_cast<size_t>(endPosition);
    file.seekg(0, std::ios::beg);
    
    std::vector<char> buffer(size);
    file.read(buffer.data(), static_cast<std::streamsize>(size));
    if (!file) return {};
    
    return buffer;
}

size_t TrtEngine::getElementSize(nvinfer1::DataType type) {
    switch (type) {
        case nvinfer1::DataType::kFLOAT: return 4;
        case nvinfer1::DataType::kHALF: return 2;
        case nvinfer1::DataType::kBOOL: return 1;
        case nvinfer1::DataType::kINT8: return 1;
        case nvinfer1::DataType::kINT32: return 4;
        case nvinfer1::DataType::kUINT8: return 1;
        case nvinfer1::DataType::kFP8: return 1;
        case nvinfer1::DataType::kBF16: return 2;
        case nvinfer1::DataType::kINT64: return 8;
        case nvinfer1::DataType::kINT4: return 0;
        default: return 0;
    }
}

bool TrtEngine::calculateTensorBytes(const nvinfer1::Dims& dims,
                                     nvinfer1::DataType type,
                                     size_t& bytes) {
    bytes = 0;
    if (dims.nbDims <= 0) return false;

    size_t volume = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) return false;
        const size_t extent = static_cast<size_t>(dims.d[i]);
        if (volume > std::numeric_limits<size_t>::max() / extent) return false;
        volume *= extent;
    }

    const size_t elementSize = getElementSize(type);
    if (elementSize == 0 || volume > std::numeric_limits<size_t>::max() / elementSize) return false;
    bytes = volume * elementSize;
    return true;
}

bool TrtEngine::allocateBuffers(int maxBatchSize) {
    (void)maxBatchSize;
    for (int i = 0; i < engine_->getNbIOTensors(); i++) {
        const char* name = engine_->getIOTensorName(i);
        nvinfer1::Dims dims = engine_->getTensorShape(name);
        nvinfer1::DataType type = engine_->getTensorDataType(name);

        Binding b;
        b.index = i;
        b.name = name;
        b.type = type;
        b.dims = dims;
        b.isInput = (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT);

        bindings_[name] = b;
        if (b.isInput) {
            input_name_ = name;
        }
    }

    return !input_name_.empty();
}

std::filesystem::path TrtEngine::getEngineCachePath(const std::filesystem::path& onnxPath,
                                                    const EngineCacheKey& key) {
    // Deterministic identity for a derived engine cache. Every input that can
    // change the engine bytes is encoded here:
    //   * source ONNX content hash (FNV-1a over the file bytes),
    //   * profile/input shape,
    //   * requested precision (the builder flag request; TensorRT >= 11 derives
    //     the actual precision from the ONNX tensor dtypes regardless),
    //   * TF32 policy,
    //   * provenance sidecar contract version (P4),
    //   * cache schema version (bumped when this naming or its meaning changes).
    // A cache can therefore never be silently reused under a different identity.
    const std::string filename = onnxPath.stem().string() + "." +
        std::to_string(key.profile_height) + "x" + std::to_string(key.profile_width) +
        ".onnx-" + fileIdentityToken(onnxPath) +
        (key.tf32_disabled ? ".tf32off" : ".tf32on") +
        ".req" + precisionTag(key.requested_precision) +
        ".cv" + std::to_string(key.contract_version) +
        ".s" + std::to_string(key.schema_version) + ".engine";
    return onnxPath.parent_path() / filename;
}

// P4: sidecar resolution for engines. Primary naming removes the ".engine"
// extension and appends ".meta.json" (x.engine -> x.meta.json), matching the
// converter default; the legacy full-path naming (x.engine.meta.json) is kept as
// a fallback and reported as a WARNING when it is the only one found.
std::vector<std::filesystem::path> TrtEngine::getEngineSidecarCandidates(
    const std::filesystem::path& enginePath) {
    std::vector<std::filesystem::path> candidates;
    const std::filesystem::path parent = enginePath.parent_path();
    const std::string stem = enginePath.stem().string();
    if (!stem.empty()) {
        candidates.push_back(parent / (stem + ".meta.json"));
    }
    candidates.push_back(std::filesystem::path(enginePath.string() + ".meta.json"));
    return candidates;
}

std::filesystem::path TrtEngine::getEngineSidecarPath(const std::filesystem::path& enginePath) {
    for (const auto& candidate : getEngineSidecarCandidates(enginePath)) {
        std::error_code ec;
        if (std::filesystem::exists(candidate, ec)) {
            return candidate;
        }
    }
    return {};
}

bool TrtEngine::validateSourceSidecar(const std::string& sourcePath,
                                      const SidecarRequest& request,
                                      SidecarProvenance& provenance,
                                      std::string& error) {
    provenance = SidecarProvenance{};
    error.clear();

    const std::filesystem::path source(sourcePath);
    const std::string extension = source.extension().string();
    const bool strict = envFlagEnabled("LMR_STRICT_SIDECAR");

    if (extension == ".engine") {
        const std::filesystem::path sidecar = getEngineSidecarPath(source);
        if (sidecar.empty()) {
            if (strict) {
                error = "Missing provenance sidecar for engine '" + sourcePath +
                        "' (LMR_STRICT_SIDECAR=1 requires <model>.meta.json)";
                return false;
            }
            std::cout << "[WARN] No provenance sidecar for engine '" << sourcePath
                      << "'; loading as legacy artifact (engine SHA256 not verified)" << std::endl;
            return true;
        }
        provenance.found = true;
        provenance.path = sidecar.string();
        const std::vector<std::filesystem::path> candidates = getEngineSidecarCandidates(source);
        if (!candidates.empty() && sidecar != candidates.front()) {
            std::cout << "[WARN] Legacy sidecar naming detected: '" << sidecar.string()
                      << "'; expected '" << candidates.front().string()
                      << "' (x.engine -> x.meta.json)" << std::endl;
        }

        JsonValue meta;
        if (!parseJsonFile(sidecar, meta, error)) {
            return false;
        }
        if (meta.type != JsonValue::Type::Object) {
            error = "Sidecar '" + sidecar.string() + "' is not a JSON object";
            return false;
        }

        // 1) Contract version. Legacy schema_version=1 sidecars predate the field
        // and are treated as contract v1 with a WARNING (unless strict mode).
        const JsonValue* contractValue = meta.find("contract_version");
        if (contractValue) {
            long long contractVersion = 0;
            if (!jsonInteger(contractValue, contractVersion) ||
                contractVersion != kDeliveryContractVersion) {
                error = "Sidecar '" + sidecar.string() + "' contract_version does not match the "
                        "runtime contract version " + std::to_string(kDeliveryContractVersion);
                return false;
            }
            provenance.contract_version = static_cast<int>(contractVersion);
        } else {
            long long schemaVersion = 0;
            const JsonValue* schemaValue = meta.find("schema_version");
            if (schemaValue && (!jsonInteger(schemaValue, schemaVersion) || schemaVersion > 1)) {
                error = "Sidecar '" + sidecar.string() +
                        "' has no contract_version and an unsupported schema_version";
                return false;
            }
            if (strict) {
                error = "Strict provenance mode requires contract_version in sidecar '" +
                        sidecar.string() + "'";
                return false;
            }
            provenance.contract_version = 1;
            std::cout << "[WARN] Legacy sidecar '" << sidecar.string()
                      << "' has no contract_version; treating as contract v1" << std::endl;
        }

        // 2) Precision / TF32 policy recorded at build time must match the request.
        std::string precisionText;
        if (!meta.stringField("precision", precisionText)) {
            error = "Sidecar '" + sidecar.string() + "' has no precision field";
            return false;
        }
        if (normalizeDtypeTag(precisionText) != precisionTag(request.requested_precision)) {
            error = "Sidecar '" + sidecar.string() + "' records precision '" + precisionText +
                    "', but the request is '" + precisionTag(request.requested_precision) + "'";
            return false;
        }
        std::string tf32Text;
        if (!meta.stringField("tf32", tf32Text)) {
            error = "Sidecar '" + sidecar.string() + "' has no tf32 field";
            return false;
        }
        std::string tf32Lower = tf32Text;
        std::transform(tf32Lower.begin(), tf32Lower.end(), tf32Lower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (tf32Lower != "on" && tf32Lower != "off") {
            error = "Sidecar '" + sidecar.string() + "' has an invalid tf32 value '" + tf32Text + "'";
            return false;
        }
        if ((tf32Lower == "off") != request.tf32_off) {
            error = "Sidecar '" + sidecar.string() + "' records tf32=" + tf32Text +
                    ", but the request expects tf32=" + (request.tf32_off ? "off" : "on");
            return false;
        }

        // 3) Engine identity: declared size + recorded SHA256 vs actual bytes.
        const JsonValue* engine = meta.find("engine");
        if (!engine || engine->type != JsonValue::Type::Object) {
            error = "Sidecar '" + sidecar.string() + "' has no engine object";
            return false;
        }
        const JsonValue* bytesValue = engine->find("bytes");
        if (bytesValue) {
            long long recordedBytes = 0;
            std::error_code sizeError;
            const std::uintmax_t actualBytes = std::filesystem::file_size(source, sizeError);
            if (sizeError || !jsonInteger(bytesValue, recordedBytes) ||
                static_cast<std::uintmax_t>(recordedBytes) != actualBytes) {
                error = "Sidecar '" + sidecar.string() +
                        "' engine.bytes does not match the engine file size";
                return false;
            }
        }
        std::string recordedSha;
        if (!engine->stringField("sha256", recordedSha) || recordedSha.empty()) {
            error = "Sidecar '" + sidecar.string() + "' has no engine.sha256";
            return false;
        }
        const std::string actualSha = sha256FileHex(sourcePath);
        std::string recordedShaLower = recordedSha;
        std::transform(recordedShaLower.begin(), recordedShaLower.end(), recordedShaLower.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (actualSha != recordedShaLower) {
            error = "Engine SHA256 mismatch for '" + sourcePath + "': sidecar records " +
                    recordedSha + ", actual " + actualSha;
            return false;
        }
        provenance.model_sha256 = actualSha;

        // 4) Declared IO records; cross-checked against the loaded engine later.
        const JsonValue* input = meta.find("input");
        if (!input || input->type != JsonValue::Type::Object) {
            error = "Sidecar '" + sidecar.string() + "' has no input object";
            return false;
        }
        if (!input->stringField("name", provenance.input_name) ||
            !input->stringField("dtype", provenance.input_dtype) ||
            !jsonShape(input->find("shape"), provenance.input_shape)) {
            error = "Sidecar '" + sidecar.string() + "' has an incomplete input record";
            return false;
        }
        const JsonValue* outputs = meta.find("outputs");
        if (!outputs || outputs->type != JsonValue::Type::Array) {
            error = "Sidecar '" + sidecar.string() + "' has no outputs array";
            return false;
        }
        for (const JsonValue& entry : outputs->items) {
            SidecarTensor tensor;
            if (entry.type != JsonValue::Type::Object || !entry.stringField("name", tensor.name) ||
                !entry.stringField("dtype", tensor.dtype) ||
                !jsonShape(entry.find("shape"), tensor.shape)) {
                error = "Sidecar '" + sidecar.string() + "' has an incomplete output record";
                return false;
            }
            provenance.outputs.push_back(std::move(tensor));
        }
        return true;
    }

    if (extension == ".onnx") {
        std::filesystem::path sidecar;
        for (const auto& candidate : onnxSidecarCandidates(source)) {
            std::error_code ec;
            if (std::filesystem::exists(candidate, ec)) {
                sidecar = candidate;
                break;
            }
        }
        if (sidecar.empty()) {
            if (strict) {
                error = "Missing provenance sidecar for ONNX '" + sourcePath +
                        "' (LMR_STRICT_SIDECAR=1 requires <model>.meta.json or "
                        "benchmark_onnx_export.json)";
                return false;
            }
            std::cout << "[WARN] No ONNX provenance sidecar for '" << sourcePath
                      << "'; continuing without source SHA256 verification" << std::endl;
            return true;
        }
        provenance.found = true;
        provenance.path = sidecar.string();

        JsonValue meta;
        if (!parseJsonFile(sidecar, meta, error)) {
            return false;
        }
        if (meta.type != JsonValue::Type::Object) {
            error = "ONNX sidecar '" + sidecar.string() + "' is not a JSON object";
            return false;
        }

        // Recorded hash: converter-style onnx.sha256, flat onnx_sha256 or sha256.
        std::string recordedSha;
        const JsonValue* onnxObject = meta.find("onnx");
        if (onnxObject && onnxObject->type == JsonValue::Type::Object) {
            onnxObject->stringField("sha256", recordedSha);
        }
        if (recordedSha.empty()) meta.stringField("onnx_sha256", recordedSha);
        if (recordedSha.empty()) meta.stringField("sha256", recordedSha);
        long long recordedBytes = 0;
        bool hasRecordedBytes = false;
        if (onnxObject && onnxObject->type == JsonValue::Type::Object) {
            hasRecordedBytes = jsonInteger(onnxObject->find("bytes"), recordedBytes);
        }
        if (!hasRecordedBytes) {
            hasRecordedBytes = jsonInteger(meta.find("onnx_bytes"), recordedBytes);
        }

        if (recordedSha.empty()) {
            std::cout << "[WARN] ONNX provenance sidecar '" << sidecar.string()
                      << "' has no sha256 record; only shape/IO will be cross-checked" << std::endl;
        } else {
            std::error_code sizeError;
            const std::uintmax_t actualBytes = std::filesystem::file_size(source, sizeError);
            if (!sizeError && hasRecordedBytes &&
                static_cast<std::uintmax_t>(recordedBytes) != actualBytes) {
                error = "ONNX sidecar '" + sidecar.string() + "' onnx bytes do not match '" +
                        sourcePath + "'";
                return false;
            }
            const std::string actualSha = sha256FileHex(sourcePath);
            std::string recordedShaLower = recordedSha;
            std::transform(recordedShaLower.begin(), recordedShaLower.end(), recordedShaLower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (actualSha != recordedShaLower) {
                error = "ONNX SHA256 mismatch for '" + sourcePath + "': sidecar records " +
                        recordedSha + ", actual " + actualSha;
                return false;
            }
            provenance.model_sha256 = actualSha;
        }

        // Recorded input shape: io.inputs[0].shape, network_input_shape or image_size.
        std::vector<int64_t> recordedShape;
        const JsonValue* io = meta.find("io");
        if (io && io->type == JsonValue::Type::Object) {
            const JsonValue* inputs = io->find("inputs");
            if (inputs && inputs->type == JsonValue::Type::Array && !inputs->items.empty()) {
                jsonShape(inputs->items.front().find("shape"), recordedShape);
                std::string inputName;
                if (inputs->items.front().stringField("name", inputName)) {
                    provenance.input_name = inputName;
                }
                std::string dtypeText;
                if (inputs->items.front().stringField("dtype", dtypeText) &&
                    normalizeDtypeTag(dtypeText) != precisionTag(request.requested_precision)) {
                    std::cout << "[WARN] ONNX sidecar records input dtype '" << dtypeText
                              << "', request is '" << precisionTag(request.requested_precision)
                              << "'; TensorRT >= 11 follows the ONNX dtypes" << std::endl;
                }
            }
        }
        if (recordedShape.empty()) {
            jsonShape(meta.find("network_input_shape"), recordedShape);
        }
        if (!recordedShape.empty()) {
            provenance.input_shape = recordedShape;
        }
        if (!recordedShape.empty() && request.height > 0 && request.width > 0 &&
            recordedShape.size() == 4) {
            if ((recordedShape[2] > 0 && recordedShape[2] != request.height) ||
                (recordedShape[3] > 0 && recordedShape[3] != request.width)) {
                error = "ONNX sidecar '" + sidecar.string() + "' records input shape [" +
                        std::to_string(recordedShape[0]) + "," +
                        std::to_string(recordedShape[1]) + "," +
                        std::to_string(recordedShape[2]) + "," +
                        std::to_string(recordedShape[3]) + "] but requested [" +
                        std::to_string(request.height) + "," +
                        std::to_string(request.width) + "]";
                return false;
            }
        }
        return true;
    }

    // Other extensions are rejected later by load(); nothing to verify here.
    return true;
}

bool TrtEngine::validateSidecarIo(const SidecarProvenance& provenance) {
    if (!provenance.found) return true;

    const Binding* input = getTensorInfo(input_name_);
    if (!input) {
        last_error_ = "Provenance sidecar IO check failed: engine input binding not available";
        return false;
    }
    if (!provenance.input_name.empty() && provenance.input_name != input->name) {
        last_error_ = "Provenance sidecar input name '" + provenance.input_name +
                      "' does not match engine input '" + input->name + "'";
        return false;
    }
    std::string detail;
    if (!provenance.input_shape.empty() &&
        !dimsMatchShape(input->dims, provenance.input_shape, detail)) {
        last_error_ = "Provenance sidecar input shape does not match the engine: " + detail;
        return false;
    }
    if (!provenance.input_dtype.empty() &&
        normalizeDtypeTag(provenance.input_dtype) != dataTypeName(input->type)) {
        last_error_ = "Provenance sidecar input dtype '" + provenance.input_dtype +
                      "' does not match engine dtype '" + dataTypeName(input->type) + "'";
        return false;
    }

    std::map<std::string, const Binding*> actualOutputs;
    for (const auto& pair : bindings_) {
        if (!pair.second.isInput) {
            actualOutputs[pair.second.name] = &pair.second;
        }
    }
    if (provenance.outputs.size() != actualOutputs.size()) {
        last_error_ = "Provenance sidecar records " + std::to_string(provenance.outputs.size()) +
                      " outputs but the engine exposes " + std::to_string(actualOutputs.size());
        return false;
    }
    for (const SidecarTensor& expected : provenance.outputs) {
        const auto it = actualOutputs.find(expected.name);
        if (it == actualOutputs.end()) {
            last_error_ = "Provenance sidecar output '" + expected.name +
                          "' is missing from the engine";
            return false;
        }
        const Binding& actual = *it->second;
        if (!dimsMatchShape(actual.dims, expected.shape, detail)) {
            last_error_ = "Provenance sidecar output '" + expected.name +
                          "' shape does not match: " + detail;
            return false;
        }
        if (normalizeDtypeTag(expected.dtype) != dataTypeName(actual.type)) {
            last_error_ = "Provenance sidecar output '" + expected.name + "' dtype '" +
                          expected.dtype + "' does not match engine dtype '" +
                          dataTypeName(actual.type) + "'";
            return false;
        }
    }
    return true;
}

const SidecarProvenance& TrtEngine::lastSidecar() const {
    return sidecar_;
}

bool TrtEngine::updateBindingBuffers() {
    struct PendingBindingUpdate {
        Binding* binding;
        nvinfer1::Dims dims;
        size_t requiredSize;
        void* replacement = nullptr;
    };

    std::vector<PendingBindingUpdate> updates;
    updates.reserve(bindings_.size());

    for (auto& pair : bindings_) {
        Binding& binding = pair.second;
        nvinfer1::Dims dims = context_->getTensorShape(binding.name.c_str());
        size_t requiredSize = 0;
        if (!calculateTensorBytes(dims, binding.type, requiredSize)) {
            std::cerr << "Unresolved or invalid TensorRT shape for tensor: " << binding.name << std::endl;
            return false;
        }
        updates.push_back(PendingBindingUpdate{&binding, dims, requiredSize});
    }

    for (auto& update : updates) {
        if (update.binding->capacity >= update.requiredSize) continue;

        const cudaError_t allocationStatus = cudaMalloc(&update.replacement, update.requiredSize);
        if (allocationStatus != cudaSuccess) {
            std::cerr << "Failed to grow TensorRT buffer for " << update.binding->name << ": "
                      << cudaGetErrorString(allocationStatus) << std::endl;
            for (const auto& allocated : updates) {
                if (allocated.replacement) cudaFree(allocated.replacement);
            }
            return false;
        }
    }

    for (auto& update : updates) {
        Binding& binding = *update.binding;
        void* targetBuffer = update.replacement ? update.replacement : binding.buffer;
        if (!targetBuffer || !context_->setTensorAddress(binding.name.c_str(), targetBuffer)) {
            std::cerr << "Failed to update TensorRT binding address for tensor: " << binding.name << std::endl;
            for (auto& pending : updates) {
                if (pending.replacement) cudaFree(pending.replacement);
                pending.replacement = nullptr;
            }
            return false;
        }
        if (update.replacement) {
            void* previousBuffer = binding.buffer;
            binding.buffer = update.replacement;
            update.replacement = nullptr;
            binding.capacity = update.requiredSize;
            if (previousBuffer) cudaFree(previousBuffer);
        }
        binding.size = update.requiredSize;
        binding.dims = update.dims;
    }

    return true;
}

void TrtEngine::clearLoadedEngine() {
    freeBuffers();
    context_.reset();
    engine_.reset();
    runtime_.reset();
    input_name_.clear();
    input_spatial_dynamic_ = false;
    initialized_ = false;
    contract_ = EngineContract{};
}

void TrtEngine::freeBuffers() {
    for (auto& pair : bindings_) {
        if (pair.second.buffer != nullptr) {
            cudaFree(pair.second.buffer);
        }
    }
    bindings_.clear();
}

void TrtEngine::infer(void* inputData, int batchSize, cudaStream_t stream) {
    if (!initialized_) {
        throw std::runtime_error("Engine not initialized");
    }
    
    const auto inputIt = bindings_.find(input_name_);
    if (inputIt == bindings_.end()) {
        throw std::runtime_error("TensorRT input binding is missing");
    }
    Binding& in_b = inputIt->second;
    if (in_b.type != nvinfer1::DataType::kFLOAT || in_b.dims.nbDims != 4 ||
        in_b.dims.d[0] != batchSize || in_b.dims.d[1] != 3) {
        throw std::runtime_error("TensorRT input must be a concrete NCHW float tensor with three channels");
    }
    if (batchSize != 1) {
        throw std::runtime_error("Changing batch size after engine initialization is not supported");
    }
    if (!inputData || !in_b.buffer || in_b.size == 0) {
        throw std::runtime_error("TensorRT input buffer is not ready");
    }
    cudaStream_t executionStream = stream ? stream : stream_;
    const cudaError_t copyStatus = cudaMemcpyAsync(
        in_b.buffer, inputData, in_b.size, cudaMemcpyDeviceToDevice, executionStream);
    if (copyStatus != cudaSuccess) {
        throw std::runtime_error(std::string("Failed to copy TensorRT input: ") + cudaGetErrorString(copyStatus));
    }

    if (!context_->enqueueV3(executionStream)) {
        throw std::runtime_error("TensorRT enqueueV3 failed");
    }
}

bool TrtEngine::setInputShape(int height, int width) {
    if (!engine_ || !context_ || height <= 0 || width <= 0) return false;

    if (input_spatial_dynamic_ &&
        !isSupportedDynamicSpatialShape(InputShape{1, 3, height, width})) {
        return false;
    }

    nvinfer1::Dims dims = engine_->getTensorShape(input_name_.c_str());
    if (dims.nbDims != 4) return false;
    if (dims.d[0] != -1 && dims.d[0] != 1) return false;
    if (dims.d[1] != -1 && dims.d[1] != 3) return false;
    if (dims.d[2] != -1 && dims.d[2] != height) return false;
    if (dims.d[3] != -1 && dims.d[3] != width) return false;

    dims.d[0] = 1;
    dims.d[1] = 3;
    dims.d[2] = height;
    dims.d[3] = width;
    if (!context_->setInputShape(input_name_.c_str(), dims)) return false;
    return updateBindingBuffers();
}

bool TrtEngine::isInputSpatialDynamic() const {
    return input_spatial_dynamic_;
}

void* TrtEngine::getBuffer(const std::string& name) {
    auto it = bindings_.find(name);
    if (it != bindings_.end()) {
        return it->second.buffer;
    }
    return nullptr;
}

void* TrtEngine::inputDevicePtr() const {
    const auto it = bindings_.find(input_name_);
    if (it == bindings_.end()) return nullptr;
    return it->second.buffer;
}

const Binding* TrtEngine::getTensorInfo(const std::string& name) const {
    const auto it = bindings_.find(name);
    return it == bindings_.end() ? nullptr : &it->second;
}

nvinfer1::ICudaEngine* TrtEngine::getEngine() const {
    return engine_.get();
}

nvinfer1::IExecutionContext* TrtEngine::getContext() const {
    return context_.get();
}

cudaStream_t TrtEngine::getStream() const {
    return stream_;
}

const std::map<std::string, Binding>& TrtEngine::getBindings() const {
    return bindings_;
}

int TrtEngine::getNbBindings() const {
    return engine_->getNbIOTensors();
}

const char* TrtEngine::getBindingName(int index) const {
    return engine_->getIOTensorName(index);
}

bool TrtEngine::isOutput(int index) const {
    const char* tensorName = getBindingName(index);
    return engine_->getTensorIOMode(tensorName) == nvinfer1::TensorIOMode::kOUTPUT;
}

size_t TrtEngine::getInputSize() const {
    auto it = bindings_.find(input_name_);
    if (it != bindings_.end()) {
        return it->second.size;
    }
    return 0;
}

size_t TrtEngine::getOutputSize() const {
    size_t totalSize = 0;
    for (const auto& pair : bindings_) {
        if (!pair.second.isInput) {
            totalSize += pair.second.size;
        }
    }
    return totalSize;
}

nvinfer1::Dims TrtEngine::getInputShape() const {
    auto it = bindings_.find(input_name_);
    if (it != bindings_.end()) {
        return it->second.dims;
    }
    return nvinfer1::Dims();
}

nvinfer1::Dims TrtEngine::getOutputShape() const {
    auto anomalyMap = bindings_.find("anomaly_map");
    if (anomalyMap != bindings_.end()) {
        return anomalyMap->second.dims;
    }
    for (const auto& pair : bindings_) {
        if (!pair.second.isInput) {
            return pair.second.dims;
        }
    }
    return nvinfer1::Dims();
}

int TrtEngine::getNbAuxStreams() const {
    return engine_ ? engine_->getNbAuxStreams() : -1;
}

const EngineContract& TrtEngine::getEngineContract() const {
    return contract_;
}

const std::string& TrtEngine::lastError() const {
    return last_error_;
}

bool TrtEngine::validateLoadedContract(Precision requested_precision) {
    contract_ = EngineContract{};

    // The single input must be the LiMR RGB image tensor: NCHW float32,
    // batch 1, three channels. Shape is matched separately by load().
    const Binding* input = nullptr;
    for (const auto& pair : bindings_) {
        if (!pair.second.isInput) continue;
        if (input != nullptr) {
            last_error_ = "Delivery contract violation: engine exposes multiple inputs";
            return false;
        }
        input = &pair.second;
    }
    if (input == nullptr) {
        last_error_ = "Delivery contract violation: engine does not expose an input tensor";
        return false;
    }
    if (input->name != "input") {
        last_error_ = "Delivery contract violation: input tensor is '" + input->name +
                      "', expected 'input'";
        return false;
    }
    if (input->type != nvinfer1::DataType::kFLOAT || input->dims.nbDims != 4 ||
        input->dims.d[0] != 1 || input->dims.d[1] != 3) {
        last_error_ = std::string("Delivery contract violation: input must be float32 [1,3,H,W], got ") +
                      dataTypeName(input->type) + " " + dimsToString(input->dims);
        return false;
    }

    // Deploy engines expose exactly the four tensors consumed by lmr_infer().
    const Binding* score = getTensorInfo("pred_score");
    const Binding* label = getTensorInfo("pred_label");
    const Binding* map = getTensorInfo("anomaly_map");
    const Binding* mask = getTensorInfo("pred_mask");
    if (score == nullptr || map == nullptr) {
        last_error_ = "Delivery contract violation: engine is not a LiMR deploy engine "
                      "(missing pred_score and/or anomaly_map)";
        return false;
    }
    if (label == nullptr || mask == nullptr) {
        // Raw-only engines are a research artifact: they carry score+map for
        // diagnostic comparisons only and must never reach lmr_infer().
        last_error_ = "raw-only engine rejected: missing pred_label and/or pred_mask; the DLL "
                      "requires a deploy engine exported with the full four-tensor output "
                      "contract (see docs/model_delivery_contract.md)";
        return false;
    }
    if (score->type != nvinfer1::DataType::kFLOAT || score->dims.nbDims != 1 ||
        score->dims.d[0] != 1) {
        last_error_ = std::string("Delivery contract violation: pred_score must be float32 [1], got ") +
                      dataTypeName(score->type) + " " + dimsToString(score->dims);
        return false;
    }
    if (map->type != nvinfer1::DataType::kFLOAT) {
        last_error_ = std::string("Delivery contract violation: anomaly_map must be float32, got ") +
                      dataTypeName(map->type);
        return false;
    }
    int map_h = 0;
    int map_w = 0;
    if (!parseAnomalyMapDims(map->dims, map_h, map_w)) {
        last_error_ = "Delivery contract violation: anomaly_map shape " + dimsToString(map->dims) +
                      " is not [1,1,H,W] or [1,H,W]";
        return false;
    }
    if (label->type != nvinfer1::DataType::kBOOL || label->dims.nbDims != 1 ||
        label->dims.d[0] != 1) {
        last_error_ = std::string("Delivery contract violation: pred_label must be bool [1], got ") +
                      dataTypeName(label->type) + " " + dimsToString(label->dims);
        return false;
    }
    int mask_h = 0;
    int mask_w = 0;
    if (mask->type != nvinfer1::DataType::kBOOL ||
        !parseAnomalyMapDims(mask->dims, mask_h, mask_w) || mask_h != map_h || mask_w != map_w) {
        last_error_ = "Delivery contract violation: pred_mask must be bool with the same "
                      "[1,1,H,W]/[1,H,W] shape as anomaly_map";
        return false;
    }

    contract_.role = EngineRole::Deploy;
    contract_.input_name = input->name;
    contract_.input_height = static_cast<int>(input->dims.d[2]);
    contract_.input_width = static_cast<int>(input->dims.d[3]);
    contract_.output_height = map_h;
    contract_.output_width = map_w;
    contract_.detail = "deploy engine: input " + dimsToString(input->dims) + " " +
                       dataTypeName(input->type) +
                       "; outputs pred_score/pred_label/anomaly_map/pred_mask";
    std::cout << "[INFO] Engine delivery contract: role=deploy input="
              << dimsToString(input->dims) << " " << dataTypeName(input->type)
              << " map=" << map_h << "x" << map_w
              << " requested_precision=" << precisionTag(requested_precision)
              << " TensorRT=" << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR << std::endl;
#if NV_TENSORRT_MAJOR >= 11
    if (requested_precision == Precision::FP16) {
        // TensorRT 11 is strongly typed: the builder flag no longer selects the
        // precision, the ONNX tensor dtypes do. Keep the request visible instead
        // of pretending it was honoured.
        std::cout << "[WARN] Requested FP16, but TensorRT >= 11 follows the ONNX tensor dtypes; "
                     "actual input dtype is " << dataTypeName(input->type) << std::endl;
    }
#endif
    return true;
}

bool TrtEngine::buildEngineFile(const std::string& onnxPath,
                                const std::string& outputEnginePath,
                                Precision precision,
                                int dynamic_input_height,
                                int dynamic_input_width,
                                int maxAuxStreams,
                                BuildStats* stats,
                                ProfilingVerbosity profiling_verbosity) {
    // 只建引擎文件，不改动本对象的加载状态：BuildStats 里的 actual_aux_streams
    // 来自一次独立的临时反序列化，用来验证“构建时的请求”是否真的落到了引擎上。
    try {
        if (!std::filesystem::exists(onnxPath)) {
            throw std::runtime_error("ONNX file not found: " + onnxPath);
        }

        const auto buildStart = std::chrono::steady_clock::now();
        std::unique_ptr<nvinfer1::IHostMemory> plan = buildSerializedNetwork(
            onnxPath, precision, dynamic_input_height, dynamic_input_width, maxAuxStreams, logger_,
            profiling_verbosity, /*disable_tf32=*/false);
        const double buildSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - buildStart).count();
        if (!plan) {
            throw std::runtime_error("Failed to build serialized network");
        }

        if (!saveEngine(outputEnginePath, plan->data(), plan->size())) {
            throw std::runtime_error("Failed to save engine to: " + outputEnginePath);
        }

        // 反序列化一次，确认文件可用并读出引擎真正启用的辅助流数量。
        auto probeRuntime = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(logger_));
        if (!probeRuntime) {
            throw std::runtime_error("Failed to create probe runtime");
        }
        auto probeEngine = std::unique_ptr<nvinfer1::ICudaEngine>(
            probeRuntime->deserializeCudaEngine(plan->data(), plan->size()));
        if (!probeEngine) {
            throw std::runtime_error("Built engine failed to deserialize: " + outputEnginePath);
        }

        logEngineRuntimeFacts(*probeEngine, outputEnginePath);

        if (stats) {
            stats->requested_max_aux_streams = maxAuxStreams;
            stats->actual_aux_streams = probeEngine->getNbAuxStreams();
            stats->engine_bytes = plan->size();
            stats->build_seconds = buildSeconds;
        }
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Failed to build engine file: " << e.what() << std::endl;
        return false;
    }
}

} // namespace trt
