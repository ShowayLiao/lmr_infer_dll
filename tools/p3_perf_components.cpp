// P3.3 (2026-12-06): unified performance measurement harness.
//
// Pure addition for the P3.3 measurement protocol; it does not change the
// production DLL. It reproduces the exact stage sequence of lmr_infer() (see
// src/limr/lmr_infer_shim.cpp) with the same kernels and the same TrtEngine
// class, and separates the stages with CUDA events:
//
//   H2D raw frame -> NPP resize (optional inner-rect path) -> BGR->RGB/[0,1]
//   layout kernel -> D2D staging into the engine input buffer -> enqueueV3
//   (engine) -> anomaly_map D2D -> mask postprocess (mode 0: D2H pred_mask;
//   mode 1: threshold kernel + D2H) -> score/label D2H -> stream sync.
//
// The production tensor geometry is reproduced unmodified. The 7/8 inner-rect
// path only exists because the shim still supports it, disabled today
// (kPreCropNum/kPreCropDen = 8/8).
//
// Modes:
//   --mode stages   per-stage CUDA-event timings + a separate plain CPU-wall
//                   loop (boundary: wall clock around launch + stream sync).
//                   Optional dumps are used to cross-check the DLL path.
//   --mode dll      loads lmr_infer.dll and times lmr_infer() end-to-end by CPU
//                   wall clock (boundary includes H2D/D2H and the internal
//                   stream sync) and lmr_preprocess_debug() (boundary includes
//                   the debug tensor D2H).
//   --mode info     engine/binding/device info as JSON.
//   --mode mem      fresh-process staged memory report (7 phases).
//
// Run from the build output directory with the TensorRT bin directory and the
// CUDA bin directory on PATH (runtime DLL resolution only; no link-time need).

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <npp.h>
#include <nppi.h>

#include "engine/TrtEngine.h"

extern void launchLayoutConvertNorm(uint8_t* src, float* dst, int w, int h,
                                    cudaStream_t stream, bool skip_normalization);
extern void launchGenerateMaskFromMap(float* d_map, uint8_t* d_mask, int w, int h,
                                      float threshold, cudaStream_t stream);
extern void launchPlacePaddedBGR(const uint8_t* inner, int iw, int ih,
                                 uint8_t* dst, int w, int h, int ox, int oy,
                                 cudaStream_t stream);

namespace {

// ---------------------------------------------------------------------------
// small utilities
// ---------------------------------------------------------------------------

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(status));
}

std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (char ch : input) {
        switch (ch) {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += ch; break;
        }
    }
    return out;
}

std::string fmt(const char* format, ...) {
    char buffer[8192];
    va_list args;
    va_start(args, format);
    std::vsnprintf(buffer, sizeof(buffer), format, args);
    va_end(args);
    return std::string(buffer);
}

std::string dims_to_string(const nvinfer1::Dims& dims) {
    std::string text;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (i) text += "x";
        text += std::to_string(dims.d[i]);
    }
    return text;
}

const char* dtype_name(nvinfer1::DataType type) {
    switch (type) {
        case nvinfer1::DataType::kFLOAT: return "float32";
        case nvinfer1::DataType::kHALF: return "float16";
        case nvinfer1::DataType::kBOOL: return "bool";
        case nvinfer1::DataType::kINT32: return "int32";
        case nvinfer1::DataType::kINT64: return "int64";
        case nvinfer1::DataType::kUINT8: return "uint8";
        default: return "other";
    }
}

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) fail("cannot open file: " + path);
    input.seekg(0, std::ios::end);
    const std::streamoff size = input.tellg();
    input.seekg(0, std::ios::beg);
    if (size < 0) fail("cannot stat file: " + path);
    std::vector<uint8_t> data(static_cast<size_t>(size));
    if (!data.empty() && !input.read(reinterpret_cast<char*>(data.data()), size)) {
        fail("cannot read file: " + path);
    }
    return data;
}

void write_file_bytes(const std::string& path, const void* data, size_t bytes) {
    std::ofstream output(path, std::ios::binary);
    if (!output) fail("cannot create file: " + path);
    if (bytes > 0) {
        output.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    }
    if (!output) fail("cannot write file: " + path);
}

void write_text_file(const std::string& path, const std::string& text) {
    std::ofstream output(path, std::ios::binary);
    if (!output) fail("cannot create file: " + path);
    output << text;
    if (!output) fail("cannot write file: " + path);
}

uint64_t process_rss_bytes() {
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(),
                              reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                              sizeof(counters))) {
        return 0;
    }
    return static_cast<uint64_t>(counters.WorkingSetSize);
}

struct MemInfo {
    uint64_t free_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t used_bytes = 0;
    bool valid = false;
};

MemInfo read_mem_info() {
    MemInfo info;
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        info.free_bytes = free_bytes;
        info.total_bytes = total_bytes;
        info.used_bytes = total_bytes - free_bytes;
        info.valid = true;
    }
    return info;
}

std::string cuda_device_json() {
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess) {
        return "{}";
    }
    int driver_version = 0;
    int runtime_version = 0;
    cudaDriverGetVersion(&driver_version);
    cudaRuntimeGetVersion(&runtime_version);
    return fmt(
        "{\"name\":\"%s\",\"total_mib\":%d,\"sm\":\"%d.%d\",\"driver_version\":%d,"
        "\"runtime_version\":%d}",
        json_escape(prop.name).c_str(),
        static_cast<int>(prop.totalGlobalMem / (1024ull * 1024ull)), prop.major, prop.minor,
        driver_version, runtime_version);
}

// ---------------------------------------------------------------------------
// stats: mean / P50 / P95 / P99 / min / max / std in milliseconds
// ---------------------------------------------------------------------------

struct Stats {
    std::vector<double> samples;

    void add(double value_ms) { samples.push_back(value_ms); }

    double percentile(double p) const {
        if (samples.empty()) return 0.0;
        std::vector<double> sorted = samples;
        std::sort(sorted.begin(), sorted.end());
        const double position = p / 100.0 * static_cast<double>(sorted.size() - 1);
        size_t index = static_cast<size_t>(std::llround(position));
        if (index >= sorted.size()) index = sorted.size() - 1;
        return sorted[index];
    }

    double mean() const {
        if (samples.empty()) return 0.0;
        double sum = 0.0;
        for (double sample : samples) sum += sample;
        return sum / static_cast<double>(samples.size());
    }

    double stddev() const {
        if (samples.size() < 2) return 0.0;
        const double m = mean();
        double sum = 0.0;
        for (double sample : samples) {
            const double delta = sample - m;
            sum += delta * delta;
        }
        return std::sqrt(sum / static_cast<double>(samples.size() - 1));
    }

    std::string to_json() const {
        if (samples.empty()) return "{}";
        double minimum = samples[0];
        double maximum = samples[0];
        for (double sample : samples) {
            minimum = std::min(minimum, sample);
            maximum = std::max(maximum, sample);
        }
        return fmt(
            "{\"n\":%zu,\"mean_ms\":%.6f,\"p50_ms\":%.6f,\"p95_ms\":%.6f,"
            "\"p99_ms\":%.6f,\"min_ms\":%.6f,\"max_ms\":%.6f,\"std_ms\":%.6f}",
            samples.size(), mean(), percentile(50.0), percentile(95.0), percentile(99.0),
            minimum, maximum, stddev());
    }
};

struct JsonObject {
    std::vector<std::pair<std::string, std::string>> fields;

    void add(const std::string& key, const std::string& raw_json) {
        fields.emplace_back(key, raw_json);
    }
    void add_string(const std::string& key, const std::string& value) {
        add(key, "\"" + json_escape(value) + "\"");
    }
    void add_bool(const std::string& key, bool value) { add(key, value ? "true" : "false"); }
    void add_number(const std::string& key, double value) { add(key, fmt("%.10g", value)); }
    void add_int(const std::string& key, long long value) { add(key, std::to_string(value)); }

    std::string dump(int indent = 0) const {
        const std::string pad(static_cast<size_t>(indent), ' ');
        const std::string pad_inner(static_cast<size_t>(indent + 2), ' ');
        std::ostringstream out;
        out << "{\n";
        for (size_t i = 0; i < fields.size(); ++i) {
            out << pad_inner << "\"" << json_escape(fields[i].first) << "\": "
                << fields[i].second;
            if (i + 1 < fields.size()) out << ",";
            out << "\n";
        }
        out << pad << "}";
        return out.str();
    }
};

// ---------------------------------------------------------------------------
// device buffer RAII
// ---------------------------------------------------------------------------

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    size_t bytes = 0;

    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t byte_count) { allocate(byte_count); }
    ~DeviceBuffer() { release(); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void allocate(size_t byte_count) {
        release();
        if (byte_count == 0) return;
        if (cudaMalloc(reinterpret_cast<void**>(&ptr), byte_count) != cudaSuccess) {
            fail(fmt("cudaMalloc(%zu) failed", byte_count));
        }
        bytes = byte_count;
    }

    void release() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
        bytes = 0;
    }
};

// ---------------------------------------------------------------------------
// CLI options
// ---------------------------------------------------------------------------

struct Options {
    std::string mode = "stages";
    std::string engine_path;
    std::string dll_path;
    std::string frame_bin;
    std::string json_out;
    std::string csv_out;
    std::string dump_preprocessed;
    std::string dump_mask;
    std::string dump_raw_map;

    int src_w = 900;
    int src_h = 900;
    int input_w = 672;
    int input_h = 672;
    int model_w = 672;
    int model_h = 672;
    int inner_w = 0;
    int inner_h = 0;
    int warmup = 20;
    int iters = 100;
    int mem_iters = 100;
    int mask_mode = 0;
    int max_frames = 8;
    float threshold = 0.5f;
    bool plain_wall_loop = true;
};

void print_usage() {
    std::cout
        << "usage: p3_perf_components --mode stages|dll|info|mem --engine ENGINE [options]\n"
        << "  --frames-bin FILE   raw BGR frames (w*h*3 each); synthetic frame if omitted\n"
        << "  --w/--h N           source frame size (default 900x900)\n"
        << "  --input-w/--input-h N  engine input size (default 672x672)\n"
        << "  --model-w/--model-h N  mask size (default 672x672)\n"
        << "  --inner-w/--inner-h N  inner content rect (default = whole tensor)\n"
        << "  --warmup N --iters N --mem-iters N --max-frames N\n"
        << "  --mask-mode 0|1 --threshold F\n"
        << "  --json-out FILE --csv-out FILE\n"
        << "  --dump-preprocessed FILE --dump-mask FILE --dump-raw-map FILE\n"
        << "  --dll FILE          path to lmr_infer.dll (mode dll)\n"
        << "  --no-plain-wall-loop\n";
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) fail(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (arg == "--mode") options.mode = next("--mode");
        else if (arg == "--engine") options.engine_path = next("--engine");
        else if (arg == "--dll") options.dll_path = next("--dll");
        else if (arg == "--frames-bin") options.frame_bin = next("--frames-bin");
        else if (arg == "--json-out") options.json_out = next("--json-out");
        else if (arg == "--csv-out") options.csv_out = next("--csv-out");
        else if (arg == "--dump-preprocessed") options.dump_preprocessed = next("--dump-preprocessed");
        else if (arg == "--dump-mask") options.dump_mask = next("--dump-mask");
        else if (arg == "--dump-raw-map") options.dump_raw_map = next("--dump-raw-map");
        else if (arg == "--w") options.src_w = std::stoi(next("--w"));
        else if (arg == "--h") options.src_h = std::stoi(next("--h"));
        else if (arg == "--input-w") options.input_w = std::stoi(next("--input-w"));
        else if (arg == "--input-h") options.input_h = std::stoi(next("--input-h"));
        else if (arg == "--model-w") options.model_w = std::stoi(next("--model-w"));
        else if (arg == "--model-h") options.model_h = std::stoi(next("--model-h"));
        else if (arg == "--inner-w") options.inner_w = std::stoi(next("--inner-w"));
        else if (arg == "--inner-h") options.inner_h = std::stoi(next("--inner-h"));
        else if (arg == "--warmup") options.warmup = std::stoi(next("--warmup"));
        else if (arg == "--iters") options.iters = std::stoi(next("--iters"));
        else if (arg == "--mem-iters") options.mem_iters = std::stoi(next("--mem-iters"));
        else if (arg == "--mask-mode") options.mask_mode = std::stoi(next("--mask-mode"));
        else if (arg == "--max-frames") options.max_frames = std::stoi(next("--max-frames"));
        else if (arg == "--threshold") options.threshold = std::stof(next("--threshold"));
        else if (arg == "--no-plain-wall-loop") options.plain_wall_loop = false;
        else if (arg == "--help" || arg == "-h") {
            print_usage();
            std::exit(0);
        } else {
            fail("unknown argument: " + arg);
        }
    }
    if (options.mode != "info" && options.engine_path.empty()) fail("--engine is required");
    if (options.inner_w <= 0) options.inner_w = options.input_w;
    if (options.inner_h <= 0) options.inner_h = options.input_h;
    if (options.warmup < 0) fail("--warmup must be >= 0");
    if (options.iters <= 0) fail("--iters must be > 0");
    return options;
}

std::vector<std::vector<uint8_t>> load_frames(const Options& options) {
    const size_t frame_bytes = static_cast<size_t>(options.src_w) * options.src_h * 3;
    std::vector<std::vector<uint8_t>> frames;
    if (!options.frame_bin.empty()) {
        const std::vector<uint8_t> raw = read_file_bytes(options.frame_bin);
        if (raw.empty() || raw.size() % frame_bytes != 0) {
            fail(fmt("frames file size %zu is not a multiple of frame size %zu",
                     raw.size(), frame_bytes));
        }
        size_t count = raw.size() / frame_bytes;
        if (static_cast<int>(count) > options.max_frames) {
            count = static_cast<size_t>(options.max_frames);
        }
        frames.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            frames.emplace_back(raw.begin() + static_cast<std::ptrdiff_t>(i * frame_bytes),
                                raw.begin() + static_cast<std::ptrdiff_t>((i + 1) * frame_bytes));
        }
    }
    if (frames.empty()) {
        // deterministic synthetic frame (horizontal/vertical gradient + diagonal)
        std::vector<uint8_t> frame(frame_bytes);
        for (int y = 0; y < options.src_h; ++y) {
            for (int x = 0; x < options.src_w; ++x) {
                const size_t index = static_cast<size_t>(y * options.src_w + x) * 3;
                frame[index + 0] = static_cast<uint8_t>(
                    (x * 255) / std::max(1, options.src_w - 1));
                frame[index + 1] = static_cast<uint8_t>(
                    (y * 255) / std::max(1, options.src_h - 1));
                frame[index + 2] = static_cast<uint8_t>(
                    ((x + y) * 255) / std::max(1, options.src_w + options.src_h - 2));
            }
        }
        frames.push_back(std::move(frame));
    }
    return frames;
}

// ---------------------------------------------------------------------------
// pipeline: the exact stage sequence of lmr_infer(), split into functions so
// that the CUDA events can be placed between stages
// ---------------------------------------------------------------------------

struct Pipeline {
    trt::TrtEngine engine;
    cudaStream_t stream = nullptr;
    std::string input_name;

    int src_w = 0, src_h = 0;
    int in_w = 0, in_h = 0;
    int out_w = 0, out_h = 0;
    int inner_w = 0, inner_h = 0;
    int off_x = 0, off_y = 0;
    bool padded = false;
    int mask_mode = 0;
    float threshold = 0.5f;

    size_t src_bytes = 0;
    size_t inner_bytes = 0;
    size_t resized_bytes = 0;
    size_t input_bytes = 0;
    size_t map_bytes = 0;
    size_t mask_bytes = 0;

    DeviceBuffer<uint8_t> d_bgr;
    DeviceBuffer<uint8_t> d_inner;
    DeviceBuffer<uint8_t> d_resized;
    DeviceBuffer<float> d_input;
    DeviceBuffer<float> d_raw_map;
    DeviceBuffer<uint8_t> d_mask;

    float h_score = 0.0f;
    int h_label = 0;
    uint8_t h_label_u8 = 0;
    std::vector<uint8_t> h_mask;

    int aux_streams = -1;
    long long engine_device_memory_bytes = 0;

    ~Pipeline() {
        if (stream) cudaStreamDestroy(stream);
    }

    void init_engine(const Options& options) {
        src_w = options.src_w;
        src_h = options.src_h;
        in_w = options.input_w;
        in_h = options.input_h;
        out_w = options.model_w;
        out_h = options.model_h;
        mask_mode = options.mask_mode;
        threshold = options.threshold;

        check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
        if (!engine.load(options.engine_path, trt::Precision::FP32, in_h, in_w)) {
            fail("failed to load engine: " + options.engine_path);
        }
        if (engine.isInputSpatialDynamic()) {
            if (!engine.setInputShape(in_h, in_w)) fail("setInputShape failed");
        }
        if (engine.getEngine()) {
            engine_device_memory_bytes = engine.getEngine()->getDeviceMemorySizeV2();
        }
        aux_streams = engine.getNbAuxStreams();

        for (const auto& pair : engine.getBindings()) {
            if (pair.second.isInput) input_name = pair.first;
        }
        if (input_name.empty()) fail("engine has no input binding");

        const trt::Binding* input_binding = engine.getTensorInfo(input_name);
        if (!input_binding) fail("input binding missing");
        if (input_binding->type != nvinfer1::DataType::kFLOAT) fail("engine input is not float32");
        if (input_binding->dims.nbDims != 4 || input_binding->dims.d[0] != 1 ||
            input_binding->dims.d[1] != 3 || input_binding->dims.d[2] != in_h ||
            input_binding->dims.d[3] != in_w) {
            fail(fmt("engine input dims %s do not match %dx%d",
                     dims_to_string(input_binding->dims).c_str(), in_w, in_h));
        }
        const trt::Binding* map_binding = engine.getTensorInfo("anomaly_map");
        if (!map_binding || map_binding->type != nvinfer1::DataType::kFLOAT) {
            fail("engine anomaly_map binding missing or not float32");
        }
        int map_h = 0, map_w = 0;
        if (map_binding->dims.nbDims == 4 && map_binding->dims.d[0] == 1 &&
            map_binding->dims.d[1] == 1) {
            map_h = static_cast<int>(map_binding->dims.d[2]);
            map_w = static_cast<int>(map_binding->dims.d[3]);
        } else if (map_binding->dims.nbDims == 3 && map_binding->dims.d[0] == 1) {
            map_h = static_cast<int>(map_binding->dims.d[1]);
            map_w = static_cast<int>(map_binding->dims.d[2]);
        } else {
            fail("unsupported anomaly_map dims: " + dims_to_string(map_binding->dims));
        }
        if (map_h != out_h || map_w != out_w) {
            fail(fmt("engine anomaly_map is %dx%d, expected %dx%d", map_w, map_h, out_w, out_h));
        }
        const trt::Binding* score_binding = engine.getTensorInfo("pred_score");
        const trt::Binding* label_binding = engine.getTensorInfo("pred_label");
        const trt::Binding* mask_binding = engine.getTensorInfo("pred_mask");
        if (!score_binding || score_binding->type != nvinfer1::DataType::kFLOAT) {
            fail("pred_score missing");
        }
        if (!label_binding || label_binding->type != nvinfer1::DataType::kBOOL) {
            fail("pred_label missing");
        }
        if (!mask_binding || mask_binding->type != nvinfer1::DataType::kBOOL) {
            fail("pred_mask missing");
        }

        inner_w = options.inner_w;
        inner_h = options.inner_h;
        padded = (inner_w != in_w || inner_h != in_h);
        if (padded && (inner_w <= 0 || inner_h <= 0 || inner_w > in_w || inner_h > in_h)) {
            fail("invalid inner content rect");
        }
        off_x = (in_w - inner_w) / 2;
        off_y = (in_h - inner_h) / 2;
    }

    void init_buffers() {
        src_bytes = static_cast<size_t>(src_w) * src_h * 3;
        resized_bytes = static_cast<size_t>(in_w) * in_h * 3;
        inner_bytes = padded ? static_cast<size_t>(inner_w) * inner_h * 3 : resized_bytes;
        input_bytes = static_cast<size_t>(in_w) * in_h * 3 * sizeof(float);
        map_bytes = static_cast<size_t>(out_w) * out_h * sizeof(float);
        mask_bytes = static_cast<size_t>(out_w) * out_h;

        d_bgr.allocate(src_bytes);
        if (padded) d_inner.allocate(inner_bytes);
        d_resized.allocate(resized_bytes);
        d_input.allocate(input_bytes);
        d_raw_map.allocate(map_bytes);
        d_mask.allocate(mask_bytes);
        h_mask.resize(mask_bytes);
    }

    // stage 1: host frame -> device raw BGR (async on stream)
    void stage_h2d(const uint8_t* host_bgr) {
        check_cuda(cudaMemcpyAsync(d_bgr.ptr, host_bgr, src_bytes,
                                   cudaMemcpyHostToDevice, stream), "H2D frame copy");
    }

    // stage 2: NPP resize (plus the optional edge-replicated inner rect)
    void stage_resize() {
        NppStreamContext npp_ctx{};
        if (nppGetStreamContext(&npp_ctx) != NPP_SUCCESS) fail("nppGetStreamContext failed");
        npp_ctx.hStream = stream;
        const NppiSize o_src_size = { src_w, src_h };
        const NppiRect o_src_roi = { 0, 0, src_w, src_h };
        const NppiSize o_dst_size = { in_w, in_h };
        const NppiRect o_dst_roi = { 0, 0, in_w, in_h };
        if (!padded) {
            if (nppiResize_8u_C3R_Ctx(d_bgr.ptr, src_w * 3, o_src_size, o_src_roi,
                                      d_resized.ptr, in_w * 3, o_dst_size, o_dst_roi,
                                      NPPI_INTER_LINEAR, npp_ctx) != NPP_SUCCESS) {
                fail("nppiResize_8u_C3R_Ctx failed");
            }
        } else {
            const NppiSize o_inner_size = { inner_w, inner_h };
            const NppiRect o_inner_roi = { 0, 0, inner_w, inner_h };
            if (nppiResize_8u_C3R_Ctx(d_bgr.ptr, src_w * 3, o_src_size, o_src_roi,
                                      d_inner.ptr, inner_w * 3, o_inner_size, o_inner_roi,
                                      NPPI_INTER_LINEAR, npp_ctx) != NPP_SUCCESS) {
                fail("nppiResize_8u_C3R_Ctx (inner) failed");
            }
            launchPlacePaddedBGR(d_inner.ptr, inner_w, inner_h, d_resized.ptr,
                                 in_w, in_h, off_x, off_y, stream);
        }
    }

    // stage 3: BGR uint8 -> RGB float /255 layout kernel (skip_normalization=true)
    void stage_layout() {
        launchLayoutConvertNorm(d_resized.ptr, d_input.ptr, in_w, in_h, stream, true);
    }

    // stage 4: D2D staging input tensor into the engine input buffer
    void stage_staging() {
        void* engine_input = engine.getBuffer(input_name);
        if (!engine_input) fail("engine input buffer is null");
        check_cuda(cudaMemcpyAsync(engine_input, d_input.ptr, input_bytes,
                                   cudaMemcpyDeviceToDevice, stream), "D2D staging copy");
    }

    // stage 5: enqueueV3 only (no host sync)
    void stage_engine() {
        if (!engine.getContext()->enqueueV3(stream)) fail("enqueueV3 failed");
    }

    // stage 6: anomaly_map D2D into the harness buffer
    void stage_map_copy() {
        float* engine_map = static_cast<float*>(engine.getBuffer("anomaly_map"));
        if (!engine_map) fail("engine anomaly_map buffer is null");
        check_cuda(cudaMemcpyAsync(d_raw_map.ptr, engine_map, map_bytes,
                                   cudaMemcpyDeviceToDevice, stream), "D2D anomaly_map copy");
    }

    // stage 7: mask postprocess + D2H
    void stage_mask() {
        if (mask_mode == 1) {
            launchGenerateMaskFromMap(d_raw_map.ptr, d_mask.ptr, out_w, out_h, threshold, stream);
            check_cuda(cudaMemcpyAsync(h_mask.data(), d_mask.ptr, mask_bytes,
                                       cudaMemcpyDeviceToHost, stream), "D2H threshold mask");
        } else {
            const uint8_t* engine_mask = static_cast<const uint8_t*>(engine.getBuffer("pred_mask"));
            if (!engine_mask) fail("engine pred_mask buffer is null");
            check_cuda(cudaMemcpyAsync(h_mask.data(), engine_mask, mask_bytes,
                                       cudaMemcpyDeviceToHost, stream), "D2H pred_mask");
        }
    }

    // stage 8: score/label D2H
    void stage_score_label() {
        const float* engine_score = static_cast<const float*>(engine.getBuffer("pred_score"));
        const uint8_t* engine_label = static_cast<const uint8_t*>(engine.getBuffer("pred_label"));
        if (!engine_score || !engine_label) fail("pred_score/pred_label buffer is null");
        check_cuda(cudaMemcpyAsync(&h_score, engine_score, sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "D2H pred_score");
        check_cuda(cudaMemcpyAsync(&h_label_u8, engine_label, sizeof(uint8_t),
                                   cudaMemcpyDeviceToHost, stream), "D2H pred_label");
    }

    void sync() {
        check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        h_label = h_label_u8 ? 1 : 0;
    }

    void run_full(const uint8_t* host_bgr) {
        stage_h2d(host_bgr);
        stage_resize();
        stage_layout();
        stage_staging();
        stage_engine();
        stage_map_copy();
        stage_mask();
        stage_score_label();
        sync();
    }

    std::string io_json() const {
        std::ostringstream out;
        out << "[";
        bool first = true;
        for (const auto& pair : engine.getBindings()) {
            const trt::Binding& binding = pair.second;
            if (!first) out << ",";
            first = false;
            out << fmt(
                "{\"name\":\"%s\",\"dims\":\"%s\",\"dtype\":\"%s\",\"bytes\":%zu,"
                "\"is_input\":%s}",
                json_escape(binding.name).c_str(), dims_to_string(binding.dims).c_str(),
                dtype_name(binding.type), binding.size, binding.isInput ? "true" : "false");
        }
        out << "]";
        return out.str();
    }
};

// ---------------------------------------------------------------------------
// shared JSON fragments
// ---------------------------------------------------------------------------

std::string config_json(const Options& options, size_t frame_count) {
    JsonObject config;
    config.add_int("src_w", options.src_w);
    config.add_int("src_h", options.src_h);
    config.add_int("input_w", options.input_w);
    config.add_int("input_h", options.input_h);
    config.add_int("model_w", options.model_w);
    config.add_int("model_h", options.model_h);
    config.add_int("inner_w", options.inner_w);
    config.add_int("inner_h", options.inner_h);
    config.add_int("mask_mode", options.mask_mode);
    config.add_number("threshold", options.threshold);
    config.add_int("warmup", options.warmup);
    config.add_int("iters", options.iters);
    config.add_int("frames", static_cast<long long>(frame_count));
    config.add_bool("has_frame_bin", !options.frame_bin.empty());
    return config.dump(2);
}

std::string engine_info_json(const Pipeline& pipeline) {
    JsonObject info;
    info.add_int("aux_streams", pipeline.aux_streams);
    info.add_int("engine_device_memory_bytes", pipeline.engine_device_memory_bytes);
    info.add_string("input_shape", dims_to_string(pipeline.engine.getInputShape()));
    info.add_string("output_shape", dims_to_string(pipeline.engine.getOutputShape()));
    info.add_string("io", pipeline.io_json());
    return info.dump(2);
}

std::string stats_sum_json(const Stats& first, const Stats& second) {
    const size_t count = std::min(first.samples.size(), second.samples.size());
    Stats sum;
    for (size_t i = 0; i < count; ++i) {
        sum.add(first.samples[i] + second.samples[i]);
    }
    return sum.to_json();
}

long long mask_sum(const std::vector<uint8_t>& mask) {
    long long sum = 0;
    for (uint8_t value : mask) sum += (value != 0) ? 1 : 0;
    return sum;
}

// ---------------------------------------------------------------------------
// mode: info
// ---------------------------------------------------------------------------

int run_info(const Options& options) {
    Pipeline pipeline;
    pipeline.init_engine(options);

    JsonObject root;
    root.add_string("mode", "info");
    root.add_string("engine", options.engine_path);
    root.add_string("device", cuda_device_json());
    root.add_string("engine_info", engine_info_json(pipeline));
    const std::string text = root.dump();
    std::cout << text << std::endl;
    if (!options.json_out.empty()) write_text_file(options.json_out, text + "\n");
    return 0;
}

// ---------------------------------------------------------------------------
// mode: stages
// ---------------------------------------------------------------------------

const char* kStageNames[8] = {
    "h2d", "npp_resize", "layout_convert", "staging_d2d",
    "engine_enqueue", "anomaly_map_d2d", "mask_postprocess", "score_label_d2h"
};

int run_stages(const Options& options) {
    const std::vector<std::vector<uint8_t>> frames = load_frames(options);
    Pipeline pipeline;
    pipeline.init_engine(options);
    pipeline.init_buffers();

    // warmup: identical full pipeline on the same stream, not timed
    for (int i = 0; i < options.warmup; ++i) {
        pipeline.run_full(frames[static_cast<size_t>(i) % frames.size()].data());
    }

    // timed loop: one CUDA event pair per stage boundary (9 events -> 8 stages)
    std::vector<Stats> stage_stats(8);
    Stats total_event_stats;
    std::vector<cudaEvent_t> events(9, nullptr);
    for (auto& event : events) check_cuda(cudaEventCreate(&event), "cudaEventCreate");

    for (int i = 0; i < options.iters; ++i) {
        const std::vector<uint8_t>& frame = frames[static_cast<size_t>(i) % frames.size()];
        check_cuda(cudaEventRecord(events[0], pipeline.stream), "record e0");
        pipeline.stage_h2d(frame.data());
        check_cuda(cudaEventRecord(events[1], pipeline.stream), "record e1");
        pipeline.stage_resize();
        check_cuda(cudaEventRecord(events[2], pipeline.stream), "record e2");
        pipeline.stage_layout();
        check_cuda(cudaEventRecord(events[3], pipeline.stream), "record e3");
        pipeline.stage_staging();
        check_cuda(cudaEventRecord(events[4], pipeline.stream), "record e4");
        pipeline.stage_engine();
        check_cuda(cudaEventRecord(events[5], pipeline.stream), "record e5");
        pipeline.stage_map_copy();
        check_cuda(cudaEventRecord(events[6], pipeline.stream), "record e6");
        pipeline.stage_mask();
        check_cuda(cudaEventRecord(events[7], pipeline.stream), "record e7");
        pipeline.stage_score_label();
        check_cuda(cudaEventRecord(events[8], pipeline.stream), "record e8");
        check_cuda(cudaStreamSynchronize(pipeline.stream), "sync after iteration");

        float total_ms = 0.0f;
        for (size_t stage = 0; stage < 8; ++stage) {
            float elapsed_ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&elapsed_ms, events[stage], events[stage + 1]),
                       "cudaEventElapsedTime");
            stage_stats[stage].add(elapsed_ms);
            total_ms += elapsed_ms;
        }
        total_event_stats.add(total_ms);
    }
    for (auto& event : events) {
        if (event) cudaEventDestroy(event);
    }
    pipeline.h_label = pipeline.h_label_u8 ? 1 : 0;
    const float last_score = pipeline.h_score;
    const int last_label = pipeline.h_label;
    const long long last_mask_sum = mask_sum(pipeline.h_mask);

    // plain CPU-wall loop (no CUDA events inside the measured iteration); the
    // boundary is wall clock around "launch pipeline + stream sync", i.e. it
    // includes host launch overhead and the final synchronization.
    Stats wall_stats;
    if (options.plain_wall_loop) {
        for (int i = 0; i < options.iters; ++i) {
            const std::vector<uint8_t>& frame = frames[static_cast<size_t>(i) % frames.size()];
            const auto start = std::chrono::steady_clock::now();
            pipeline.run_full(frame.data());
            const auto stop = std::chrono::steady_clock::now();
            wall_stats.add(std::chrono::duration<double, std::milli>(stop - start).count());
        }
    }

    // dumps from one deterministic re-run with frame[0]
    JsonObject dumps;
    if (!options.dump_preprocessed.empty() || !options.dump_raw_map.empty() ||
        !options.dump_mask.empty()) {
        pipeline.run_full(frames[0].data());
    }
    if (!options.dump_preprocessed.empty()) {
        std::vector<float> host_input(pipeline.input_bytes / sizeof(float));
        check_cuda(cudaMemcpy(host_input.data(), pipeline.d_input.ptr, pipeline.input_bytes,
                              cudaMemcpyDeviceToHost), "dump preprocessed D2H");
        write_file_bytes(options.dump_preprocessed, host_input.data(), pipeline.input_bytes);
        dumps.add_string("preprocessed",
                         fmt("{\"path\":\"%s\",\"dtype\":\"float32\",\"layout\":\"NCHW\","
                             "\"bytes\":%zu}",
                             json_escape(options.dump_preprocessed).c_str(),
                             pipeline.input_bytes));
    }
    if (!options.dump_raw_map.empty()) {
        std::vector<float> host_map(pipeline.map_bytes / sizeof(float));
        check_cuda(cudaMemcpy(host_map.data(), pipeline.d_raw_map.ptr, pipeline.map_bytes,
                              cudaMemcpyDeviceToHost), "dump raw map D2H");
        write_file_bytes(options.dump_raw_map, host_map.data(), pipeline.map_bytes);
        dumps.add_string("raw_anomaly_map",
                         fmt("{\"path\":\"%s\",\"dtype\":\"float32\",\"bytes\":%zu}",
                             json_escape(options.dump_raw_map).c_str(), pipeline.map_bytes));
    }
    if (!options.dump_mask.empty()) {
        write_file_bytes(options.dump_mask, pipeline.h_mask.data(), pipeline.h_mask.size());
        dumps.add_string("mask",
                         fmt("{\"path\":\"%s\",\"dtype\":\"uint8\",\"bytes\":%zu}",
                             json_escape(options.dump_mask).c_str(), pipeline.h_mask.size()));
    }

    std::ostringstream metrics;
    metrics << "{";
    for (size_t stage = 0; stage < 8; ++stage) {
        metrics << (stage ? "," : "") << "\"" << kStageNames[stage] << "\": "
                << stage_stats[stage].to_json();
    }
    metrics << ",\"event_total\": " << total_event_stats.to_json();
    if (!wall_stats.samples.empty()) {
        metrics << ",\"wall_total\": " << wall_stats.to_json();
    }
    metrics << ",\"staging_plus_engine\": "
            << stats_sum_json(stage_stats[3], stage_stats[4]);
    metrics << "}";

    JsonObject root;
    root.add_string("mode", "stages");
    root.add_string("engine", options.engine_path);
    root.add_string("device", cuda_device_json());
    root.add_string("config", config_json(options, frames.size()));
    root.add_string("engine_info", engine_info_json(pipeline));
    root.add_string("metrics", metrics.str());
    root.add_string("last_output",
                    fmt("{\"score\":%.9g,\"label\":%d,\"mask_sum\":%lld}", last_score,
                        last_label, last_mask_sum));
    root.add("dumps", dumps.dump(2));
    root.add_string("boundaries",
                    "{\"stage_times\":\"CUDA events between adjacent stages, same stream, "
                    "includes host launch gaps of the next stage\",\"event_total\":\"sum of "
                    "the 8 stage event intervals\",\"wall_total\":\"CPU wall clock around full "
                    "pipeline launch + cudaStreamSynchronize\"}");
    if (!options.csv_out.empty()) {
        std::ostringstream csv;
        csv << "stage,n,mean_ms,p50_ms,p95_ms,p99_ms,min_ms,max_ms,std_ms\n";
        for (size_t stage = 0; stage < 8; ++stage) {
            const Stats& stats = stage_stats[stage];
            csv << kStageNames[stage] << "," << stats.samples.size() << ","
                << fmt("%.6f", stats.mean()) << "," << fmt("%.6f", stats.percentile(50.0))
                << "," << fmt("%.6f", stats.percentile(95.0)) << ","
                << fmt("%.6f", stats.percentile(99.0)) << ","
                << fmt("%.6f", stats.percentile(0.0)) << ","
                << fmt("%.6f", stats.percentile(100.0)) << ","
                << fmt("%.6f", stats.stddev()) << "\n";
        }
        write_text_file(options.csv_out, csv.str());
    }
    if (!options.json_out.empty()) write_text_file(options.json_out, root.dump() + "\n");
    std::cout << root.dump() << std::endl;
    return 0;
}

// ---------------------------------------------------------------------------
// mode: dll (end-to-end through the real production DLL)
// ---------------------------------------------------------------------------

typedef void* (*LmrCreateFn)(const char*, int, int, int, int, float);
typedef int (*LmrInferFn)(void*, const uint8_t*, int, int, uint8_t*, float*, int*);
typedef void (*LmrSetMaskModeFn)(void*, int);
typedef int (*LmrPreprocessDebugFn)(void*, const uint8_t*, int, int, float*);
typedef void (*LmrDestroyFn)(void*);

int run_dll(const Options& options) {
    const std::vector<std::vector<uint8_t>> frames = load_frames(options);
    const std::string dll_path = options.dll_path.empty() ? "lmr_infer.dll" : options.dll_path;
    HMODULE module = LoadLibraryA(dll_path.c_str());
    if (!module) {
        fail(fmt("cannot load DLL '%s' (GetLastError=%lu)",
                 dll_path.c_str(), static_cast<unsigned long>(GetLastError())));
    }
    auto resolve = [&](const char* name) -> FARPROC {
        FARPROC address = GetProcAddress(module, name);
        if (!address) fail(std::string("missing export: ") + name);
        return address;
    };
    auto lmr_create = reinterpret_cast<LmrCreateFn>(resolve("lmr_create"));
    auto lmr_infer = reinterpret_cast<LmrInferFn>(resolve("lmr_infer"));
    auto lmr_destroy = reinterpret_cast<LmrDestroyFn>(resolve("lmr_destroy"));
    auto lmr_set_mask_mode = reinterpret_cast<LmrSetMaskModeFn>(resolve("lmr_set_mask_mode"));
    LmrPreprocessDebugFn lmr_preprocess_debug = nullptr;
    if (GetProcAddress(module, "lmr_preprocess_debug")) {
        lmr_preprocess_debug =
            reinterpret_cast<LmrPreprocessDebugFn>(GetProcAddress(module, "lmr_preprocess_debug"));
    }

    const auto create_start = std::chrono::steady_clock::now();
    void* context = lmr_create(options.engine_path.c_str(), options.input_w, options.input_h,
                               options.model_w, options.model_h, options.threshold);
    const auto create_stop = std::chrono::steady_clock::now();
    if (!context) fail("lmr_create returned NULL");
    lmr_set_mask_mode(context, options.mask_mode);

    const size_t mask_bytes = static_cast<size_t>(options.model_w) * options.model_h;
    std::vector<uint8_t> mask(mask_bytes);
    std::vector<float> debug_tensor;
    if (lmr_preprocess_debug) {
        debug_tensor.resize(static_cast<size_t>(options.input_w) * options.input_h * 3);
    }
    float score = 0.0f;
    int label = 0;

    auto infer_once = [&](const std::vector<uint8_t>& frame) {
        return lmr_infer(context, frame.data(), options.src_w, options.src_h, mask.data(),
                         &score, &label);
    };

    for (int i = 0; i < options.warmup; ++i) {
        const int status = infer_once(frames[static_cast<size_t>(i) % frames.size()]);
        if (status != 0) fail(fmt("lmr_infer failed during warmup: %d", status));
    }

    Stats e2e_stats;
    for (int i = 0; i < options.iters; ++i) {
        const std::vector<uint8_t>& frame = frames[static_cast<size_t>(i) % frames.size()];
        const auto start = std::chrono::steady_clock::now();
        const int status = infer_once(frame);
        const auto stop = std::chrono::steady_clock::now();
        if (status != 0) fail(fmt("lmr_infer failed: %d", status));
        e2e_stats.add(std::chrono::duration<double, std::milli>(stop - start).count());
    }

    Stats preprocess_stats;
    bool preprocess_supported = false;
    if (lmr_preprocess_debug) {
        preprocess_supported = true;
        for (int i = 0; i < options.warmup; ++i) {
            const int status = lmr_preprocess_debug(
                context, frames[static_cast<size_t>(i) % frames.size()].data(),
                options.src_w, options.src_h, debug_tensor.data());
            if (status != 0) fail(fmt("lmr_preprocess_debug failed during warmup: %d", status));
        }
        for (int i = 0; i < options.iters; ++i) {
            const std::vector<uint8_t>& frame = frames[static_cast<size_t>(i) % frames.size()];
            const auto start = std::chrono::steady_clock::now();
            const int status = lmr_preprocess_debug(context, frame.data(), options.src_w,
                                                    options.src_h, debug_tensor.data());
            const auto stop = std::chrono::steady_clock::now();
            if (status != 0) fail(fmt("lmr_preprocess_debug failed: %d", status));
            preprocess_stats.add(std::chrono::duration<double, std::milli>(stop - start).count());
        }
    }

    JsonObject metrics;
    metrics.add("dll_e2e", e2e_stats.to_json());
    if (preprocess_supported) metrics.add("dll_preprocess_debug", preprocess_stats.to_json());

    JsonObject root;
    root.add_string("mode", "dll");
    root.add_string("engine", options.engine_path);
    root.add_string("dll", dll_path);
    root.add_string("device", cuda_device_json());
    root.add_string("config", config_json(options, frames.size()));
    root.add_number("create_ms",
                    std::chrono::duration<double, std::milli>(create_stop - create_start).count());
    root.add_string("engine_info",
                    fmt("{\"preprocess_debug_supported\":%s}",
                        preprocess_supported ? "true" : "false"));
    root.add_string("metrics", metrics.dump(2));
    root.add_string("last_output",
                    fmt("{\"score\":%.9g,\"label\":%d,\"mask_sum\":%lld}", score, label,
                        mask_sum(mask)));
    root.add_string("boundaries",
                    "{\"dll_e2e\":\"CPU wall clock around lmr_infer; includes H2D, NPP resize, "
                    "layout kernel, engine, mask/score D2H and the internal stream sync\","
                    "\"dll_preprocess_debug\":\"CPU wall clock around lmr_preprocess_debug; "
                    "includes H2D raw frame, NPP resize, layout kernel and the full preprocessed "
                    "tensor D2H\"}");
    if (!options.dump_mask.empty()) {
        write_file_bytes(options.dump_mask, mask.data(), mask.size());
        root.add_string("dumps",
                        fmt("{\"mask\":{\"path\":\"%s\",\"dtype\":\"uint8\",\"bytes\":%zu}}",
                            json_escape(options.dump_mask).c_str(), mask.size()));
    }
    lmr_destroy(context);
    FreeLibrary(module);
    if (!options.json_out.empty()) write_text_file(options.json_out, root.dump() + "\n");
    std::cout << root.dump() << std::endl;
    return 0;
}

// ---------------------------------------------------------------------------
// mode: mem (fresh-process staged memory report)
// ---------------------------------------------------------------------------

std::string mem_phase_json(const std::string& name, size_t frame_count,
                           long long engine_device_memory_bytes, int aux_streams,
                           bool include_device) {
    const uint64_t rss = process_rss_bytes();
    const MemInfo info = read_mem_info();
    JsonObject phase;
    phase.add_string("phase", name);
    phase.add_int("rss_bytes", static_cast<long long>(rss));
    if (include_device) {
        phase.add("cuda_mem", fmt(
            "{\"valid\":%s,\"used_bytes\":%llu,\"free_bytes\":%llu,\"total_bytes\":%llu}",
            info.valid ? "true" : "false",
            static_cast<unsigned long long>(info.used_bytes),
            static_cast<unsigned long long>(info.free_bytes),
            static_cast<unsigned long long>(info.total_bytes)));
    }
    phase.add_int("engine_device_memory_bytes", engine_device_memory_bytes);
    phase.add_int("aux_streams", aux_streams);
    phase.add_int("frames", static_cast<long long>(frame_count));
    return phase.dump(2);
}

int run_mem(const Options& options) {
    const std::vector<std::vector<uint8_t>> frames = load_frames(options);
    std::ostringstream phases;
    phases << "[";

    bool first = true;
    auto add_phase = [&](const std::string& text) {
        if (!first) phases << ",";
        first = false;
        phases << text;
    };

    // phase 0: process start, before any CUDA call (cudaMemGetInfo would already
    // initialize the context, so this phase reports only the process RSS)
    add_phase(mem_phase_json("process_start", frames.size(), 0, -1, false));

    // phase 1: CUDA context initialized
    check_cuda(cudaSetDevice(0), "cudaSetDevice");
    check_cuda(cudaFree(nullptr), "cudaFree(0)");
    add_phase(mem_phase_json("cuda_context", frames.size(), 0, -1, true));

    // phase 2: engine loaded (deserialize + execution context + binding buffers)
    Pipeline pipeline;
    pipeline.init_engine(options);
    add_phase(mem_phase_json("engine_loaded", frames.size(),
                             pipeline.engine_device_memory_bytes, pipeline.aux_streams, true));

    // phase 3: harness I/O buffers allocated
    pipeline.init_buffers();
    add_phase(mem_phase_json("io_buffers", frames.size(),
                             pipeline.engine_device_memory_bytes, pipeline.aux_streams, true));

    // phase 4: one inference (cold L2, first execution)
    pipeline.run_full(frames[0].data());
    add_phase(mem_phase_json("first_inference", frames.size(),
                             pipeline.engine_device_memory_bytes, pipeline.aux_streams, true));

    // phase 5: warmup complete
    for (int i = 1; i < options.warmup; ++i) {
        pipeline.run_full(frames[static_cast<size_t>(i) % frames.size()].data());
    }
    add_phase(mem_phase_json("warmup_done", frames.size(),
                             pipeline.engine_device_memory_bytes, pipeline.aux_streams, true));

    // phase 6: steady state during the measured loop; record peaks
    uint64_t rss_peak = process_rss_bytes();
    uint64_t used_peak = read_mem_info().used_bytes;
    uint64_t used_sum = 0;
    for (int i = 0; i < options.mem_iters; ++i) {
        pipeline.run_full(frames[static_cast<size_t>(i) % frames.size()].data());
        const uint64_t rss = process_rss_bytes();
        const MemInfo info = read_mem_info();
        rss_peak = std::max(rss_peak, rss);
        used_peak = std::max(used_peak, info.used_bytes);
        used_sum += info.used_bytes;
    }
    {
        const MemInfo info = read_mem_info();
        JsonObject phase;
        phase.add_string("phase", "steady_state");
        phase.add_int("rss_bytes", static_cast<long long>(process_rss_bytes()));
        phase.add_int("rss_peak_bytes", static_cast<long long>(rss_peak));
        phase.add("cuda_mem", fmt(
            "{\"valid\":%s,\"last_used_bytes\":%llu,\"peak_used_bytes\":%llu,"
            "\"mean_used_bytes\":%llu,\"free_bytes\":%llu,\"total_bytes\":%llu}",
            info.valid ? "true" : "false",
            static_cast<unsigned long long>(info.used_bytes),
            static_cast<unsigned long long>(used_peak),
            static_cast<unsigned long long>(used_sum / static_cast<uint64_t>(options.mem_iters)),
            static_cast<unsigned long long>(info.free_bytes),
            static_cast<unsigned long long>(info.total_bytes)));
        phase.add_int("engine_device_memory_bytes", pipeline.engine_device_memory_bytes);
        phase.add_int("aux_streams", pipeline.aux_streams);
        phase.add_int("mem_iters", options.mem_iters);
        add_phase(phase.dump(2));
    }
    phases << "]";

    JsonObject root;
    root.add_string("mode", "mem");
    root.add_string("engine", options.engine_path);
    root.add_string("device", cuda_device_json());
    root.add_string("config", config_json(options, frames.size()));
    root.add_string("phases", phases.str());
    root.add_string("notes",
                    "{\"cuda_mem\":\"cudaMemGetInfo used = total - free: device-wide reservation "
                    "visible to this process; WDDM/driver/other processes also count here, so it "
                    "is NOT the model's own footprint\",\"engine_device_memory_bytes\":\"upper "
                    "bound reported by ICudaEngine::getDeviceMemorySizeV2()\",\"rss\":\"Win32 "
                    "PROCESS_MEMORY_COUNTERS_EX WorkingSetSize\"}");
    if (!options.json_out.empty()) write_text_file(options.json_out, root.dump() + "\n");
    std::cout << root.dump() << std::endl;
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        if (options.mode == "info") return run_info(options);
        if (options.mode == "stages") return run_stages(options);
        if (options.mode == "dll") return run_dll(options);
        if (options.mode == "mem") return run_mem(options);
        fail("unknown --mode: " + options.mode);
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << std::endl;
        return 2;
    }
}
