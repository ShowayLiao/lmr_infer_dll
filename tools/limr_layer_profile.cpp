// limr_layer_profile.cpp - 固定模型分层计时工具（实验用，不是发布物）
//
// 目的：为 H009 模块耗时实验提供
//   1) 无插桩 / 有插桩（IProfiler）两条可复现的逐迭代计时路径；
//   2) 逐层逐迭代耗时原始数据（CSV），供模块归属、P50/P95 与尾延迟分解；
//   3) 同一引擎在 profiler 开关两种模式下的输出张量 dump（输出一致性护栏）。
//
// 与生产 DLL 的关系：本工具直连 TensorRT、不做 H2D/预处理（B1 模型边界），
// 不修改生产引擎/ONNX/DLL；输出对比用于验证「插桩不改变数值」。
//
// 计时口径：
//   - total_ms  = 同一 stream 上 CUDA event(start) -> enqueueV3 -> event(stop) 的 GPU 墙钟，
//                 不含 H2D（8 张输入在计时前已分别驻留 device）。
//   - host_ms   = perf_counter 包住 enqueueV3 + 同步（宿主侧参考值）。
//   - profiler=1 时逐层 reportLayerTime 由 TensorRT 以 CUDA event 打点给出，会扰动调度；
//                 因此本工具的 profiler 模式只用于模块归属/排序与慢迭代分解，
//                 端到端 P50/P95 一律另用 profiler=0 的 B1/B2 基准。
//
// 用法示例：
//   limr_layer_profile.exe --engine <detailed.engine> --input-dir <sample_inputs/workshop_1120> \
//       --warmup 30 --iters 200 --profiler 0 --out-prefix raw/base_g1
#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace nvinfer1;

namespace {

class Logger : public ILogger {
public:
    void log(Severity severity, AsciiChar const* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::fprintf(stderr, "[TRT] %s\n", msg ? msg : "");
        }
    }
};

class LayerProfiler : public IProfiler {
public:
    void reportLayerTime(char const* layerName, float ms) noexcept override {
        records.emplace_back(layerName ? layerName : "", ms);
    }
    void clear() { records.clear(); }
    std::vector<std::pair<std::string, float>> records;
};

struct Args {
    std::string engine;
    std::string inputDir;
    int warmup = 30;
    int iters = 200;
    int profiler = 0;
    std::string outPrefix;
    std::string dumpOutputs;
    int maxDumpInputs = 8;
};

Args parseArgs(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (k == "--engine") a.engine = next("--engine");
        else if (k == "--input-dir") a.inputDir = next("--input-dir");
        else if (k == "--warmup") a.warmup = std::atoi(next("--warmup").c_str());
        else if (k == "--iters") a.iters = std::atoi(next("--iters").c_str());
        else if (k == "--profiler") a.profiler = std::atoi(next("--profiler").c_str());
        else if (k == "--out-prefix") a.outPrefix = next("--out-prefix");
        else if (k == "--dump-outputs") a.dumpOutputs = next("--dump-outputs");
        else if (k == "--max-dump-inputs") a.maxDumpInputs = std::atoi(next("--max-dump-inputs").c_str());
        else {
            std::fprintf(stderr, "unknown arg: %s\n", k.c_str());
            std::exit(2);
        }
    }
    if (a.engine.empty() || a.inputDir.empty() || a.outPrefix.empty()) {
        std::fprintf(stderr, "usage: --engine <path> --input-dir <dir> [--warmup N] [--iters N] "
                             "[--profiler 0|1] --out-prefix <prefix> [--dump-outputs <dir>]\n");
        std::exit(2);
    }
    return a;
}

size_t dtypeSize(DataType t) {
    switch (t) {
        case DataType::kFLOAT: return 4;
        case DataType::kHALF: return 2;
        case DataType::kBF16: return 2;
        case DataType::kINT8: return 1;
        case DataType::kUINT8: return 1;
        case DataType::kFP8: return 1;
        case DataType::kINT32: return 4;
        case DataType::kINT64: return 8;
        case DataType::kBOOL: return 1;
        default: return 0;
    }
}

size_t tensorElems(Dims const& d) {
    size_t n = 1;
    for (int i = 0; i < d.nbDims; ++i) n *= static_cast<size_t>(d.d[i]);
    return n;
}

std::string dimsToString(Dims const& d) {
    std::ostringstream os;
    os << "[";
    for (int i = 0; i < d.nbDims; ++i) os << (i ? "," : "") << d.d[i];
    os << "]";
    return os.str();
}

void checkCuda(cudaError_t rc, const char* what) {
    if (rc != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(rc));
        std::exit(3);
    }
}

std::string devName() {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    return std::string(prop.name) + " (sm_" + std::to_string(prop.major * 10 + prop.minor) + ", " +
           std::to_string(prop.totalGlobalMem / (1024 * 1024)) + " MiB, cc " + std::to_string(prop.major) + "." +
           std::to_string(prop.minor) + ")";
}

}  // namespace

int main(int argc, char** argv) {
    Args a = parseArgs(argc, argv);

    // ---- 引擎加载 ----
    std::ifstream f(a.engine, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot open engine: %s\n", a.engine.c_str());
        return 1;
    }
    std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    Logger logger;
    IRuntime* runtime = createInferRuntime(logger);
    if (!runtime) {
        std::fprintf(stderr, "createInferRuntime failed\n");
        return 1;
    }
    ICudaEngine* engine = runtime->deserializeCudaEngine(blob.data(), blob.size());
    if (!engine) {
        std::fprintf(stderr, "deserializeCudaEngine failed\n");
        return 1;
    }
    IExecutionContext* ctx = engine->createExecutionContext();
    if (!ctx) {
        std::fprintf(stderr, "createExecutionContext failed\n");
        return 1;
    }

    // ---- IO 张量与 device buffer ----
    struct Tensor {
        std::string name;
        bool isInput = false;
        Dims dims{};
        DataType dtype{DataType::kFLOAT};
        size_t bytes = 0;
        void* dev = nullptr;
    };
    std::vector<Tensor> tensors;
    int32_t nIO = engine->getNbIOTensors();
    for (int32_t i = 0; i < nIO; ++i) {
        Tensor t;
        t.name = engine->getIOTensorName(i);
        t.isInput = engine->getTensorIOMode(t.name.c_str()) == TensorIOMode::kINPUT;
        t.dims = engine->getTensorShape(t.name.c_str());
        t.dtype = engine->getTensorDataType(t.name.c_str());
        for (int k = 0; k < t.dims.nbDims; ++k) {
            if (t.dims.d[k] < 0) {
                std::fprintf(stderr, "dynamic dims not supported by this tool: %s %s\n", t.name.c_str(),
                             dimsToString(t.dims).c_str());
                return 1;
            }
        }
        t.bytes = tensorElems(t.dims) * dtypeSize(t.dtype);
        checkCuda(cudaMalloc(&t.dev, t.bytes), "cudaMalloc");
        if (!ctx->setTensorAddress(t.name.c_str(), t.dev)) {
            std::fprintf(stderr, "setTensorAddress failed for %s\n", t.name.c_str());
            return 1;
        }
        std::printf("IO %s %-14s %s %s %zu B\n", t.isInput ? "IN " : "OUT", t.name.c_str(),
                    dimsToString(t.dims).c_str(), t.isInput ? "" : "", t.bytes);
        tensors.push_back(std::move(t));
    }
    Tensor* inputT = nullptr;
    for (auto& t : tensors) {
        if (t.isInput) { inputT = &t; break; }
    }
    if (!inputT) {
        std::fprintf(stderr, "no input tensor\n");
        return 1;
    }

    // ---- 输入样本 ----
    std::vector<fs::path> files;
    for (auto const& e : fs::directory_iterator(a.inputDir)) {
        if (e.is_regular_file() && e.path().extension() == ".f32") files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        std::fprintf(stderr, "no .f32 inputs in %s\n", a.inputDir.c_str());
        return 1;
    }
    if (inputT->bytes % 4 != 0) {
        std::fprintf(stderr, "input tensor is not fp32\n");
        return 1;
    }
    const size_t floatsPerInput = inputT->bytes / 4;
    // 每张输入一份 device buffer；计时窗口内不含 H2D
    std::vector<void*> inputDev(files.size(), nullptr);
    for (size_t s = 0; s < files.size(); ++s) {
        if (fs::file_size(files[s]) != inputT->bytes) {
            std::fprintf(stderr, "input size mismatch: %s (%llu B vs expected %zu B)\n", files[s].string().c_str(),
                         static_cast<unsigned long long>(fs::file_size(files[s])), inputT->bytes);
            return 1;
        }
        checkCuda(cudaMalloc(&inputDev[s], inputT->bytes), "cudaMalloc input");
        std::ifstream in(files[s], std::ios::binary);
        std::vector<float> host(floatsPerInput);
        in.read(reinterpret_cast<char*>(host.data()), static_cast<std::streamsize>(inputT->bytes));
        checkCuda(cudaMemcpy(inputDev[s], host.data(), inputT->bytes, cudaMemcpyHostToDevice), "cudaMemcpy input");
    }

    // ---- profiler / stream / events ----
    LayerProfiler profiler;
    if (a.profiler) ctx->setProfiler(&profiler);
    cudaStream_t stream;
    checkCuda(cudaStreamCreate(&stream), "cudaStreamCreate");
    cudaEvent_t evStart, evStop;
    checkCuda(cudaEventCreate(&evStart), "cudaEventCreate");
    checkCuda(cudaEventCreate(&evStop), "cudaEventCreate");

    size_t freeMem0 = 0, totalMem = 0;
    checkCuda(cudaMemGetInfo(&freeMem0, &totalMem), "cudaMemGetInfo");

    // ---- env / layer meta 输出 ----
    fs::create_directories(fs::path(a.outPrefix).parent_path());
    {
        std::ofstream env(a.outPrefix + "_env.txt");
        env << "engine=" << a.engine << "\n";
        env << "engine_bytes=" << blob.size() << "\n";
        env << "trt_version=" << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR << "." << NV_TENSORRT_PATCH << "."
            << NV_TENSORRT_BUILD << "\n";
        env << "device=" << devName() << "\n";
        env << "engine_device_memory_size_v2=" << engine->getDeviceMemorySizeV2() << "\n";
        env << "profiler=" << a.profiler << "\n";
        env << "warmup=" << a.warmup << "\n";
        env << "iters=" << a.iters << "\n";
        env << "n_inputs=" << files.size() << "\n";
        env << "device_free_before_run=" << freeMem0 << "\n";
        env << "device_total=" << totalMem << "\n";
        env << "cudaRuntime=" << CUDART_VERSION << "\n";
        env << "layer_count=" << engine->getNbLayers() << "\n";
    }
    {
        std::ofstream meta(a.outPrefix + "_layers_meta.csv");
        meta << "layer_index,oneliner\n";
        IEngineInspector* insp = engine->createEngineInspector();
        if (insp) {
            for (int32_t i = 0; i < engine->getNbLayers(); ++i) {
                std::string line = insp->getLayerInformation(i, LayerInformationFormat::kONELINE);
                for (auto& c : line) if (c == '\n' || c == '\r') c = ' ';
                meta << i << ",\"" << line << "\"\n";
            }
            delete insp;
        }
    }

    // ---- 计时：warmup ----
    auto runOnce = [&](size_t sampleIdx, float* outTotalMs, float* outHostMs) {
        ctx->setTensorAddress(inputT->name.c_str(), inputDev[sampleIdx]);
        profiler.clear();
        auto t0 = std::chrono::steady_clock::now();
        checkCuda(cudaEventRecord(evStart, stream), "eventRecord start");
        bool ok = ctx->enqueueV3(stream);
        checkCuda(cudaEventRecord(evStop, stream), "eventRecord stop");
        checkCuda(cudaEventSynchronize(evStop), "eventSynchronize");
        auto t1 = std::chrono::steady_clock::now();
        if (!ok) {
            std::fprintf(stderr, "enqueueV3 failed\n");
            std::exit(4);
        }
        float ms = 0.0f;
        checkCuda(cudaEventElapsedTime(&ms, evStart, evStop), "eventElapsedTime");
        if (outTotalMs) *outTotalMs = ms;
        if (outHostMs) *outHostMs = std::chrono::duration<float, std::milli>(t1 - t0).count();
    };

    for (int i = 0; i < a.warmup; ++i) runOnce(i % files.size(), nullptr, nullptr);

    // ---- 计时：正式采集 ----
    std::ofstream iterCsv(a.outPrefix + "_iter.csv");
    iterCsv << "iter,sample,total_ms,host_ms,sum_layer_ms,n_layers\n";
    std::ofstream layerCsv;
    if (a.profiler) layerCsv.open(a.outPrefix + "_layers.csv"), layerCsv << "iter,seq,layer,ms\n";

    double sumTotal = 0.0;
    for (int i = 0; i < a.iters; ++i) {
        size_t s = static_cast<size_t>(i) % files.size();
        float totalMs = 0.0f, hostMs = 0.0f;
        runOnce(s, &totalMs, &hostMs);
        double sumLayer = 0.0;
        if (a.profiler) {
            for (size_t k = 0; k < profiler.records.size(); ++k) {
                layerCsv << i << "," << k << ",\"" << profiler.records[k].first << "\"," << profiler.records[k].second
                         << "\n";
                sumLayer += profiler.records[k].second;
            }
        }
        iterCsv << i << "," << files[s].filename().string() << "," << totalMs << "," << hostMs << "," << sumLayer
                << "," << profiler.records.size() << "\n";
        sumTotal += totalMs;
    }
    iterCsv.flush();
    if (layerCsv.is_open()) layerCsv.flush();

    // ---- 输出 dump（一致性护栏）：profiler 开关两种模式各 dump 同一批输入 ----
    if (!a.dumpOutputs.empty()) {
        fs::create_directories(a.dumpOutputs);
        int nDump = std::min<int>(a.maxDumpInputs, static_cast<int>(files.size()));
        std::ofstream idx(a.dumpOutputs + "/dump_manifest.csv");
        idx << "sample,input_file,dump_id\n";
        for (int s = 0; s < nDump; ++s) {
            std::string id = files[s].stem().string();
            runOnce(static_cast<size_t>(s), nullptr, nullptr);
            for (auto& t : tensors) {
                if (t.isInput) continue;
                std::vector<char> host(t.bytes);
                checkCuda(cudaMemcpy(host.data(), t.dev, t.bytes, cudaMemcpyDeviceToHost), "cudaMemcpy output");
                std::ofstream out(a.dumpOutputs + "/" + id + "__" + t.name + ".bin", std::ios::binary);
                out.write(host.data(), static_cast<std::streamsize>(t.bytes));
            }
            // 分数/标签的文本快照（便于快速核对）
            std::ofstream txt(a.dumpOutputs + "/" + id + "__score_label.txt");
            for (auto& t : tensors) {
                if (t.isInput || (t.name != "pred_score" && t.name != "pred_label")) continue;
                std::vector<char> host(t.bytes);
                checkCuda(cudaMemcpy(host.data(), t.dev, t.bytes, cudaMemcpyDeviceToHost), "cudaMemcpy score");
                if (t.name == "pred_score") {
                    float v = 0.0f;
                    std::memcpy(&v, host.data(), sizeof(float));
                    txt << "pred_score=" << v << "\n";
                } else {
                    txt << "pred_label=" << static_cast<int>(host[0]) << "\n";
                }
            }
            idx << s << "," << files[s].filename().string() << "," << id << "\n";
        }
    }

    size_t freeMem1 = 0;
    checkCuda(cudaMemGetInfo(&freeMem1, &totalMem), "cudaMemGetInfo");
    std::printf("profiler=%d iters=%d mean_total_ms=%.4f engine_mem=%.1f MiB device_used_delta=%.1f MiB\n", a.profiler,
                a.iters, a.iters > 0 ? sumTotal / a.iters : 0.0, engine->getDeviceMemorySizeV2() / 1048576.0,
                (static_cast<double>(freeMem0) - static_cast<double>(freeMem1)) / 1048576.0);

    // ---- 清理 ----
    cudaEventDestroy(evStart);
    cudaEventDestroy(evStop);
    cudaStreamDestroy(stream);
    for (void* p : inputDev) cudaFree(p);
    for (auto& t : tensors) cudaFree(t.dev);
    delete ctx;
    delete engine;
    delete runtime;
    return 0;
}
