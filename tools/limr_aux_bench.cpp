// limr_aux_bench.cpp - Aux Streams（A0–A3）对照实验的 C++ 测量工具。
//
// 两条测量口径，严格分开，绝不混为一谈：
//
//   --mode dll     从生产 DLL 的导出入口 lmr_infer() 开始到结果可用的端到端延迟。
//                  包含：H2D 拷入 + NPP resize + uint8->float 排布转换 + TRT 前向
//                  + 三路回拷 + 流的必要同步。这是上层调用方真正感知到的响应时间。
//
//   --mode engine  只量 TensorRT 引擎本身：设备内存里已有输入，用 CUDA Events 记时，
//                  不含 H2D/D2H、不含 resize、不含反序列化与首次 CUDA 初始化。
//                  TensorRT 在 enqueueV3() 结尾会让主流等待所有辅助流，所以主流上的
//                  end event 覆盖了主流+辅助流的全部推理工作。
//
//   --mode compare 数值一致性：对同一份输入，把各引擎的 4 路原始输出逐张量比对，
//                  并在同一引擎上重复多次以检查是否偶发 NaN / 漂移。
//
//   --mode dll-compare 上层可见结果的一致性：走 lmr_create/lmr_infer 真实导出接口，
//                  比对 DLL 最终写出的 mask/score/label（mask_mode 0 与 1 各测一遍）。
//
// 统一条件（batch=1、同一 GPU、同一输入、同一测量区间、先热身再计时、每配置多轮）
// 由本工具强制保证；调用参数不做区分，任何一组都不可能单独调优。
#include "limr/lmr_infer.h"

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// 小工具

class BenchLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kERROR) std::cerr << "[TensorRT] " << msg << std::endl;
    }
};

[[noreturn]] void fail(const std::string& msg) {
    std::cerr << "FAIL: " << msg << std::endl;
    std::exit(1);
}

void checkCuda(cudaError_t status, const std::string& what) {
    if (status != cudaSuccess) {
        fail(what + ": " + cudaGetErrorString(status));
    }
}

// cudaMemGetInfo 的“占用量”= 空闲显存的减少量。必须走有符号：空闲显存有可能变多
// （本进程释放、或机器上其它进程同时退出），直接对 size_t 相减会下溢成天文数字。
//
// 约定：返回正值 = 占用了这么多 MiB。注意这不是“峰值显存”，只是两次采样之间的一次
// 差值；它同时包含该进程的 CUDA 上下文基线（Windows/WDDM 上通常数百 MiB），
// 因此只能作量级参考，不能当成引擎本身的显存需求。
double memoryConsumedMiB(size_t freeBefore, size_t freeAfter) {
    return (static_cast<double>(freeBefore) - static_cast<double>(freeAfter)) / 1048576.0;
}

size_t elementSize(nvinfer1::DataType type) {
    switch (type) {
        case nvinfer1::DataType::kFLOAT: return 4;
        case nvinfer1::DataType::kHALF: return 2;
        case nvinfer1::DataType::kBOOL:
        case nvinfer1::DataType::kINT8:
        case nvinfer1::DataType::kUINT8:
        case nvinfer1::DataType::kFP8: return 1;
        case nvinfer1::DataType::kINT32: return 4;
        case nvinfer1::DataType::kINT64: return 8;
        case nvinfer1::DataType::kBF16: return 2;
        default: return 0;
    }
}

std::string dimsToString(const nvinfer1::Dims& dims) {
    std::ostringstream out;
    out << "[";
    for (int i = 0; i < dims.nbDims; ++i) {
        if (i) out << "x";
        out << dims.d[i];
    }
    out << "]";
    return out.str();
}

struct Stats {
    double mean = 0, p50 = 0, p95 = 0, stddev = 0, min = 0, max = 0;
};

Stats summarize(std::vector<double> values) {
    Stats s;
    if (values.empty()) return s;
    std::sort(values.begin(), values.end());
    double sum = 0;
    for (double v : values) sum += v;
    s.mean = sum / values.size();
    s.min = values.front();
    s.max = values.back();
    s.p50 = values[values.size() / 2];
    s.p95 = values[std::min(values.size() - 1, static_cast<size_t>(std::ceil(0.95 * values.size()) - 1))];
    double var = 0;
    for (double v : values) var += (v - s.mean) * (v - s.mean);
    s.stddev = std::sqrt(var / values.size());
    return s;
}

// ---------------------------------------------------------------------------
// 测试输入：确定性合成图（无需外部解码库），也支持 24 位未压缩 BMP。

struct TestImage {
    std::vector<uint8_t> bgr;
    int w = 0, h = 0;
};

// 程序化生成的确定性测试图：低频渐变 + 若干高对比圆斑。
// 目的是让 anomaly_map 出现非平凡内容，且每次运行逐字节一致。
TestImage makeSyntheticImage(int w, int h) {
    TestImage img;
    img.w = w;
    img.h = h;
    img.bgr.resize(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            const uint8_t gx = static_cast<uint8_t>(255.0 * x / std::max(1, w - 1));
            const uint8_t gy = static_cast<uint8_t>(255.0 * y / std::max(1, h - 1));
            img.bgr[i + 0] = gx;
            img.bgr[i + 1] = gy;
            img.bgr[i + 2] = static_cast<uint8_t>((gx + gy) / 2);
        }
    }
    const int radius = std::max(4, w / 32);
    for (int k = 0; k < 12; ++k) {
        const int cx = (w / 13) * (k + 1);
        const int cy = (h / 13) * ((k * 5) % 12 + 1);
        for (int dy = -radius; dy <= radius; ++dy) {
            for (int dx = -radius; dx <= radius; ++dx) {
                const int x = cx + dx, y = cy + dy;
                if (x < 0 || y < 0 || x >= w || y >= h) continue;
                if (dx * dx + dy * dy > radius * radius) continue;
                const size_t i = (static_cast<size_t>(y) * w + x) * 3;
                img.bgr[i + 0] = 250; img.bgr[i + 1] = 20; img.bgr[i + 2] = 20;
            }
        }
    }
    return img;
}

#pragma pack(push, 1)
struct BmpHeader {
    uint16_t type;
    uint32_t size;
    uint16_t reserved1;
    uint16_t reserved2;
    uint32_t offset;
};
struct BmpInfo {
    uint32_t size;
    int32_t width;
    int32_t height;
    uint16_t planes;
    uint16_t bitCount;
    uint32_t compression;
    uint32_t imageSize;
    int32_t xppm;
    int32_t yppm;
    uint32_t colorsUsed;
    uint32_t colorsImportant;
};
#pragma pack(pop)

// 裸 BGR 文件（3 通道交错、无头部），尺寸由外部给出。比 BMP 更适合几千万字节的
// 全分辨率测试帧：省掉自下而上翻转和行填充对齐。
bool loadRawBgr(const std::string& path, int w, int h, TestImage& out) {
    if (w <= 0 || h <= 0) return false;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const size_t expected = static_cast<size_t>(w) * h * 3;
    if (static_cast<size_t>(in.tellg()) != expected) return false;
    in.seekg(0, std::ios::beg);
    out.w = w;
    out.h = h;
    out.bgr.resize(expected);
    in.read(reinterpret_cast<char*>(out.bgr.data()), static_cast<std::streamsize>(expected));
    return static_cast<bool>(in);
}

// 只支持 24 位未压缩 BMP（自下而上或自上而下），够用了。
bool loadBmp(const std::string& path, TestImage& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    BmpHeader header{};
    BmpInfo info{};
    in.read(reinterpret_cast<char*>(&header), sizeof(header));
    in.read(reinterpret_cast<char*>(&info), sizeof(info));
    if (!in || header.type != 0x4D42 || info.bitCount != 24 || info.compression != 0) return false;

    const int w = info.width;
    const int h = std::abs(info.height);
    const bool topDown = info.height < 0;
    const size_t rowStride = ((static_cast<size_t>(w) * 3 + 3) / 4) * 4;
    std::vector<uint8_t> row(rowStride);
    out.w = w;
    out.h = h;
    out.bgr.resize(static_cast<size_t>(w) * h * 3);
    in.seekg(header.offset, std::ios::beg);
    for (int y = 0; y < h; ++y) {
        in.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(rowStride));
        if (!in) return false;
        const int dstRow = topDown ? y : (h - 1 - y);
        std::memcpy(out.bgr.data() + static_cast<size_t>(dstRow) * w * 3, row.data(),
                    static_cast<size_t>(w) * 3);
    }
    return true;
}

// ---------------------------------------------------------------------------
// CSV 输出（追加写；文件为空时补表头）

class CsvWriter {
public:
    CsvWriter(const std::string& path, const std::string& header) : path_(path), header_(header) {}

    void row(const std::vector<std::string>& cells) { rows_.push_back(cells); }

    void flush() {
        if (rows_.empty()) return;
        const bool exists = std::filesystem::exists(path_) && std::filesystem::file_size(path_) > 0;
        std::ofstream out(path_, std::ios::app);
        if (!out) fail("无法写入 CSV: " + path_);
        if (!exists) out << header_ << "\n";
        for (const auto& cells : rows_) {
            for (size_t i = 0; i < cells.size(); ++i) {
                if (i) out << ",";
                out << cells[i];
            }
            out << "\n";
        }
    }

private:
    std::string path_;
    std::string header_;
    std::vector<std::vector<std::string>> rows_;
};

std::string fmt(double v, int precision = 3) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(precision) << v;
    return out.str();
}

// ---------------------------------------------------------------------------
// 一个已加载的 TensorRT 引擎（直连，不经 DLL）

struct RawEngine {
    std::string id;
    std::string path;
    int requested_aux = -1;
    int64_t trt_device_mem_bytes = 0;

    std::unique_ptr<nvinfer1::IRuntime> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
    cudaStream_t stream = nullptr;

    struct Tensor {
        std::string name;
        bool isInput = false;
        nvinfer1::Dims dims{};
        nvinfer1::DataType type = nvinfer1::DataType::kFLOAT;
        size_t bytes = 0;
        void* device = nullptr;
        std::vector<uint8_t> host;  // 输出回读 / 输入源
    };
    std::vector<Tensor> tensors;

    int actual_aux = -1;
    int input_index = -1;
};

void destroyRawEngine(RawEngine& e) {
    if (e.stream) cudaStreamDestroy(e.stream);
    for (auto& t : e.tensors) {
        if (t.device) cudaFree(t.device);
    }
    e.tensors.clear();
}

RawEngine loadRawEngine(const std::string& id, const std::string& path, int requestedAux,
                        BenchLogger& logger) {
    RawEngine e;
    e.id = id;
    e.path = path;
    e.requested_aux = requestedAux;

    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) fail("找不到引擎文件: " + path);
    const std::streampos end = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<char> blob(static_cast<size_t>(end));
    in.read(blob.data(), static_cast<std::streamsize>(blob.size()));
    if (!in) fail("读取引擎失败: " + path);

    e.runtime.reset(nvinfer1::createInferRuntime(logger));
    if (!e.runtime) fail("createInferRuntime 失败");
    e.engine.reset(e.runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!e.engine) fail("引擎反序列化失败: " + path);
    e.context.reset(e.engine->createExecutionContext());
    if (!e.context) fail("createExecutionContext 失败: " + path);

    e.actual_aux = e.engine->getNbAuxStreams();
    e.trt_device_mem_bytes = e.engine->getDeviceMemorySizeV2();

    checkCuda(cudaStreamCreate(&e.stream), "cudaStreamCreate");

    for (int i = 0; i < e.engine->getNbIOTensors(); ++i) {
        const char* name = e.engine->getIOTensorName(i);
        RawEngine::Tensor t;
        t.name = name;
        t.isInput = e.engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
        t.dims = e.engine->getTensorShape(name);
        t.type = e.engine->getTensorDataType(name);

        // 本实验的引擎 Profile 为定值，正常不应出现 -1；出现就说明模型是动态的，
        // 需要外部显式指定形状，这里直接报错而不是猜。
        for (int d = 0; d < t.dims.nbDims; ++d) {
            if (t.dims.d[d] < 0) {
                fail("引擎 " + id + " 的张量 " + name + " 仍是动态形状 " + dimsToString(t.dims) +
                     "；本工具只支持固定 Profile 的引擎");
            }
        }

        size_t volume = 1;
        for (int d = 0; d < t.dims.nbDims; ++d) volume *= static_cast<size_t>(t.dims.d[d]);
        const size_t esize = elementSize(t.type);
        if (esize == 0) fail(std::string("不支持的张量类型: ") + name);
        t.bytes = volume * esize;
        t.host.assign(t.bytes, 0);
        checkCuda(cudaMalloc(&t.device, t.bytes), std::string("cudaMalloc(") + name + ")");
        if (!e.context->setTensorAddress(name, t.device)) {
            fail(std::string("setTensorAddress 失败: ") + name);
        }
        if (t.isInput) e.input_index = static_cast<int>(e.tensors.size());
        e.tensors.push_back(std::move(t));
    }
    return e;
}

// 把输入一次性写进设备（在计时区间之外）。
void primeInput(RawEngine& e, const std::vector<uint8_t>& inputBytes) {
    if (e.input_index < 0) fail("引擎 " + e.id + " 没有输入张量");
    RawEngine::Tensor& in = e.tensors[e.input_index];
    if (inputBytes.size() != in.bytes) {
        fail("输入字节数不匹配: 提供 " + std::to_string(inputBytes.size()) + "，引擎需要 " +
             std::to_string(in.bytes));
    }
    checkCuda(cudaMemcpy(in.device, inputBytes.data(), in.bytes, cudaMemcpyHostToDevice),
              "输入 H2D（预热阶段）");
}

// ---------------------------------------------------------------------------
// 模式 1：纯引擎前向（CUDA Events，含辅助流）

struct EngineBenchResult {
    Stats stats;
    std::vector<Stats> perRound;
};

EngineBenchResult benchEngine(RawEngine& e, int warmup, int iters, int rounds) {
    for (int i = 0; i < warmup; ++i) {
        if (!e.context->enqueueV3(e.stream)) fail("热身 enqueueV3 失败 (" + e.id + ")");
    }
    checkCuda(cudaStreamSynchronize(e.stream), "热身同步");

    cudaEvent_t start = nullptr, stop = nullptr;
    checkCuda(cudaEventCreate(&start), "cudaEventCreate");
    checkCuda(cudaEventCreate(&stop), "cudaEventCreate");

    EngineBenchResult result;
    std::vector<double> all;
    for (int round = 0; round < rounds; ++round) {
        std::vector<double> samples;
        samples.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            checkCuda(cudaEventRecord(start, e.stream), "cudaEventRecord(start)");
            if (!e.context->enqueueV3(e.stream)) fail("enqueueV3 失败 (" + e.id + ")");
            checkCuda(cudaEventRecord(stop, e.stream), "cudaEventRecord(stop)");
            checkCuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
            float ms = 0;
            checkCuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
            samples.push_back(static_cast<double>(ms));
        }
        result.perRound.push_back(summarize(samples));
        all.insert(all.end(), samples.begin(), samples.end());
    }
    result.stats = summarize(all);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return result;
}

// ---------------------------------------------------------------------------
// 模式 1b：CUDA Graph 对照（可选）
//
// 只是把「一次 enqueueV3」换成「一次 graph launch」，其余测量口径与 benchEngine 相同，
// 因此两者的差值就是 graph 省下来的提交/跨流同步开销。
// 在独立工具里做，不改动 DLL 的推理路径。

struct GraphBenchResult {
    bool ok = false;
    std::string error;
    Stats stats;
    std::vector<Stats> perRound;
    int capturedNodes = 0;
};

GraphBenchResult benchEngineGraph(RawEngine& e, int warmup, int iters, int rounds) {
    GraphBenchResult result;

    for (int i = 0; i < warmup; ++i) {
        if (!e.context->enqueueV3(e.stream)) {
            result.error = "热身 enqueueV3 失败";
            return result;
        }
    }
    checkCuda(cudaStreamSynchronize(e.stream), "热身同步");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    cudaError_t status = cudaStreamBeginCapture(e.stream, cudaStreamCaptureModeThreadLocal);
    if (status != cudaSuccess) {
        result.error = std::string("cudaStreamBeginCapture 失败: ") + cudaGetErrorString(status);
        return result;
    }
    if (!e.context->enqueueV3(e.stream)) {
        cudaStreamEndCapture(e.stream, &graph);  // 必须配对结束，否则流停留在捕获态
        result.error = "捕获期间 enqueueV3 失败";
        return result;
    }
    status = cudaStreamEndCapture(e.stream, &graph);
    if (status != cudaSuccess || !graph) {
        result.error = std::string("cudaStreamEndCapture 失败: ") + cudaGetErrorString(status);
        return result;
    }
    status = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if (status != cudaSuccess || !exec) {
        cudaGraphDestroy(graph);
        result.error = std::string("cudaGraphInstantiate 失败: ") + cudaGetErrorString(status);
        return result;
    }

    size_t nodeCount = 0;
    cudaGraphGetNodes(graph, nullptr, &nodeCount);
    result.capturedNodes = static_cast<int>(nodeCount);

    for (int i = 0; i < warmup; ++i) {
        checkCuda(cudaGraphLaunch(exec, e.stream), "graph 热身");
    }
    checkCuda(cudaStreamSynchronize(e.stream), "graph 热身同步");

    cudaEvent_t start = nullptr, stop = nullptr;
    checkCuda(cudaEventCreate(&start), "cudaEventCreate");
    checkCuda(cudaEventCreate(&stop), "cudaEventCreate");

    std::vector<double> all;
    for (int round = 0; round < rounds; ++round) {
        std::vector<double> samples;
        samples.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            checkCuda(cudaEventRecord(start, e.stream), "cudaEventRecord(start)");
            checkCuda(cudaGraphLaunch(exec, e.stream), "cudaGraphLaunch");
            checkCuda(cudaEventRecord(stop, e.stream), "cudaEventRecord(stop)");
            checkCuda(cudaEventSynchronize(stop), "cudaEventSynchronize");
            float ms = 0;
            checkCuda(cudaEventElapsedTime(&ms, start, stop), "cudaEventElapsedTime");
            samples.push_back(static_cast<double>(ms));
        }
        result.perRound.push_back(summarize(samples));
        all.insert(all.end(), samples.begin(), samples.end());
    }
    result.stats = summarize(all);
    result.ok = true;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    return result;
}

// ---------------------------------------------------------------------------
// 模式 2：DLL 端到端

// 直接从引擎文件读出“实际启用的辅助流数量”。DLL 不导出这个值（也不该为了实验去扩
// 对外 ABI），所以基准工具自己用 TensorRT 打开同一个文件读一次——同一个文件、同一个
// 值，与 DLL 日志里那行 getNbAuxStreams 必然一致。
struct EngineProbe {
    int actual_aux = -1;
    int64_t device_mem_bytes = 0;
};

EngineProbe probeEngineFile(const std::string& path, BenchLogger& logger) {
    EngineProbe probe;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) fail("找不到引擎文件: " + path);
    const std::streampos end = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<char> blob(static_cast<size_t>(end));
    in.read(blob.data(), static_cast<std::streamsize>(blob.size()));
    if (!in) fail("读取引擎失败: " + path);

    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    if (!runtime) fail("createInferRuntime 失败");
    std::unique_ptr<nvinfer1::ICudaEngine> engine(
        runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine) fail("引擎反序列化失败: " + path);
    probe.actual_aux = engine->getNbAuxStreams();
    probe.device_mem_bytes = engine->getDeviceMemorySizeV2();
    return probe;
}

int runDllMode(const std::string& dllEnginePath, const std::string& id, int inputW, int inputH,
               int outW, int outH, const TestImage& image, int warmup, int iters, int rounds,
               const std::string& csvPath) {
    const size_t maskBytes = static_cast<size_t>(outW) * outH;
    std::vector<uint8_t> mask(maskBytes);
    float score = 0;
    int label = 0;

    BenchLogger logger;
    const EngineProbe probe = probeEngineFile(dllEnginePath, logger);

    size_t freeBefore = 0, totalBefore = 0;
    checkCuda(cudaMemGetInfo(&freeBefore, &totalBefore), "cudaMemGetInfo(前)");

    LmrContext* ctx = lmr_create(dllEnginePath.c_str(), inputW, inputH, outW, outH, 0.5f);
    if (!ctx) fail("lmr_create 返回 NULL: " + dllEnginePath);

    size_t freeAfterCreate = 0, totalAfterCreate = 0;
    checkCuda(cudaMemGetInfo(&freeAfterCreate, &totalAfterCreate), "cudaMemGetInfo(create 后)");

    for (int i = 0; i < warmup; ++i) {
        if (lmr_infer(ctx, image.bgr.data(), image.w, image.h, mask.data(), &score, &label) != 0) {
            fail("热身 lmr_infer 失败");
        }
    }

    size_t freeAfterWarm = 0, totalAfterWarm = 0;
    checkCuda(cudaMemGetInfo(&freeAfterWarm, &totalAfterWarm), "cudaMemGetInfo(热身完)");

    const double ctxDeltaMiB = memoryConsumedMiB(freeBefore, freeAfterCreate);
    const double warmDeltaMiB = memoryConsumedMiB(freeAfterCreate, freeAfterWarm);

    CsvWriter csv(csvPath,
                  "resolution,id,mode,round,iters,mean_ms,p50_ms,p95_ms,std_ms,min_ms,max_ms,"
                  "actual_aux,engine_device_mem_mib,mem_consumed_create_mib,mem_consumed_warmup_mib,"
                  "image_w,image_h,input_w,input_h");

    std::vector<double> all;
    for (int round = 0; round < rounds; ++round) {
        std::vector<double> samples;
        samples.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            const int rc = lmr_infer(ctx, image.bgr.data(), image.w, image.h, mask.data(), &score, &label);
            const auto t1 = std::chrono::steady_clock::now();
            if (rc != 0) fail("lmr_infer 返回 " + std::to_string(rc));
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const Stats s = summarize(samples);
        all.insert(all.end(), samples.begin(), samples.end());
        csv.row({std::to_string(inputW), id, "dll_e2e", std::to_string(round + 1), std::to_string(iters),
                 fmt(s.mean), fmt(s.p50), fmt(s.p95), fmt(s.stddev), fmt(s.min), fmt(s.max),
                 std::to_string(probe.actual_aux),
                 fmt(probe.device_mem_bytes / 1048576.0, 2),
                 fmt(ctxDeltaMiB, 2), fmt(warmDeltaMiB, 2),
                 std::to_string(image.w), std::to_string(image.h),
                 std::to_string(inputW), std::to_string(inputH)});
        std::cout << "  round " << (round + 1) << ": mean " << fmt(s.mean) << " ms  p50 " << fmt(s.p50)
                  << " ms  p95 " << fmt(s.p95) << " ms" << std::endl;
    }

    const Stats s = summarize(all);
    std::cout << "引擎 " << dllEnginePath << std::endl;
    std::cout << "  实际 aux streams=" << probe.actual_aux
              << ", TRT 声明设备显存 " << fmt(probe.device_mem_bytes / 1048576.0, 2) << " MiB" << std::endl;
    std::cout << "DLL 端到端 (" << (rounds * iters) << " 次): mean " << fmt(s.mean)
              << " ms  p50 " << fmt(s.p50) << " ms  p95 " << fmt(s.p95)
              << " ms  std " << fmt(s.stddev) << " ms" << std::endl;
    std::cout << "显存观测: create 阶段 " << fmt(ctxDeltaMiB, 2)
              << " MiB, 首次推理后新增 " << fmt(warmDeltaMiB, 2) << " MiB" << std::endl;
    std::cout << "最后结果: score=" << score << " label=" << label
              << " mask 非零=" << std::count_if(mask.begin(), mask.end(), [](uint8_t v) { return v != 0; })
              << "/" << maskBytes << std::endl;

    csv.flush();
    lmr_destroy(ctx);
    (void)freeBefore; (void)freeAfterCreate; (void)freeAfterWarm;
    (void)totalBefore; (void)totalAfterCreate; (void)totalAfterWarm;
    return 0;
}

// ---------------------------------------------------------------------------
// 模式 3：数值一致性

struct TensorDiff {
    std::string name;
    bool shapeMatch = false;
    double maxAbs = 0, meanAbs = 0, maxRel = 0;
    size_t mismatchedBytes = 0;
    size_t nonFiniteRef = 0, nonFiniteCmp = 0;
    double refScalar = 0, cmpScalar = 0;
};

// 相对误差用稳定分母：|a-b| / max(|ref|, eps)，避免 ref≈0 时相对误差爆炸成无意义的巨值。
constexpr double kRelEps = 1e-6;

bool sameDims(const nvinfer1::Dims& a, const nvinfer1::Dims& b) {
    if (a.nbDims != b.nbDims) return false;
    for (int i = 0; i < a.nbDims; ++i) {
        if (a.d[i] != b.d[i]) return false;
    }
    return true;
}

TensorDiff diffTensors(const std::string& name, const RawEngine::Tensor& ref,
                       const RawEngine::Tensor& cmp, bool asFloat) {
    TensorDiff d;
    d.name = name;
    d.shapeMatch = ref.bytes == cmp.bytes && sameDims(ref.dims, cmp.dims);
    if (ref.bytes != cmp.bytes) return d;

    if (asFloat) {
        const float* a = reinterpret_cast<const float*>(ref.host.data());
        const float* b = reinterpret_cast<const float*>(cmp.host.data());
        const size_t n = ref.bytes / sizeof(float);
        double sumAbs = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(a[i])) ++d.nonFiniteRef;
            if (!std::isfinite(b[i])) ++d.nonFiniteCmp;
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) continue;
            const double diff = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
            sumAbs += diff;
            d.maxAbs = std::max(d.maxAbs, diff);
            d.maxRel = std::max(d.maxRel, diff / std::max(std::fabs(static_cast<double>(a[i])), kRelEps));
        }
        d.meanAbs = n ? sumAbs / n : 0;
    } else {
        for (size_t i = 0; i < ref.bytes; ++i) {
            if (ref.host[i] != cmp.host[i]) ++d.mismatchedBytes;
        }
    }
    return d;
}

int runCompareMode(const std::vector<std::string>& enginePaths, const std::string& refPath,
                   const std::vector<uint8_t>& inputBytes, int repeats, int resolution,
                   const std::string& csvPath) {
    BenchLogger logger;
    CsvWriter csv(csvPath,
                  "resolution,role,ref_id,cmp_id,tensor,shape_ok,max_abs_err,mean_abs_err,max_rel_err,"
                  "mismatched_bytes,nonfinite_ref,nonfinite_cmp");

    // 先收集所有引擎的文件名作为 id。
    auto idOf = [](const std::string& p) { return std::filesystem::path(p).stem().string(); };

    std::vector<std::string> order;
    order.push_back(refPath);
    for (const auto& p : enginePaths) {
        if (p != refPath) order.push_back(p);
    }

    int stabilityViolations = 0;

    // 参考引擎跑一次，保留输出。
    std::vector<std::map<std::string, RawEngine::Tensor>> snapshots;
    std::vector<int> actualAux;
    std::vector<double> scores;

    for (const auto& path : order) {
        RawEngine e = loadRawEngine(idOf(path), path, -1, logger);
        actualAux.push_back(e.actual_aux);
        primeInput(e, inputBytes);

        // 同一个引擎重复跑 repeats 次：每一次都把输出回读，最后与首轮逐字节比对，
        // 用来发现“跑一次没问题、连跑才偶发 NaN/漂移”的情况。
        std::map<std::string, RawEngine::Tensor> firstRun;
        for (int r = 0; r < repeats; ++r) {
            if (!e.context->enqueueV3(e.stream)) fail("enqueueV3 失败: " + path);
            checkCuda(cudaStreamSynchronize(e.stream), "同步");
            for (auto& t : e.tensors) {
                if (t.isInput) continue;
                checkCuda(cudaMemcpy(t.host.data(), t.device, t.bytes, cudaMemcpyDeviceToHost),
                          "输出 D2H: " + t.name);
            }
            if (r == 0) {
                for (const auto& t : e.tensors) {
                    if (!t.isInput) firstRun[t.name] = t;
                }
            }
        }
        for (const auto& t : e.tensors) {
            if (t.isInput) continue;
            const auto& baseline = firstRun.at(t.name);
            size_t drift = 0;
            for (size_t i = 0; i < t.bytes; ++i) {
                if (t.host[i] != baseline.host[i]) ++drift;
            }
            if (drift != 0) {
                std::cerr << "  [" << idOf(path) << "] " << t.name << " 在 " << repeats
                          << " 次重复推理间出现漂移: " << drift << " 字节不一致" << std::endl;
                ++stabilityViolations;
            }
        }

        std::map<std::string, RawEngine::Tensor> snapshot;
        for (const auto& t : e.tensors) {
            if (!t.isInput) snapshot[t.name] = t;
        }
        snapshots.push_back(std::move(snapshot));
        double sc = 0;
        auto it = snapshots.back().find("pred_score");
        if (it != snapshots.back().end() && it->second.bytes >= sizeof(float)) {
            std::memcpy(&sc, it->second.host.data(), sizeof(float));
        }
        scores.push_back(sc);
        std::cout << "  " << idOf(path) << ": actual aux streams=" << actualAux.back()
                  << ", pred_score=" << fmt(sc, 6) << std::endl;
    }

    const auto& refSnap = snapshots.front();
    const std::string refId = idOf(order.front());

    int violations = 0;
    for (size_t k = 1; k < snapshots.size(); ++k) {
        const std::string cmpId = idOf(order[k]);
        for (const auto& kv : refSnap) {
            auto other = snapshots[k].find(kv.first);
            if (other == snapshots[k].end()) {
                std::cerr << "  张量缺失: " << cmpId << " 无 " << kv.first << std::endl;
                ++violations;
                continue;
            }
            const bool asFloat = kv.second.type == nvinfer1::DataType::kFLOAT;
            const TensorDiff d = diffTensors(kv.first, kv.second, other->second, asFloat);
            csv.row({resolution > 0 ? std::to_string(resolution) : "-",
                     "engine", refId, cmpId, kv.first, d.shapeMatch ? "1" : "0",
                     fmt(d.maxAbs, 6), fmt(d.meanAbs, 6), fmt(d.maxRel, 6),
                     std::to_string(d.mismatchedBytes), std::to_string(d.nonFiniteRef),
                     std::to_string(d.nonFiniteCmp)});
            if (!d.shapeMatch || d.nonFiniteRef || d.nonFiniteCmp) ++violations;
            std::cout << "  " << kv.first << " : " << cmpId << " vs " << refId
                      << "  maxAbs=" << fmt(d.maxAbs, 6)
                      << " maxRel=" << fmt(d.maxRel, 6)
                      << " 非有限值(ref/cmp)=" << d.nonFiniteRef << "/" << d.nonFiniteCmp
                      << " 字节不一致=" << d.mismatchedBytes << std::endl;
        }
    }

    csv.flush();

    if (stabilityViolations) {
        std::cout << "compare: 重复推理稳定性检查发现 " << stabilityViolations << " 处漂移" << std::endl;
    } else {
        std::cout << "compare: 重复推理 " << repeats << " 次输出逐字节一致（无漂移）" << std::endl;
    }
    std::cout << (violations ? "compare: 发现结构性不一致" : "compare: 形状与有限性检查通过")
              << std::endl;
    return (violations || stabilityViolations) ? 1 : 0;
}

// ---------------------------------------------------------------------------
// 模式 4：DLL 最终输出比对
//
// 上一种 compare 比的是引擎原始张量；这里比的是**上层真正拿到的东西**——lmr_infer()
// 写出的 mask / score / label。两者都测，是因为 mask_mode 1 会先把 anomaly_map 按阈值
// 二值化，那一步会把引擎间微小的浮点差异放大成边界像素的翻转，只看原始张量会漏掉。

struct DllOutput {
    std::vector<uint8_t> mask;
    float score = 0;
    int label = 0;
};

DllOutput runDllOnce(const std::string& enginePath, int w, int h, const TestImage& image, int maskMode) {
    DllOutput out;
    out.mask.assign(static_cast<size_t>(w) * h, 0);
    LmrContext* ctx = lmr_create(enginePath.c_str(), w, h, w, h, 0.5f);
    if (!ctx) fail("lmr_create 返回 NULL: " + enginePath);
    lmr_set_mask_mode(ctx, maskMode);
    // 第一次调用会分配 d_bgr 并触发 cuDNN/CUDA 惰性初始化，先热身一次再取结果。
    for (int i = 0; i < 2; ++i) {
        if (lmr_infer(ctx, image.bgr.data(), image.w, image.h, out.mask.data(),
                      &out.score, &out.label) != 0) {
            fail("lmr_infer 失败: " + enginePath);
        }
    }
    lmr_destroy(ctx);
    return out;
}

int runDllCompareMode(const std::vector<std::string>& enginePaths, const std::string& refPath,
                      const TestImage& image, int size, const std::string& csvPath) {
    auto idOf = [](const std::string& p) { return std::filesystem::path(p).stem().string(); };

    std::vector<std::string> order;
    order.push_back(refPath);
    for (const auto& p : enginePaths) {
        if (p != refPath) order.push_back(p);
    }

    CsvWriter csv(csvPath,
                  "resolution,mode_setting,ref_id,cmp_id,mask_mismatch_pixels,mask_total_pixels,"
                  "mask_mismatch_ratio,score_ref,score_cmp,score_abs_diff,label_ref,label_cmp,label_equal");

    int violations = 0;
    for (int maskMode : {0, 1}) {
        std::vector<DllOutput> outputs;
        std::vector<std::string> ids;
        for (const auto& path : order) {
            outputs.push_back(runDllOnce(path, size, size, image, maskMode));
            ids.push_back(idOf(path));
        }

        const DllOutput& ref = outputs.front();
        for (size_t k = 1; k < outputs.size(); ++k) {
            const DllOutput& cmp = outputs[k];
            size_t mismatch = 0;
            for (size_t i = 0; i < ref.mask.size(); ++i) {
                if (ref.mask[i] != cmp.mask[i]) ++mismatch;
            }
            const double ratio = ref.mask.size()
                ? static_cast<double>(mismatch) / ref.mask.size() * 100.0 : 0.0;
            const double scoreDiff = std::fabs(static_cast<double>(ref.score) - cmp.score);
            const bool labelEqual = ref.label == cmp.label;
            if (!labelEqual) ++violations;

            csv.row({std::to_string(size), maskMode == 0 ? "mask_mode=0(pred_mask)" : "mask_mode=1(thr=0.5)",
                     ids.front(), ids[k],
                     std::to_string(mismatch), std::to_string(ref.mask.size()),
                     fmt(ratio, 4), fmt(ref.score, 6), fmt(cmp.score, 6), fmt(scoreDiff, 6),
                     std::to_string(ref.label), std::to_string(cmp.label), labelEqual ? "1" : "0"});

            std::cout << "  mask_mode=" << maskMode << "  " << ids[k] << " vs " << ids.front()
                      << ": mask 不一致 " << mismatch << "/" << ref.mask.size()
                      << " (" << fmt(ratio, 4) << "%), score 差 " << fmt(scoreDiff, 6)
                      << ", label " << ref.label << "/" << cmp.label << std::endl;
        }
    }
    csv.flush();
    std::cout << (violations ? "dll-compare: label 不一致" : "dll-compare: 各组 label 一致")
              << std::endl;
    return violations ? 1 : 0;
}

// ---------------------------------------------------------------------------
// 模式 6：全数据集批处理（走真实 DLL，逐样本落 CSV）
//
// H1-F1 需要的是「整个数据集上 fp32 参考 vs fp16 MinFix」的逐样本结果，而不是
// 单张图的对比。这里与 dll-compare 用完全相同的推理路径（真实 lmr_infer.dll，
// 真实 NPP 缩放 + layoutConvertNorm），区别只有两点：
//
//   1. 每个引擎只创建一次上下文并复用 —— dll-compare 每次调用都 create/destroy，
//      几十张图会把引擎重复加载上百次，光反序列化就是几十分钟。
//   2. 输入来自冻结清单（frozen/dataset_manifest.csv），逐样本记录 split 与
//      图像级标签，便于下游直接算 AUROC/AUPR/F1Max/PB5。
//
// 输入是 prepare_dataset.py 解码出来的裸 BGR，尺寸取自清单的 w/h：两组精度拿到
// 的字节完全相同，差异只可能来自引擎本身。

struct ManifestRow {
    std::string id, rawPath, split;
    std::string rawPathAlt;  // 可选的「第二份输入」：cmp 组读这份，用来做输入敏感性对照
    int w = 0, h = 0, gtLabel = 0;
};

std::vector<ManifestRow> readManifest(const std::string& path) {
    std::ifstream in(path);
    if (!in) fail("找不到清单: " + path);
    std::vector<ManifestRow> rows;
    std::string line;
    bool header = true;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (header) { header = false; continue; }  // id,raw_bgr,w,h,split,gt_label[,raw_bgr_alt]
        std::stringstream ls(line);
        std::vector<std::string> cells;
        std::string c;
        while (std::getline(ls, c, ',')) cells.push_back(c);
        if (cells.size() < 6) continue;
        ManifestRow r;
        r.id = cells[0];
        r.rawPath = cells[1];
        r.w = std::atoi(cells[2].c_str());
        r.h = std::atoi(cells[3].c_str());
        r.split = cells[4];
        r.gtLabel = std::atoi(cells[5].c_str());
        if (cells.size() >= 7) r.rawPathAlt = cells[6];
        rows.push_back(r);
    }
    if (rows.empty()) fail("清单为空: " + path);
    return rows;
}

// threshold 只影响 mask_mode=1（DLL 侧对 anomaly_map 做阈值化）；
// mask_mode=0 取的是图内 pred_mask，其阈值 0.5 写死在 ONNX 里（/post_processor/Greater_1），
// 因此 threshold=0.5 时两档 mask_mode 在数学上等价、结果必然逐行相同 —— 要让 mask_mode
// 成为独立对照轴，必须给一个非 0.5 的 threshold。CSV 里记下 threshold 以免事后无法分辨。
// 逐像素掩膜落盘（PGM P5，二进制、无压缩、零依赖）。
// 只导出 --ids 指定的样本：全量导出一张 672x672 掩膜仅 450 KB，但 3 个引擎 x 107 张
// 就是 145 MB 的中间文件，而可视化只需要少数几张有代表性的样本。
void writeMaskPgm(const std::string& path, const std::vector<uint8_t>& mask, int w, int h) {
    std::ofstream out(path, std::ios::binary);
    if (!out) fail("无法写入掩膜文件: " + path);
    out << "P5\n" << w << " " << h << "\n255\n";
    // 掩膜里的 0/1 直接落盘会是一张全黑图；映射成 0/255 才能在任意看图器里看见。
    std::vector<uint8_t> px(mask.size());
    for (size_t i = 0; i < mask.size(); ++i) px[i] = mask[i] ? 255 : 0;
    out.write(reinterpret_cast<const char*>(px.data()), static_cast<std::streamsize>(px.size()));
}

int runBatchDllMode(const std::vector<std::string>& enginePaths, const std::string& refPath,
                    const std::string& manifestPath, int size, const std::vector<int>& maskModes,
                    const std::string& csvPath, float threshold = 0.5f,
                    const std::string& maskOutDir = std::string(),
                    const std::vector<std::string>& onlyIds = std::vector<std::string>()) {
    auto idOf = [](const std::string& p) { return std::filesystem::path(p).stem().string(); };

    // 不去重：--ref 与 --engines 传同一个引擎是合法用法（同引擎换输入做敏感性对照）。
    // 之前去重会让这种调用一行都不产出，CSV 静默为空 —— 排查成本很高，所以显式保留。
    std::vector<std::string> order;
    order.push_back(refPath);
    for (const auto& p : enginePaths) order.push_back(p);

    std::vector<ManifestRow> rows = readManifest(manifestPath);
    std::cout << "清单 " << manifestPath << " = " << rows.size() << " 个样本" << std::endl;

    std::vector<LmrContext*> ctxs;
    for (const auto& path : order) {
        LmrContext* ctx = lmr_create(path.c_str(), size, size, size, size, threshold);
        if (!ctx) fail("lmr_create 返回 NULL（引擎与声明尺寸不符）: " + path);
        ctxs.push_back(ctx);
        std::cout << "  已加载引擎 " << idOf(path) << std::endl;
    }

    CsvWriter csv(csvPath,
                  "split,gt_label,id,image_w,image_h,size,mask_mode,threshold,ref_id,cmp_id,"
                  "score_ref,score_cmp,score_diff,mask_mismatch,mask_total,mask_mismatch_pct,"
                  "mask_ref_pixels,mask_cmp_pixels,label_ref,label_cmp,label_equal");

    std::vector<uint8_t> mask(static_cast<size_t>(size) * size, 0);
    int violations = 0;
    size_t done = 0;

    for (const ManifestRow& row : rows) {
        TestImage image;
        if (!loadRawBgr(row.rawPath, row.w, row.h, image)) {
            fail("读不出裸 BGR（清单尺寸与实际字节数不符）: " + row.rawPath);
        }
        TestImage imageAlt;
        const bool hasAlt = !row.rawPathAlt.empty();
        if (hasAlt && !loadRawBgr(row.rawPathAlt, row.w, row.h, imageAlt)) {
            fail("读不出第二份输入: " + row.rawPathAlt);
        }

        for (int maskMode : maskModes) {
            std::vector<DllOutput> outputs;
            for (size_t k = 0; k < ctxs.size(); ++k) {
                // 第 0 个（ref）读原始输入；其余组在有第二份输入时读第二份。
                const TestImage& fed = (hasAlt && k > 0) ? imageAlt : image;
                lmr_set_mask_mode(ctxs[k], maskMode);
                DllOutput out;
                out.mask.assign(mask.size(), 0);
                // 首图第一遍含惰性初始化（cuDNN/工作区分配），多跑一遍再取结果；
                // 之后的样本只跑一遍，避免把 59 张图都算两遍。
                const int passes = (done == 0 && maskMode == maskModes.front()) ? 2 : 1;
                for (int p = 0; p < passes; ++p) {
                    if (lmr_infer(ctxs[k], fed.bgr.data(), fed.w, fed.h, out.mask.data(),
                                  &out.score, &out.label) != 0) {
                        fail("lmr_infer 失败: " + order[k]);
                    }
                }
                outputs.push_back(std::move(out));
            }

            // 可视化用的逐像素导出（可选）。掩膜必须在 DLL 侧拿到 —— 那才是生产实际输出的
            // 位图，而不是事后用 anomaly_map 重新阈值化的近似。
            if (!maskOutDir.empty()) {
                bool wanted = onlyIds.empty();
                for (const std::string& id : onlyIds) if (id == row.id) { wanted = true; break; }
                if (wanted) {
                    std::filesystem::create_directories(maskOutDir);
                    for (size_t k = 0; k < outputs.size(); ++k) {
                        // ref 与 cmp 用同一个引擎时文件名会撞，加 k 前缀区分
                        const std::string arm = (k == 0) ? "ref" : idOf(order[k]);
                        writeMaskPgm(maskOutDir + "/" + row.id + "__m" + std::to_string(maskMode) +
                                     "__k" + std::to_string(k) + "__" + arm + ".pgm",
                                     outputs[k].mask, size, size);
                    }
                }
            }

            const DllOutput& ref = outputs.front();
            size_t refPixels = 0;
            for (uint8_t v : ref.mask) if (v) ++refPixels;

            for (size_t k = 1; k < outputs.size(); ++k) {
                const DllOutput& cmp = outputs[k];
                size_t mismatch = 0, cmpPixels = 0;
                for (size_t i = 0; i < ref.mask.size(); ++i) {
                    if (ref.mask[i] != cmp.mask[i]) ++mismatch;
                    if (cmp.mask[i]) ++cmpPixels;
                }
                const double ratio = ref.mask.size()
                    ? static_cast<double>(mismatch) / ref.mask.size() * 100.0 : 0.0;
                const double scoreDiff = std::fabs(static_cast<double>(ref.score) - cmp.score);
                const bool labelEqual = ref.label == cmp.label;
                if (!labelEqual) ++violations;

                csv.row({row.split, std::to_string(row.gtLabel), row.id,
                         std::to_string(row.w), std::to_string(row.h), std::to_string(size),
                         std::to_string(maskMode), fmt(threshold, 4), idOf(order.front()),
                         idOf(order[k]) + (hasAlt ? "__altinput" : ""),
                         fmt(ref.score, 6), fmt(cmp.score, 6), fmt(scoreDiff, 6),
                         std::to_string(mismatch), std::to_string(ref.mask.size()), fmt(ratio, 4),
                         std::to_string(refPixels), std::to_string(cmpPixels),
                         std::to_string(ref.label), std::to_string(cmp.label),
                         labelEqual ? "1" : "0"});
            }
        }

        if (++done % 10 == 0 || done == rows.size()) {
            std::cout << "  已完成 " << done << "/" << rows.size() << " 个样本" << std::endl;
        }
    }

    csv.flush();
    for (LmrContext* c : ctxs) lmr_destroy(c);

    std::cout << "batch-dll: " << rows.size() << " 个样本 × " << maskModes.size()
              << " 个 mask_mode (threshold=" << fmt(threshold, 4) << ")，label 不一致 "
              << violations << " 次" << std::endl;
    if (threshold == 0.5f) {
        std::cout << "  [提示] threshold=0.5 时 mask_mode 0 与 1 等价（图内 pred_mask 就是 "
                     "anomaly_map > 0.5），两档结果必然逐行相同；要单独考察阈值敏感性请用 "
                     "--threshold <非0.5> 配合 --mask-modes 1。" << std::endl;
    }
    return violations ? 1 : 0;
}

// ---------------------------------------------------------------------------
// 模式 5：把各引擎的原始输出张量导出成裸文件
//
// 精度审计需要的东西（Mask IoU、阈值附近翻转、分数排序变化）都不是单值统计量，
// 必须在 Python 里对完整张量做运算。这里只负责如实导出，不做任何加工。

// Windows 路径里的反斜杠必须转义，否则生成的 manifest 不是合法 JSON
// （实测会让 json.loads 报 Invalid \escape）。
std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\' || c == '"') out += '\\';
        out += c;
    }
    return out;
}

int runDumpTensorsMode(const std::vector<std::string>& enginePaths,
                       const std::vector<std::string>& ids,
                       const std::vector<uint8_t>& inputBytes,
                       int resolution, const std::string& outDir) {
    BenchLogger logger;
    std::filesystem::create_directories(outDir);
    // 追加模式：多次调用（例如先导 fp32 基准、后导 fp16 变体）落在同一个目录时，
    // 默认的截断模式会把先前引擎的清单行悄悄删掉，分析脚本随后报"参考 id 不在 dump 里"。
    // 追加写入保证同一目录里的对照关系不会因为调用顺序而丢失。
    std::ofstream manifest(std::filesystem::path(outDir) / "manifest.jsonl",
                           std::ios::app);
    if (!manifest) fail("无法写入 manifest: " + outDir);

    for (size_t ei = 0; ei < enginePaths.size(); ++ei) {
        const std::string& path = enginePaths[ei];
        // 用调用方给的可读 id（如 fp32_prod / fp16_full），而不是引擎文件名——
        // 文件名带缓存哈希，分析脚本没法稳定识别。
        const std::string id = ei < ids.size() ? ids[ei]
                                               : std::filesystem::path(path).stem().string();
        RawEngine e = loadRawEngine(id, path, -1, logger);
        primeInput(e, inputBytes);
        if (!e.context->enqueueV3(e.stream)) fail("enqueueV3 失败: " + path);
        checkCuda(cudaStreamSynchronize(e.stream), "同步");

        for (auto& t : e.tensors) {
            if (t.isInput) continue;
            checkCuda(cudaMemcpy(t.host.data(), t.device, t.bytes, cudaMemcpyDeviceToHost),
                      "输出 D2H: " + t.name);
            // 诊断引擎的张量名是 ONNX 全路径（含 '/'），直接落盘会因为目录不存在
            // 而 "无法写入张量文件"。统一把路径分隔符与其它非法字符换成 '_'，
            // manifest 里保留原始名字，反查不受影响。
            std::string safeName = t.name;
            for (char& c : safeName) {
                const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                                (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_';
                if (!ok) c = '_';
            }
            std::ostringstream fn;
            fn << id << "__" << safeName << ".bin";
            std::ofstream out(std::filesystem::path(outDir) / fn.str(), std::ios::binary);
            if (!out) fail("无法写入张量文件: " + fn.str());
            out.write(reinterpret_cast<const char*>(t.host.data()),
                      static_cast<std::streamsize>(t.bytes));
            manifest << "{\"id\":\"" << jsonEscape(id) << "\",\"engine\":\""
                     << jsonEscape(path)
                     << "\",\"tensor\":\"" << jsonEscape(t.name) << "\",\"file\":\""
                     << jsonEscape(fn.str())
                     << "\",\"bytes\":" << t.bytes << ",\"shape\":\""
                     << jsonEscape(dimsToString(t.dims)) << "\",\"dtype\":\""
                     // kHALF 也要认出来：诊断引擎会把 fp16 中间张量声明成图输出，
                     // 落到 "other" 的话下游分析脚本会整行跳过（等于没 dump）。
                     << (t.type == nvinfer1::DataType::kFLOAT ? "float32"
                         : t.type == nvinfer1::DataType::kBOOL ? "bool8"
                         : t.type == nvinfer1::DataType::kHALF ? "float16" : "other")
                     << "\",\"resolution\":" << resolution
                     << ",\"actual_aux\":" << e.actual_aux << "}\n";
        }
        std::cout << "  已导出 " << id << " 的输出张量" << std::endl;
        destroyRawEngine(e);
    }
    std::cout << "导出完成 -> " << outDir << std::endl;
    return 0;
}

void printUsage() {
    std::cout <<
        "limr_aux_bench - Aux Streams 对照测量工具\n"
        "\n"
        "  --mode engine   --engine <e.engine> --input-bytes <raw> --size <N> [--max-aux <N>] [--id <A0>]\n"
        "  --mode engine-graph  同上，额外做一次 CUDA Graph 对照（同一引擎、同一口径）\n"
        "  --mode dll      --engine <e.engine> --input-bytes <raw> --image <bmp|-> --image-size <WxH>\n"
        "                  --size <N>\n"
        "  --mode compare  --engines <a.engine,b.engine,...> --ref <a0.engine> --input-bytes <raw>\n"
        "                  [--repeats <N>]\n"
        "  --mode dll-compare  --engines <...> --ref <a0.engine> --image <bmp|raw> ^\n"
        "                      --image-size <WxH> --size <N>   （比对 DLL 最终 mask/score/label）\n"
        "  --mode batch-dll  --engines <...> --ref <a0.engine> --manifest <manifest.csv> ^\n"
        "                    --size <N> [--mask-modes 0,1] [--threshold 0.5] --csv <out.csv>\n"
        "                    [--mask-out <dir> --ids <id1,id2>]  （导出指定样本的逐像素掩膜 PGM）\n"
        "                    （全数据集跑真实 DLL，逐样本落 CSV；清单由\n"
        "                      reports/trt_fp16_minfix_validation/tools/prepare_dataset.py 生成）\n"
        "\n"
        "  公共：--iters <N> --warmup <N> --rounds <N> --csv <path>\n"
        "  --input-bytes 原始 float32 NCHW 输入（RGB 顺序、已归一化到网络输入值域），\n"
        "                由 tools/gen_aux_input.py 生成一次，所有对照组共用同一份。\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string mode, enginePath, enginesCsv, refPath, inputPath, imagePath, csvPath, id = "A?",
                imageSize, outDir, idsCsv, manifestPath, maskModesCsv = "0,1", maskOutDir;
    int size = 0, maxAux = -1, iters = 300, warmup = 100, rounds = 3, repeats = 5;
    float batchThreshold = 0.5f;   // 仅 batch-dll 的 mask_mode=1 用；默认 0.5 与既有行为一致

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "缺少 " << what << " 的参数值" << std::endl;
                std::exit(2);
            }
            return argv[++i];
        };
        if (arg == "--mode")            mode = next("--mode");
        else if (arg == "--engine")     enginePath = next("--engine");
        else if (arg == "--engines")    enginesCsv = next("--engines");
        else if (arg == "--ref")        refPath = next("--ref");
        else if (arg == "--input-bytes") inputPath = next("--input-bytes");
        else if (arg == "--image")      imagePath = next("--image");
        else if (arg == "--image-size") imageSize = next("--image-size");
        else if (arg == "--size")       size = std::atoi(next("--size").c_str());
        else if (arg == "--max-aux")    maxAux = std::atoi(next("--max-aux").c_str());
        else if (arg == "--id")         id = next("--id");
        else if (arg == "--iters")      iters = std::atoi(next("--iters").c_str());
        else if (arg == "--warmup")     warmup = std::atoi(next("--warmup").c_str());
        else if (arg == "--rounds")     rounds = std::atoi(next("--rounds").c_str());
        else if (arg == "--repeats")    repeats = std::atoi(next("--repeats").c_str());
        else if (arg == "--csv")        csvPath = next("--csv");
        else if (arg == "--out-dir")    outDir = next("--out-dir");
        else if (arg == "--ids")        idsCsv = next("--ids");
        else if (arg == "--manifest")   manifestPath = next("--manifest");
        else if (arg == "--mask-modes") maskModesCsv = next("--mask-modes");
        else if (arg == "--threshold")  batchThreshold = static_cast<float>(std::atof(next("--threshold").c_str()));
        else if (arg == "--mask-out")   maskOutDir = next("--mask-out");
        else if (arg == "-h" || arg == "--help") { printUsage(); return 0; }
        else { std::cerr << "未知参数: " << arg << std::endl; printUsage(); return 2; }
    }

    if (mode == "compare" || mode == "dump-tensors") {
        if (enginesCsv.empty() || inputPath.empty()) {
            printUsage();
            return 2;
        }
        std::vector<std::string> paths;
        std::stringstream ss(enginesCsv);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) paths.push_back(item);
        }
        std::ifstream in(inputPath, std::ios::binary | std::ios::ate);
        if (!in) fail("找不到输入文件: " + inputPath);
        const std::streampos n = in.tellg();
        in.seekg(0, std::ios::beg);
        std::vector<uint8_t> bytes(static_cast<size_t>(n));
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!in) fail("读取输入失败: " + inputPath);
        std::cout << "输入 " << inputPath << " = " << bytes.size() << " 字节" << std::endl;
        if (mode == "dump-tensors") {
            if (outDir.empty()) { printUsage(); return 2; }
            std::vector<std::string> ids;
            std::stringstream ist(idsCsv);
            std::string one_id;
            while (std::getline(ist, one_id, ',')) { if (!one_id.empty()) ids.push_back(one_id); }
            return runDumpTensorsMode(paths, ids, bytes, size, outDir);
        }
        if (refPath.empty()) { printUsage(); return 2; }
        return runCompareMode(paths, refPath, bytes, repeats, size,
                              csvPath.empty() ? "correctness.csv" : csvPath);
    }

    // dll-compare / batch-dll 用 --engines 列表，不需要单个 --engine
    if (enginePath.empty() && mode != "dll-compare" && mode != "batch-dll") {
        printUsage();
        return 2;
    }

    if (mode == "batch-dll") {
        if (enginesCsv.empty() || refPath.empty() || manifestPath.empty() || size <= 0) {
            printUsage();
            return 2;
        }
        std::vector<std::string> paths;
        std::stringstream es(enginesCsv);
        std::string one;
        while (std::getline(es, one, ',')) {
            if (!one.empty()) paths.push_back(one);
        }
        std::vector<int> maskModes;
        std::stringstream ms(maskModesCsv);
        std::string m;
        while (std::getline(ms, m, ',')) {
            if (!m.empty()) maskModes.push_back(std::atoi(m.c_str()));
        }
        if (maskModes.empty()) maskModes = {0, 1};
        std::vector<std::string> onlyIds;
        {
            std::stringstream is(idsCsv);
            std::string one;
            while (std::getline(is, one, ',')) if (!one.empty()) onlyIds.push_back(one);
        }
        return runBatchDllMode(paths, refPath, manifestPath, size, maskModes,
                               csvPath.empty() ? "batch_dll.csv" : csvPath, batchThreshold,
                               maskOutDir, onlyIds);
    }

    if (mode == "engine" || mode == "engine-graph") {
        if (inputPath.empty() || size <= 0) { printUsage(); return 2; }
        std::ifstream in(inputPath, std::ios::binary | std::ios::ate);
        if (!in) fail("找不到输入文件: " + inputPath);
        const std::streampos n = in.tellg();
        in.seekg(0, std::ios::beg);
        std::vector<uint8_t> bytes(static_cast<size_t>(n));
        in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!in) fail("读取输入失败: " + inputPath);

        BenchLogger logger;
        size_t freeBefore = 0, totalBefore = 0;
        checkCuda(cudaMemGetInfo(&freeBefore, &totalBefore), "cudaMemGetInfo(前)");

        RawEngine e = loadRawEngine(id, enginePath, maxAux, logger);
        size_t freeAfter = 0, totalAfter = 0;
        checkCuda(cudaMemGetInfo(&freeAfter, &totalAfter), "cudaMemGetInfo(后)");

        primeInput(e, bytes);
        const EngineBenchResult r = benchEngine(e, warmup, iters, rounds);

        std::cout << "引擎 " << e.path << std::endl;
        std::cout << "  请求 maxAuxStreams=" << e.requested_aux
                  << ", 实际 aux streams=" << e.actual_aux << std::endl;
        std::cout << "  TRT 声明设备显存需求: " << fmt(e.trt_device_mem_bytes / 1048576.0, 2) << " MiB"
                  << std::endl;
        std::cout << "  观测到的显存差(反序列化+缓冲): "
                  << fmt(memoryConsumedMiB(freeBefore, freeAfter), 2) << " MiB" << std::endl;
        std::cout << "  纯引擎前向 (" << (iters * rounds) << " 次): mean " << fmt(r.stats.mean)
                  << " ms  p50 " << fmt(r.stats.p50) << " ms  p95 " << fmt(r.stats.p95)
                  << " ms  std " << fmt(r.stats.stddev) << " ms" << std::endl;
        for (size_t i = 0; i < r.perRound.size(); ++i) {
            std::cout << "    round " << (i + 1) << ": mean " << fmt(r.perRound[i].mean)
                      << "  p50 " << fmt(r.perRound[i].p50) << "  p95 " << fmt(r.perRound[i].p95)
                      << "  std " << fmt(r.perRound[i].stddev) << std::endl;
        }

        // 可选：CUDA Graph 对照（同一引擎、同一测量口径，只换提交方式）
        GraphBenchResult gr;
        if (mode == "engine-graph") {
            std::cout << "  ---- CUDA Graph 对照 ----" << std::endl;
            gr = benchEngineGraph(e, warmup, iters, rounds);
            if (!gr.ok) {
                std::cout << "  CUDA Graph 不可用: " << gr.error << std::endl;
            } else {
                std::cout << "  捕获节点数 " << gr.capturedNodes << "; graph launch ("
                          << (iters * rounds) << " 次): mean " << fmt(gr.stats.mean)
                          << " ms  p50 " << fmt(gr.stats.p50) << " ms  p95 " << fmt(gr.stats.p95)
                          << " ms  std " << fmt(gr.stats.stddev) << " ms" << std::endl;
                std::cout << "  相对普通 enqueueV3 的变化: "
                          << fmt((r.stats.p50 / gr.stats.p50 - 1.0) * 100.0, 2) << " %" << std::endl;
            }
        }

        if (!csvPath.empty()) {
            CsvWriter csv(csvPath,
                          "resolution,id,mode,round,iters,mean_ms,p50_ms,p95_ms,std_ms,min_ms,max_ms,"
                          "actual_aux,engine_device_mem_mib,mem_consumed_create_mib,mem_consumed_warmup_mib,image_w,image_h,input_w,input_h");
            for (size_t i = 0; i < r.perRound.size(); ++i) {
                const Stats& s = r.perRound[i];
                csv.row({std::to_string(size), id, "engine_gpu", std::to_string(i + 1), std::to_string(iters),
                         fmt(s.mean), fmt(s.p50), fmt(s.p95), fmt(s.stddev), fmt(s.min), fmt(s.max),
                         std::to_string(e.actual_aux),
                         fmt(e.trt_device_mem_bytes / 1048576.0, 2),
                         fmt(memoryConsumedMiB(freeBefore, freeAfter), 2),
                         "-", "-", "-", "-", "-"});
            }
            if (gr.ok) {
                for (size_t i = 0; i < gr.perRound.size(); ++i) {
                    const Stats& s = gr.perRound[i];
                    csv.row({std::to_string(size), id, "engine_graph", std::to_string(i + 1),
                             std::to_string(iters),
                             fmt(s.mean), fmt(s.p50), fmt(s.p95), fmt(s.stddev), fmt(s.min), fmt(s.max),
                             std::to_string(e.actual_aux),
                             fmt(e.trt_device_mem_bytes / 1048576.0, 2),
                             fmt(memoryConsumedMiB(freeBefore, freeAfter), 2),
                             "-", "-", "-", "-", "-"});
                }
            }
            csv.flush();
        }

        destroyRawEngine(e);
        return 0;
    }

    if (mode == "dll" || mode == "dll-compare") {
        if (size <= 0) { printUsage(); return 2; }

        // 形如 3024x3024；解析不出来就退化成模型输入尺寸本身。
        int iw = size, ih = size;
        const size_t sep = imageSize.find('x');
        if (sep != std::string::npos) {
            const int parsedW = std::atoi(imageSize.substr(0, sep).c_str());
            const int parsedH = std::atoi(imageSize.substr(sep + 1).c_str());
            if (parsedW > 0 && parsedH > 0) {
                iw = parsedW;
                ih = parsedH;
            }
        }

        TestImage image;
        if (imagePath.empty() || imagePath == "-") {
            image = makeSyntheticImage(iw, ih);
            std::cout << "测试图: 程序化合成 " << image.w << "x" << image.h << std::endl;
        } else if (loadRawBgr(imagePath, iw, ih, image)) {
            std::cout << "测试图: 裸 BGR " << imagePath << " " << image.w << "x" << image.h << std::endl;
        } else if (loadBmp(imagePath, image)) {
            std::cout << "测试图: BMP " << imagePath << " " << image.w << "x" << image.h << std::endl;
        } else {
            fail("无法读取测试图（支持 24 位未压缩 BMP，或按 --image-size 指定的裸 BGR）: " + imagePath);
        }

        if (mode == "dll") {
            return runDllMode(enginePath, id, size, size, size, size, image, warmup, iters, rounds,
                              csvPath.empty() ? "benchmark.csv" : csvPath);
        }

        if (enginesCsv.empty() || refPath.empty()) { printUsage(); return 2; }
        std::vector<std::string> paths;
        std::stringstream es(enginesCsv);
        std::string one;
        while (std::getline(es, one, ',')) {
            if (!one.empty()) paths.push_back(one);
        }
        return runDllCompareMode(paths, refPath, image, size,
                                 csvPath.empty() ? "dll_correctness.csv" : csvPath);
    }

    printUsage();
    return 2;
}
