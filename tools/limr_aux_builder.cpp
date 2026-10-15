// limr_aux_builder.cpp - 离线生成 A0–A3 四组 Aux Streams 对照引擎。
//
// 为什么单独做一个工具，而不是让 lmr_infer.dll 去建引擎：
//   IBuilderConfig::setMaxAuxStreams() 是 **构建期** 配置，一旦序列化进 .engine，
//   运行时无法再改（ICudaEngine 只提供只读的 getNbAuxStreams()）。而生产 DLL 的
//   运行时职责就是反序列化 + 推理，把 builder 的开关塞进 DLL 只会扩大生产代码面。
//   所以这里做成独立 EXE，复用 TrtEngine::buildEngineFile()——它和 DLL 运行时
//   路径 load() 内部调用的是同一段构建代码，A0–A3 之间不可能出现精度/Profile 漂移。
//
// 绝不覆盖生产引擎：输出名固定为 <prefix>_aux<N>.engine，只写在 --out-dir 下。
//
// 用法：
//   limr_aux_builder.exe --onnx <onnx> --size 672 --out-dir <dir> --prefix limr_print_672
//   limr_aux_builder.exe --onnx <onnx> --size 1120 --out-dir <dir> --streams 0,1
//   limr_aux_builder.exe --inspect <some.engine>        # 只读，打印引擎运行时事实
#include "engine/TrtEngine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#endif

namespace {

std::string escapeJson(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (char c : in) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

std::string json(const std::string& s) { return "\"" + escapeJson(s) + "\""; }

// SHA256(文件内容)。用 Windows CNG，避免把一个自研哈希实现留在构建链路里。
// 非 Windows 平台返回 "unavailable"（本工具的目标环境就是 Windows）。
std::string sha256OfFile(const std::string& path) {
#ifdef _WIN32
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    std::string result = "unavailable";

    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0) return result;

    DWORD objectSize = 0, cb = 0;
    if (BCryptGetProperty(alg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&objectSize),
                          sizeof(objectSize), &cb, 0) != 0 ||
        BCryptCreateHash(alg, &hash, nullptr, 0, nullptr, 0, 0) != 0) {
        BCryptCloseAlgorithmProvider(alg, 0);
        return result;
    }

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        BCryptDestroyHash(hash);
        BCryptCloseAlgorithmProvider(alg, 0);
        return result;
    }

    std::vector<unsigned char> block(64 * 1024);
    while (in) {
        in.read(reinterpret_cast<char*>(block.data()), static_cast<std::streamsize>(block.size()));
        const std::streamsize got = in.gcount();
        if (got > 0 && BCryptHashData(hash, block.data(), static_cast<ULONG>(got), 0) != 0) {
            BCryptDestroyHash(hash);
            BCryptCloseAlgorithmProvider(alg, 0);
            return result;
        }
    }

    unsigned char digest[32] = {};
    if (BCryptFinishHash(hash, digest, sizeof(digest), 0) == 0) {
        std::ostringstream hex;
        hex << std::hex << std::setfill('0');
        for (unsigned char b : digest) hex << std::setw(2) << static_cast<unsigned>(b);
        result = hex.str();
    }

    BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(alg, 0);
    return result;
#else
    (void)path;
    return "unavailable";
#endif
}

std::string gpuDescription() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return "unknown";
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return "unknown";
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s (sm_%d%d, %d MiB, %d.%d driver API)",
                  prop.name, prop.major, prop.minor,
                  static_cast<int>(prop.totalGlobalMem / 1048576),
                  prop.major, prop.minor);
    return buf;
}

int cudaRuntimeVersion() {
    int v = 0;
    cudaRuntimeGetVersion(&v);
    return v;
}

int cudaDriverVersion() {
    int v = 0;
    cudaDriverGetVersion(&v);
    return v;
}

void printUsage() {
    std::cout <<
        "limr_aux_builder - 生成 A0-A3 Aux Streams 对照引擎\n"
        "\n"
        "  limr_aux_builder --onnx <onnx> --size <N> [--out-dir <dir>] [--prefix <name>]\n"
        "                   [--streams -1,0,1,2,3] [--fp16|--fp32]\n"
        "  limr_aux_builder --inspect <engine.engine>\n"
        "\n"
        "  --size      正方形输入边长（与 ONNX 的 Profile 一致），如 672 或 1120\n"
        "  --streams   IBuilderConfig::setMaxAuxStreams 的取值列表，默认 -1,0,1,2,3\n"
        "              -1 = 不设置该字段（TensorRT 默认启发式，即现有生产引擎的构建方式）\n"
        "  --out-dir   引擎与元数据 JSON 的输出目录，默认 ./aux_engines\n"
        "  --prefix    输出文件名前缀，默认 <onnx-stem>_<size>\n";
}

// 取值 -1 表示“不设置 setMaxAuxStreams”，即让 TensorRT 用它自带的启发式——
// 这正是现有生产引擎的构建方式，作为 P 组与 A0–A3 并列，用来验证 A2 是否等价于生产。
bool parseStreams(const std::string& text, std::vector<int>& out) {
    out.clear();
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        char* endPtr = nullptr;
        const long value = std::strtol(item.c_str(), &endPtr, 10);
        if (!endPtr || *endPtr != '\0' || value < -1 || value > 32) {
            std::cerr << "无效的 --streams 取值: " << item << "（允许 -1 或 0..32）" << std::endl;
            return false;
        }
        out.push_back(static_cast<int>(value));
    }
    std::sort(out.begin(), out.end());
    return !out.empty();
}

// A0..A3 是“上限 N 条辅助流”，P 是“TensorRT 默认启发式”。
std::string groupId(int maxAuxStreams) {
    return maxAuxStreams < 0 ? "P" : ("A" + std::to_string(maxAuxStreams));
}

std::string groupSuffix(int maxAuxStreams) {
    return maxAuxStreams < 0 ? "_default" : ("_aux" + std::to_string(maxAuxStreams));
}

// 20261015 精度审计：kDETAILED 的引擎只多一份诊断元数据，算子/精度/调度都不变，
// 但文件名必须区分开，免得和性能基线引擎混用。
trt::TrtEngine::ProfilingVerbosity parseProfilingVerbosity(const std::string& text) {
    if (text == "detailed") return trt::TrtEngine::ProfilingVerbosity::Detailed;
    if (text == "layer" || text == "layer-names-only") {
        return trt::TrtEngine::ProfilingVerbosity::LayerNamesOnly;
    }
    return trt::TrtEngine::ProfilingVerbosity::Unset;
}

std::string profilingSuffix(trt::TrtEngine::ProfilingVerbosity v) {
    switch (v) {
        case trt::TrtEngine::ProfilingVerbosity::Detailed: return "_detailed";
        case trt::TrtEngine::ProfilingVerbosity::LayerNamesOnly: return "_layernames";
        default: return "";
    }
}

} // namespace

int main(int argc, char** argv) {
    // 默认建 -1(生产默认启发式) 与 0..3（A0–A3）。P 组是本次实验的参照锚点：
    // 它证明“A2 ≈ 现有生产引擎”，从而让 A0–A3 的结论能直接回答生产问题。
    std::string onnxPath, outDir = "aux_engines", prefix, streamsText = "-1,0,1,2,3", inspectPath;
    std::string verbosityText = "none";
    int size = 0;
    bool fp16 = true;

    // 允许 --key=value 与 --key value 两种写法：前者在 cmd/脚本里更省心
    // （负数值如 --streams=-1,0,1 不会被误当成选项），这里统一成后者。
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(argc));
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a.size() > 3 && a.rfind("--", 0) == 0) {
            const size_t eq = a.find('=');
            if (eq != std::string::npos) {
                args.push_back(a.substr(0, eq));
                args.push_back(a.substr(eq + 1));
                continue;
            }
        }
        args.push_back(a);
    }

    for (size_t i = 0; i < args.size(); ++i) {
        const std::string arg = args[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= args.size()) {
                std::cerr << "缺少 " << what << " 的参数值" << std::endl;
                std::exit(2);
            }
            return args[++i];
        };
        if (arg == "--onnx")             onnxPath = next("--onnx");
        else if (arg == "--size")        size = std::atoi(next("--size").c_str());
        else if (arg == "--out-dir")     outDir = next("--out-dir");
        else if (arg == "--prefix")      prefix = next("--prefix");
        else if (arg == "--streams")     streamsText = next("--streams");
        else if (arg == "--inspect")     inspectPath = next("--inspect");
        else if (arg == "--profiling-verbosity") verbosityText = next("--profiling-verbosity");
        else if (arg == "--fp16")        fp16 = true;
        else if (arg == "--fp32")        fp16 = false;
        else if (arg == "-h" || arg == "--help") { printUsage(); return 0; }
        else {
            std::cerr << "未知参数: " << arg << std::endl;
            printUsage();
            return 2;
        }
    }

    if (!inspectPath.empty()) {
        // 只读探针：读取已有引擎（含生产引擎）实际启用的辅助流数量。
        // 用于判断“现有生产引擎是不是本来就是多流”，避免把已多流的引擎当成单流基线。
        trt::TrtEngine probe;
        // 用一个不可能通过的 Profile 尺寸走 load()：这里只关心它把引擎反序列化并打印事实。
        // load() 对 .engine 分支会先反序列化再校验尺寸，因此打印发生在返回之前。
        const bool ok = probe.load(inspectPath, trt::Precision::FP16, 672, 672);
        if (!ok) {
            std::cout << "[inspect] load() 返回 false（可能是尺寸不匹配）；已打印的引擎事实仍然有效"
                      << std::endl;
        }
        std::cout << "RESULT aux_streams=" << probe.getNbAuxStreams() << std::endl;
        return 0;
    }

    if (onnxPath.empty() || size <= 0) {
        printUsage();
        return 2;
    }
    if (!std::filesystem::exists(onnxPath)) {
        std::cerr << "ONNX 不存在: " << onnxPath << std::endl;
        return 1;
    }

    std::vector<int> streams;
    if (!parseStreams(streamsText, streams)) return 2;
    const trt::TrtEngine::ProfilingVerbosity verbosity = parseProfilingVerbosity(verbosityText);

    const std::string resolvedPrefix =
        prefix.empty() ? (std::filesystem::path(onnxPath).stem().string() + "_" + std::to_string(size))
                       : prefix;
    std::filesystem::create_directories(outDir);

    const std::string onnxSha = sha256OfFile(onnxPath);
    const std::string gpu = gpuDescription();
    const int cudaRuntime = cudaRuntimeVersion();
    const int cudaDriver = cudaDriverVersion();

    std::cout << "==== limr_aux_builder ====" << std::endl;
    std::cout << "ONNX        : " << onnxPath << std::endl;
    std::cout << "ONNX SHA256 : " << onnxSha << std::endl;
    std::cout << "输入边长     : " << size << "x" << size << std::endl;
    std::cout << "精度         : " << (fp16 ? "FP16" : "FP32") << std::endl;
    std::cout << "GPU         : " << gpu << std::endl;
    std::cout << "CUDA        : runtime " << cudaRuntime << ", driver " << cudaDriver << std::endl;
    std::cout << "TensorRT    : " << NV_TENSORRT_MAJOR << "." << NV_TENSORRT_MINOR << "."
              << NV_TENSORRT_PATCH << "." << NV_TENSORRT_BUILD << std::endl;
    std::cout << "输出目录     : " << std::filesystem::absolute(outDir).string() << std::endl;
    std::cout << std::endl;

    int failures = 0;
    for (int maxAux : streams) {
        const std::string enginePath =
            (std::filesystem::path(outDir) /
             (resolvedPrefix + groupSuffix(maxAux) + profilingSuffix(verbosity) + ".engine")).string();

        std::cout << "---- " << groupId(maxAux) << ": maxAuxStreams="
                  << (maxAux < 0 ? std::string("(不设置，用 TRT 默认启发式)") : std::to_string(maxAux))
                  << " ----" << std::endl;

        trt::TrtEngine engine;
        trt::TrtEngine::BuildStats stats;
        const trt::Precision precision = fp16 ? trt::Precision::FP16 : trt::Precision::FP32;
        if (!engine.buildEngineFile(onnxPath, enginePath, precision, size, size, maxAux, &stats,
                                    verbosity)) {
            std::cerr << "构建失败: A" << maxAux << std::endl;
            ++failures;
            continue;
        }

        // 元数据 JSON：构建参数 + 引擎事实，报告与复现都靠它。
        const std::string metaPath =
            (std::filesystem::path(outDir) /
             (resolvedPrefix + groupSuffix(maxAux) + profilingSuffix(verbosity) + ".json")).string();

        std::ofstream meta(metaPath);
        if (!meta) {
            std::cerr << "无法写元数据: " << metaPath << std::endl;
            ++failures;
            continue;
        }
        meta << "{\n"
             << "  \"id\": " << json(groupId(maxAux)) << ",\n"
             << "  \"engine_path\": " << json(std::filesystem::absolute(enginePath).string()) << ",\n"
             << "  \"onnx_path\": " << json(std::filesystem::absolute(onnxPath).string()) << ",\n"
             << "  \"onnx_sha256\": " << json(onnxSha) << ",\n"
             << "  \"input_size\": " << size << ",\n"
             << "  \"precision\": " << json(fp16 ? "FP16" : "FP32") << ",\n"
             << "  \"builder_max_aux_streams\": " << maxAux << ",\n"
             << "  \"engine_actual_aux_streams\": " << stats.actual_aux_streams << ",\n"
             << "  \"workspace_limit_bytes\": " << (1ULL << 30) << ",\n"
             << "  \"build_seconds\": " << std::fixed << std::setprecision(3) << stats.build_seconds << ",\n"
             << "  \"engine_bytes\": " << stats.engine_bytes << ",\n"
             << "  \"tensorrt_version\": "
             << json(std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." +
                     std::to_string(NV_TENSORRT_PATCH) + "." + std::to_string(NV_TENSORRT_BUILD))
             << ",\n"
             << "  \"cuda_runtime_version\": " << cudaRuntime << ",\n"
             << "  \"cuda_driver_version\": " << cudaDriver << ",\n"
             << "  \"gpu\": " << json(gpu) << "\n"
             << "}\n";
        meta.close();

        std::cout << "  -> " << enginePath << "  ("
                  << (stats.engine_bytes / 1048576.0) << " MiB, "
                  << stats.build_seconds << " s)"
                  << std::endl;
        std::cout << "  -> " << metaPath << std::endl;
        std::cout << "  actual aux streams = " << stats.actual_aux_streams
                  << " / requested " << maxAux << std::endl;
    }

    std::cout << std::endl;
    if (failures) {
        std::cerr << "完成，但有 " << failures << " 组失败" << std::endl;
        return 1;
    }
    std::cout << "完成：全部 " << streams.size() << " 组引擎已生成" << std::endl;
    return 0;
}
