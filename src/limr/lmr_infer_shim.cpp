#include "limr/lmr_infer.h"
#include "limr/preprocess_kernels.h"
#include "engine/TrtEngine.h"
#include "common/CudaMemory.hpp"
#include <cuda_runtime.h>
#include <npp.h>
#include <nppi.h>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <new>
#include <string>
#include <vector>
#include <iostream>

// Defined in src/kernels/postprocess_mask.cu (not part of the P4 change set; the
// return value cannot be propagated here, so the launch error is read back with
// cudaGetLastError() before any dependent copy). Must stay at global scope: an
// extern declaration inside an anonymous namespace would get internal linkage.
extern void launchGenerateMaskFromMap(float* d_map, uint8_t* d_mask, int w, int h,
                                      float threshold, cudaStream_t stream);

namespace {

// ---------------------------------------------------------------------------
// P4 (2026-12-07): diagnostics and deployment guards.
//
// The C ABI keeps returning NULL / non-zero on failure, but never silently:
// every failure is printed to stderr with an explicit reason and recorded in a
// process-wide last-error slot (exposed through lmr_last_error()).
// ---------------------------------------------------------------------------
int g_last_error_code = LMR_ERR_NONE;
char g_last_error_message[1024] = {0};

void setLastError(int code, const std::string& message) {
    g_last_error_code = code;
    std::snprintf(g_last_error_message, sizeof(g_last_error_message), "%s", message.c_str());
    std::fprintf(stderr, "[ERROR] lmr: %s (code %d)\n", message.c_str(), code);
}

void clearLastError() {
    g_last_error_code = LMR_ERR_NONE;
    g_last_error_message[0] = '\0';
}

std::string dimsToString(const nvinfer1::Dims& dims) {
    if (dims.nbDims < 0) return "<invalid>";
    std::string out = "[";
    for (int i = 0; i < dims.nbDims; ++i) {
        if (i != 0) out += ",";
        out += std::to_string(static_cast<long long>(dims.d[i]));
    }
    out += "]";
    return out;
}

std::string trimAndLower(const char* raw) {
    std::string value = (raw != nullptr) ? raw : "";
    const size_t begin = value.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return std::string();
    const size_t end = value.find_last_not_of(" \t\r\n");
    value = value.substr(begin, end - begin + 1);
    for (char& c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return value;
}

enum class SwitchValue { kUnset, kCuda, kNpp, kInvalid };

// LMR_NPP_RESIZE / LMR_PREPROCESS_BACKEND grammar (P4):
//   unset / "" / 0 / cuda      -> CUDA resize kernel (default)
//   1 / npp / true             -> legacy NPP path
//   anything else              -> warning, then CUDA resize kernel
SwitchValue parseSwitchValue(const char* raw, std::string& normalized) {
    normalized = trimAndLower(raw);
    if (normalized.empty()) return SwitchValue::kUnset;
    if (normalized == "0" || normalized == "cuda") return SwitchValue::kCuda;
    if (normalized == "1" || normalized == "npp" || normalized == "true") return SwitchValue::kNpp;
    return SwitchValue::kInvalid;
}

// Resolve the preprocessing backend, honouring the legacy variable only when the
// P3.1 variable is unset. Returns true for the NPP fallback.
bool selectNppBackend(std::string& source) {
    const char* primary = std::getenv("LMR_NPP_RESIZE");
    const char* legacy = std::getenv("LMR_PREPROCESS_BACKEND");
    std::string normalized;

    if (primary != nullptr) {
        const SwitchValue value = parseSwitchValue(primary, normalized);
        source = "LMR_NPP_RESIZE=" + (normalized.empty() ? std::string("<empty>") : normalized);
        if (value == SwitchValue::kNpp) return true;
        if (value == SwitchValue::kInvalid) {
            std::fprintf(stderr,
                         "[WARN] lmr: LMR_NPP_RESIZE='%s' is not a recognised value "
                         "(expected 0/cuda or 1/npp/true); defaulting to the CUDA resize kernel\n",
                         normalized.c_str());
        }
        return false;
    }
    if (legacy != nullptr) {
        const SwitchValue value = parseSwitchValue(legacy, normalized);
        source = "LMR_PREPROCESS_BACKEND=" + (normalized.empty() ? std::string("<empty>") : normalized);
        if (value == SwitchValue::kNpp) return true;
        if (value == SwitchValue::kInvalid) {
            std::fprintf(stderr,
                         "[WARN] lmr: LMR_PREPROCESS_BACKEND='%s' is not a recognised value "
                         "(expected 0/cuda or 1/npp/true); defaulting to the CUDA resize kernel\n",
                         normalized.c_str());
        }
        return false;
    }
    source = "default";
    return false;
}

// Turn a launcher's returned cudaError_t into a printed, recorded failure.
int failCuda(const char* what, cudaError_t error) {
    setLastError(LMR_ERR_CUDA_INIT, std::string(what) + " failed: " + cudaGetErrorString(error));
    return -2;
}

// ---------------------------------------------------------------------------
// 20261014 the engines' built-in preprocessing crop.
//
// /pre_processor/export_transform is baked into the ONNX of every engine of this
// family: the tensor is resized to 8/7 of its size and then center-cropped back
// to 7/8 of it (768 -> 672, 1280 -> 1120). The network thus only ever sees the
// central 7/8 of the tensor it is handed; the outer 1/16 margin per side is
// thrown away before the first convolution. The engine's declared I/O size is the
// *crop* size, not the network's field of view.
//
// That crop is the native, training-time geometry: the network is only ever
// trained on "frame resized, central 7/8 kept". The caller must therefore treat
// the 672x672 mask as covering the central 7/8 of the frame, which is what
// IPP/LiMRBridge.cpp now does. Feeding a padded tensor whose central 7/8 is the
// whole frame (kPreCropNum/Den below, disabled by default) would give full frame
// coverage at the cost of running 12.5% away from the trained scale.
//
// Disabled by decision of 2026-10-14: keep the network on the trained geometry.
// Setting both constants to different values re-enables the padded path, which
// keeps the whole frame inside the tensor's visible sub-rect (the caller's mask
// mapping then has to be reverted to the plain whole-frame upscale).
constexpr int kPreCropNum = 8;
constexpr int kPreCropDen = 8;

// content rect of the padded tensor and its offset inside it
void paddedGeometry(int w, int h, int& inner_w, int& inner_h, int& off_x, int& off_y) {
    inner_w = w * kPreCropNum / kPreCropDen;
    inner_h = h * kPreCropNum / kPreCropDen;
    if (inner_w < 1) inner_w = 1;
    if (inner_h < 1) inner_h = 1;
    off_x = (w - inner_w) / 2;
    off_y = (h - inner_h) / 2;
}

// Parse (H, W) from an anomaly_map tensor whose dims are [1,1,H,W] or [1,H,W].
// Returns false when the tensor does not match either supported contract.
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

} // namespace

struct LmrContext {
    trt::TrtEngine engine;
    cudaStream_t stream = nullptr;
    int input_w = 0, input_h = 0;
    int model_out_w = 0, model_out_h = 0;
    float threshold = 0.5f;
    bool skip_normalization = true; // model does its own mean/std internally; feed raw/255 (see MODEL_IO.md)
    // P3.1: false = torchvision-aligned float bilinear resize (default, fixes the
    // P2 WARN caused by uint8 NPP resize before the 1/255 scaling); true = legacy
    // NPP uint8 path, selectable with LMR_PREPROCESS_BACKEND=npp for A/B runs.
    bool npp_preprocess_backend = false;
    int mask_mode = 0; // 0 = model's pred_mask (fixed); 1 = threshold anomaly_map (adjustable via threshold)
    DeviceBuffer d_bgr;
    size_t d_bgr_cap = 0; // bytes currently allocated for d_bgr (source image)
    DeviceBuffer d_resized;
    DeviceBuffer d_inner; // frame stretched to the engine's visible sub-rect
    int inner_w = 0, inner_h = 0, off_x = 0, off_y = 0;
    DeviceBuffer d_trt_input;
    DeviceBuffer d_raw_anomaly_map;
    DeviceBuffer d_mask;
    std::vector<uint8_t> h_mask;
};

namespace {

// P2 A5.2: the complete host-side preprocessing of one frame into the engine input
// tensor: H2D copy -> resize (torchvision-aligned float bilinear by default, NPP
// fallback) -> layout/normalize kernel. Shared by lmr_infer() and
// lmr_preprocess_debug() so the debug entry point exercises exactly the
// production path instead of a re-implementation.
// Returns 0 on success, -2 on a CUDA/NPP failure (also recorded in the
// process-wide last-error slot).
int preprocess_frame_to_input(LmrContext* ctx, const uint8_t* bgr, int high_w, int high_h) {
    cudaStream_t s = ctx->stream;
    const size_t src_bytes = (size_t)high_w * high_h * 3;
    if (src_bytes > ctx->d_bgr_cap) {
        ctx->d_bgr = make_device_buffer(src_bytes);
        ctx->d_bgr_cap = src_bytes;
    }
    cudaError_t status = cudaMemcpyAsync(ctx->d_bgr.get(), bgr, src_bytes,
                                         cudaMemcpyHostToDevice, s);
    if (status != cudaSuccess) return failCuda("frame upload (H2D)", status);

    // P3.1 default path: resize in float32 after the 1/255 scaling, exactly like
    // the benchmark-v1 deployment reference (torchvision Resize(bilinear,
    // antialias=False) applied to float RGB01). This only covers the no-crop
    // geometry, which is the default (kPreCropNum == kPreCropDen); the padded
    // geometry keeps the historical NPP path below.
    if (!ctx->npp_preprocess_backend &&
        ctx->inner_w == ctx->input_w && ctx->inner_h == ctx->input_h) {
        status = launchResizeBilinearRGB01((const uint8_t*)ctx->d_bgr.get(), high_w, high_h,
                                           (float*)ctx->d_trt_input.get(),
                                           ctx->input_w, ctx->input_h, s, ctx->skip_normalization);
        if (status != cudaSuccess) return failCuda("CUDA resize kernel launch", status);
        return 0;
    }

    NppStreamContext npp_ctx{};
    if (nppGetStreamContext(&npp_ctx) != NPP_SUCCESS) {
        setLastError(LMR_ERR_CUDA_INIT, "nppGetStreamContext() failed (NPP fallback path)");
        return -2;
    }
    npp_ctx.hStream = s;
    const NppiSize oSrcSize = { high_w, high_h };
    const NppiRect oSrcROI = { 0, 0, high_w, high_h };
    const NppiSize oDstSize = { ctx->input_w, ctx->input_h };
    if (ctx->inner_w == ctx->input_w && ctx->inner_h == ctx->input_h) {
        // no built-in crop padding (the default): the frame fills the tensor
        const NppiRect oDstROI = { 0, 0, ctx->input_w, ctx->input_h };
        if (nppiResize_8u_C3R_Ctx(
                (const Npp8u*)ctx->d_bgr.get(), high_w * 3, oSrcSize, oSrcROI,
                (Npp8u*)ctx->d_resized.get(), ctx->input_w * 3, oDstSize, oDstROI,
                NPPI_INTER_LINEAR, npp_ctx) != NPP_SUCCESS) {
            setLastError(LMR_ERR_CUDA_INIT, "NPP resize (packed BGR) failed");
            return -2;
        }
    }
    else {
        // stretch the frame into the inner buffer first (an ordinary whole-image
        // resize), then drop it into the middle of the tensor with an edge
        // replicated margin -- see paddedGeometry / placePaddedBGRKernel
        const NppiSize oInnerSize = { ctx->inner_w, ctx->inner_h };
        const NppiRect oInnerROI = { 0, 0, ctx->inner_w, ctx->inner_h };
        if (nppiResize_8u_C3R_Ctx(
                (const Npp8u*)ctx->d_bgr.get(), high_w * 3, oSrcSize, oSrcROI,
                (Npp8u*)ctx->d_inner.get(), ctx->inner_w * 3, oInnerSize, oInnerROI,
                NPPI_INTER_LINEAR, npp_ctx) != NPP_SUCCESS) {
            setLastError(LMR_ERR_CUDA_INIT, "NPP resize (inner content rect) failed");
            return -2;
        }
        status = launchPlacePaddedBGR((const uint8_t*)ctx->d_inner.get(), ctx->inner_w, ctx->inner_h,
                                      (uint8_t*)ctx->d_resized.get(), ctx->input_w, ctx->input_h,
                                      ctx->off_x, ctx->off_y, s);
        if (status != cudaSuccess) return failCuda("padded placement kernel launch", status);
    }

    status = launchLayoutConvertNorm((uint8_t*)ctx->d_resized.get(),
                                     (float*)ctx->d_trt_input.get(),
                                     ctx->input_w, ctx->input_h, s, ctx->skip_normalization);
    if (status != cudaSuccess) return failCuda("layout/normalize kernel launch", status);
    return 0;
}

} // namespace

extern "C" {

LmrContext* lmr_create(const char* engine_path, int input_w, int input_h,
                       int model_out_w, int model_out_h, float threshold) {
    clearLastError();

    // P4 (2026-12-07) argument guards: explicit failure code + printed reason,
    // never a silent truncation or a partially initialised context.
    if (engine_path == nullptr || engine_path[0] == '\0') {
        setLastError(LMR_ERR_INVALID_ARG, "engine_path is null or empty");
        return nullptr;
    }
    if (input_w <= 0 || input_h <= 0) {
        setLastError(LMR_ERR_INVALID_ARG,
                     "input width/height must be positive (got " + std::to_string(input_w) + "x" +
                         std::to_string(input_h) + ")");
        return nullptr;
    }
    if (input_w > LMR_MAX_INPUT_DIMENSION || input_h > LMR_MAX_INPUT_DIMENSION) {
        setLastError(LMR_ERR_INVALID_ARG,
                     "input width/height exceed the supported maximum " +
                         std::to_string(LMR_MAX_INPUT_DIMENSION) + " (got " +
                         std::to_string(input_w) + "x" + std::to_string(input_h) + ")");
        return nullptr;
    }
    if (model_out_w <= 0 || model_out_h <= 0) {
        setLastError(LMR_ERR_INVALID_ARG,
                     "model_out width/height must be positive (got " + std::to_string(model_out_w) + "x" +
                         std::to_string(model_out_h) + ")");
        return nullptr;
    }
    if (model_out_w > LMR_MAX_INPUT_DIMENSION || model_out_h > LMR_MAX_INPUT_DIMENSION) {
        setLastError(LMR_ERR_INVALID_ARG,
                     "model_out width/height exceed the supported maximum " +
                         std::to_string(LMR_MAX_INPUT_DIMENSION) + " (got " +
                         std::to_string(model_out_w) + "x" + std::to_string(model_out_h) + ")");
        return nullptr;
    }

    LmrContext* ctx = nullptr;
    std::string backend_source = "default";
    auto fail = [&ctx](int code, const std::string& message) -> LmrContext* {
        setLastError(code, message);
        if (ctx != nullptr) {
            if (ctx->stream != nullptr) cudaStreamDestroy(ctx->stream);
            delete ctx;
            ctx = nullptr;
        }
        return nullptr;
    };

    try {
        ctx = new LmrContext();
        ctx->input_w = input_w;
        ctx->input_h = input_h;
        ctx->model_out_w = model_out_w;
        ctx->model_out_h = model_out_h;
        ctx->threshold = threshold;

        // P3.1/P4 backend switch: default is the torchvision-aligned float
        // bilinear resize; LMR_NPP_RESIZE=1 restores the historical NPP uint8
        // path. P4 makes the parsing explicit (0/cuda, 1/npp/true, anything else
        // warns and falls back to CUDA) and keeps LMR_PREPROCESS_BACKEND working
        // as an alias when LMR_NPP_RESIZE is unset.
        ctx->npp_preprocess_backend = selectNppBackend(backend_source);

        const cudaError_t stream_status = cudaStreamCreate(&ctx->stream);
        if (stream_status != cudaSuccess) {
            return fail(LMR_ERR_CUDA_INIT,
                        std::string("cudaStreamCreate failed: ") + cudaGetErrorString(stream_status));
        }
        // The engine is a deploy graph built with FP32 tensor storage (TRT 11
        // strongly typed); the precision enum below only affects the cache-file
        // naming, so it is passed as FP32 to keep the cache name truthful.
        if (!ctx->engine.load(engine_path, trt::Precision::FP32, input_h, input_w)) {
            return fail(LMR_ERR_ENGINE_LOAD,
                        std::string("failed to load engine '") + engine_path + "' for input " +
                            std::to_string(input_w) + "x" + std::to_string(input_h) +
                            "; the file may be missing, corrupt, or not a TensorRT-11 plan");
        }

        // 20261014 Aux Streams 实验：如实记录流初始化结果与设备信息。
        //
        // 本 DLL 只创建一条主流并把它交给 enqueueV3()，从始至终不调用
        // IExecutionContext::setAuxStreams()——按 TensorRT 的约定，此时辅助流由 TRT
        // 在 enqueueV3() 内部自行创建与释放。因此这里能记录的只有“引擎声明要用几条
        // 辅助流”（下一步的 getNbAuxStreams 日志），而不是我们自己持有的流句柄。
        {
            int device = 0;
            cudaDeviceProp prop{};
            if (cudaGetDevice(&device) == cudaSuccess &&
                cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
                std::cout << "[INFO] CUDA device: " << prop.name << " (sm_" << prop.major
                          << prop.minor << "), " << (prop.totalGlobalMem / 1048576) << " MiB"
                          << std::endl;
            }
            std::cout << "[INFO] CUDA stream init: main stream created OK; aux streams delegated to TensorRT"
                      << std::endl;
        }

        // Validate the caller-provided sizes against the engine's actual shapes so a
        // mismatch can never drive out-of-bounds device access downstream.
        const nvinfer1::Dims input_dims = ctx->engine.getInputShape();
        if (input_dims.nbDims != 4 || input_dims.d[0] != 1 || input_dims.d[1] != 3 ||
            input_dims.d[2] != input_h || input_dims.d[3] != input_w) {
            return fail(LMR_ERR_ENGINE_MISMATCH,
                        "engine input shape " + dimsToString(input_dims) +
                            " does not match the requested [1,3," + std::to_string(input_h) + "x" +
                            std::to_string(input_w) + "], so lmr_infer would read out of bounds");
        }

        const trt::Binding* map_binding = ctx->engine.getTensorInfo("anomaly_map");
        if (map_binding == nullptr) {
            return fail(LMR_ERR_TENSOR_CONTRACT,
                        std::string("engine '") + engine_path + "' has no 'anomaly_map' output tensor");
        }
        if (map_binding->type != nvinfer1::DataType::kFLOAT) {
            return fail(LMR_ERR_TENSOR_CONTRACT,
                        "'anomaly_map' must be float32, got TensorRT dtype " +
                            std::to_string(static_cast<int>(map_binding->type)));
        }
        int eng_out_h = 0, eng_out_w = 0;
        if (!parseAnomalyMapDims(map_binding->dims, eng_out_h, eng_out_w)) {
            return fail(LMR_ERR_TENSOR_CONTRACT,
                        "'anomaly_map' dims " + dimsToString(map_binding->dims) +
                            " are neither [1,1,H,W] nor [1,H,W]");
        }
        if (eng_out_h != model_out_h || eng_out_w != model_out_w) {
            return fail(LMR_ERR_TENSOR_CONTRACT,
                        "'anomaly_map' spatial size " + std::to_string(eng_out_w) + "x" +
                            std::to_string(eng_out_h) + " does not match the requested model_out " +
                            std::to_string(model_out_w) + "x" + std::to_string(model_out_h));
        }

        // Verify the auxiliary output tensor contracts before first use.
        const trt::Binding* score_binding = ctx->engine.getTensorInfo("pred_score");
        const trt::Binding* label_binding = ctx->engine.getTensorInfo("pred_label");
        const trt::Binding* pred_mask_binding = ctx->engine.getTensorInfo("pred_mask");
        if (score_binding == nullptr || score_binding->type != nvinfer1::DataType::kFLOAT) {
            return fail(LMR_ERR_TENSOR_CONTRACT,
                        "'pred_score' is missing or not float32 (TensorRT dtype " +
                            std::to_string(score_binding ? static_cast<int>(score_binding->type) : -1) + ")");
        }
        if (label_binding == nullptr || label_binding->type != nvinfer1::DataType::kBOOL) {
            return fail(LMR_ERR_TENSOR_CONTRACT,
                        "'pred_label' is missing or not bool (TensorRT dtype " +
                            std::to_string(label_binding ? static_cast<int>(label_binding->type) : -1) + ")");
        }
        if (pred_mask_binding == nullptr || pred_mask_binding->type != nvinfer1::DataType::kBOOL) {
            return fail(LMR_ERR_TENSOR_CONTRACT,
                        "'pred_mask' is missing or not bool (TensorRT dtype " +
                            std::to_string(pred_mask_binding ? static_cast<int>(pred_mask_binding->type) : -1) + ")");
        }

        const size_t in_bytes = (size_t)input_w * input_h * 3;
        const size_t out_pixels = (size_t)model_out_w * model_out_h;
        // the frame goes into the part of the tensor the network can actually see
        paddedGeometry(input_w, input_h, ctx->inner_w, ctx->inner_h, ctx->off_x, ctx->off_y);
        if (ctx->inner_w != input_w || ctx->inner_h != input_h)
            ctx->d_inner = make_device_buffer((size_t)ctx->inner_w * ctx->inner_h * 3);
        ctx->d_resized = make_device_buffer(in_bytes);
        ctx->d_trt_input = make_device_buffer(ctx->engine.getInputSize());
        ctx->d_raw_anomaly_map = make_device_buffer(out_pixels * sizeof(float));
        ctx->d_mask = make_device_buffer(out_pixels);
        ctx->h_mask.resize(out_pixels);

        std::cout << "[INFO] lmr_create: OK (input " << input_w << "x" << input_h
                  << ", model_out " << model_out_w << "x" << model_out_h
                  << ", preprocessing backend="
                  << (ctx->npp_preprocess_backend ? "npp-resize" : "cuda-resize")
                  << ", selected by " << backend_source << ")" << std::endl;
        return ctx;
    } catch (const std::bad_alloc&) {
        return fail(LMR_ERR_OUT_OF_MEMORY, "host allocation failed in lmr_create");
    } catch (const std::exception& error) {
        const std::string message = error.what();
        const bool allocation = message.find("Malloc") != std::string::npos ||
                                message.find("allocation") != std::string::npos;
        return fail(allocation ? LMR_ERR_OUT_OF_MEMORY : LMR_ERR_INTERNAL,
                    std::string("unexpected failure in lmr_create: ") + message);
    } catch (...) {
        return fail(LMR_ERR_INTERNAL, "unexpected unknown failure in lmr_create");
    }
}

int lmr_infer(LmrContext* ctx, const uint8_t* bgr, int high_w, int high_h,
              uint8_t* mask_out, float* score_out, int* label_out) {
    if (!ctx || !bgr || !mask_out || !score_out || !label_out) {
        setLastError(LMR_ERR_INVALID_ARG, "lmr_infer: null context/argument pointer");
        return -1;
    }
    if (high_w <= 0 || high_h <= 0) {
        setLastError(LMR_ERR_INVALID_ARG,
                     "lmr_infer: frame width/height must be positive (got " + std::to_string(high_w) +
                         "x" + std::to_string(high_h) + ")");
        return -1;
    }
    if (high_w > LMR_MAX_INPUT_DIMENSION || high_h > LMR_MAX_INPUT_DIMENSION) {
        setLastError(LMR_ERR_INVALID_ARG,
                     "lmr_infer: frame width/height exceed the supported maximum " +
                         std::to_string(LMR_MAX_INPUT_DIMENSION) + " (got " + std::to_string(high_w) +
                         "x" + std::to_string(high_h) + ")");
        return -1;
    }
    try {
        cudaStream_t s = ctx->stream;
        const int prep = preprocess_frame_to_input(ctx, bgr, high_w, high_h);
        if (prep != 0) return prep;
        ctx->engine.infer(ctx->d_trt_input.get(), 1, s);

        float* d_map = (float*)ctx->engine.getBuffer("anomaly_map");
        const trt::Binding* map_binding = ctx->engine.getTensorInfo("anomaly_map");
        if (!d_map || !map_binding || map_binding->size == 0) {
            setLastError(LMR_ERR_TENSOR_CONTRACT, "lmr_infer: 'anomaly_map' buffer is unavailable");
            return -2;
        }
        const size_t out_bytes = map_binding->size;
        cudaError_t status = cudaMemcpyAsync(ctx->d_raw_anomaly_map.get(), d_map, out_bytes,
                                             cudaMemcpyDeviceToDevice, s);
        if (status != cudaSuccess) return failCuda("anomaly_map copy (D2D)", status);
        // mask_mode 1 = threshold anomaly_map with ctx->threshold (adjustable).
        // mask_mode 0 (default) = model's own binary mask (pred_mask), threshold fixed by the model.
        const size_t mask_bytes = (size_t)ctx->model_out_w * ctx->model_out_h;
        if (ctx->mask_mode == 1) {
            launchGenerateMaskFromMap((float*)ctx->d_raw_anomaly_map.get(),
                                      (uint8_t*)ctx->d_mask.get(),
                                      ctx->model_out_w, ctx->model_out_h, ctx->threshold, s);
            // postprocess_mask.cu is outside the P4 change set, so read the
            // launch status back here instead of relying on the stream sync.
            const cudaError_t mask_launch = cudaGetLastError();
            if (mask_launch != cudaSuccess) return failCuda("threshold-mask kernel launch", mask_launch);
            status = cudaMemcpyAsync(ctx->h_mask.data(), ctx->d_mask.get(), mask_bytes,
                                     cudaMemcpyDeviceToHost, s);
            if (status != cudaSuccess) return failCuda("threshold mask copy (D2H)", status);
        } else {
            uint8_t* d_pred_mask = (uint8_t*)ctx->engine.getBuffer("pred_mask");
            if (!d_pred_mask) {
                setLastError(LMR_ERR_TENSOR_CONTRACT, "lmr_infer: 'pred_mask' buffer is unavailable");
                return -2;
            }
            status = cudaMemcpyAsync(ctx->h_mask.data(), d_pred_mask, mask_bytes,
                                     cudaMemcpyDeviceToHost, s);
            if (status != cudaSuccess) return failCuda("pred_mask copy (D2H)", status);
        }

        float* d_score = (float*)ctx->engine.getBuffer("pred_score");
        uint8_t* d_label = (uint8_t*)ctx->engine.getBuffer("pred_label");
        if (!d_score || !d_label) {
            setLastError(LMR_ERR_TENSOR_CONTRACT, "lmr_infer: pred_score/pred_label buffer is unavailable");
            return -2;
        }
        uint8_t lb = 0;
        status = cudaMemcpyAsync(score_out, d_score, sizeof(float), cudaMemcpyDeviceToHost, s);
        if (status != cudaSuccess) return failCuda("pred_score copy (D2H)", status);
        status = cudaMemcpyAsync(&lb, d_label, sizeof(uint8_t), cudaMemcpyDeviceToHost, s);
        if (status != cudaSuccess) return failCuda("pred_label copy (D2H)", status);
        if (cudaStreamSynchronize(s) != cudaSuccess) return failCuda("stream synchronisation", cudaGetLastError());

        *label_out = lb ? 1 : 0;
        std::memcpy(mask_out, ctx->h_mask.data(), mask_bytes);
        return 0;
    } catch (const std::exception& error) {
        setLastError(LMR_ERR_INTERNAL, std::string("unexpected failure in lmr_infer: ") + error.what());
        return -3;
    } catch (...) {
        setLastError(LMR_ERR_INTERNAL, "unexpected unknown failure in lmr_infer");
        return -3;
    }
}

int lmr_preprocess_debug(LmrContext* ctx, const uint8_t* bgr, int high_w, int high_h,
                         float* out_chw) {
    if (!ctx || !bgr || !out_chw) {
        setLastError(LMR_ERR_INVALID_ARG, "lmr_preprocess_debug: null context/argument pointer");
        return -1;
    }
    if (high_w <= 0 || high_h <= 0) {
        setLastError(LMR_ERR_INVALID_ARG,
                     "lmr_preprocess_debug: frame width/height must be positive (got " +
                         std::to_string(high_w) + "x" + std::to_string(high_h) + ")");
        return -1;
    }
    try {
        const int prep = preprocess_frame_to_input(ctx, bgr, high_w, high_h);
        if (prep != 0) return prep;

        const size_t expected_bytes = (size_t)ctx->input_w * ctx->input_h * 3 * sizeof(float);
        const size_t input_bytes = ctx->engine.getInputSize();
        void* d_engine_input = ctx->engine.inputDevicePtr();
        if (!d_engine_input || input_bytes != expected_bytes || !ctx->d_trt_input.get()) {
            setLastError(LMR_ERR_TENSOR_CONTRACT,
                         "lmr_preprocess_debug: engine input tensor does not match " + std::to_string(ctx->input_w) +
                             "x" + std::to_string(ctx->input_h) + " float32 CHW");
            return -2;
        }

        // Mirror lmr_infer(): the preprocessing kernel fills the staging buffer and
        // TrtEngine::infer() copies it into the engine's bound input tensor. Do the
        // same D2D copy here, then read back the engine input tensor so the debug
        // output is byte-identical to what the network would consume.
        cudaError_t status = cudaMemcpyAsync(d_engine_input, ctx->d_trt_input.get(), input_bytes,
                                             cudaMemcpyDeviceToDevice, ctx->stream);
        if (status != cudaSuccess) return failCuda("engine input copy (D2D)", status);
        status = cudaMemcpyAsync(out_chw, d_engine_input, input_bytes,
                                 cudaMemcpyDeviceToHost, ctx->stream);
        if (status != cudaSuccess) return failCuda("engine input copy (D2H)", status);
        if (cudaStreamSynchronize(ctx->stream) != cudaSuccess)
            return failCuda("stream synchronisation", cudaGetLastError());
        return 0;
    } catch (const std::exception& error) {
        setLastError(LMR_ERR_INTERNAL, std::string("unexpected failure in lmr_preprocess_debug: ") + error.what());
        return -3;
    } catch (...) {
        setLastError(LMR_ERR_INTERNAL, "unexpected unknown failure in lmr_preprocess_debug");
        return -3;
    }
}

void lmr_set_mask_mode(LmrContext* ctx, int mode) {
    if (ctx) ctx->mask_mode = (mode == 1) ? 1 : 0;
}

int lmr_last_error(void) { return g_last_error_code; }

const char* lmr_last_error_message(void) { return g_last_error_message; }

void lmr_destroy(LmrContext* ctx) {
    if (!ctx) return;
    if (ctx->stream) {
        cudaStreamSynchronize(ctx->stream); // best-effort; ignore failure
        cudaStreamDestroy(ctx->stream);
    }
    delete ctx;
}

} // extern "C"
