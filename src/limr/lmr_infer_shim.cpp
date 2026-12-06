#include "limr/lmr_infer.h"
#include "engine/TrtEngine.h"
#include "common/CudaMemory.hpp"
#include <cuda_runtime.h>
#include <npp.h>
#include <nppi.h>
#include <new>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <iostream>

extern void launchLayoutConvertNorm(uint8_t* src, float* dst, int w, int h,
                                    cudaStream_t stream, bool skip_normalization);
extern void launchGenerateMaskFromMap(float* d_map, uint8_t* d_mask, int w, int h,
                                      float threshold, cudaStream_t stream);
extern void launchPlacePaddedBGR(const uint8_t* inner, int iw, int ih,
                                 uint8_t* dst, int w, int h, int ox, int oy,
                                 cudaStream_t stream);
// P3.1: torchvision-aligned bilinear resize (uint8 BGR -> float RGB01/ImageNet CHW,
// float32 interpolation after the 1/255 scaling, pixel centers of torchvision
// Resize(bilinear, antialias=False)). Declared here in the same style as the other
// kernels; defined in src/kernels/preprocess.cu.
extern void launchResizeBilinearRGB01(const uint8_t* src, int src_w, int src_h,
                                      float* dst, int dst_w, int dst_h,
                                      cudaStream_t stream, bool skip_normalization);

namespace {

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
// tensor: H2D copy -> NPP resize (plus optional edge-replicated padding) -> layout
// kernel (BGR -> RGB, [0,1] scaling, optional normalization). Shared by lmr_infer()
// and lmr_preprocess_debug() so the debug entry point exercises exactly the
// production path instead of a re-implementation.
// Returns 0 on success, -2 on a CUDA/NPP failure.
int preprocess_frame_to_input(LmrContext* ctx, const uint8_t* bgr, int high_w, int high_h) {
    cudaStream_t s = ctx->stream;
    const size_t src_bytes = (size_t)high_w * high_h * 3;
    if (src_bytes > ctx->d_bgr_cap) {
        ctx->d_bgr = make_device_buffer(src_bytes);
        ctx->d_bgr_cap = src_bytes;
    }
    if (cudaMemcpyAsync(ctx->d_bgr.get(), bgr, src_bytes,
                        cudaMemcpyHostToDevice, s) != cudaSuccess) return -2;

    // P3.1 default path: resize in float32 after the 1/255 scaling, exactly like
    // the benchmark-v1 deployment reference (torchvision Resize(bilinear,
    // antialias=False) applied to float RGB01). This only covers the no-crop
    // geometry, which is the default (kPreCropNum == kPreCropDen); the padded
    // geometry keeps the historical NPP path below.
    if (!ctx->npp_preprocess_backend &&
        ctx->inner_w == ctx->input_w && ctx->inner_h == ctx->input_h) {
        launchResizeBilinearRGB01((const uint8_t*)ctx->d_bgr.get(), high_w, high_h,
                                  (float*)ctx->d_trt_input.get(),
                                  ctx->input_w, ctx->input_h, s, ctx->skip_normalization);
        return 0;
    }

    NppStreamContext npp_ctx{};
    if (nppGetStreamContext(&npp_ctx) != NPP_SUCCESS) return -2;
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
                NPPI_INTER_LINEAR, npp_ctx) != NPP_SUCCESS) return -2;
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
                NPPI_INTER_LINEAR, npp_ctx) != NPP_SUCCESS) return -2;
        launchPlacePaddedBGR((const uint8_t*)ctx->d_inner.get(), ctx->inner_w, ctx->inner_h,
                             (uint8_t*)ctx->d_resized.get(), ctx->input_w, ctx->input_h,
                             ctx->off_x, ctx->off_y, s);
    }

    launchLayoutConvertNorm((uint8_t*)ctx->d_resized.get(),
                            (float*)ctx->d_trt_input.get(),
                            ctx->input_w, ctx->input_h, s, ctx->skip_normalization);
    return 0;
}

} // namespace

extern "C" {

LmrContext* lmr_create(const char* engine_path, int input_w, int input_h,
                       int model_out_w, int model_out_h, float threshold) {
    if (!engine_path || input_w <= 0 || input_h <= 0 ||
        model_out_w <= 0 || model_out_h <= 0) return nullptr;
    LmrContext* ctx = nullptr;
    try {
        ctx = new LmrContext();
        ctx->input_w = input_w;
        ctx->input_h = input_h;
        ctx->model_out_w = model_out_w;
        ctx->model_out_h = model_out_h;
        ctx->threshold = threshold;

        // P3.1 A/B switch. The engine is a deploy graph built with FP32 tensor
        // storage (TRT 11 strongly typed); the precision enum below only affects
        // the cache-file naming, so it is now passed as FP32 to keep the cache
        // name truthful. Preprocessing backend: default is the torchvision-
        // aligned float bilinear resize; LMR_NPP_RESIZE=1 restores the
        // historical NPP uint8 path for measurements/regressions (the older
        // LMR_PREPROCESS_BACKEND=npp spelling is still honoured).
        {
            const char* npp_resize = std::getenv("LMR_NPP_RESIZE");
            const char* backend = std::getenv("LMR_PREPROCESS_BACKEND");
            ctx->npp_preprocess_backend =
                (npp_resize != nullptr && std::strcmp(npp_resize, "0") != 0) ||
                (backend != nullptr && std::strcmp(backend, "npp") == 0);
        }

        if (cudaStreamCreate(&ctx->stream) != cudaSuccess) { delete ctx; return nullptr; }
        if (!ctx->engine.load(engine_path, trt::Precision::FP32, input_h, input_w)) {
            cudaStreamDestroy(ctx->stream); delete ctx; return nullptr;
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
            cudaStreamDestroy(ctx->stream); delete ctx; return nullptr;
        }

        const trt::Binding* map_binding = ctx->engine.getTensorInfo("anomaly_map");
        if (!map_binding || map_binding->type != nvinfer1::DataType::kFLOAT) {
            cudaStreamDestroy(ctx->stream); delete ctx; return nullptr;
        }
        int eng_out_h = 0, eng_out_w = 0;
        if (!parseAnomalyMapDims(map_binding->dims, eng_out_h, eng_out_w) ||
            eng_out_h != model_out_h || eng_out_w != model_out_w) {
            cudaStreamDestroy(ctx->stream); delete ctx; return nullptr;
        }

        // Verify the auxiliary output tensor contracts before first use.
        const trt::Binding* score_binding = ctx->engine.getTensorInfo("pred_score");
        const trt::Binding* label_binding = ctx->engine.getTensorInfo("pred_label");
        const trt::Binding* pred_mask_binding = ctx->engine.getTensorInfo("pred_mask");
        if (!score_binding || score_binding->type != nvinfer1::DataType::kFLOAT ||
            !label_binding || label_binding->type != nvinfer1::DataType::kBOOL ||
            !pred_mask_binding || pred_mask_binding->type != nvinfer1::DataType::kBOOL) {
            cudaStreamDestroy(ctx->stream); delete ctx; return nullptr;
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
        return ctx;
    } catch (...) {
        if (ctx) {
            if (ctx->stream) cudaStreamDestroy(ctx->stream);
            delete ctx;
        }
        return nullptr;
    }
}

int lmr_infer(LmrContext* ctx, const uint8_t* bgr, int high_w, int high_h,
              uint8_t* mask_out, float* score_out, int* label_out) {
    if (!ctx || !bgr || !mask_out || !score_out || !label_out) return -1;
    try {
        cudaStream_t s = ctx->stream;
        const int prep = preprocess_frame_to_input(ctx, bgr, high_w, high_h);
        if (prep != 0) return prep;
        ctx->engine.infer(ctx->d_trt_input.get(), 1, s);

        float* d_map = (float*)ctx->engine.getBuffer("anomaly_map");
        const trt::Binding* map_binding = ctx->engine.getTensorInfo("anomaly_map");
        if (!d_map || !map_binding || map_binding->size == 0) return -2;
        const size_t out_bytes = map_binding->size;
        if (cudaMemcpyAsync(ctx->d_raw_anomaly_map.get(), d_map, out_bytes,
                            cudaMemcpyDeviceToDevice, s) != cudaSuccess) return -2;
        // mask_mode 1 = threshold anomaly_map with ctx->threshold (adjustable).
        // mask_mode 0 (default) = model's own binary mask (pred_mask), threshold fixed by the model.
        const size_t mask_bytes = (size_t)ctx->model_out_w * ctx->model_out_h;
        if (ctx->mask_mode == 1) {
            launchGenerateMaskFromMap((float*)ctx->d_raw_anomaly_map.get(),
                                      (uint8_t*)ctx->d_mask.get(),
                                      ctx->model_out_w, ctx->model_out_h, ctx->threshold, s);
            if (cudaMemcpyAsync(ctx->h_mask.data(), ctx->d_mask.get(), mask_bytes,
                                cudaMemcpyDeviceToHost, s) != cudaSuccess) return -2;
        } else {
            uint8_t* d_pred_mask = (uint8_t*)ctx->engine.getBuffer("pred_mask");
            if (!d_pred_mask) return -2;
            if (cudaMemcpyAsync(ctx->h_mask.data(), d_pred_mask, mask_bytes,
                                cudaMemcpyDeviceToHost, s) != cudaSuccess) return -2;
        }

        float* d_score = (float*)ctx->engine.getBuffer("pred_score");
        uint8_t* d_label = (uint8_t*)ctx->engine.getBuffer("pred_label");
        uint8_t lb = 0;
        if (cudaMemcpyAsync(score_out, d_score, sizeof(float),
                            cudaMemcpyDeviceToHost, s) != cudaSuccess) return -2;
        if (cudaMemcpyAsync(&lb, d_label, sizeof(uint8_t),
                            cudaMemcpyDeviceToHost, s) != cudaSuccess) return -2;
        if (cudaStreamSynchronize(s) != cudaSuccess) return -2;

        *label_out = lb ? 1 : 0;
        std::memcpy(mask_out, ctx->h_mask.data(), mask_bytes);
        return 0;
    } catch (...) {
        return -3;
    }
}

int lmr_preprocess_debug(LmrContext* ctx, const uint8_t* bgr, int high_w, int high_h,
                         float* out_chw) {
    if (!ctx || !bgr || !out_chw || high_w <= 0 || high_h <= 0) return -1;
    try {
        const int prep = preprocess_frame_to_input(ctx, bgr, high_w, high_h);
        if (prep != 0) return prep;

        const size_t expected_bytes = (size_t)ctx->input_w * ctx->input_h * 3 * sizeof(float);
        const size_t input_bytes = ctx->engine.getInputSize();
        void* d_engine_input = ctx->engine.inputDevicePtr();
        if (!d_engine_input || input_bytes != expected_bytes ||
            !ctx->d_trt_input.get()) return -2;

        // Mirror lmr_infer(): the preprocessing kernel fills the staging buffer and
        // TrtEngine::infer() copies it into the engine's bound input tensor. Do the
        // same D2D copy here, then read back the engine input tensor so the debug
        // output is byte-identical to what the network would consume.
        if (cudaMemcpyAsync(d_engine_input, ctx->d_trt_input.get(), input_bytes,
                            cudaMemcpyDeviceToDevice, ctx->stream) != cudaSuccess) return -2;
        if (cudaMemcpyAsync(out_chw, d_engine_input, input_bytes,
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -2;
        if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -2;
        return 0;
    } catch (...) {
        return -3;
    }
}

void lmr_set_mask_mode(LmrContext* ctx, int mode) {
    if (ctx) ctx->mask_mode = (mode == 1) ? 1 : 0;
}

void lmr_destroy(LmrContext* ctx) {
    if (!ctx) return;
    if (ctx->stream) {
        cudaStreamSynchronize(ctx->stream); // best-effort; ignore failure
        cudaStreamDestroy(ctx->stream);
    }
    delete ctx;
}

} // extern "C"
