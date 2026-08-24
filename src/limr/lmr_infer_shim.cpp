#include "limr/lmr_infer.h"
#include "engine/TrtEngine.h"
#include "common/CudaMemory.hpp"
#include <cuda_runtime.h>
#include <npp.h>
#include <nppi.h>
#include <new>
#include <vector>
#include <cstring>

extern void launchLayoutConvertNorm(uint8_t* src, float* dst, int w, int h,
                                    cudaStream_t stream, bool skip_normalization);
extern void launchGenerateMaskFromMap(float* d_map, uint8_t* d_mask, int w, int h,
                                      float threshold, cudaStream_t stream);

namespace {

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
    int mask_mode = 0; // 0 = model's pred_mask (fixed); 1 = threshold anomaly_map (adjustable via threshold)
    DeviceBuffer d_bgr;
    size_t d_bgr_cap = 0; // bytes currently allocated for d_bgr (source image)
    DeviceBuffer d_resized;
    DeviceBuffer d_trt_input;
    DeviceBuffer d_raw_anomaly_map;
    DeviceBuffer d_mask;
    std::vector<uint8_t> h_mask;
};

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

        if (cudaStreamCreate(&ctx->stream) != cudaSuccess) { delete ctx; return nullptr; }
        if (!ctx->engine.load(engine_path, trt::Precision::FP16, input_h, input_w)) {
            cudaStreamDestroy(ctx->stream); delete ctx; return nullptr;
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
        const size_t src_bytes = (size_t)high_w * high_h * 3;
        if (src_bytes > ctx->d_bgr_cap) {
            ctx->d_bgr = make_device_buffer(src_bytes);
            ctx->d_bgr_cap = src_bytes;
        }
        if (cudaMemcpyAsync(ctx->d_bgr.get(), bgr, src_bytes,
                            cudaMemcpyHostToDevice, s) != cudaSuccess) return -2;

        NppStreamContext npp_ctx{};
        if (nppGetStreamContext(&npp_ctx) != NPP_SUCCESS) return -2;
        npp_ctx.hStream = s;
        const NppiSize oSrcSize = { high_w, high_h };
        const NppiRect oSrcROI = { 0, 0, high_w, high_h };
        const NppiSize oDstSize = { ctx->input_w, ctx->input_h };
        const NppiRect oDstROI = { 0, 0, ctx->input_w, ctx->input_h };
        if (nppiResize_8u_C3R_Ctx(
                (const Npp8u*)ctx->d_bgr.get(), high_w * 3, oSrcSize, oSrcROI,
                (Npp8u*)ctx->d_resized.get(), ctx->input_w * 3, oDstSize, oDstROI,
                NPPI_INTER_LINEAR, npp_ctx) != NPP_SUCCESS) return -2;

        launchLayoutConvertNorm((uint8_t*)ctx->d_resized.get(),
                                (float*)ctx->d_trt_input.get(),
                                ctx->input_w, ctx->input_h, s, ctx->skip_normalization);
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
