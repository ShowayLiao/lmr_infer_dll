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

struct LmrContext {
    trt::TrtEngine engine;
    cudaStream_t stream = nullptr;
    int input_w = 0, input_h = 0;
    int model_out_w = 0, model_out_h = 0;
    float threshold = 0.5f;
    bool skip_normalization = false; // training uses ImageNet norm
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
    if (!engine_path || input_w <= 0 || input_h <= 0) return nullptr;
    LmrContext* ctx = new (std::nothrow) LmrContext();
    if (!ctx) return nullptr;
    ctx->input_w = input_w;
    ctx->input_h = input_h;
    ctx->model_out_w = model_out_w;
    ctx->model_out_h = model_out_h;
    ctx->threshold = threshold;
    try {
        if (cudaStreamCreate(&ctx->stream) != cudaSuccess) { delete ctx; return nullptr; }
        if (!ctx->engine.load(engine_path, trt::Precision::FP16, input_h, input_w)) {
            cudaStreamDestroy(ctx->stream); delete ctx; return nullptr;
        }
        const trt::Binding* map_binding = ctx->engine.getTensorInfo("anomaly_map");
        if (!map_binding || map_binding->type != nvinfer1::DataType::kFLOAT) {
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
        if (ctx->stream) cudaStreamDestroy(ctx->stream);
        delete ctx;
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
        const size_t out_bytes = (size_t)ctx->model_out_w * ctx->model_out_h * sizeof(float);
        if (!d_map || cudaMemcpyAsync(ctx->d_raw_anomaly_map.get(), d_map, out_bytes,
                                      cudaMemcpyDeviceToDevice, s) != cudaSuccess) return -2;
        launchGenerateMaskFromMap((float*)ctx->d_raw_anomaly_map.get(),
                                  (uint8_t*)ctx->d_mask.get(),
                                  ctx->model_out_w, ctx->model_out_h, ctx->threshold, s);
        const size_t mask_bytes = (size_t)ctx->model_out_w * ctx->model_out_h;
        if (cudaMemcpyAsync(ctx->h_mask.data(), ctx->d_mask.get(), mask_bytes,
                            cudaMemcpyDeviceToHost, s) != cudaSuccess) return -2;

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

void lmr_destroy(LmrContext* ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    delete ctx;
}

} // extern "C"
