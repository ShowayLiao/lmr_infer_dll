#ifndef LMR_INFER_H
#define LMR_INFER_H
#include <stdint.h>

/* Export/import macro for the Windows DLL boundary. On Linux/macOS use
   default visibility; consumers outside this DLL must not define
   LMR_INFER_EXPORTS. */
#ifdef _WIN32
  #ifdef LMR_INFER_EXPORTS
    #define LMR_API __declspec(dllexport)
  #else
    #define LMR_API __declspec(dllimport)
  #endif
#else
  #define LMR_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LmrContext LmrContext;

/* Create inference context: load engine, allocate GPU buffers. Returns NULL on failure. */
LMR_API LmrContext* lmr_create(const char* engine_path,
                               int input_w, int input_h,
                               int model_out_w, int model_out_h,
                               float threshold);

/* Run inference on one frame of contiguous BGR (3-channel interleaved).
   bgr: pointer to BGR memory of width high_w, height high_h.
   mask_out: caller buffer of at least model_out_w*model_out_h bytes,
             written with 0/1 mask (1 = defect).
   score_out/label_out: outputs overall anomaly score and OK/NG label.
   Returns 0 on success, non-zero on failure. */
LMR_API int lmr_infer(LmrContext* ctx,
                      const uint8_t* bgr, int high_w, int high_h,
                      uint8_t* mask_out,
                      float* score_out, int* label_out);

/* Select the defect-mask source.
   mode 0 (default): use the model's own binary mask (pred_mask); threshold is fixed by the model.
   mode 1: threshold the anomaly_map with lmr_create's threshold (adjustable). */
LMR_API void lmr_set_mask_mode(LmrContext* ctx, int mode);

/* P2 A5.2 debug-only entry point: run exactly the same host-side preprocessing as
   lmr_infer (H2D copy -> NPP resize / optional edge-replicated padding -> BGR->RGB
   layout kernel with [0,1] scaling) and copy the resulting engine input tensor back
   to the host.
   bgr: pointer to contiguous BGR memory of width high_w, height high_h.
   out_chw: caller buffer of at least 3*input_h*input_w floats, filled with the
            NCHW tensor that would be handed to TensorRT (channel 0 = R).
   Returns 0 on success, non-zero on failure. This does not run the network. */
LMR_API int lmr_preprocess_debug(LmrContext* ctx,
                                 const uint8_t* bgr, int high_w, int high_h,
                                 float* out_chw);

/* Destroy the context and release all GPU resources. */
LMR_API void lmr_destroy(LmrContext* ctx);

#ifdef __cplusplus
}
#endif
#endif
