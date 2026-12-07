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

/* P4 (2026-12-07): process-wide last-error slot for the C ABI.
 *
 * The existing entry points keep their signatures and return NULL / non-zero on
 * failure; these accessors expose the concrete reason (invalid argument, engine
 * shape mismatch, CUDA failure, ...) without changing that interface. The slot
 * records the most recent lmr_create()/lmr_infer()/lmr_preprocess_debug()
 * failure (a successful lmr_create() clears it) and is intentionally simple:
 * one process-wide value, so concurrent callers must not rely on it. It is
 * diagnostic only and every error is also printed to stderr with its code. */
#define LMR_MAX_INPUT_DIMENSION 16384

enum LmrErrorCode {
    LMR_ERR_NONE = 0,
    LMR_ERR_INVALID_ARG = 1,       /* bad pointer / non-positive or too large dimension */
    LMR_ERR_ENGINE_MISMATCH = 2,   /* caller dimensions disagree with the engine shapes */
    LMR_ERR_CUDA_INIT = 3,         /* CUDA runtime / kernel launch / copy failure */
    LMR_ERR_ENGINE_LOAD = 4,       /* engine file could not be loaded or deserialized */
    LMR_ERR_TENSOR_CONTRACT = 5,   /* required output tensor missing / wrong dtype / wrong dims */
    LMR_ERR_OUT_OF_MEMORY = 6,     /* host or device allocation failed */
    LMR_ERR_INTERNAL = 7           /* unexpected exception; should not happen */
};

/* Reason for the most recent failure (LMR_ERR_NONE when the last call succeeded). */
LMR_API int lmr_last_error(void);
/* Human-readable message for lmr_last_error(); never NULL, "" when no error. */
LMR_API const char* lmr_last_error_message(void);

/* Destroy the context and release all GPU resources. */
LMR_API void lmr_destroy(LmrContext* ctx);

#ifdef __cplusplus
}
#endif
#endif
