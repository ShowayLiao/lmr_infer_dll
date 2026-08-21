#ifndef LMR_INFER_H
#define LMR_INFER_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LmrContext LmrContext;

/* Create inference context: load engine, allocate GPU buffers. Returns NULL on failure. */
LmrContext* lmr_create(const char* engine_path,
                       int input_w, int input_h,
                       int model_out_w, int model_out_h,
                       float threshold);

/* Run inference on one frame of contiguous BGR (3-channel interleaved).
   bgr: pointer to BGR memory of width high_w, height high_h.
   mask_out: caller buffer of at least model_out_w*model_out_h bytes,
             written with 0/1 mask (1 = defect).
   score_out/label_out: outputs overall anomaly score and OK/NG label.
   Returns 0 on success, non-zero on failure. */
int lmr_infer(LmrContext* ctx,
              const uint8_t* bgr, int high_w, int high_h,
              uint8_t* mask_out,
              float* score_out, int* label_out);

/* Destroy the context and release all GPU resources. */
void lmr_destroy(LmrContext* ctx);

#ifdef __cplusplus
}
#endif
#endif
