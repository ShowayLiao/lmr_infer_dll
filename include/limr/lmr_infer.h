#ifndef LMR_INFER_H
#define LMR_INFER_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LmrContext LmrContext;

/* 创建推理上下文：加载引擎、分配 GPU 缓冲。失败返回 NULL。 */
LmrContext* lmr_create(const char* engine_path,
                       int input_w, int input_h,
                       int model_out_w, int model_out_h,
                       float threshold);

/* 对一帧连续 BGR（3 通道交错）推理。
   bgr: 指向宽 high_w、高 high_h 的 BGR 内存。
   mask_out: 调用者缓冲，至少 model_out_w*model_out_h 字节，写 0/1 mask（1=缺陷）。
   score_out/label_out: 输出整体异常分数与 OK/NG 标签。
   返回 0 成功，非 0 失败。 */
int lmr_infer(LmrContext* ctx,
              const uint8_t* bgr, int high_w, int high_h,
              uint8_t* mask_out,
              float* score_out, int* label_out);

/* 释放上下文与所有 GPU 资源。 */
void lmr_destroy(LmrContext* ctx);

#ifdef __cplusplus
}
#endif
#endif
