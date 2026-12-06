#ifndef LMR_PREPROCESS_KERNELS_H
#define LMR_PREPROCESS_KERNELS_H

#include <cstdint>

#include <cuda_runtime.h>

/* P3.1 (2026-12-06): torchvision-aligned resize kernel declarations.
 *
 * The production preprocessing path resized the frame with NPP (8-bit packed
 * BGR, NPPI_INTER_LINEAR) and then converted the BGR 8-bit resized image to
 * RGB float [0,1] CHW. The benchmark-v1 deployment reference instead resizes
 * an already decoded float32 RGB [0,1] image with torchvision
 * Resize(bilinear, antialias=False). The two differ in both the intermediate
 * precision (8-bit round trip) and the sampling convention, so a float32
 * resize that follows torchvision's half-pixel/bilinear convention is provided
 * here. It resizes the uint8 BGR frame to float32 RGB [0,1] CHW in one pass
 * (optional ImageNet normalization) and is therefore a drop-in replacement for
 * the NPP resize + layoutConvertNorm pair.
 */

void launchResizeBilinearRGB01(const uint8_t* src, int src_w, int src_h,
                               float* dst, int dst_w, int dst_h,
                               cudaStream_t stream, bool skip_normalization);

#endif  // LMR_PREPROCESS_KERNELS_H
