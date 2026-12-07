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

/* P4 (2026-12-07): every launcher returns the CUDA error of the launch itself
 * (cudaGetLastError() after the launch) so callers can no longer ignore a
 * failed kernel. cudaSuccess means the launch was enqueued; asynchronous
 * failures still surface on the stream (cudaStreamSynchronize in the caller). */
cudaError_t launchResizeBilinearRGB01(const uint8_t* src, int src_w, int src_h,
                                      float* dst, int dst_w, int dst_h,
                                      cudaStream_t stream, bool skip_normalization);

/* BGR packed -> RGB planar float32, [0,1] scaling (or ImageNet normalization). */
cudaError_t launchLayoutConvertNorm(uint8_t* src, float* dst, int w, int h,
                                    cudaStream_t stream, bool skip_normalization);

/* Place the content rect in the middle of the tensor, replicating edges. */
cudaError_t launchPlacePaddedBGR(const uint8_t* inner, int iw, int ih,
                                 uint8_t* dst, int w, int h, int ox, int oy,
                                 cudaStream_t stream);

#endif  // LMR_PREPROCESS_KERNELS_H
