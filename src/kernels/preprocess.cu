#include <cuda_runtime.h>
#include <cstdint>

#include "limr/preprocess_kernels.h"

// P2 A5.1 (2026-12-06): the caller passes contiguous BGR (B at byte 0), while the
// benchmark-v1 algorithm graph normalizes as if fed RGB (channel 0 = R). The DLL
// must therefore convert the channel order here: plan 0 = R, 1 = G, 2 = B.
__global__ void layoutConvertNormKernel(uint8_t* src, float* dst, int w, int h, bool skip_normalization) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        const int src_idx = (y * w + x) * 3;
        const int plane = h * w;
        const int dst_idx = y * w + x;

        const float b = (float)src[src_idx + 0];
        const float g = (float)src[src_idx + 1];
        const float r = (float)src[src_idx + 2];
        const float scale = 1.0f / 255.0f;

        if (skip_normalization) {
            // Only layout conversion (BGR -> RGB) and [0,1] scaling, no mean/std.
            // The production path (skip_normalization = true) lands here: the graph
            // applies ImageNet mean/std internally.
            dst[0 * plane + dst_idx] = r * scale;
            dst[1 * plane + dst_idx] = g * scale;
            dst[2 * plane + dst_idx] = b * scale;
        } else {
            // Layout conversion + ImageNet normalization; mean/std follow the RGB
            // plane order of the destination.
            const float mean_r = 0.485f;
            const float mean_g = 0.456f;
            const float mean_b = 0.406f;
            const float std_r = 0.229f;
            const float std_g = 0.224f;
            const float std_b = 0.225f;

            dst[0 * plane + dst_idx] = (r * scale - mean_r) / std_r;
            dst[1 * plane + dst_idx] = (g * scale - mean_g) / std_g;
            dst[2 * plane + dst_idx] = (b * scale - mean_b) / std_b;
        }
    }
}

cudaError_t launchLayoutConvertNorm(uint8_t* src, float* dst, int w, int h, cudaStream_t stream, bool skip_normalization) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);

    layoutConvertNormKernel<<<grid, block, 0, stream>>>(src, dst, w, h, skip_normalization);
    // P4 (2026-12-07): report the launch error instead of silently continuing.
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// 20261014 padded input placement.
//
// The deployed engines carry the training-time preprocessing inside the graph
// (/pre_processor/export_transform in the ONNX): whatever tensor it is handed,
// the engine first resizes it to 8/7 of its size and then keeps only the central
// 7/8 of that (768 -> crop 672 for the 672 engines, 1280 -> crop 1120 for the
// 1120 one). The network therefore never sees the outer 1/16 margin on each
// side of the tensor - it only sees the central 7/8 of it.
//
// Feeding the engine a plainly stretched frame therefore makes the mask cover
// just that central part, which the caller's upscale (mask -> whole frame) turns
// into a mask magnified by 8/7 about the frame centre.
//
// The fix is to stretch the frame into the central 7/8 of the tensor: the engine
// scales it by 8/7, which lands exactly on the crop window, so the network sees
// the whole frame and the mask maps 1:1 back onto it. The margin left around the
// content is filled by replicating the content edge, so the half-pixel sample the
// engine's resize takes across the crop boundary still lands on real content.
//
// If an engine without that built-in crop ever has to be supported, passing
// inner == the whole tensor (offset 0) degenerates to the previous behaviour.
// ---------------------------------------------------------------------------
__global__ void placePaddedBGRKernel(const uint8_t* inner, int iw, int ih,
                                     uint8_t* dst, int w, int h, int ox, int oy) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        // clamp into the content rect: inside it the copy is 1:1, outside it
        // replicates the nearest content row/column
        int sx = x - ox;
        sx = (sx < 0) ? 0 : (sx >= iw ? iw - 1 : sx);
        int sy = y - oy;
        sy = (sy < 0) ? 0 : (sy >= ih ? ih - 1 : sy);

        int s = (sy * iw + sx) * 3;
        int d = (y * w + x) * 3;
        dst[d] = inner[s];
        dst[d + 1] = inner[s + 1];
        dst[d + 2] = inner[s + 2];
    }
}

cudaError_t launchPlacePaddedBGR(const uint8_t* inner, int iw, int ih,
                                 uint8_t* dst, int w, int h, int ox, int oy, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    placePaddedBGRKernel<<<grid, block, 0, stream>>>(inner, iw, ih, dst, w, h, ox, oy);
    // P4 (2026-12-07): report the launch error instead of silently continuing.
    return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// P3.1 (2026-12-06) torchvision-aligned bilinear resize.
//
// benchmark-v1 exports its preprocessing graph as Resize(bilinear) -> Normalize,
// but the exported graph cannot carry antialiasing, so the deployment reference
// tensor is produced by torchvision Resize(bilinear, antialias=False) on a
// float32 RGB [0,1] image (see
// F:\p1_e2e\LiMR-\src\anomalib\pre_processing\utils\transform.py,
// disable_antialiasing()). The P2 DLL path instead resized 8-bit packed BGR
// with NPP and converted the channel order afterwards, which differs from the
// reference in two independent ways: (a) the resize output is rounded to 8 bit
// before it is scaled to [0,1], and (b) NPP's sampling grid is not the
// torchvision half-pixel convention.
//
// This kernel reproduces torchvision's antialias=False bilinear resize:
//   scale   = input_size / output_size
//   source  = max((dst + 0.5) * scale - 0.5, 0)
//   idx0    = floor(source); idx1 = min(idx0 + 1, size - 1)
//   lambda  = source - idx0
//   value   = (1 - ly) * ((1 - lx) * v00 + lx * v01)
//           + ly * ((1 - lx) * v10 + lx * v11)
// with the uint8 BGR source scaled by 1/255 before interpolation, then written
// as packed-to-planar RGB with optional ImageNet normalization. This mirrors
// PyTorch's upsample_bilinear2d CUDA kernel for align_corners=False.
// ---------------------------------------------------------------------------
__global__ void resizeBilinearRGB01Kernel(const uint8_t* __restrict__ src, int src_w, int src_h,
                                          float* __restrict__ dst, int dst_w, int dst_h,
                                          bool skip_normalization) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) {
        return;
    }

    const float scale_x = (float)src_w / (float)dst_w;
    const float scale_y = (float)src_h / (float)dst_h;
    float sx = (x + 0.5f) * scale_x - 0.5f;
    float sy = (y + 0.5f) * scale_y - 0.5f;
    sx = sx < 0.0f ? 0.0f : sx;
    sy = sy < 0.0f ? 0.0f : sy;

    const int x0 = (int)sx;
    const int y0 = (int)sy;
    const int x1 = (x0 < src_w - 1) ? x0 + 1 : x0;
    const int y1 = (y0 < src_h - 1) ? y0 + 1 : y0;
    const float lx = sx - (float)x0;
    const float ly = sy - (float)y0;

    const int i00 = (y0 * src_w + x0) * 3;
    const int i01 = (y0 * src_w + x1) * 3;
    const int i10 = (y1 * src_w + x0) * 3;
    const int i11 = (y1 * src_w + x1) * 3;

    const float inv255 = 1.0f / 255.0f;
    const float b00 = (float)src[i00 + 0] * inv255;
    const float g00 = (float)src[i00 + 1] * inv255;
    const float r00 = (float)src[i00 + 2] * inv255;
    const float b01 = (float)src[i01 + 0] * inv255;
    const float g01 = (float)src[i01 + 1] * inv255;
    const float r01 = (float)src[i01 + 2] * inv255;
    const float b10 = (float)src[i10 + 0] * inv255;
    const float g10 = (float)src[i10 + 1] * inv255;
    const float r10 = (float)src[i10 + 2] * inv255;
    const float b11 = (float)src[i11 + 0] * inv255;
    const float g11 = (float)src[i11 + 1] * inv255;
    const float r11 = (float)src[i11 + 2] * inv255;

    const float w0x = 1.0f - lx;
    const float w1y = 1.0f - ly;
    const float r = w1y * (w0x * r00 + lx * r01) + ly * (w0x * r10 + lx * r11);
    const float g = w1y * (w0x * g00 + lx * g01) + ly * (w0x * g10 + lx * g11);
    const float b = w1y * (w0x * b00 + lx * b01) + ly * (w0x * b10 + lx * b11);

    const int plane = dst_h * dst_w;
    const int dst_idx = y * dst_w + x;
    if (skip_normalization) {
        dst[0 * plane + dst_idx] = r;
        dst[1 * plane + dst_idx] = g;
        dst[2 * plane + dst_idx] = b;
    } else {
        dst[0 * plane + dst_idx] = (r - 0.485f) / 0.229f;
        dst[1 * plane + dst_idx] = (g - 0.456f) / 0.224f;
        dst[2 * plane + dst_idx] = (b - 0.406f) / 0.225f;
    }
}

cudaError_t launchResizeBilinearRGB01(const uint8_t* src, int src_w, int src_h,
                                      float* dst, int dst_w, int dst_h,
                                      cudaStream_t stream, bool skip_normalization) {
    dim3 block(16, 16);
    dim3 grid((dst_w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y);
    resizeBilinearRGB01Kernel<<<grid, block, 0, stream>>>(src, src_w, src_h, dst, dst_w, dst_h, skip_normalization);
    // P4 (2026-12-07): report the launch error instead of silently continuing.
    return cudaGetLastError();
}
