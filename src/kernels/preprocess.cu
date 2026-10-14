#include <cuda_runtime.h>
#include <cstdint>

__global__ void layoutConvertNormKernel(uint8_t* src, float* dst, int w, int h, bool skip_normalization) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < w && y < h) {
        int src_idx = (y * w + x) * 3;
        
        if (skip_normalization) {
            // Only do layout conversion, no normalization
            float scale = 1.0f / 255.0f;
            dst[0 * h * w + y * w + x] = (float)src[src_idx + 0] * scale;
            dst[1 * h * w + y * w + x] = (float)src[src_idx + 1] * scale;
            dst[2 * h * w + y * w + x] = (float)src[src_idx + 2] * scale;
        } else {
            // Do both layout conversion and normalization
            float scale = 1.0f / 255.0f;
            float mean_r = 0.485f;
            float mean_g = 0.456f;
            float mean_b = 0.406f;
            float std_r = 0.229f;
            float std_g = 0.224f;
            float std_b = 0.225f;
            
            dst[0 * h * w + y * w + x] = ((float)src[src_idx + 0] * scale - mean_r) / std_r;
            dst[1 * h * w + y * w + x] = ((float)src[src_idx + 1] * scale - mean_g) / std_g;
            dst[2 * h * w + y * w + x] = ((float)src[src_idx + 2] * scale - mean_b) / std_b;
        }
    }
}

void launchLayoutConvertNorm(uint8_t* src, float* dst, int w, int h, cudaStream_t stream, bool skip_normalization) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);

    layoutConvertNormKernel<<<grid, block, 0, stream>>>(src, dst, w, h, skip_normalization);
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

void launchPlacePaddedBGR(const uint8_t* inner, int iw, int ih,
                          uint8_t* dst, int w, int h, int ox, int oy, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    placePaddedBGRKernel<<<grid, block, 0, stream>>>(inner, iw, ih, dst, w, h, ox, oy);
}
