// P2：融合切片前处理 Kernel
//
// 数据流：GPU 原始 BGR uint8 图像 + GPU TileInfo 数组 -> 模型输入 binding [B,3,M,M]。
// 一个 kernel launch 内完成：Batch 索引、TileInfo 读取、模型像素->切片像素坐标映射、
// ROI 边界约束、双线性插值、边缘复制 Padding、HWC->NCHW、uint8->float、/255。
// 不创建独立切片图像，不做 Stack，不为每张切片分配额外 GPU 缓冲。
#include <cfloat>
#include <cstddef>
#include <cstdint>

#include "limr/tile_kernels.h"

namespace {

using namespace limr::tiling;

// 每个线程处理一个模型空间像素的三个颜色通道；dst 为 NCHW 连续 FP32。
__global__ void tilePreprocessKernel(const uint8_t* __restrict__ src, int src_w, int src_h,
                                     int src_pitch,
                                     const TileInfo* __restrict__ tiles, int batch_size,
                                     int model_w, int model_h,
                                     float* __restrict__ dst) {
    const int per_image = model_h * model_w;
    const int total = batch_size * per_image;
    const int step = blockDim.x * gridDim.x;

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += step) {
        const int b = idx / per_image;
        const int rem = idx - b * per_image;
        const int my = rem / model_w;
        const int mx = rem - my * model_w;

        const TileInfo tile = tiles[b];
        const size_t channel_stride = (size_t)per_image;
        float* dst_pixel =
            dst + (size_t)b * (size_t)3 * channel_stride + (size_t)my * model_w + mx;

        if (tile.tile_width == model_w && tile.tile_height == model_h) {
            // 切片尺寸 == 模型输入尺寸：不做无意义插值，直接按 tile-local 坐标取像素。
            const int ix = clampInt(tile.x + mx, 0, src_w - 1);
            const int iy = clampInt(tile.y + my, 0, src_h - 1);
            const uint8_t* p = src + (size_t)iy * (size_t)src_pitch + (size_t)ix * 3;
            const float inv = 1.0f / 255.0f;
            dst_pixel[0] = (float)p[0] * inv;
            dst_pixel[channel_stride] = (float)p[1] * inv;
            dst_pixel[2 * channel_stride] = (float)p[2] * inv;
        } else {
            const float tx = modelToTileCoord((float)mx, model_w, tile.tile_width);
            const float ty = modelToTileCoord((float)my, model_h, tile.tile_height);
            const float image_x = tileToImageCoord(tx, tile.x, src_w);
            const float image_y = tileToImageCoord(ty, tile.y, src_h);
            dst_pixel[0] = sampleImageBilinear(src, src_pitch, src_w, src_h, image_x, image_y, 0);
            dst_pixel[channel_stride] =
                sampleImageBilinear(src, src_pitch, src_w, src_h, image_x, image_y, 1);
            dst_pixel[2 * channel_stride] =
                sampleImageBilinear(src, src_pitch, src_w, src_h, image_x, image_y, 2);
        }
    }
}

}  // namespace

namespace limr {
namespace tiling {

void launchTilePreprocess(const uint8_t* src, int src_width, int src_height, int src_pitch_bytes,
                          const TileInfo* device_tiles, int batch_size,
                          float* dst, int model_width, int model_height,
                          cudaStream_t stream) {
    if (src == nullptr || device_tiles == nullptr || dst == nullptr || batch_size <= 0 ||
        model_width <= 0 || model_height <= 0) {
        return;
    }
    const int total = batch_size * model_height * model_width;
    const int threads = 256;
    int blocks = (total + threads - 1) / threads;
    if (blocks > 65535) {
        blocks = 65535;  // grid-stride 覆盖剩余像素
    }
    tilePreprocessKernel<<<blocks, threads, 0, stream>>>(
        src, src_width, src_height, src_pitch_bytes, device_tiles, batch_size, model_width,
        model_height, dst);
}

}  // namespace tiling
}  // namespace limr
