// Auto Tiling GPU Kernel 启动入口（P2 融合前处理 / P3 融合拼接）
//
// 所有函数都只负责 launch，不建立额外缓冲、不同步、不检查错误：调用方在同一条 CUDA Stream
// 上依次入队，并在需要结果时统一 cudaStreamSynchronize + 错误检查。
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

#include "limr/tile_geometry.h"

namespace limr {
namespace tiling {

// P2：把原始 BGR uint8 图像 + 当前批次的 TileInfo 直接写成 TensorRT 输入张量 [B,3,M,M]。
//   src              原始图像设备指针（BGR 交错，uint8）
//   src_pitch_bytes  原始图像行 pitch（字节），支持非紧凑行宽
//   device_tiles     当前批次的 TileInfo 设备数组，长度 = batch_size
//   dst              模型输入 binding（FP32，NCHW，连续）
// 每个线程处理一个模型空间像素的三个通道，整批一次 kernel 完成。
void launchTilePreprocess(const uint8_t* src, int src_width, int src_height, int src_pitch_bytes,
                          const TileInfo* device_tiles, int batch_size,
                          float* dst, int model_width, int model_height,
                          cudaStream_t stream);

// P3：把当前批次的异常图 [batch, map_h, map_w] 反向插值并按 Max Fusion 融合到全图异常图。
//   device_tiles     当前批次的 TileInfo 设备数组（tile_id 为全局序号）
//   cols             切片网格列数（tile_id = row * cols + col）
//   device_cover_x/y 每个图像列/行覆盖的切片索引区间，长度 = image_width / image_height
//   full_map         全图浮点异常图 [image_h, image_w]，调用方负责在每帧开始时初始化
// 输出像素驱动：一个线程负责一个原始图像像素，直接对覆盖它的切片取值并取最大。
void launchTileStitch(const float* tile_maps, int map_width, int map_height,
                      const TileInfo* device_tiles, int batch_size, int cols,
                      const TileAxisSpan* device_cover_x,
                      const TileAxisSpan* device_cover_y,
                      int image_width, int image_height, float* full_map,
                      cudaStream_t stream);

// 用固定值填充浮点缓冲（每帧重置融合缓冲用）。
void launchFillFloat(float* dst, size_t count, float value, cudaStream_t stream);

// 统计缓冲中的 NaN/Inf 数量并返回（内部同步）。仅用于调试与测试；生产路径应结合错误状态使用。
int launchCountNonFinite(const float* src, size_t count, cudaStream_t stream);

}  // namespace tiling
}  // namespace limr
