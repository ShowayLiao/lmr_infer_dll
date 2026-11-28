// P3：融合切片后处理 Kernel（反向插值 + Max Fusion）
//
// 数据流：当前批次异常图 [B, Hm, Wm] + TileInfo + 覆盖区间 -> 原始图像尺寸浮点异常图。
// 采用输出像素驱动的 gather 实现：一个线程负责一个原始图像像素，读取覆盖它的所有切片
// 异常值并取最大。这样不同线程不会写同一位置，无需浮点 atomicMax，也天然支持多批次增量融合。
#include <cfloat>
#include <cmath>
#include <cstddef>

#include <math_constants.h>

#include "limr/tile_kernels.h"

namespace {

using namespace limr::tiling;

__global__ void tileStitchKernel(const float* __restrict__ tile_maps, int map_w, int map_h,
                                 const TileInfo* __restrict__ tiles, int batch_size, int cols,
                                 const TileAxisSpan* __restrict__ cover_x,
                                 const TileAxisSpan* __restrict__ cover_y,
                                 int image_w, int image_h, float* __restrict__ full_map) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= image_w || y >= image_h) {
        return;
    }

    const TileAxisSpan cx = cover_x[x];
    const TileAxisSpan cy = cover_y[y];
    if (cx.end <= cx.begin || cy.end <= cy.begin) {
        return;  // 规划保证不会发生；发生时不写入，由 P5 的一致性检查报错
    }

    float best = -FLT_MAX;
    bool contaminated = false;  // 任一有效切片贡献 NaN/Inf 时，整幅结果标记为非有限
    for (int s = 0; s < batch_size; ++s) {
        const TileInfo tile = tiles[s];
        const int ti = tile.tile_id % cols;
        const int tj = tile.tile_id / cols;
        if (ti < cx.begin || ti >= cx.end || tj < cy.begin || tj >= cy.end) {
            continue;  // 该切片不覆盖当前像素
        }

        // 原始图像像素 -> 切片内坐标，并夹到有效区内以排除 Padding 无效区。
        int lx = x - tile.x;
        int ly = y - tile.y;
        lx = clampInt(lx, tile.pad_left, tile.pad_left + tile.valid_width - 1);
        ly = clampInt(ly, tile.pad_top, tile.pad_top + tile.valid_height - 1);

        const float map_x = tileToModelCoord(lx, tile.tile_width, map_w);
        const float map_y = tileToModelCoord(ly, tile.tile_height, map_h);
        const float* map = tile_maps + (size_t)s * (size_t)map_h * (size_t)map_w;
        const float value = sampleMapBilinear(map, map_w, map_h, map_x, map_y);
        if (isnan(value) || isinf(value)) {
            contaminated = true;
        }
        best = value > best ? value : best;
    }

    const size_t out_idx = (size_t)y * (size_t)image_w + x;
    if (contaminated) {
        // 传播非有限结果，交由 P5 的同步检查判定整帧推理失败，而不是静默丢弃。
        full_map[out_idx] = CUDART_NAN_F;
        return;
    }
    if (best > -FLT_MAX) {
        const float previous = full_map[out_idx];
        full_map[out_idx] = best > previous ? best : previous;
    }
}

__global__ void fillFloatKernel(float* __restrict__ dst, size_t count, float value) {
    const size_t step = (size_t)blockDim.x * gridDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += step) {
        dst[i] = value;
    }
}

__global__ void countNonFiniteKernel(const float* __restrict__ src, size_t count,
                                     int* __restrict__ out) {
    const size_t step = (size_t)blockDim.x * gridDim.x;
    int local = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < count; i += step) {
        const float v = src[i];
        if (isnan(v) || isinf(v)) {
            ++local;
        }
    }
    if (local != 0) {
        atomicAdd(out, local);
    }
}

}  // namespace

namespace limr {
namespace tiling {

void launchTileStitch(const float* tile_maps, int map_width, int map_height,
                      const TileInfo* device_tiles, int batch_size, int cols,
                      const TileAxisSpan* device_cover_x,
                      const TileAxisSpan* device_cover_y,
                      int image_width, int image_height, float* full_map,
                      cudaStream_t stream) {
    if (tile_maps == nullptr || device_tiles == nullptr || device_cover_x == nullptr ||
        device_cover_y == nullptr || full_map == nullptr || batch_size <= 0 || cols <= 0 ||
        image_width <= 0 || image_height <= 0) {
        return;
    }
    const dim3 block(16, 16);
    const dim3 grid((unsigned)((image_width + 15) / 16), (unsigned)((image_height + 15) / 16));
    tileStitchKernel<<<grid, block, 0, stream>>>(tile_maps, map_width, map_height, device_tiles,
                                                 batch_size, cols, device_cover_x,
                                                 device_cover_y, image_width, image_height,
                                                 full_map);
}

void launchFillFloat(float* dst, size_t count, float value, cudaStream_t stream) {
    if (dst == nullptr || count == 0) {
        return;
    }
    const int threads = 256;
    int blocks = (int)((count + (size_t)threads - 1) / (size_t)threads);
    if (blocks > 65535) {
        blocks = 65535;
    }
    fillFloatKernel<<<blocks, threads, 0, stream>>>(dst, count, value);
}

int launchCountNonFinite(const float* src, size_t count, cudaStream_t stream) {
    if (src == nullptr || count == 0) {
        return 0;
    }
    int* device_count = nullptr;
    if (cudaMalloc(&device_count, sizeof(int)) != cudaSuccess) {
        return -1;
    }
    if (cudaMemsetAsync(device_count, 0, sizeof(int), stream) != cudaSuccess) {
        cudaFree(device_count);
        return -1;
    }
    const int threads = 256;
    int blocks = (int)((count + (size_t)threads - 1) / (size_t)threads);
    if (blocks > 65535) {
        blocks = 65535;
    }
    countNonFiniteKernel<<<blocks, threads, 0, stream>>>(src, count, device_count);

    int host_count = 0;
    const cudaError_t copy_status =
        cudaMemcpyAsync(&host_count, device_count, sizeof(int), cudaMemcpyDeviceToHost, stream);
    const cudaError_t sync_status = cudaStreamSynchronize(stream);
    cudaFree(device_count);
    if (copy_status != cudaSuccess || sync_status != cudaSuccess) {
        return -1;
    }
    return host_count;
}

}  // namespace tiling
}  // namespace limr
