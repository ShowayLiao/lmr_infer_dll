// Auto Tiling 几何契约（P1 CPU 规划 / P2 融合前处理 / P3 融合拼接共用）
//
// 该头文件只包含 POD 结构与纯函数坐标数学，不依赖 CUDA 运行时、OpenCV 或 STL 容器，
// 以便同时被 .cu（GPU 端）、.cpp（CPU 规划）与测试参考实现引用。所有坐标约定见下方注释，
// 三处实现必须保持完全一致，否则拼接会出现半个像素级的错位。
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define LMR_TILE_HD __host__ __device__
#else
#define LMR_TILE_HD
#endif

namespace limr {
namespace tiling {

// 合法性上限，仅用于拒绝非法输入与整数溢出，不是功能约束。
constexpr int kMaxImageSize = 32768;
constexpr int kMaxTileSize = 8192;
constexpr int kMaxModelSize = 4096;
constexpr int kMaxTilesPerBatch = 1024;
constexpr int kMaxTotalTiles = 262144;
constexpr int kOverlapPpmScale = 1000000;

// 单个切片在原始图像坐标系中的几何描述。
//
// 约定：
//   * 切片为 T x T 的正方形，(x, y) 为切片左上角在原始图像中的坐标，允许为负（Padding）
//     或越过图像右/下边界（图像尺寸小于切片尺寸时的居中 Padding）。
//   * 有效区 = 切片与原始图像的相交区域：
//         valid_begin_x = max(0, x)，valid_end_x = min(image_width, x + tile_width)
//     pad_left / pad_top 为有效区相对切片左上角的偏移（恒 >= 0）。
//   * tile_id 为全局切片序号，按行优先排列：tile_id = row * cols + col。
struct TileInfo {
    int x = 0;             // 切片左上角 X（原始图像坐标系，可为负）
    int y = 0;             // 切片左上角 Y（原始图像坐标系，可为负）
    int tile_width = 0;    // 切片宽度 T
    int tile_height = 0;   // 切片高度 T
    int valid_width = 0;   // 有效区宽度
    int valid_height = 0;  // 有效区高度
    int pad_left = 0;      // 有效区左边界相对切片左上角的偏移
    int pad_top = 0;       // 有效区上边界相对切片左上角的偏移
    int tile_id = 0;       // 全局切片序号（行优先）
};

// 某个坐标轴上覆盖某像素的切片索引闭开区间 [begin, end)。
// 切片在该轴上的原点单调递增，因此覆盖关系必然是连续区间。
struct TileAxisSpan {
    int begin = 0;
    int end = 0;
};

// 归一化后的切片配置：浮点重叠比例换算为 ppm 整数，便于缓存比较与跨进程/GPU 传递。
struct TileConfig {
    int tile_size = 300;               // 原始图像坐标下的切片边长 T
    int overlap_ratio_ppm = 250000;    // 最低重叠比例 r * 1e6（25% = 250000）
    int model_width = 224;             // 模型输入宽 M
    int model_height = 224;            // 模型输入高 M
    int max_batch = 32;                // 单次 TensorRT 推理允许的最大切片数

    float overlapRatio() const { return (float)overlap_ratio_ppm * 1e-6f; }
};

LMR_TILE_HD inline int clampInt(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

LMR_TILE_HD inline float clampFloat(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// 线性插值，两个端点同权（与双线性拆解的实现保持一致的运算顺序）。
LMR_TILE_HD inline float lerp(float a, float b, float t) {
    return a + (b - a) * t;
}

// 向下取整的整数除法（b > 0）。
LMR_TILE_HD inline int floorDiv(int a, int b) {
    int q = a / b;
    int r = a % b;
    return (r != 0 && r < 0) ? q - 1 : q;
}

// 轴方向最小步长：max_stride = floor(T * (1 - r))。
// 使用 ppm 整数运算，保证同一配置在任何平台上得到同一步长（避免浮点漂移导致切片数变化）。
LMR_TILE_HD inline int computeTileStride(int tile_size, int overlap_ratio_ppm) {
    if (tile_size <= 0 || overlap_ratio_ppm < 0 || overlap_ratio_ppm >= kOverlapPpmScale) {
        return 0;
    }
    const int64_t stride =
        (int64_t)tile_size * (int64_t)(kOverlapPpmScale - overlap_ratio_ppm) / kOverlapPpmScale;
    return stride <= 0 ? 0 : (int)stride;
}

// 轴方向切片数量：
//   length <= T : 1
//   否则        : ceil((length - T) / stride) + 1
LMR_TILE_HD inline int computeTileCount(int length, int tile_size, int stride) {
    if (length <= 0 || tile_size <= 0) {
        return 0;
    }
    if (length <= tile_size) {
        return 1;
    }
    if (stride <= 0) {
        return -1;
    }
    return (length - tile_size + stride - 1) / stride + 1;
}

// 轴方向第 index 个切片的原点：
//   count == 1 且 length > T : 0（首片与图像起点对齐）
//   count == 1 且 length <= T: 居中，origin = floor((length - T) / 2)
//   count > 1                : round(index * (length - T) / (count - 1))，首尾严格对齐
// 使用 int64 四舍五入整数运算，避免浮点取整误差破坏首尾对齐。
LMR_TILE_HD inline int computeTileOrigin(int index, int length, int tile_size, int count) {
    if (count <= 1) {
        return tile_size >= length ? floorDiv(length - tile_size, 2) : 0;
    }
    const int64_t span = (int64_t)length - tile_size;
    const int64_t num = (int64_t)index * span + (count - 1) / 2;
    return (int)(num / (count - 1));
}

// 计算有效区 [valid_begin, valid_end)；返回 false 表示切片与图像没有交集。
LMR_TILE_HD inline bool computeValidRange(int origin, int tile_size, int length,
                                          int* valid_begin, int* valid_end) {
    const int vb = origin > 0 ? origin : 0;
    const int ve = (origin + tile_size < length) ? (origin + tile_size) : length;
    *valid_begin = vb;
    *valid_end = ve;
    return ve > vb;
}

// 计算覆盖原始图像像素 u 的切片索引区间（供 CPU 规划预计算，再由 P3 消费）。
// origins 必须按升序排列；count 为该轴切片数。
LMR_TILE_HD inline TileAxisSpan computeCoverSpan(const int* origins, int count,
                                                 int tile_size, int u) {
    TileAxisSpan span{0, 0};
    if (count <= 0) {
        return span;
    }
    int lo = 0;
    int hi = 0;
    while (hi < count && origins[hi] <= u) {
        ++hi;
    }
    while (lo < count && origins[lo] + tile_size - 1 < u) {
        ++lo;
    }
    if (lo < hi) {
        span.begin = lo;
        span.end = hi;
    }
    return span;
}

// ---------------------------------------------------------------------------
// 前向映射：模型空间像素中心 -> 切片内连续坐标 -> 原始图像连续坐标 -> 双线性索引
// ---------------------------------------------------------------------------

// 模型坐标（像素中心 m）映射到切片内连续坐标：
//   t = (m + 0.5) * T / M - 0.5，clamp 到 [0, T-1]
LMR_TILE_HD inline float modelToTileCoord(float model_coord, int model_size, int tile_size) {
    const float t = (model_coord + 0.5f) * (float)tile_size / (float)model_size - 0.5f;
    return clampFloat(t, 0.0f, (float)(tile_size - 1));
}

// 切片内连续坐标映射到原始图像连续坐标，clamp 到 [0, length-1]。
// clamp 即实现"边缘复制 Padding"：越界坐标夹到图像边界，等价于 padded image 的 replicate 边界。
LMR_TILE_HD inline float tileToImageCoord(float tile_coord, int origin, int length) {
    return clampFloat((float)origin + tile_coord, 0.0f, (float)(length - 1));
}

// 连续坐标 -> 双线性采样索引与权重。coord 必须已经 clamp 到 [0, size-1]。
LMR_TILE_HD inline void bilinearCoeffs(float coord, int size,
                                       int* i0, int* i1, float* frac) {
    int a = (int)coord;
    if (a > size - 1) {
        a = size - 1;
    }
    if (a < 0) {
        a = 0;
    }
    int b = a + 1;
    if (b > size - 1) {
        b = size - 1;
    }
    *i0 = a;
    *i1 = b;
    *frac = coord - (float)a;
}

// 从 uint8 BGR 图像（行 pitch 以字节计，通道交错）双线性采样单个通道并归一化到 [0,1]。
// 采样坐标必须已经 clamp 到图像范围内（调用方负责，见 tileToImageCoord）。
LMR_TILE_HD inline float sampleImageBilinear(const uint8_t* src, int pitch, int width, int height,
                                             float image_x, float image_y, int channel) {
    int x0 = 0;
    int x1 = 0;
    int y0 = 0;
    int y1 = 0;
    float fx = 0.0f;
    float fy = 0.0f;
    bilinearCoeffs(image_x, width, &x0, &x1, &fx);
    bilinearCoeffs(image_y, height, &y0, &y1, &fy);

    const uint8_t* row0 = src + (size_t)y0 * (size_t)pitch;
    const uint8_t* row1 = src + (size_t)y1 * (size_t)pitch;
    const int c = channel * 1;
    const float v00 = (float)row0[x0 * 3 + c];
    const float v01 = (float)row0[x1 * 3 + c];
    const float v10 = (float)row1[x0 * 3 + c];
    const float v11 = (float)row1[x1 * 3 + c];

    const float top = lerp(v00, v01, fx);
    const float bottom = lerp(v10, v11, fx);
    return lerp(top, bottom, fy) * (1.0f / 255.0f);
}

// ---------------------------------------------------------------------------
// 反向映射：原始图像像素 -> 切片内坐标（有效区） -> 异常图连续坐标 -> 双线性采样
// ---------------------------------------------------------------------------

// 切片内整数坐标映射到模型/异常图空间连续坐标：
//   m = (t + 0.5) * M / T - 0.5，clamp 到 [0, M-1]
LMR_TILE_HD inline float tileToModelCoord(int tile_local, int tile_size, int model_size) {
    const float m = ((float)tile_local + 0.5f) * (float)model_size / (float)tile_size - 0.5f;
    return clampFloat(m, 0.0f, (float)(model_size - 1));
}

// 从 [map_h, map_w] 单通道浮点异常图双线性采样。map_x/map_y 必须已 clamp。
LMR_TILE_HD inline float sampleMapBilinear(const float* map, int map_width, int map_height,
                                           float map_x, float map_y) {
    int x0 = 0;
    int x1 = 0;
    int y0 = 0;
    int y1 = 0;
    float fx = 0.0f;
    float fy = 0.0f;
    bilinearCoeffs(map_x, map_width, &x0, &x1, &fx);
    bilinearCoeffs(map_y, map_height, &y0, &y1, &fy);

    const float v00 = map[(size_t)y0 * (size_t)map_width + x0];
    const float v01 = map[(size_t)y0 * (size_t)map_width + x1];
    const float v10 = map[(size_t)y1 * (size_t)map_width + x0];
    const float v11 = map[(size_t)y1 * (size_t)map_width + x1];

    const float top = lerp(v00, v01, fx);
    const float bottom = lerp(v10, v11, fx);
    return lerp(top, bottom, fy);
}

}  // namespace tiling
}  // namespace limr
