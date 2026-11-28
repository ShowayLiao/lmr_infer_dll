// Auto Tiling P1：CPU 切片规划
//
// 本模块只做 CPU 侧的几何规划，不依赖 CUDA / TensorRT，可在任意测试进程中单独运行。
// 规划结果（TilePlan）是 CPU 规划、GPU 前处理（P2）与 GPU 拼接（P3）共享的唯一几何来源。
#pragma once

#include <cstdint>
#include <vector>

#include "limr/tile_geometry.h"

namespace limr {
namespace tiling {

// 规划状态码。只有 kOk 表示 plan 有效。
enum class TileStatus {
    kOk = 0,
    kInvalidImageSize,
    kInvalidTileSize,
    kInvalidOverlap,
    kInvalidModelSize,
    kInvalidBatchSize,
    kTooManyTiles,
    kInternalError,
};

const char* tileStatusToString(TileStatus status);

// 一次推理的切片分组：tiles[first_tile, first_tile + count)。
struct TileBatch {
    int first_tile = 0;
    int count = 0;
};

// 完整切片计划。所有字段在构造后即固定，逐帧推理时只读。
struct TilePlan {
    int image_width = 0;
    int image_height = 0;
    TileConfig config;  // 归一化后的配置副本（含 ppm 重叠比例）

    int cols = 0;  // X 轴切片数
    int rows = 0;  // Y 轴切片数
    int stride_x = 0;
    int stride_y = 0;
    int nominal_model_overlap = 0;  // r * min(model_w, model_h)，仅用于诊断/日志

    std::vector<TileInfo> tiles;       // 行优先，tile_id = row * cols + col
    std::vector<TileBatch> batches;    // 按 max_batch 分组，末批可小于 max_batch
    std::vector<TileAxisSpan> cover_x; // 每个图像列覆盖的切片列区间
    std::vector<TileAxisSpan> cover_y; // 每个图像行覆盖的切片行区间

    int tileCount() const { return (int)tiles.size(); }
    int batchCount() const { return (int)batches.size(); }
    bool empty() const { return tiles.empty(); }
};

bool sameTileConfig(const TileConfig& a, const TileConfig& b);

// 切片规划器。plan() 每次重新规划；planCached() 在图像尺寸与配置都未变化时复用上次结果。
// 该类不持有任何全局状态，可被单个推理上下文独占使用（非线程安全）。
class TilePlanner {
public:
    TileStatus plan(int image_width, int image_height, const TileConfig& config);
    TileStatus planCached(int image_width, int image_height, const TileConfig& config,
                          bool* cache_hit);

    const TilePlan& plan() const { return plan_; }
    const char* lastError() const { return last_error_; }
    void invalidate();

private:
    TilePlan plan_;
    TileConfig last_config_{};
    int last_image_width_ = 0;
    int last_image_height_ = 0;
    bool has_cache_ = false;
    const char* last_error_ = "";
};

// 供测试与外部复用的单步计算入口。
int computeTileStrideForTest(int tile_size, int overlap_ratio_ppm);
int computeTileCountForTest(int length, int tile_size, int stride);
int computeTileOriginForTest(int index, int length, int tile_size, int count);

}  // namespace tiling
}  // namespace limr
