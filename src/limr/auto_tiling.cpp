#include "limr/auto_tiling.h"

#include <utility>

namespace limr {
namespace tiling {
namespace {

// 计算某个坐标轴上的覆盖区间表。origins 单调递增，切片在该轴上连续覆盖整幅图像。
bool buildCoverSpans(const std::vector<int>& origins, int tile_size, int length,
                     std::vector<TileAxisSpan>* spans) {
    if (origins.empty() || length <= 0) {
        return false;
    }
    const int count = (int)origins.size();
    spans->assign((size_t)length, TileAxisSpan{0, 0});

    int lo = 0;
    int hi = 0;
    for (int u = 0; u < length; ++u) {
        while (hi < count && origins[hi] <= u) {
            ++hi;
        }
        while (lo < count && origins[lo] + tile_size - 1 < u) {
            ++lo;
        }
        if (lo >= hi) {
            return false;  // 该像素没有任何切片覆盖，规划自相矛盾
        }
        (*spans)[u].begin = lo;
        (*spans)[u].end = hi;
    }
    return true;
}

// 校验一个轴上的切片原点序列：首尾严格对齐、相邻间距不超过最小步长。
bool validateOrigins(const std::vector<int>& origins, int length, int tile_size, int stride) {
    if (origins.empty()) {
        return false;
    }
    if ((int)origins.size() == 1) {
        if (length > tile_size) {
            return origins[0] == 0;
        }
        return true;  // 小图居中，原点为负属于合法 Padding
    }
    if (origins.front() != 0 || origins.back() != length - tile_size) {
        return false;
    }
    for (size_t i = 1; i < origins.size(); ++i) {
        const int step = origins[i] - origins[i - 1];
        if (step <= 0 || step > stride) {
            return false;
        }
    }
    return true;
}

}  // namespace

const char* tileStatusToString(TileStatus status) {
    switch (status) {
        case TileStatus::kOk:
            return "ok";
        case TileStatus::kInvalidImageSize:
            return "invalid image size";
        case TileStatus::kInvalidTileSize:
            return "invalid tile size";
        case TileStatus::kInvalidOverlap:
            return "invalid overlap ratio";
        case TileStatus::kInvalidModelSize:
            return "invalid model input size";
        case TileStatus::kInvalidBatchSize:
            return "invalid max batch size";
        case TileStatus::kTooManyTiles:
            return "too many tiles";
        case TileStatus::kInternalError:
            return "internal planning error";
        default:
            return "unknown status";
    }
}

bool sameTileConfig(const TileConfig& a, const TileConfig& b) {
    return a.tile_size == b.tile_size && a.overlap_ratio_ppm == b.overlap_ratio_ppm &&
           a.model_width == b.model_width && a.model_height == b.model_height &&
           a.max_batch == b.max_batch;
}

TileStatus TilePlanner::plan(int image_width, int image_height, const TileConfig& config) {
    last_error_ = "";

    if (image_width <= 0 || image_height <= 0 || image_width > kMaxImageSize ||
        image_height > kMaxImageSize) {
        last_error_ = "image size out of range";
        return TileStatus::kInvalidImageSize;
    }
    if (config.tile_size < 2 || config.tile_size > kMaxTileSize) {
        last_error_ = "tile size out of range";
        return TileStatus::kInvalidTileSize;
    }
    if (config.overlap_ratio_ppm < 0 || config.overlap_ratio_ppm >= kOverlapPpmScale) {
        last_error_ = "overlap ratio out of range";
        return TileStatus::kInvalidOverlap;
    }
    if (config.model_width < 2 || config.model_height < 2 ||
        config.model_width > kMaxModelSize || config.model_height > kMaxModelSize) {
        last_error_ = "model input size out of range";
        return TileStatus::kInvalidModelSize;
    }
    if (config.max_batch < 1 || config.max_batch > kMaxTilesPerBatch) {
        last_error_ = "max batch out of range";
        return TileStatus::kInvalidBatchSize;
    }

    const int stride_x = computeTileStride(config.tile_size, config.overlap_ratio_ppm);
    const int stride_y = stride_x;  // 正方形切片 + 单一重叠比例，两个轴步长一致
    if (stride_x <= 0) {
        last_error_ = "overlap ratio leaves zero stride";
        return TileStatus::kInvalidOverlap;
    }

    const int cols = computeTileCount(image_width, config.tile_size, stride_x);
    const int rows = computeTileCount(image_height, config.tile_size, stride_y);
    if (cols <= 0 || rows <= 0) {
        last_error_ = "tile count invalid";
        return TileStatus::kInternalError;
    }
    const int64_t total = (int64_t)cols * (int64_t)rows;
    if (total > kMaxTotalTiles) {
        last_error_ = "tile count exceeds limit";
        return TileStatus::kTooManyTiles;
    }

    std::vector<int> origins_x((size_t)cols);
    std::vector<int> origins_y((size_t)rows);
    for (int i = 0; i < cols; ++i) {
        origins_x[(size_t)i] = computeTileOrigin(i, image_width, config.tile_size, cols);
    }
    for (int j = 0; j < rows; ++j) {
        origins_y[(size_t)j] = computeTileOrigin(j, image_height, config.tile_size, rows);
    }

    if (!validateOrigins(origins_x, image_width, config.tile_size, stride_x) ||
        !validateOrigins(origins_y, image_height, config.tile_size, stride_y)) {
        last_error_ = "tile origins failed validation";
        return TileStatus::kInternalError;
    }

    TilePlan result;
    result.image_width = image_width;
    result.image_height = image_height;
    result.config = config;
    result.cols = cols;
    result.rows = rows;
    result.stride_x = stride_x;
    result.stride_y = stride_y;
    const int min_model = config.model_width < config.model_height ? config.model_width
                                                                  : config.model_height;
    result.nominal_model_overlap =
        (int)(config.overlapRatio() * (float)min_model + 0.5f);

    result.tiles.resize((size_t)total);
    int tile_id = 0;
    for (int j = 0; j < rows; ++j) {
        const int y = origins_y[(size_t)j];
        for (int i = 0; i < cols; ++i) {
            const int x = origins_x[(size_t)i];
            TileInfo info;
            info.x = x;
            info.y = y;
            info.tile_width = config.tile_size;
            info.tile_height = config.tile_size;
            info.tile_id = tile_id++;

            int vx0 = 0;
            int vx1 = 0;
            int vy0 = 0;
            int vy1 = 0;
            if (!computeValidRange(x, config.tile_size, image_width, &vx0, &vx1) ||
                !computeValidRange(y, config.tile_size, image_height, &vy0, &vy1)) {
                last_error_ = "tile has empty valid region";
                return TileStatus::kInternalError;
            }
            info.valid_width = vx1 - vx0;
            info.valid_height = vy1 - vy0;
            info.pad_left = vx0 - x;
            info.pad_top = vy0 - y;

            if (info.pad_left < 0 || info.pad_top < 0 ||
                info.pad_left + info.valid_width > info.tile_width ||
                info.pad_top + info.valid_height > info.tile_height ||
                info.valid_width > image_width || info.valid_height > image_height) {
                last_error_ = "tile valid region inconsistent";
                return TileStatus::kInternalError;
            }
            result.tiles[(size_t)info.tile_id] = info;
        }
    }

    if (!buildCoverSpans(origins_x, config.tile_size, image_width, &result.cover_x) ||
        !buildCoverSpans(origins_y, config.tile_size, image_height, &result.cover_y)) {
        last_error_ = "image coverage incomplete";
        return TileStatus::kInternalError;
    }

    result.batches.clear();
    for (int first = 0; first < (int)total; first += config.max_batch) {
        const int remain = (int)total - first;
        TileBatch batch;
        batch.first_tile = first;
        batch.count = remain < config.max_batch ? remain : config.max_batch;
        result.batches.push_back(batch);
    }

    plan_ = std::move(result);
    return TileStatus::kOk;
}

TileStatus TilePlanner::planCached(int image_width, int image_height, const TileConfig& config,
                                   bool* cache_hit) {
    if (cache_hit != nullptr) {
        *cache_hit = false;
    }
    if (has_cache_ && last_image_width_ == image_width && last_image_height_ == image_height &&
        sameTileConfig(last_config_, config)) {
        if (cache_hit != nullptr) {
            *cache_hit = true;
        }
        return TileStatus::kOk;
    }

    const TileStatus status = plan(image_width, image_height, config);
    if (status == TileStatus::kOk) {
        has_cache_ = true;
        last_image_width_ = image_width;
        last_image_height_ = image_height;
        last_config_ = config;
    }
    return status;
}

void TilePlanner::invalidate() {
    has_cache_ = false;
    last_image_width_ = 0;
    last_image_height_ = 0;
    last_config_ = TileConfig{};
    plan_ = TilePlan{};
    last_error_ = "";
}

int computeTileStrideForTest(int tile_size, int overlap_ratio_ppm) {
    return computeTileStride(tile_size, overlap_ratio_ppm);
}

int computeTileCountForTest(int length, int tile_size, int stride) {
    return computeTileCount(length, tile_size, stride);
}

int computeTileOriginForTest(int index, int length, int tile_size, int count) {
    return computeTileOrigin(index, length, tile_size, count);
}

}  // namespace tiling
}  // namespace limr
