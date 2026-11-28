// P1 验收测试：CPU 切片规划
//
// 覆盖：计划验收数表、覆盖率 100%、首尾对齐、重叠约束、无重复坐标、分批正确、
// 随机尺寸与极端长宽比、非法输入拒绝、规划缓存命中。
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

#include "limr/auto_tiling.h"

using namespace limr::tiling;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const char* what) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

void checkInt(int actual, int expected, const char* what) {
    ++g_checks;
    if (actual != expected) {
        ++g_failures;
        std::printf("FAIL: %s (actual=%d expected=%d)\n", what, actual, expected);
    }
}

std::vector<int> originX(const TilePlan& plan) {
    std::vector<int> origins((size_t)plan.cols);
    for (int i = 0; i < plan.cols; ++i) {
        origins[(size_t)i] = plan.tiles[(size_t)i].x;
    }
    return origins;
}

std::vector<int> originY(const TilePlan& plan) {
    std::vector<int> origins((size_t)plan.rows);
    for (int j = 0; j < plan.rows; ++j) {
        origins[(size_t)j] = plan.tiles[(size_t)j * (size_t)plan.cols].y;
    }
    return origins;
}

// 逐像素暴力核对覆盖区间：每个像素至少被一个切片覆盖，且覆盖集合与规划一致。
void checkCoverAxis(const std::vector<int>& origins, int tile_size, int length,
                    const std::vector<TileAxisSpan>& spans, const char* label) {
    const int count = (int)origins.size();
    for (int u = 0; u < length; ++u) {
        int bf_begin = -1;
        int bf_end = -1;
        for (int i = 0; i < count; ++i) {
            if (origins[(size_t)i] <= u && u <= origins[(size_t)i] + tile_size - 1) {
                if (bf_begin < 0) {
                    bf_begin = i;
                }
                bf_end = i + 1;
            }
        }
        ++g_checks;
        if (bf_begin < 0) {
            ++g_failures;
            std::printf("FAIL: %s: pixel %d not covered\n", label, u);
            continue;
        }
        if (spans[(size_t)u].begin != bf_begin || spans[(size_t)u].end != bf_end) {
            ++g_failures;
            std::printf("FAIL: %s: pixel %d span=[%d,%d) brute=[%d,%d)\n", label, u,
                        spans[(size_t)u].begin, spans[(size_t)u].end, bf_begin, bf_end);
        }
    }
}

void validatePlan(const TilePlan& plan, int image_w, int image_h, const TileConfig& config,
                  const char* label) {
    checkInt(plan.cols * plan.rows, plan.tileCount(), label);

    const std::vector<int> origins_x = originX(plan);
    const std::vector<int> origins_y = originY(plan);

    // 首尾对齐：图像尺寸 >= 切片时，首片原点 0、末片原点 length - T。
    if (image_w >= config.tile_size) {
        checkInt(origins_x.front(), 0, label);
        checkInt(origins_x.back(), image_w - config.tile_size, label);
    }
    if (image_h >= config.tile_size) {
        checkInt(origins_y.front(), 0, label);
        checkInt(origins_y.back(), image_h - config.tile_size, label);
    }

    // 均匀分布 + 实际步长不超过最小允许步长（即重叠不小于要求）。
    for (size_t i = 1; i < origins_x.size(); ++i) {
        check(origins_x[i] > origins_x[i - 1], label);
        check(origins_x[i] - origins_x[i - 1] <= plan.stride_x, label);
        check(config.tile_size - (origins_x[i] - origins_x[i - 1]) >=
                  config.tile_size - plan.stride_x,
              label);
    }
    for (size_t j = 1; j < origins_y.size(); ++j) {
        check(origins_y[j] > origins_y[j - 1], label);
        check(origins_y[j] - origins_y[j - 1] <= plan.stride_y, label);
        check(config.tile_size - (origins_y[j] - origins_y[j - 1]) >=
                  config.tile_size - plan.stride_y,
              label);
    }

    // 无重复坐标：任意两个切片原点不能完全相同。
    {
        std::vector<std::pair<int, int>> keys;
        keys.reserve(plan.tiles.size());
        for (const TileInfo& tile : plan.tiles) {
            keys.emplace_back(tile.x, tile.y);
        }
        std::sort(keys.begin(), keys.end());
        const auto duplicate = std::adjacent_find(keys.begin(), keys.end());
        if (duplicate != keys.end()) {
            ++g_checks;
            ++g_failures;
            std::printf("FAIL: %s: duplicated tile origin (%d,%d)\n", label, duplicate->first,
                        duplicate->second);
        }
    }

    // 每个切片的有效区、Padding 偏移与 tile_id 一致性。
    for (size_t k = 0; k < plan.tiles.size(); ++k) {
        const TileInfo& tile = plan.tiles[k];
        checkInt(tile.tile_id, (int)k, label);
        check(tile.valid_width > 0 && tile.valid_height > 0, label);
        check(tile.pad_left >= 0 && tile.pad_top >= 0, label);
        check(tile.pad_left + tile.valid_width <= tile.tile_width, label);
        check(tile.pad_top + tile.valid_height <= tile.tile_height, label);
        check(tile.valid_width <= image_w && tile.valid_height <= image_h, label);
        check(tile.x + tile.pad_left >= 0 && tile.y + tile.pad_top >= 0, label);
        check(tile.x + tile.pad_left + tile.valid_width <= image_w, label);
        check(tile.y + tile.pad_top + tile.valid_height <= image_h, label);
    }

    // 覆盖率 100% 且覆盖区间与暴力结果一致。
    checkCoverAxis(origins_x, config.tile_size, image_w, plan.cover_x, label);
    checkCoverAxis(origins_y, config.tile_size, image_h, plan.cover_y, label);

    // 分批：数量之和等于切片总数，逐批连续，单批不超过 max_batch。
    int total = 0;
    int expected_first = 0;
    for (const TileBatch& batch : plan.batches) {
        checkInt(batch.first_tile, expected_first, label);
        check(batch.count >= 1 && batch.count <= config.max_batch, label);
        expected_first += batch.count;
        total += batch.count;
    }
    checkInt(total, plan.tileCount(), label);
    checkInt((int)plan.batches.size(), (plan.tileCount() + config.max_batch - 1) / config.max_batch,
             label);
}

struct TableCase {
    int image_w;
    int image_h;
    int tile_size;
    int overlap_ppm;
    int expected_cols;
    int expected_rows;
};

void testAcceptanceTable() {
    const TableCase cases[] = {
        {224, 224, 224, 250000, 1, 1},     // P1 验收：224x224 / 224 / 25% -> 1
        {300, 2000, 300, 180000, 1, 8},    // P1 验收：300x2000 / 300 / 18% -> 8
        {300, 2000, 300, 250000, 1, 9},    // P1 验收：300x2000 / 300 / 25% -> 9
        {300, 2000, 224, 285714, 2, 13},   // P1 验收：64px 等效重叠 -> 26（2x13）
        {224, 4000, 224, 285714, 1, 25},   // P1 验收：224x4000 -> 25
        {180, 200, 224, 250000, 1, 1},     // P1 验收：180x200 / 224 -> 1 带 Padding
        {300, 2000, 300, 50000, 1, 7},     // 实验 E1：300 / 5% -> 7
        {300, 2000, 300, 350000, 1, 10},   // 实验 E4：300 / 35% -> 10
        {300, 2000, 400, 250000, 1, 7},    // 实验 E5：400 / 25% -> 7
    };

    for (const TableCase& c : cases) {
        TileConfig config;
        config.tile_size = c.tile_size;
        config.overlap_ratio_ppm = c.overlap_ppm;
        config.model_width = 224;
        config.model_height = 224;
        config.max_batch = 32;

        TilePlanner planner;
        const TileStatus status = planner.plan(c.image_w, c.image_h, config);
        char label[128];
        std::snprintf(label, sizeof(label), "table %dx%d tile=%d ppm=%d", c.image_w, c.image_h,
                      c.tile_size, c.overlap_ppm);
        check(status == TileStatus::kOk, label);
        if (status != TileStatus::kOk) {
            std::printf("  status=%s\n", tileStatusToString(status));
            continue;
        }
        const TilePlan& plan = planner.plan();
        checkInt(plan.cols, c.expected_cols, label);
        checkInt(plan.rows, c.expected_rows, label);
        checkInt(plan.tileCount(), c.expected_cols * c.expected_rows, label);
        validatePlan(plan, c.image_w, c.image_h, config, label);
        std::printf("  %5dx%-5d tile=%3d ppm=%6d -> cols=%2d rows=%2d tiles=%3d batches=%2d\n",
                    c.image_w, c.image_h, c.tile_size, c.overlap_ppm, plan.cols, plan.rows,
                    plan.tileCount(), plan.batchCount());
    }
}

void testRandomPlans() {
    std::mt19937 rng(20261128u);
    int planned = 0;
    for (int iter = 0; iter < 400; ++iter) {
        const int image_w = 1 + (int)(rng() % 300);
        const int image_h = 1 + (int)(rng() % 300);
        TileConfig config;
        config.tile_size = 16 + (int)(rng() % 300);
        config.overlap_ratio_ppm = (int)(rng() % 850001);
        config.model_width = 32 + (int)(rng() % 300);
        config.model_height = 32 + (int)(rng() % 300);
        config.max_batch = 1 + (int)(rng() % 8);

        TilePlanner planner;
        const TileStatus status = planner.plan(image_w, image_h, config);
        if (status == TileStatus::kTooManyTiles || status == TileStatus::kInvalidOverlap) {
            continue;
        }
        char label[160];
        std::snprintf(label, sizeof(label), "random %dx%d T=%d ppm=%d", image_w, image_h,
                      config.tile_size, config.overlap_ratio_ppm);
        check(status == TileStatus::kOk, label);
        if (status != TileStatus::kOk) {
            std::printf("  status=%s\n", tileStatusToString(status));
            continue;
        }
        validatePlan(planner.plan(), image_w, image_h, config, label);
        ++planned;
    }
    std::printf("random plans validated: %d\n", planned);
}

void testExtremeAspect() {
    const int sizes[][2] = {{1, 1}, {1, 10000}, {10000, 1}, {1, 300}, {2, 2}, {32768, 1}};
    for (const auto& size : sizes) {
        TileConfig config;
        config.tile_size = 224;
        config.overlap_ratio_ppm = 250000;
        config.max_batch = 32;
        TilePlanner planner;
        const TileStatus status = planner.plan(size[0], size[1], config);
        char label[128];
        std::snprintf(label, sizeof(label), "extreme %dx%d", size[0], size[1]);
        check(status == TileStatus::kOk, label);
        if (status == TileStatus::kOk) {
            validatePlan(planner.plan(), size[0], size[1], config, label);
        }
    }
}

void testInvalidInputs() {
    TileConfig config;
    auto expect = [&](int w, int h, const TileConfig& cfg, TileStatus expected, const char* what) {
        TilePlanner planner;
        const TileStatus status = planner.plan(w, h, cfg);
        ++g_checks;
        if (status != expected) {
            ++g_failures;
            std::printf("FAIL: %s (actual=%s expected=%s)\n", what, tileStatusToString(status),
                        tileStatusToString(expected));
        }
    };

    expect(0, 224, config, TileStatus::kInvalidImageSize, "image w=0");
    expect(224, -1, config, TileStatus::kInvalidImageSize, "image h=-1");
    expect(40000, 224, config, TileStatus::kInvalidImageSize, "image w too large");

    TileConfig bad = config;
    bad.tile_size = 1;
    expect(300, 300, bad, TileStatus::kInvalidTileSize, "tile too small");
    bad.tile_size = 20000;
    expect(300, 300, bad, TileStatus::kInvalidTileSize, "tile too large");

    bad = config;
    bad.overlap_ratio_ppm = 1000000;
    expect(300, 300, bad, TileStatus::kInvalidOverlap, "overlap 100%");
    bad.overlap_ratio_ppm = -1;
    expect(300, 300, bad, TileStatus::kInvalidOverlap, "overlap negative");
    bad.overlap_ratio_ppm = 990000;
    bad.tile_size = 8;
    expect(300, 300, bad, TileStatus::kInvalidOverlap, "overlap leaves zero stride");

    bad = config;
    bad.model_width = 1;
    expect(300, 300, bad, TileStatus::kInvalidModelSize, "model too small");
    bad.model_width = 10000;
    expect(300, 300, bad, TileStatus::kInvalidModelSize, "model too large");

    bad = config;
    bad.max_batch = 0;
    expect(300, 300, bad, TileStatus::kInvalidBatchSize, "batch 0");
    bad.max_batch = 5000;
    expect(300, 300, bad, TileStatus::kInvalidBatchSize, "batch too large");

    // 极端组合触发切片总数上限，且不产生整数溢出。
    bad = config;
    bad.tile_size = 2;
    bad.overlap_ratio_ppm = 0;
    expect(32768, 32768, bad, TileStatus::kTooManyTiles, "too many tiles");
}

void testCache() {
    TileConfig config;
    config.tile_size = 300;
    config.overlap_ratio_ppm = 250000;
    config.max_batch = 4;

    TilePlanner planner;
    bool hit = true;
    check(planner.planCached(300, 2000, config, &hit) == TileStatus::kOk, "cache first plan");
    check(!hit, "cache first plan should miss");
    const TileInfo first_tile = planner.plan().tiles.front();
    const int first_count = planner.plan().tileCount();

    hit = false;
    check(planner.planCached(300, 2000, config, &hit) == TileStatus::kOk, "cache second plan");
    check(hit, "cache second plan should hit");
    check(planner.plan().tiles.front().tile_id == first_tile.tile_id, "cache plan stable");
    checkInt(planner.plan().tileCount(), first_count, "cache tile count stable");

    // 尺寸变化 -> 未命中
    hit = true;
    check(planner.planCached(301, 2000, config, &hit) == TileStatus::kOk, "cache resize plan");
    check(!hit, "cache should miss on image size change");

    // 配置变化 -> 未命中
    hit = true;
    config.max_batch = 8;
    check(planner.planCached(301, 2000, config, &hit) == TileStatus::kOk, "cache config plan");
    check(!hit, "cache should miss on config change");

    planner.invalidate();
    checkInt(planner.plan().tileCount(), 0, "invalidate clears plan");
}

void testConfigEquality() {
    TileConfig a;
    TileConfig b;
    check(sameTileConfig(a, b), "default configs equal");
    b.max_batch = a.max_batch + 1;
    check(!sameTileConfig(a, b), "batch change detected");
    b = a;
    b.overlap_ratio_ppm = a.overlap_ratio_ppm + 1;
    check(!sameTileConfig(a, b), "overlap change detected");
}

}  // namespace

int main() {
    std::printf("=== P1 tile planner test ===\n");
    testAcceptanceTable();
    testRandomPlans();
    testExtremeAspect();
    testInvalidInputs();
    testCache();
    testConfigEquality();
    std::printf("checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::printf("PASS: test_tile_planner\n");
        return 0;
    }
    std::printf("FAIL: test_tile_planner\n");
    return 1;
}
