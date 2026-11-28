// P3 验收测试：融合切片后处理 Kernel（反向插值 + Max Fusion）
//
// 覆盖：单切片恒等还原、多切片坐标还原、重叠区最大值保留、横向/纵向拼接、多 Batch
// 增量融合一致性、Padding 无效区排除、切片顺序无关性、非有限值传播，并与 CPU reference
// 逐元素比对；另外记录反向插值对窄峰值的衰减，作为精度风险证据。
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "limr/auto_tiling.h"
#include "limr/tile_kernels.h"
#include "tile_reference.h"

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

bool cudaCheck(const char* label) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        ++g_failures;
        std::printf("FAIL: CUDA error at %s: %s\n", label, cudaGetErrorString(status));
        return false;
    }
    return true;
}

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;

    ~DeviceBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }

    bool allocate(size_t size) {
        bytes = size;
        return cudaMalloc(&ptr, size) == cudaSuccess;
    }
};

// 一次性准备某个计划的设备端 TileInfo 与覆盖区间，并按给定切片顺序分批执行拼接。
struct StitchFixture {
    TilePlan plan;
    DeviceBuffer d_tiles;
    DeviceBuffer d_cover_x;
    DeviceBuffer d_cover_y;
    DeviceBuffer d_maps;
    DeviceBuffer d_full;
    int map_w = 0;
    int map_h = 0;
    size_t map_elems = 0;
    size_t map_bytes = 0;

    bool setup(int image_w, int image_h, const TileConfig& config, int map_size) {
        TilePlanner planner;
        const TileStatus status = planner.plan(image_w, image_h, config);
        check(status == TileStatus::kOk, "fixture plan");
        if (status != TileStatus::kOk) {
            return false;
        }
        plan = planner.plan();
        map_w = map_size;
        map_h = map_size;
        map_elems = (size_t)map_w * (size_t)map_h;
        map_bytes = map_elems * sizeof(float);

        const int max_batch = config.max_batch;
        const size_t cover_bytes_x = sizeof(TileAxisSpan) * (size_t)image_w;
        const size_t cover_bytes_y = sizeof(TileAxisSpan) * (size_t)image_h;
        if (!d_tiles.allocate(sizeof(TileInfo) * (size_t)plan.tileCount()) ||
            !d_cover_x.allocate(cover_bytes_x) || !d_cover_y.allocate(cover_bytes_y) ||
            !d_maps.allocate(map_bytes * (size_t)max_batch) ||
            !d_full.allocate(sizeof(float) * (size_t)image_w * (size_t)image_h)) {
            check(false, "fixture cudaMalloc");
            return false;
        }
        cudaMemcpy(d_tiles.ptr, plan.tiles.data(), sizeof(TileInfo) * (size_t)plan.tileCount(),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(d_cover_x.ptr, plan.cover_x.data(), cover_bytes_x, cudaMemcpyHostToDevice);
        cudaMemcpy(d_cover_y.ptr, plan.cover_y.data(), cover_bytes_y, cudaMemcpyHostToDevice);
        return true;
    }

    void resetFull(float value) { launchFillFloat(static_cast<float*>(d_full.ptr),
                                                  (size_t)plan.image_width * (size_t)plan.image_height,
                                                  value, nullptr); }

    // all_maps: 按 plan.tiles 顺序排列的全部异常图（tile_count * map_elems）。
    void runBatch(const std::vector<float>& all_maps, const std::vector<int>& tile_ids,
                  const std::vector<TileInfo>& tiles) {
        const int batch = (int)tile_ids.size();
        std::vector<float> host_maps(map_elems * (size_t)batch);
        std::vector<TileInfo> host_tiles((size_t)batch);
        for (int s = 0; s < batch; ++s) {
            const int tile_id = tile_ids[(size_t)s];
            std::memcpy(host_maps.data() + (size_t)s * map_elems,
                        all_maps.data() + (size_t)tile_id * map_elems, map_bytes);
            host_tiles[(size_t)s] = tiles[(size_t)tile_id];
        }
        cudaMemcpy(d_maps.ptr, host_maps.data(), map_bytes * (size_t)batch, cudaMemcpyHostToDevice);
        cudaMemcpy(d_tiles.ptr, host_tiles.data(), sizeof(TileInfo) * (size_t)batch,
                   cudaMemcpyHostToDevice);
        launchTileStitch(static_cast<const float*>(d_maps.ptr), map_w, map_h,
                         static_cast<const TileInfo*>(d_tiles.ptr), batch, plan.cols,
                         static_cast<const TileAxisSpan*>(d_cover_x.ptr),
                         static_cast<const TileAxisSpan*>(d_cover_y.ptr),
                         plan.image_width, plan.image_height,
                         static_cast<float*>(d_full.ptr), nullptr);
    }

    void download(std::vector<float>* out) const {
        out->resize((size_t)plan.image_width * (size_t)plan.image_height);
        cudaMemcpy(out->data(), d_full.ptr, out->size() * sizeof(float), cudaMemcpyDeviceToHost);
    }
};

void comparePlane(const std::vector<float>& actual, const std::vector<float>& expected,
                  float tolerance, const char* label) {
    check(actual.size() == expected.size(), label);
    const size_t count = std::min(actual.size(), expected.size());
    bool all_ok = true;
    for (size_t i = 0; i < count; ++i) {
        if (!(std::fabs(actual[i] - expected[i]) <= tolerance)) {
            all_ok = false;
            ++g_failures;
            std::printf("FAIL: %s idx=%zu actual=%.9f expected=%.9f\n", label, i, actual[i],
                        expected[i]);
            if (g_failures > 40) {
                return;
            }
        }
    }
    ++g_checks;
    check(all_ok, label);
}

// 生成按全部切片顺序排列的异常图（每片相同尺寸）。
std::vector<float> makeMaps(int tile_count, int map_size, const char* mode, std::mt19937& rng) {
    const size_t elems = (size_t)map_size * (size_t)map_size;
    std::vector<float> maps(elems * (size_t)tile_count, 0.0f);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    for (int t = 0; t < tile_count; ++t) {
        float* map = maps.data() + (size_t)t * elems;
        if (std::strcmp(mode, "linear") == 0) {
            for (int y = 0; y < map_size; ++y) {
                for (int x = 0; x < map_size; ++x) {
                    map[(size_t)y * map_size + x] =
                        0.5f + 1e-4f * (float)(x + 2 * y) + 0.01f * (float)t;
                }
            }
        } else if (std::strcmp(mode, "constant") == 0) {
            const float value = 0.1f + 0.03f * (float)t;
            std::fill(map, map + elems, value);
        } else {
            for (size_t i = 0; i < elems; ++i) {
                map[i] = uniform(rng);
            }
        }
    }
    return maps;
}

// 1) 单切片、切片尺寸 == 模型尺寸：必须逐像素精确还原（无插值损失）。
void testIdentity(std::mt19937& rng) {
    TileConfig config;
    config.tile_size = 224;
    config.overlap_ratio_ppm = 250000;
    config.model_width = 224;
    config.model_height = 224;
    config.max_batch = 4;

    StitchFixture fixture;
    if (!fixture.setup(224, 224, config, 224)) {
        return;
    }
    const std::vector<float> maps = makeMaps(fixture.plan.tileCount(), 224, "random", rng);
    fixture.resetFull(-FLT_MAX);
    fixture.runBatch(maps, {0}, fixture.plan.tiles);
    cudaCheck("identity stitch");

    std::vector<float> gpu;
    fixture.download(&gpu);
    comparePlane(gpu, maps, 0.0f, "identity single tile");
    std::printf("  %-42s exact=%s\n", "identity (224->224)",
                g_failures == 0 ? "yes" : "no");
}

// 2) 多切片、多 Batch、横纵拼接：与 CPU reference 比对。
void testMultiTileMultiBatch(std::mt19937& rng) {
    TileConfig config;
    config.tile_size = 300;
    config.overlap_ratio_ppm = 250000;
    config.model_width = 224;
    config.model_height = 224;
    config.max_batch = 4;

    StitchFixture fixture;
    if (!fixture.setup(300, 2000, config, 224)) {
        return;
    }
    const int map_elems = 224 * 224;
    const std::vector<float> maps = makeMaps(fixture.plan.tileCount(), 224, "linear", rng);
    fixture.resetFull(-FLT_MAX);

    // 逐批执行（9 片 -> 4+4+1）。
    std::vector<float> expected((size_t)fixture.plan.image_width * (size_t)fixture.plan.image_height,
                                -FLT_MAX);
    for (const TileBatch& batch : fixture.plan.batches) {
        std::vector<int> ids;
        for (int k = 0; k < batch.count; ++k) {
            ids.push_back(batch.first_tile + k);
        }
        fixture.runBatch(maps, ids, fixture.plan.tiles);

        // reference 用同一切片数组顺序。
        std::vector<float> batch_maps((size_t)batch.count * (size_t)map_elems);
        std::vector<TileInfo> batch_tiles((size_t)batch.count);
        for (int k = 0; k < batch.count; ++k) {
            std::memcpy(batch_maps.data() + (size_t)k * map_elems,
                        maps.data() + (size_t)ids[(size_t)k] * map_elems,
                        sizeof(float) * (size_t)map_elems);
            batch_tiles[(size_t)k] = fixture.plan.tiles[(size_t)ids[(size_t)k]];
        }
        limr_test::stitchBatchReference(batch_maps.data(), 224, 224, batch_tiles.data(), batch.count,
                                        fixture.plan.cols, fixture.plan.cover_x.data(),
                                        fixture.plan.cover_y.data(), fixture.plan.image_width,
                                        fixture.plan.image_height, expected.data());
    }
    cudaCheck("multi batch stitch");

    std::vector<float> gpu;
    fixture.download(&gpu);
    comparePlane(gpu, expected, 1e-6f, "multi tile multi batch vs reference");
    std::printf("  %-42s tiles=%d batches=%d\n", "300x2000 tile=300 -> fused",
                fixture.plan.tileCount(), (int)fixture.plan.batches.size());
}

// 3) 重叠区最大值：用常量异常图，期望值可直接由覆盖关系推出（不依赖 reference）。
void testOverlapMaxima(std::mt19937& rng) {
    (void)rng;
    TileConfig config;
    config.tile_size = 300;
    config.overlap_ratio_ppm = 500000;  // 50% -> stride 150，3x3 切片，重叠区很大
    config.model_width = 224;
    config.model_height = 224;
    config.max_batch = 9;

    StitchFixture fixture;
    if (!fixture.setup(600, 600, config, 224)) {
        return;
    }
    check(fixture.plan.cols == 3 && fixture.plan.rows == 3, "overlap plan 3x3");
    const std::vector<float> maps = makeMaps(fixture.plan.tileCount(), 224, "constant", rng);
    fixture.resetFull(-FLT_MAX);

    std::vector<int> ids;
    for (int t = 0; t < fixture.plan.tileCount(); ++t) {
        ids.push_back(t);
    }
    fixture.runBatch(maps, ids, fixture.plan.tiles);
    cudaCheck("overlap stitch");

    std::vector<float> gpu;
    fixture.download(&gpu);
    bool all_ok = true;
    for (int y = 0; y < fixture.plan.image_height && all_ok; ++y) {
        for (int x = 0; x < fixture.plan.image_width; ++x) {
            float expected = -FLT_MAX;
            for (int t = 0; t < fixture.plan.tileCount(); ++t) {
                const TileInfo& tile = fixture.plan.tiles[(size_t)t];
                if (x >= tile.x && x < tile.x + tile.tile_width && y >= tile.y &&
                    y < tile.y + tile.tile_height) {
                    const size_t tile_elems = 224u * 224u;
                    const float value = maps[(size_t)t * tile_elems];
                    expected = value > expected ? value : expected;
                }
            }
            const float actual = gpu[(size_t)y * fixture.plan.image_width + x];
            if (std::fabs(actual - expected) > 1e-6f) {
                all_ok = false;
                std::printf("FAIL: overlap max at (%d,%d) actual=%.6f expected=%.6f\n", x, y,
                            actual, expected);
                ++g_failures;
                break;
            }
        }
    }
    ++g_checks;
    check(all_ok, "overlap maxima");
    std::printf("  %-42s 3x3 overlap=%dpx\n", "overlap max fusion", 150);
}

// 4) Padding：图像小于切片时，只允许有效区参与融合，且与 reference 一致。
void testPaddingExcluded(std::mt19937& rng) {
    TileConfig config;
    config.tile_size = 224;
    config.overlap_ratio_ppm = 250000;
    config.model_width = 224;
    config.model_height = 224;
    config.max_batch = 1;

    StitchFixture fixture;
    if (!fixture.setup(180, 200, config, 224)) {
        return;
    }
    check(fixture.plan.tileCount() == 1, "padding single tile");
    const std::vector<float> maps = makeMaps(1, 224, "random", rng);
    fixture.resetFull(-FLT_MAX);
    fixture.runBatch(maps, {0}, fixture.plan.tiles);
    cudaCheck("padding stitch");

    std::vector<float> gpu;
    fixture.download(&gpu);
    std::vector<float> expected((size_t)180 * 200, -FLT_MAX);
    limr_test::stitchBatchReference(maps.data(), 224, 224, fixture.plan.tiles.data(), 1, 1,
                                    fixture.plan.cover_x.data(), fixture.plan.cover_y.data(), 180,
                                    200, expected.data());
    comparePlane(gpu, expected, 1e-6f, "padding excluded vs reference");
}

// 5) 切片处理顺序无关：批次顺序与批内顺序反转后，结果必须逐位一致。
void testOrderIndependence(std::mt19937& rng) {
    TileConfig config;
    config.tile_size = 300;
    config.overlap_ratio_ppm = 250000;
    config.model_width = 224;
    config.model_height = 224;
    config.max_batch = 3;

    StitchFixture fixture;
    if (!fixture.setup(900, 900, config, 224)) {
        return;
    }
    const int tile_count = fixture.plan.tileCount();
    check(tile_count == 16, "order plan 4x4");
    const std::vector<float> maps = makeMaps(tile_count, 224, "random", rng);

    std::vector<int> forward_order((size_t)tile_count);
    for (int t = 0; t < tile_count; ++t) {
        forward_order[(size_t)t] = t;
    }

    fixture.resetFull(-FLT_MAX);
    for (int first = 0; first < tile_count; first += 3) {
        std::vector<int> ids;
        for (int k = first; k < std::min(first + 3, tile_count); ++k) {
            ids.push_back(k);
        }
        fixture.runBatch(maps, ids, fixture.plan.tiles);
    }
    cudaCheck("order forward");
    std::vector<float> forward;
    fixture.download(&forward);

    // 反转批次与批内顺序：构造 [15,14,13][12,11,10]...[0]。
    fixture.resetFull(-FLT_MAX);
    for (int last = tile_count - 1; last >= 0; last -= 3) {
        std::vector<int> ids;
        for (int k = last; k > std::max(last - 3, -1); --k) {
            ids.push_back(k);
        }
        fixture.runBatch(maps, ids, fixture.plan.tiles);
    }
    cudaCheck("order reverse");
    std::vector<float> reversed;
    fixture.download(&reversed);

    bool identical = forward.size() == reversed.size();
    for (size_t i = 0; identical && i < forward.size(); ++i) {
        if (forward[i] != reversed[i]) {
            identical = false;
        }
    }
    check(identical, "order independence");
    std::printf("  %-42s identical=%s\n", "batch order independence", identical ? "yes" : "no");
}

// 6) 非有限值：NaN/Inf 必须能被子图或融合结果检出，不允许静默通过。
void testNonFiniteDetection(std::mt19937& rng) {
    TileConfig config;
    config.tile_size = 300;
    config.overlap_ratio_ppm = 250000;
    config.model_width = 224;
    config.model_height = 224;
    config.max_batch = 9;

    StitchFixture fixture;
    if (!fixture.setup(300, 2000, config, 224)) {
        return;
    }
    const int map_elems = 224 * 224;
    std::vector<float> maps = makeMaps(fixture.plan.tileCount(), 224, "linear", rng);

    // 输入异常图含 NaN：必须在输入侧就能检出（P5 应先检查引擎输出）。
    maps[(size_t)2 * (size_t)map_elems + 1234] = std::nanf("");
    const std::vector<float> maps_with_nan = maps;
    DeviceBuffer d_maps_input;
    d_maps_input.allocate(sizeof(float) * maps.size());
    cudaMemcpy(d_maps_input.ptr, maps_with_nan.data(), sizeof(float) * maps_with_nan.size(),
               cudaMemcpyHostToDevice);
    check(launchCountNonFinite(static_cast<const float*>(d_maps_input.ptr), maps_with_nan.size(),
                               nullptr) > 0,
          "NaN detected in tile maps");

    // 融合结果也必须标记为非有限（Kernel 把污染信息写回融合图）。
    fixture.resetFull(-FLT_MAX);
    std::vector<int> ids;
    for (int t = 0; t < fixture.plan.tileCount(); ++t) {
        ids.push_back(t);
    }
    fixture.runBatch(maps_with_nan, ids, fixture.plan.tiles);
    cudaCheck("nan stitch");
    const int fused_non_finite = launchCountNonFinite(
        static_cast<const float*>(fixture.d_full.ptr),
        (size_t)fixture.plan.image_width * (size_t)fixture.plan.image_height, nullptr);
    check(fused_non_finite > 0, "NaN propagated to fused map");

    // Inf 也必须检出。
    std::vector<float> maps_with_inf = maps;
    maps_with_inf[(size_t)2 * (size_t)map_elems + 1234] = INFINITY;
    fixture.resetFull(-FLT_MAX);
    fixture.runBatch(maps_with_inf, ids, fixture.plan.tiles);
    cudaCheck("inf stitch");
    const int fused_inf = launchCountNonFinite(
        static_cast<const float*>(fixture.d_full.ptr),
        (size_t)fixture.plan.image_width * (size_t)fixture.plan.image_height, nullptr);
    check(fused_inf > 0, "Inf propagated to fused map");

    std::printf("  %-42s nan=%d inf=%d\n", "non-finite detection", fused_non_finite, fused_inf);
}

// 7) 窄峰衰减记录：向上反向插值时，单个异常图峰值在原图空间会被摊薄，记录最大值。
void testNarrowPeakAttenuation(std::mt19937& rng) {
    (void)rng;
    TileConfig config;
    config.tile_size = 300;
    config.overlap_ratio_ppm = 0;
    config.model_width = 224;
    config.model_height = 224;
    config.max_batch = 1;

    StitchFixture fixture;
    if (!fixture.setup(300, 300, config, 224)) {
        return;
    }
    check(fixture.plan.tileCount() == 1, "peak single tile");
    std::vector<float> maps((size_t)224 * 224, 0.0f);
    maps[(size_t)112 * 224 + 112] = 1.0f;  // 单像素峰值
    fixture.resetFull(0.0f);
    fixture.runBatch(maps, {0}, fixture.plan.tiles);
    cudaCheck("peak stitch");

    std::vector<float> gpu;
    fixture.download(&gpu);
    float max_value = 0.0f;
    for (float value : gpu) {
        max_value = value > max_value ? value : max_value;
    }
    const float attenuated = std::fabs(max_value - 1.0f);
    check(max_value > 0.0f, "peak survives upsampling");
    std::printf("  %-42s max=%.6f attenuation=%.1f%%\n", "narrow peak 224->300", max_value,
                attenuated * 100.0f);
}

}  // namespace

// 7) 连续帧：每帧开始时必须显式重置融合 Buffer，上一帧结果不得残留。
void testFrameIsolation(std::mt19937& rng) {
    TileConfig config;
    config.tile_size = 300;
    config.overlap_ratio_ppm = 250000;
    config.model_width = 224;
    config.model_height = 224;
    config.max_batch = 4;

    StitchFixture fixture;
    if (!fixture.setup(300, 2000, config, 224)) {
        return;
    }
    const int tile_count = fixture.plan.tileCount();
    const size_t full_elems = (size_t)fixture.plan.image_width * (size_t)fixture.plan.image_height;

    const std::vector<float> base = makeMaps(tile_count, 224, "constant", rng);
    std::vector<float> maps_a(base.size());
    std::vector<float> maps_b(base.size());
    for (size_t i = 0; i < base.size(); ++i) {
        maps_a[i] = base[i] * 0.25f;
        maps_b[i] = base[i] * 0.75f + 0.2f;
    }

    // 重置内核必须覆盖全部像素：下载后每个像素都应等于哨兵值。
    fixture.resetFull(-FLT_MAX);
    cudaCheck("frame reset");
    std::vector<float> sentinel;
    fixture.download(&sentinel);
    bool clean = sentinel.size() == full_elems;
    for (size_t i = 0; clean && i < sentinel.size(); ++i) {
        if (sentinel[i] != -FLT_MAX) {
            clean = false;
        }
    }
    check(clean, "frame reset fills sentinel");
    std::printf("  %-42s clean=%s\n", "frame reset fills sentinel", clean ? "yes" : "no");

    // 第一帧 A。
    fixture.resetFull(-FLT_MAX);
    for (int first = 0; first < tile_count; first += config.max_batch) {
        std::vector<int> ids;
        for (int t = first; t < std::min(first + config.max_batch, tile_count); ++t) {
            ids.push_back(t);
        }
        fixture.runBatch(maps_a, ids, fixture.plan.tiles);
    }
    cudaCheck("frame A");
    std::vector<float> frame_a;
    fixture.download(&frame_a);

    // 第二帧 B：运行前显式重置，结果必须与"清空后单独跑 B"逐位一致。
    fixture.resetFull(-FLT_MAX);
    for (int first = 0; first < tile_count; first += config.max_batch) {
        std::vector<int> ids;
        for (int t = first; t < std::min(first + config.max_batch, tile_count); ++t) {
            ids.push_back(t);
        }
        fixture.runBatch(maps_b, ids, fixture.plan.tiles);
    }
    cudaCheck("frame B after A");
    std::vector<float> after_a;
    fixture.download(&after_a);

    fixture.resetFull(-FLT_MAX);
    for (int first = 0; first < tile_count; first += config.max_batch) {
        std::vector<int> ids;
        for (int t = first; t < std::min(first + config.max_batch, tile_count); ++t) {
            ids.push_back(t);
        }
        fixture.runBatch(maps_b, ids, fixture.plan.tiles);
    }
    cudaCheck("frame B alone");
    std::vector<float> alone_b;
    fixture.download(&alone_b);

    comparePlane(after_a, alone_b, 0.0f, "frame isolation");

    bool differs = false;
    for (size_t i = 0; i < frame_a.size(); ++i) {
        if (std::fabs(frame_a[i] - alone_b[i]) > 1.0e-3f) {
            differs = true;
            break;
        }
    }
    check(differs, "frame A differs from B");
    std::printf("  %-42s identical=%s\n", "consecutive frame isolation",
                (after_a == alone_b) ? "yes" : "no");
}

int main() {
    std::printf("=== P3 tile stitch test ===\n");
    std::mt19937 rng(20261128u);

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("FAIL: no CUDA device available\n");
        return 2;
    }

    testIdentity(rng);
    testMultiTileMultiBatch(rng);
    testOverlapMaxima(rng);
    testPaddingExcluded(rng);
    testOrderIndependence(rng);
    testFrameIsolation(rng);
    testNonFiniteDetection(rng);
    testNarrowPeakAttenuation(rng);

    std::printf("checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::printf("PASS: test_tile_stitch\n");
        return 0;
    }
    std::printf("FAIL: test_tile_stitch\n");
    return 1;
}
