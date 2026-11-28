// P2 验收测试：融合切片前处理 Kernel
//
// 覆盖：300->224、224->224（无插值）、400->224、图像小于切片（Padding）、非紧凑行宽，
// 并且与 CPU reference 逐元素比对；同时检查 NCHW 布局、BGR 通道顺序、NaN/Inf 与耗时。
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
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

void checkNear(float actual, float expected, float tolerance, const char* label, size_t index) {
    ++g_checks;
    const float diff = std::fabs(actual - expected);
    if (diff > tolerance) {
        ++g_failures;
        std::printf("FAIL: %s idx=%zu actual=%.9f expected=%.9f diff=%.3e\n", label, index, actual,
                    expected, diff);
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

// 运行一个配置：上传图像与 TileInfo，按 batch 调 kernel，与 CPU reference 比对。
void runPreprocessCase(const char* label, int image_w, int image_h, const TileConfig& config,
                       int pitch_pad_columns, std::mt19937& rng, float tolerance) {
    TilePlanner planner;
    const TileStatus status = planner.plan(image_w, image_h, config);
    check(status == TileStatus::kOk, label);
    if (status != TileStatus::kOk) {
        std::printf("  status=%s\n", tileStatusToString(status));
        return;
    }
    const TilePlan& plan = planner.plan();
    const int model_w = config.model_width;
    const int model_h = config.model_height;
    const int per_image = model_w * model_h;
    const int tile_count = plan.tileCount();
    const int src_pitch = (image_w + pitch_pad_columns) * 3;
    const size_t src_bytes = (size_t)src_pitch * (size_t)image_h;

    // 整幅图像只上传一次；TileInfo 数组只在计划变化时上传一次。
    std::vector<uint8_t> src(src_bytes);
    std::uniform_int_distribution<int> pixel(0, 255);
    for (uint8_t& value : src) {
        value = (uint8_t)pixel(rng);
    }

    DeviceBuffer device_src;
    DeviceBuffer device_tiles;
    DeviceBuffer device_dst;
    if (!device_src.allocate(src_bytes) ||
        !device_tiles.allocate(sizeof(TileInfo) * (size_t)tile_count) ||
        !device_dst.allocate(sizeof(float) * 3 * (size_t)per_image * (size_t)tile_count)) {
        check(false, "cudaMalloc failed");
        return;
    }

    cudaMemcpy(device_src.ptr, src.data(), src_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(device_tiles.ptr, plan.tiles.data(), sizeof(TileInfo) * (size_t)tile_count,
               cudaMemcpyHostToDevice);
    cudaMemset(device_dst.ptr, 0, 3 * sizeof(float) * (size_t)per_image * (size_t)tile_count);

    // 计时：真实生产路径每个 batch 一次 launch。
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start, nullptr);

    int launches = 0;
    for (const TileBatch& batch : plan.batches) {
        float* dst_batch = static_cast<float*>(device_dst.ptr) +
                           (size_t)batch.first_tile * 3 * (size_t)per_image;
        launchTilePreprocess(static_cast<const uint8_t*>(device_src.ptr), image_w, image_h, src_pitch,
                             static_cast<const TileInfo*>(device_tiles.ptr) + batch.first_tile,
                             batch.count, dst_batch, model_w, model_h, nullptr);
        ++launches;
    }
    cudaEventRecord(stop, nullptr);
    cudaEventSynchronize(stop);
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    if (!cudaCheck(label)) {
        return;
    }

    std::vector<float> gpu(3 * (size_t)per_image * (size_t)tile_count);
    cudaMemcpy(gpu.data(), device_dst.ptr, sizeof(float) * gpu.size(), cudaMemcpyDeviceToHost);

    std::vector<float> expected(3 * (size_t)per_image * (size_t)tile_count);
    for (int t = 0; t < tile_count; ++t) {
        limr_test::preprocessTileReference(src.data(), image_w, image_h, src_pitch,
                                           plan.tiles[(size_t)t], model_w, model_h,
                                           expected.data() + (size_t)t * 3 * (size_t)per_image);
    }

    bool all_match = true;
    for (size_t i = 0; i < gpu.size(); ++i) {
        if (std::fabs(gpu[i] - expected[i]) > tolerance) {
            all_match = false;
            checkNear(gpu[i], expected[i], tolerance, label, i);
        }
        if (g_failures > 40) {
            break;
        }
    }
    check(all_match, label);

    const int non_finite = launchCountNonFinite(static_cast<const float*>(device_dst.ptr),
                                                gpu.size(), nullptr);
    check(non_finite == 0, label);

    std::printf(
        "  %-42s tiles=%2d batches=%2d launches=%2d pitch_pad=%2d kernel=%.3f ms max|d|=%.2e\n",
        label, tile_count, (int)plan.batches.size(), launches, pitch_pad_columns, elapsed_ms,
        tolerance > 0.0f ? tolerance : 0.0f);
}

void testExactNoResize(std::mt19937& rng) {
    TileConfig config;
    config.tile_size = 224;
    config.overlap_ratio_ppm = 250000;
    config.model_width = 224;
    config.model_height = 224;
    config.max_batch = 4;
    runPreprocessCase("224x224 tile=224 (=model, no resize)", 224, 224, config, 0, rng, 0.0f);
    runPreprocessCase("672x448 tile=224 (=model, no resize)", 672, 448, config, 3, rng, 0.0f);
}

void testDownscales(std::mt19937& rng) {
    TileConfig config;
    config.tile_size = 300;
    config.overlap_ratio_ppm = 250000;
    config.model_width = 224;
    config.model_height = 224;
    config.max_batch = 4;
    runPreprocessCase("300x2000 tile=300 ->224 (9 tiles)", 300, 2000, config, 0, rng, 1e-6f);

    config.tile_size = 224;
    config.overlap_ratio_ppm = 285714;
    config.max_batch = 8;
    runPreprocessCase("300x2000 tile=224 ->224 (26 tiles)", 300, 2000, config, 5, rng, 1e-6f);

    config.tile_size = 400;
    config.overlap_ratio_ppm = 250000;
    config.max_batch = 9;
    runPreprocessCase("800x800 tile=400 ->224 (9 tiles)", 800, 800, config, 0, rng, 1e-6f);
}

void testPadding(std::mt19937& rng) {
    TileConfig config;
    config.tile_size = 224;
    config.overlap_ratio_ppm = 250000;
    config.model_width = 224;
    config.model_height = 224;
    config.max_batch = 4;
    runPreprocessCase("180x200 tile=224 (padding, centered)", 180, 200, config, 0, rng, 1e-6f);
    runPreprocessCase("90x2000 tile=224 (padding X only)", 90, 2000, config, 2, rng, 1e-6f);
}

// 非紧凑行宽：同一图像内容在 pitch 与紧凑两种布局下必须得到完全一致的输出。
void testPitchEquivalence(std::mt19937& rng) {
    TileConfig config;
    config.tile_size = 300;
    config.overlap_ratio_ppm = 250000;
    config.model_width = 224;
    config.model_height = 224;
    config.max_batch = 9;

    const int image_w = 300;
    const int image_h = 2000;
    TilePlanner planner;
    check(planner.plan(image_w, image_h, config) == TileStatus::kOk, "pitch plan");
    const TilePlan& plan = planner.plan();
    const int per_image = config.model_width * config.model_height;
    const int tile_count = plan.tileCount();
    const size_t out_bytes = sizeof(float) * 3 * (size_t)per_image * (size_t)tile_count;

    const int compact_pitch = image_w * 3;
    const int padded_pitch = (image_w + 11) * 3;
    std::vector<uint8_t> compact((size_t)compact_pitch * image_h);
    std::vector<uint8_t> padded((size_t)padded_pitch * image_h);
    std::uniform_int_distribution<int> pixel(0, 255);
    for (int y = 0; y < image_h; ++y) {
        for (int x = 0; x < image_w * 3; ++x) {
            const uint8_t value = (uint8_t)pixel(rng);
            compact[(size_t)y * compact_pitch + x] = value;
            padded[(size_t)y * padded_pitch + x] = value;
        }
    }

    DeviceBuffer device_compact;
    DeviceBuffer device_padded;
    DeviceBuffer device_out_compact;
    DeviceBuffer device_out_padded;
    DeviceBuffer device_tiles;
    if (!device_compact.allocate(compact.size()) || !device_padded.allocate(padded.size()) ||
        !device_out_compact.allocate(out_bytes) || !device_out_padded.allocate(out_bytes) ||
        !device_tiles.allocate(sizeof(TileInfo) * (size_t)tile_count)) {
        check(false, "pitch cudaMalloc");
        return;
    }
    cudaMemcpy(device_compact.ptr, compact.data(), compact.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(device_padded.ptr, padded.data(), padded.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(device_tiles.ptr, plan.tiles.data(), sizeof(TileInfo) * (size_t)tile_count,
               cudaMemcpyHostToDevice);

    for (const TileBatch& batch : plan.batches) {
        const size_t offset = (size_t)batch.first_tile * 3 * (size_t)per_image;
        launchTilePreprocess(static_cast<const uint8_t*>(device_compact.ptr), image_w, image_h,
                             compact_pitch,
                             static_cast<const TileInfo*>(device_tiles.ptr) + batch.first_tile,
                             batch.count, static_cast<float*>(device_out_compact.ptr) + offset,
                             config.model_width, config.model_height, nullptr);
        launchTilePreprocess(static_cast<const uint8_t*>(device_padded.ptr), image_w, image_h,
                             padded_pitch,
                             static_cast<const TileInfo*>(device_tiles.ptr) + batch.first_tile,
                             batch.count, static_cast<float*>(device_out_padded.ptr) + offset,
                             config.model_width, config.model_height, nullptr);
    }
    cudaCheck("pitch kernels");

    std::vector<float> out_compact(3 * (size_t)per_image * (size_t)tile_count);
    std::vector<float> out_padded(3 * (size_t)per_image * (size_t)tile_count);
    cudaMemcpy(out_compact.data(), device_out_compact.ptr, out_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(out_padded.data(), device_out_padded.ptr, out_bytes, cudaMemcpyDeviceToHost);

    bool identical = true;
    for (size_t i = 0; i < out_compact.size(); ++i) {
        if (out_compact[i] != out_padded[i]) {
            identical = false;
            break;
        }
    }
    check(identical, "pitch equivalence");
    std::printf("  %-42s identical=%s\n", "pitch vs compact layout", identical ? "yes" : "no");
}

// BGR 通道顺序：输入 BGR 必须原样写入 ch0/ch1/ch2，不做 BGR<->RGB 转换。
void testChannelOrder() {
    const int image_w = 8;
    const int image_h = 8;
    TileConfig config;
    config.tile_size = 8;
    config.overlap_ratio_ppm = 0;
    config.model_width = 8;
    config.model_height = 8;
    config.max_batch = 1;

    TilePlanner planner;
    check(planner.plan(image_w, image_h, config) == TileStatus::kOk, "channel order plan");
    const TilePlan& plan = planner.plan();
    std::vector<uint8_t> src((size_t)image_w * image_h * 3);
    for (int y = 0; y < image_h; ++y) {
        for (int x = 0; x < image_w; ++x) {
            const size_t offset = ((size_t)y * image_w + x) * 3;
            src[offset + 0] = (uint8_t)(10 + x);            // B
            src[offset + 1] = (uint8_t)(40 + y);            // G
            src[offset + 2] = (uint8_t)(100 + x + y);       // R
        }
    }

    DeviceBuffer device_src;
    DeviceBuffer device_tiles;
    DeviceBuffer device_dst;
    const int per_image = image_w * image_h;
    device_src.allocate(src.size());
    device_tiles.allocate(sizeof(TileInfo));
    device_dst.allocate(sizeof(float) * 3 * (size_t)per_image);
    cudaMemcpy(device_src.ptr, src.data(), src.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(device_tiles.ptr, plan.tiles.data(), sizeof(TileInfo), cudaMemcpyHostToDevice);

    launchTilePreprocess(static_cast<const uint8_t*>(device_src.ptr), image_w, image_h, image_w * 3,
                         static_cast<const TileInfo*>(device_tiles.ptr), 1,
                         static_cast<float*>(device_dst.ptr), image_w, image_h, nullptr);
    cudaCheck("channel order kernel");

    std::vector<float> out((size_t)3 * per_image);
    cudaMemcpy(out.data(), device_dst.ptr, sizeof(float) * out.size(), cudaMemcpyDeviceToHost);
    const float inv = 1.0f / 255.0f;
    for (int y = 0; y < image_h; ++y) {
        for (int x = 0; x < image_w; ++x) {
            const size_t pixel = (size_t)y * image_w + x;
            const size_t offset = pixel * 3;
            checkNear(out[0 * (size_t)per_image + pixel], (float)src[offset + 0] * inv, 0.0f,
                      "channel B", pixel);
            checkNear(out[1 * (size_t)per_image + pixel], (float)src[offset + 1] * inv, 0.0f,
                      "channel G", pixel);
            checkNear(out[2 * (size_t)per_image + pixel], (float)src[offset + 2] * inv, 0.0f,
                      "channel R", pixel);
        }
    }
    std::printf("  %-42s ok\n", "BGR channel order preserved");
}

}  // namespace

int main() {
    std::printf("=== P2 tile preprocess test ===\n");
    std::mt19937 rng(20261128u);

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("FAIL: no CUDA device available\n");
        return 2;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("device: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    testExactNoResize(rng);
    testDownscales(rng);
    testPadding(rng);
    testPitchEquivalence(rng);
    testChannelOrder();

    std::printf("checks=%d failures=%d\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::printf("PASS: test_tile_preprocess\n");
        return 0;
    }
    std::printf("FAIL: test_tile_preprocess\n");
    return 1;
}
