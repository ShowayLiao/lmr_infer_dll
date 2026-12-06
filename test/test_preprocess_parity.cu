// P3.1 (2026-12-06) operator-level preprocessing parity harness.
//
// Standalone GPU tool (no TensorRT): reads one raw interleaved BGR uint8 frame,
// resizes it to a target size with a selectable algorithm, and writes the
// resulting float32 RGB CHW tensor (optionally ImageNet-normalized) to disk.
// tools/preprocess_parity.py drives it and compares the outputs with
// torchvision's F.interpolate reference.
//
// Modes:
//   npp_linear_u8   NPP nppiResize_8u_C3R(NPPI_INTER_LINEAR) + BGR->RGB layout
//                   kernel (the P2 production path)
//   npp_linear_f32  uint8 BGR -> float RGB packed, NPP nppiResize_32f_C3R
//                   (NPPI_INTER_LINEAR), planarize; isolates the uint8
//                   intermediate from the NPP sampling convention
//   npp_cubic_u8    NPP 8-bit cubic
//   npp_lanczos_u8  NPP 8-bit Lanczos
//   npp_super_u8    NPP 8-bit super-sampling (downscale only)
//   custom          launchResizeBilinearRGB01 (torchvision antialias=False
//                   aligned float32 bilinear)
//
// Usage:
//   test_preprocess_parity --mode <mode> --src in.bgr --sw 900 --sh 900 \
//        --dw 672 --dh 672 --out out.f32 [--norm imagenet|none] [--iters N]
//
// The raw input file must contain sw*sh*3 bytes in interleaved BGR order; the
// output file is a flat little-endian float32 array in CHW order, channel 0=R.

#include <cuda_runtime.h>
#include <nppi.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "limr/preprocess_kernels.h"

namespace {

void die(const std::string& message) {
    std::fprintf(stderr, "test_preprocess_parity: %s\n", message.c_str());
    std::exit(2);
}

bool starts_with(const std::string& value, const char* prefix) {
    return value.rfind(prefix, 0) == 0;
}

// BGR uint8 HWC -> packed RGB float32 HWC [0,1]
__global__ void bgr8ToRgbFloatKernel(const uint8_t* src, float* dst, int pixels) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pixels) {
        return;
    }
    const float scale = 1.0f / 255.0f;
    const uint8_t b = src[idx * 3 + 0];
    const uint8_t g = src[idx * 3 + 1];
    const uint8_t r = src[idx * 3 + 2];
    dst[idx * 3 + 0] = (float)r * scale;
    dst[idx * 3 + 1] = (float)g * scale;
    dst[idx * 3 + 2] = (float)b * scale;
}

// packed RGB float HWC -> planar RGB float CHW (with optional ImageNet norm)
__global__ void rgbPackedToPlanarKernel(const float* src, float* dst, int w, int h, bool skip_normalization) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixels = w * h;
    if (idx >= pixels) {
        return;
    }
    const float r = src[idx * 3 + 0];
    const float g = src[idx * 3 + 1];
    const float b = src[idx * 3 + 2];
    if (skip_normalization) {
        dst[0 * pixels + idx] = r;
        dst[1 * pixels + idx] = g;
        dst[2 * pixels + idx] = b;
    } else {
        dst[0 * pixels + idx] = (r - 0.485f) / 0.229f;
        dst[1 * pixels + idx] = (g - 0.456f) / 0.224f;
        dst[2 * pixels + idx] = (b - 0.406f) / 0.225f;
    }
}

// uint8 packed BGR -> planar RGB float CHW (with optional ImageNet norm)
__global__ void bgr8PackedToPlanarKernel(const uint8_t* src, float* dst, int w, int h, bool skip_normalization) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixels = w * h;
    if (idx >= pixels) {
        return;
    }
    const float scale = 1.0f / 255.0f;
    const float b = (float)src[idx * 3 + 0] * scale;
    const float g = (float)src[idx * 3 + 1] * scale;
    const float r = (float)src[idx * 3 + 2] * scale;
    if (skip_normalization) {
        dst[0 * pixels + idx] = r;
        dst[1 * pixels + idx] = g;
        dst[2 * pixels + idx] = b;
    } else {
        dst[0 * pixels + idx] = (r - 0.485f) / 0.229f;
        dst[1 * pixels + idx] = (g - 0.456f) / 0.224f;
        dst[2 * pixels + idx] = (b - 0.406f) / 0.225f;
    }
}

int interpolation_for_mode(const std::string& mode, bool* is_u8, bool* is_f32) {
    *is_u8 = false;
    *is_f32 = false;
    if (mode == "npp_linear_u8") {
        *is_u8 = true;
        return NPPI_INTER_LINEAR;
    }
    if (mode == "npp_linear_f32") {
        *is_f32 = true;
        return NPPI_INTER_LINEAR;
    }
    if (mode == "npp_cubic_u8") {
        *is_u8 = true;
        return NPPI_INTER_CUBIC;
    }
    if (mode == "npp_lanczos_u8") {
        *is_u8 = true;
        return NPPI_INTER_LANCZOS;
    }
    if (mode == "npp_super_u8") {
        *is_u8 = true;
        return NPPI_INTER_SUPER;
    }
    return -1;
}

std::vector<uint8_t> read_file(const char* path, size_t expected) {
    std::FILE* handle = std::fopen(path, "rb");
    if (handle == nullptr) {
        die(std::string("cannot open input ") + path);
    }
    std::fseek(handle, 0, SEEK_END);
    const long size = std::ftell(handle);
    std::fseek(handle, 0, SEEK_SET);
    if (size < 0 || (size_t)size != expected) {
        std::fclose(handle);
        die("input size mismatch: expected " + std::to_string(expected) + " bytes, got " + std::to_string(size));
    }
    std::vector<uint8_t> data(expected);
    if (std::fread(data.data(), 1, expected, handle) != expected) {
        std::fclose(handle);
        die("short read on input");
    }
    std::fclose(handle);
    return data;
}

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        die(std::string(what) + ": " + cudaGetErrorString(status));
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string mode = "custom";
    std::string src_path;
    std::string out_path;
    std::string norm = "none";
    int src_w = 900;
    int src_h = 900;
    int dst_w = 672;
    int dst_h = 672;
    int iters = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                die(std::string("missing value for ") + name);
            }
            return argv[++i];
        };
        if (arg == "--mode") {
            mode = next("--mode");
        } else if (arg == "--src") {
            src_path = next("--src");
        } else if (arg == "--out") {
            out_path = next("--out");
        } else if (arg == "--sw") {
            src_w = std::atoi(next("--sw").c_str());
        } else if (arg == "--sh") {
            src_h = std::atoi(next("--sh").c_str());
        } else if (arg == "--dw") {
            dst_w = std::atoi(next("--dw").c_str());
        } else if (arg == "--dh") {
            dst_h = std::atoi(next("--dh").c_str());
        } else if (arg == "--norm") {
            norm = next("--norm");
        } else if (arg == "--iters") {
            iters = std::atoi(next("--iters").c_str());
        } else if (arg == "--help" || arg == "-h") {
            std::printf("usage: %s --mode <mode> --src in.bgr --sw W --sh H --dw W --dh H --out out.f32 [--norm none|imagenet] [--iters N]\n", argv[0]);
            return 0;
        } else {
            die("unknown argument " + arg);
        }
    }
    if (src_path.empty() || out_path.empty()) {
        die("--src and --out are required");
    }
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        die("invalid dimensions");
    }
    const bool skip_normalization = (norm != "imagenet");

    bool is_u8 = false;
    bool is_f32 = false;
    const int interpolation = interpolation_for_mode(mode, &is_u8, &is_f32);
    const bool is_custom = (mode == "custom");
    if (!is_custom && interpolation < 0) {
        die("unknown --mode " + mode);
    }

    const size_t src_bytes = (size_t)src_w * src_h * 3;
    const size_t dst_bytes = (size_t)dst_w * dst_h * 3;
    const size_t out_floats = (size_t)dst_w * dst_h * 3;
    std::vector<uint8_t> host_src = read_file(src_path.c_str(), src_bytes);
    std::vector<float> host_out(out_floats, 0.0f);

    check(cudaSetDevice(0), "cudaSetDevice");
    uint8_t* dev_src = nullptr;
    uint8_t* dev_u8 = nullptr;
    float* dev_f32_src = nullptr;
    float* dev_f32_dst = nullptr;
    float* dev_out = nullptr;
    check(cudaMalloc((void**)&dev_src, src_bytes), "cudaMalloc src");
    check(cudaMalloc((void**)&dev_out, out_floats * sizeof(float)), "cudaMalloc out");
    if (is_u8) {
        check(cudaMalloc((void**)&dev_u8, dst_bytes), "cudaMalloc u8");
    }
    if (is_f32) {
        check(cudaMalloc((void**)&dev_f32_src, src_bytes * sizeof(float)), "cudaMalloc f32 src");
        check(cudaMalloc((void**)&dev_f32_dst, out_floats * sizeof(float)), "cudaMalloc f32 dst");
    }
    check(cudaMemcpy(dev_src, host_src.data(), src_bytes, cudaMemcpyHostToDevice), "H2D src");

    cudaEvent_t start;
    cudaEvent_t stop;
    check(cudaEventCreate(&start), "event create");
    check(cudaEventCreate(&stop), "event create");
    float total_ms = 0.0f;
    const int runs = (iters > 0) ? iters : 1;

    for (int run = 0; run < runs; ++run) {
        check(cudaEventRecord(start), "record start");
        if (is_custom) {
            launchResizeBilinearRGB01(dev_src, src_w, src_h, dev_out, dst_w, dst_h, 0, skip_normalization);
        } else if (is_u8) {
            const NppStreamContext npp_ctx = {};
            NppiSize src_size = {src_w, src_h};
            NppiRect src_roi = {0, 0, src_w, src_h};
            NppiSize dst_size = {dst_w, dst_h};
            NppiRect dst_roi = {0, 0, dst_w, dst_h};
            (void)npp_ctx;
            NppStatus status = nppiResize_8u_C3R(dev_src, src_w * 3, src_size, src_roi,
                                                 dev_u8, dst_w * 3, dst_size, dst_roi, interpolation);
            if (status != NPP_SUCCESS) {
                die("nppiResize_8u_C3R failed: " + std::to_string((int)status));
            }
            const int pixels = dst_w * dst_h;
            const int threads = 256;
            const int blocks = (pixels + threads - 1) / threads;
            bgr8PackedToPlanarKernel<<<blocks, threads>>>(dev_u8, dev_out, dst_w, dst_h, skip_normalization);
        } else {
            const int src_pixels = src_w * src_h;
            const int threads = 256;
            const int blocks = (src_pixels + threads - 1) / threads;
            bgr8ToRgbFloatKernel<<<blocks, threads>>>(dev_src, dev_f32_src, src_pixels);
            NppiSize src_size = {src_w, src_h};
            NppiRect src_roi = {0, 0, src_w, src_h};
            NppiSize dst_size = {dst_w, dst_h};
            NppiRect dst_roi = {0, 0, dst_w, dst_h};
            NppStatus status = nppiResize_32f_C3R(dev_f32_src, src_w * 3 * (int)sizeof(float), src_size, src_roi,
                                                  dev_f32_dst, dst_w * 3 * (int)sizeof(float), dst_size, dst_roi, interpolation);
            if (status != NPP_SUCCESS) {
                die("nppiResize_32f_C3R failed: " + std::to_string((int)status));
            }
            const int dst_pixels = dst_w * dst_h;
            const int dst_blocks = (dst_pixels + threads - 1) / threads;
            rgbPackedToPlanarKernel<<<dst_blocks, threads>>>(dev_f32_dst, dev_out, dst_w, dst_h, skip_normalization);
        }
        check(cudaEventRecord(stop), "record stop");
        check(cudaEventSynchronize(stop), "event sync");
        float elapsed = 0.0f;
        check(cudaEventElapsedTime(&elapsed, start, stop), "event elapsed");
        total_ms += elapsed;
    }

    check(cudaMemcpy(host_out.data(), dev_out, out_floats * sizeof(float), cudaMemcpyDeviceToHost), "D2H out");

    std::FILE* handle = std::fopen(out_path.c_str(), "wb");
    if (handle == nullptr) {
        die(std::string("cannot open output ") + out_path);
    }
    if (std::fwrite(host_out.data(), sizeof(float), out_floats, handle) != out_floats) {
        std::fclose(handle);
        die("short write on output");
    }
    std::fclose(handle);

    double sum = 0.0;
    float min_value = host_out[0];
    float max_value = host_out[0];
    for (float value : host_out) {
        sum += value;
        min_value = std::fmin(min_value, value);
        max_value = std::fmax(max_value, value);
    }
    std::printf("mode=%s src=%dx%d dst=%dx%d norm=%s mean=%.6f min=%.6f max=%.6f avg_ms=%.3f\n",
                mode.c_str(), src_w, src_h, dst_w, dst_h, norm.c_str(),
                sum / (double)out_floats, min_value, max_value, total_ms / (float)runs);

    check(cudaFree(dev_src), "free src");
    check(cudaFree(dev_u8), "free u8");
    check(cudaFree(dev_f32_src), "free f32 src");
    check(cudaFree(dev_f32_dst), "free f32 dst");
    check(cudaFree(dev_out), "free out");
    check(cudaEventDestroy(start), "event destroy");
    check(cudaEventDestroy(stop), "event destroy");
    return 0;
}
