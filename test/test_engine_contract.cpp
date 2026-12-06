// P3.4b (2026-12-07): deployment delivery-contract guard tests.
//
// Covers the three guarantees added to TrtEngine:
//   1. the engine-cache name distinguishes every identity input that can change
//      the derived engine bytes (ONNX content hash, input shape, requested
//      precision, TF32 policy, cache schema version);
//   2. raw-only engines (pred_score + anomaly_map, no pred_label/pred_mask) are
//      rejected at load() instead of failing later inside lmr_infer();
//   3. a malformed/corrupt engine, a raw-only engine and a shape mismatch all
//      produce an explicit, machine-checkable lastError() reason.
//
// Usage:
//   test_engine_contract <raw_engine> <deploy_engine> [square_size=672]
//
// The raw engine is expected to be rejected; the deploy engine is expected to
// load and to expose the full four-tensor contract. No inference is performed.

#include "engine/TrtEngine.h"

#include <cuda_runtime.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) {
        std::cout << "[PASS] " << what << std::endl;
    } else {
        ++g_failures;
        std::cout << "[FAIL] " << what << std::endl;
    }
}

bool writeTextFile(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    return out.good();
}

bool writeGarbage(const fs::path& path, size_t bytes) {
    std::vector<char> data(bytes);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<char>((i * 37u + 11u) & 0xFFu);
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    return out.good();
}

void testCacheIdentity(const fs::path& tmp) {
    std::cout << "\n== cache identity ==" << std::endl;
    const fs::path onnx_a = tmp / "identity_a.onnx";
    const fs::path onnx_b = tmp / "identity_b.onnx";
    check(writeTextFile(onnx_a, "onnx-content-A"), "write cache-identity fixture A");
    check(writeTextFile(onnx_b, "onnx-content-A-plus-one-byte"), "write cache-identity fixture B");

    trt::EngineCacheKey base;
    base.requested_precision = trt::Precision::FP32;
    base.profile_height = 672;
    base.profile_width = 672;
    base.tf32_disabled = true;

    const fs::path p_base = trt::TrtEngine::getEngineCachePath(onnx_a, base);
    const std::string name = p_base.filename().string();
    std::cout << "  cache identity example: " << name << std::endl;
    check(p_base == trt::TrtEngine::getEngineCachePath(onnx_a, base),
          "cache path is deterministic for identical identity inputs");
    check(name.find(".672x672.onnx-") != std::string::npos,
          "cache name encodes the profile/input shape");
    check(name.find(".tf32off") != std::string::npos,
          "cache name encodes the TF32 policy");
    check(name.find(".reqfp32") != std::string::npos,
          "cache name encodes the requested precision");
    check(name.find(".s2.engine") != std::string::npos,
          "cache name encodes the cache schema version");

    trt::EngineCacheKey by_content = base;
    check(trt::TrtEngine::getEngineCachePath(onnx_b, by_content) != p_base,
          "different ONNX content hash changes the cache name");

    trt::EngineCacheKey by_shape = base;
    by_shape.profile_width = 896;
    check(trt::TrtEngine::getEngineCachePath(onnx_a, by_shape) != p_base,
          "different input shape changes the cache name");

    trt::EngineCacheKey by_precision = base;
    by_precision.requested_precision = trt::Precision::FP16;
    check(trt::TrtEngine::getEngineCachePath(onnx_a, by_precision) != p_base,
          "different requested precision changes the cache name");

    trt::EngineCacheKey by_tf32 = base;
    by_tf32.tf32_disabled = false;
    check(trt::TrtEngine::getEngineCachePath(onnx_a, by_tf32) != p_base,
          "different TF32 policy changes the cache name");

    trt::EngineCacheKey by_schema = base;
    by_schema.schema_version = 3;
    check(trt::TrtEngine::getEngineCachePath(onnx_a, by_schema) != p_base,
          "different cache schema version changes the cache name");
}

void testRawEngineRejected(const fs::path& raw_engine) {
    std::cout << "\n== raw-only engine rejection ==" << std::endl;
    trt::TrtEngine engine;
    check(!engine.load(raw_engine.string(), trt::Precision::FP32, 672, 672),
          "load(raw-only engine) returns false");
    check(engine.lastError().find("raw-only engine rejected") != std::string::npos,
          "error explicitly says 'raw-only engine rejected' (lastError: " + engine.lastError() + ")");
    check(engine.getEngineContract().role == trt::EngineRole::Unknown,
          "rejected engine leaves no deploy contract behind");
}

void testDeployEngineLoad(const fs::path& deploy_engine, int size) {
    std::cout << "\n== deploy engine contract @" << size << " ==" << std::endl;
    trt::TrtEngine engine;
    check(engine.load(deploy_engine.string(), trt::Precision::FP32, size, size),
          "load(deploy engine) returns true");
    if (engine.lastError().empty()) {
        const trt::EngineContract& contract = engine.getEngineContract();
        check(contract.role == trt::EngineRole::Deploy, "contract role is Deploy");
        check(contract.input_name == "input", "contract input name is 'input'");
        check(contract.input_height == size && contract.input_width == size,
              "contract input shape matches the requested size");
        check(contract.output_height > 0 && contract.output_width > 0,
              "contract records the anomaly_map output size");
    } else {
        check(false, "unexpected lastError: " + engine.lastError());
    }
}

void testShapeMismatch(const fs::path& deploy_engine, int size) {
    std::cout << "\n== input shape mismatch ==" << std::endl;
    const int mismatch_size = (size == 672) ? 224 : 672;
    trt::TrtEngine engine;
    check(!engine.load(deploy_engine.string(), trt::Precision::FP32, mismatch_size, mismatch_size),
          "load(deploy engine, " + std::to_string(mismatch_size) + ") returns false");
    check(engine.lastError().find("shape mismatch") != std::string::npos,
          "error says 'shape mismatch' (lastError: " + engine.lastError() + ")");
}

void testCorruptEngine(const fs::path& tmp) {
    std::cout << "\n== corrupt engine rejection ==" << std::endl;
    const fs::path corrupt = tmp / "corrupt.engine";
    check(writeGarbage(corrupt, 4096), "write corrupt-engine fixture");
    trt::TrtEngine engine;
    check(!engine.load(corrupt.string(), trt::Precision::FP32, 672, 672),
          "load(corrupt engine) returns false");
    check(!engine.lastError().empty(), "error reason is reported");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: test_engine_contract <raw_engine> <deploy_engine> [square_size=672]"
                  << std::endl;
        return 2;
    }
    const fs::path raw_engine(argv[1]);
    const fs::path deploy_engine(argv[2]);
    const int size = (argc >= 4) ? std::stoi(argv[3]) : 672;
    if (!fs::exists(raw_engine) || !fs::exists(deploy_engine)) {
        std::cerr << "engine file not found: raw=" << raw_engine.string()
                  << " deploy=" << deploy_engine.string() << std::endl;
        return 2;
    }

    fs::path tmp = fs::temp_directory_path() / "lmr_engine_contract_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);
    if (!fs::exists(tmp)) {
        std::cerr << "failed to create temp dir: " << tmp.string() << std::endl;
        return 2;
    }

    std::cout << "P3.4b engine delivery-contract guard test" << std::endl;
    std::cout << "  raw engine:    " << raw_engine.string() << std::endl;
    std::cout << "  deploy engine: " << deploy_engine.string() << std::endl;
    std::cout << "  size:          " << size << std::endl;

    testCacheIdentity(tmp);
    testRawEngineRejected(raw_engine);
    testDeployEngineLoad(deploy_engine, size);
    testShapeMismatch(deploy_engine, size);
    testCorruptEngine(tmp);

    fs::remove_all(tmp, ec);

    std::cout << "\n" << (g_checks - g_failures) << "/" << g_checks << " checks passed, "
              << g_failures << " failed" << std::endl;
    return g_failures == 0 ? 0 : 1;
}
