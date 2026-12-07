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
#include <tuple>
#include <vector>
#include <cstdlib>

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
    check(name.find(".cv2") != std::string::npos,
          "cache name encodes the provenance contract version");
    check(name.find(".s3.engine") != std::string::npos,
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
    by_schema.schema_version = trt::kEngineCacheSchemaVersion + 1;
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

// ---- P4 provenance sidecar tests -------------------------------------------

fs::path engineMetaPathFor(const fs::path& engine) {
    fs::path p = engine;
    p.replace_extension();
    return fs::path(p.string() + ".meta.json");
}

std::string readTextFile(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string replaceFirst(std::string text, const std::string& from, const std::string& to) {
    const size_t pos = text.find(from);
    if (pos != std::string::npos) {
        text.replace(pos, from.size(), to);
    }
    return text;
}

std::string withProvenanceV2(const std::string& legacy, int contract_version = 2) {
    std::string v2 = legacy;
    const size_t obj = v2.find('{');
    if (obj == std::string::npos) {
        return v2;
    }
    v2.insert(obj + 1, "\n  \"contract_version\": " + std::to_string(contract_version) + ",");
    return replaceFirst(v2, "\"schema_version\": 1", "\"schema_version\": 2");
}

std::string zeroEngineSha(const std::string& text) {
    std::string s = text;
    const size_t engine = s.find("\"engine\"");
    if (engine == std::string::npos) {
        return s;
    }
    const std::string key = "\"sha256\": \"";
    const size_t sha = s.find(key, engine);
    if (sha == std::string::npos) {
        return s;
    }
    const size_t value = sha + key.size();
    const size_t end = s.find('"', value);
    if (end == std::string::npos) {
        return s;
    }
    s.replace(value, end - value, std::string(64, '0'));
    return s;
}

fs::path prepareSidecarCaseEngine(const fs::path& tmp, const fs::path& deploy_engine) {
    const fs::path engine = tmp / "sidecar_case.engine";
    std::error_code ec;
    fs::remove(engine, ec);
    fs::copy_file(deploy_engine, engine, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        std::cerr << "copy engine failed: " << ec.message() << std::endl;
        return {};
    }
    return engine;
}

void testSidecarResolution(const fs::path& tmp) {
    std::cout << "\n== sidecar path resolution ==" << std::endl;
    const fs::path engine = tmp / "resolve_case.engine";
    check(writeTextFile(engine, "not-a-real-engine"), "write sidecar-resolution fixture");
    const fs::path primary = tmp / "resolve_case.meta.json";
    const fs::path legacy = tmp / "resolve_case.engine.meta.json";
    std::error_code ec;
    fs::remove(primary, ec);
    fs::remove(legacy, ec);

    const std::vector<fs::path> candidates = trt::TrtEngine::getEngineSidecarCandidates(engine);
    check(candidates.size() == 2, "two engine sidecar candidate names are reported");
    check(candidates.size() >= 1 && candidates[0].filename() == "resolve_case.meta.json",
          "primary candidate is <stem>.meta.json");
    check(candidates.size() >= 2 && candidates[1].filename() == "resolve_case.engine.meta.json",
          "legacy candidate is <engine>.meta.json");

    check(writeTextFile(primary, "{}"), "write primary-named sidecar fixture");
    check(trt::TrtEngine::getEngineSidecarPath(engine) == primary,
          "getEngineSidecarPath resolves the primary name");
    check(writeTextFile(legacy, "{}"), "write legacy-named sidecar fixture");
    check(trt::TrtEngine::getEngineSidecarPath(engine) == primary,
          "getEngineSidecarPath keeps the primary name when both exist");
    fs::remove(primary, ec);
    check(trt::TrtEngine::getEngineSidecarPath(engine) == legacy,
          "getEngineSidecarPath falls back to the legacy name");
}

void testEngineSidecarContract(const fs::path& tmp, const fs::path& deploy_engine, int size) {
    std::cout << "\n== engine provenance sidecar ==" << std::endl;
    const std::string legacy = readTextFile(engineMetaPathFor(deploy_engine));
    check(!legacy.empty(), "read P2 deploy meta as the legacy sidecar fixture");
    const fs::path engine = prepareSidecarCaseEngine(tmp, deploy_engine);
    if (engine.empty()) {
        check(false, "prepare the sidecar case engine");
        return;
    }
    const fs::path primary = tmp / "sidecar_case.meta.json";
    const fs::path legacy_name = tmp / "sidecar_case.engine.meta.json";
    std::error_code ec;

    auto reset_meta = [&]() {
        fs::remove(primary, ec);
        fs::remove(legacy_name, ec);
    };
    auto load_case = [&]() {
        trt::TrtEngine probe;
        const bool ok = probe.load(engine.string(), trt::Precision::FP32, size, size);
        return std::make_pair(ok, probe.lastError());
    };
    auto rejected_with = [&](const std::string& meta, const fs::path& meta_path,
                             const std::string& needle, const std::string& label) {
        reset_meta();
        check(writeTextFile(meta_path, meta), "write sidecar fixture: " + label);
        const auto result = load_case();
        check(!result.first && result.second.find(needle) != std::string::npos,
              label + " (lastError: " + result.second + ")");
    };

    // a) primary naming + explicit contract_version=2 -> accepted
    reset_meta();
    check(writeTextFile(primary, withProvenanceV2(legacy)), "write v2 sidecar at primary naming");
    {
        trt::TrtEngine probe;
        const bool ok = probe.load(engine.string(), trt::Precision::FP32, size, size);
        check(ok, "load with a valid contract_version=2 sidecar succeeds");
        check(ok && probe.lastSidecar().found && probe.lastSidecar().path == primary.string(),
              "lastSidecar reports the verified sidecar path");
    }

    // b) legacy file naming -> accepted with a warning
    reset_meta();
    check(writeTextFile(legacy_name, withProvenanceV2(legacy)), "write v2 sidecar at legacy naming");
    {
        const auto result = load_case();
        check(result.first, "legacy sidecar naming is accepted (with warning)");
    }

    // c) legacy content (schema v1, no contract_version) -> accepted as v1
    reset_meta();
    check(writeTextFile(primary, legacy), "write legacy P2 sidecar content");
    {
        const auto result = load_case();
        check(result.first, "legacy sidecar without contract_version is accepted as v1");
    }

    // d) explicit contract_version mismatch -> rejected
    rejected_with(withProvenanceV2(legacy, 1), primary, "contract_version",
                  "sidecar contract_version mismatch is rejected");

    // e) engine SHA256 mismatch -> rejected
    rejected_with(zeroEngineSha(withProvenanceV2(legacy)), primary, "SHA256 mismatch",
                  "sidecar engine SHA256 mismatch is rejected");

    // f) precision mismatch -> rejected
    rejected_with(replaceFirst(withProvenanceV2(legacy), "\"precision\": \"fp32\"",
                               "\"precision\": \"fp16\""),
                  primary, "records precision", "sidecar precision mismatch is rejected");

    // g) TF32 mismatch -> rejected
    rejected_with(replaceFirst(withProvenanceV2(legacy), "\"tf32\": \"off\"", "\"tf32\": \"on\""),
                  primary, "tf32", "sidecar TF32 mismatch is rejected");

    // h) IO mismatch -> rejected after the engine is deserialized
    rejected_with(replaceFirst(withProvenanceV2(legacy), "\"name\": \"input\"", "\"name\": \"bogus\""),
                  primary, "Provenance sidecar", "sidecar/engine IO mismatch is rejected");

    // i) missing sidecar: legacy load succeeds; strict mode rejects
    reset_meta();
    {
        const auto result = load_case();
        check(result.first, "engine without a sidecar loads as a legacy artifact");
    }
    _putenv_s("LMR_STRICT_SIDECAR", "1");
    {
        const auto result = load_case();
        check(!result.first && result.second.find("Missing provenance sidecar") != std::string::npos,
              "LMR_STRICT_SIDECAR=1 rejects an engine without a sidecar (lastError: " +
                  result.second + ")");
    }
    // j) strict mode also rejects legacy sidecar content without contract_version
    check(writeTextFile(primary, legacy), "write legacy sidecar for strict-mode fixture");
    {
        const auto result = load_case();
        check(!result.first && result.second.find("Strict provenance mode") != std::string::npos,
              "strict mode rejects a sidecar without contract_version (lastError: " +
                  result.second + ")");
    }
    _putenv_s("LMR_STRICT_SIDECAR", "");
    reset_meta();
}

void testOnnxSourceValidation(const fs::path& tmp) {
    std::cout << "\n== ONNX provenance sidecar ==" << std::endl;
    const fs::path onnx = tmp / "source_case.onnx";
    check(writeTextFile(onnx, "dummy-onnx-bytes-for-sidecar-tests"), "write ONNX fixture");
    const std::string sha = trt::TrtEngine::sha256FileHex(onnx.string());
    check(sha.size() == 64, "sha256FileHex returns a 64-char hex digest");
    const std::string bytes = std::to_string(fs::file_size(onnx));
    auto make_meta = [&](const std::string& sha_value, const std::string& input_shape,
                         const std::string& dtype, int bytes_delta) {
        const long long size = static_cast<long long>(fs::file_size(onnx)) + bytes_delta;
        return std::string("{\n  \"onnx\": {\n    \"sha256\": \"") + sha_value +
               "\",\n    \"bytes\": " + std::to_string(size) +
               "\n  },\n  \"io\": {\n    \"inputs\": [\n      {\n        \"name\": \"input\",\n"
               "        \"shape\": " + input_shape + ",\n        \"dtype\": \"" + dtype +
               "\"\n      }\n    ]\n  }\n}\n";
    };
    const fs::path sidecar = tmp / "source_case.onnx.meta.json";
    const fs::path legacy_named = tmp / "source_case.meta.json";

    auto request = [](int h, int w) {
        trt::SidecarRequest req;
        req.requested_precision = trt::Precision::FP32;
        req.tf32_off = true;
        req.height = h;
        req.width = w;
        return req;
    };
    auto validate = [&](const fs::path& sidecar_path, int h, int w) {
        (void)sidecar_path;
        trt::SidecarProvenance provenance;
        std::string error;
        const bool ok = trt::TrtEngine::validateSourceSidecar(
            onnx.string(), request(h, w), provenance, error);
        return std::make_tuple(ok, provenance, error);
    };

    std::error_code ec;
    fs::remove(sidecar, ec);
    fs::remove(legacy_named, ec);

    // a) valid sidecar at the primary naming -> accepted
    check(writeTextFile(sidecar, make_meta(sha, "[1,3,224,224]", "float32", 0)),
          "write valid ONNX sidecar");
    {
        auto result = validate(sidecar, 224, 224);
        const auto& provenance = std::get<1>(result);
        check(std::get<0>(result) && provenance.found,
              "valid ONNX sidecar is accepted and reported as found");
        check(provenance.input_shape == std::vector<int64_t>{1, 3, 224, 224},
              "ONNX sidecar input shape is parsed");
    }

    // b) shape mismatch -> rejected
    {
        auto result = validate(sidecar, 672, 672);
        check(!std::get<0>(result) && std::get<2>(result).find("records input shape") !=
                  std::string::npos,
              "ONNX sidecar shape mismatch is rejected (error: " + std::get<2>(result) + ")");
    }

    // c) hash mismatch -> rejected
    check(writeTextFile(sidecar, make_meta(std::string(64, '0'), "[1,3,224,224]", "float32", 0)),
          "write ONNX sidecar with a wrong SHA256");
    {
        auto result = validate(sidecar, 224, 224);
        check(!std::get<0>(result) &&
                  std::get<2>(result).find("ONNX SHA256 mismatch") != std::string::npos,
              "ONNX sidecar SHA256 mismatch is rejected");
    }

    // d) dtype mismatch is a warning only (TensorRT follows the ONNX dtypes)
    check(writeTextFile(sidecar, make_meta(sha, "[1,3,224,224]", "float16", 0)),
          "write ONNX sidecar with a non-matching dtype");
    {
        auto result = validate(sidecar, 224, 224);
        check(std::get<0>(result), "ONNX sidecar dtype mismatch is a warning, not an error");
    }

    // e) byte-size mismatch -> rejected
    check(writeTextFile(sidecar, make_meta(sha, "[1,3,224,224]", "float32", 1)),
          "write ONNX sidecar with a wrong byte size");
    {
        auto result = validate(sidecar, 224, 224);
        check(!std::get<0>(result) && std::get<2>(result).find("bytes") != std::string::npos,
              "ONNX sidecar byte-size mismatch is rejected");
    }

    // f) missing sidecar: warning only; strict mode rejects
    fs::remove(sidecar, ec);
    {
        auto result = validate(sidecar, 224, 224);
        check(std::get<0>(result) && !std::get<1>(result).found,
              "missing ONNX sidecar is accepted with a warning");
    }
    _putenv_s("LMR_STRICT_SIDECAR", "1");
    {
        auto result = validate(sidecar, 224, 224);
        check(!std::get<0>(result) &&
                  std::get<2>(result).find("Missing provenance sidecar") != std::string::npos,
              "LMR_STRICT_SIDECAR=1 rejects a missing ONNX sidecar");
    }
    _putenv_s("LMR_STRICT_SIDECAR", "");

    // g) explicit <stem>.meta.json is also discovered (secondary candidate)
    check(writeTextFile(legacy_named, make_meta(sha, "[1,3,224,224]", "float32", 0)),
          "write ONNX sidecar at the stem naming");
    {
        auto result = validate(legacy_named, 224, 224);
        check(std::get<0>(result) && std::get<1>(result).found,
              "ONNX sidecar at <stem>.meta.json is discovered");
    }
    fs::remove(legacy_named, ec);
}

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
    testSidecarResolution(tmp);
    testEngineSidecarContract(tmp, deploy_engine, size);
    testOnnxSourceValidation(tmp);

    fs::remove_all(tmp, ec);

    std::cout << "\n" << (g_checks - g_failures) << "/" << g_checks << " checks passed, "
              << g_failures << " failed" << std::endl;
    return g_failures == 0 ? 0 : 1;
}
