// P4 (2026-12-07) deployment-guard self test.
//
// Covers the P4 hardening of the C ABI without changing it:
//   * lmr_create() argument validation (null/empty path, non-positive or
//     oversized dimensions) returning NULL plus an explicit error code/message;
//   * engine I/O contract validation (input shape mismatch, model_out mismatch)
//     reported as distinct error codes instead of a bare NULL;
//   * the LMR_NPP_RESIZE / LMR_PREPROCESS_BACKEND grammar (unset/0/cuda,
//     1/npp/true, unknown -> warning + CUDA) as far as it is observable from
//     outside the DLL: every accepted spelling must still create a working
//     context, and the resolved backend is printed by lmr_create();
//   * CUDA launch/copy error propagation: exercised through the real
//     preprocess/infer path (a launch failure cannot be forced portably, so the
//     positive path is asserted instead: debug preprocess + infer still succeed
//     and return finite values after the checked launches).
//
// Usage:
//   test_deploy_guard [engine_path] [input_size]
// With no engine path only the argument/grammar tests run (engine-dependent
// cases are reported as SKIP). Returns 0 when all executed checks pass.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "limr/lmr_infer.h"

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const std::string& what) {
    ++g_checks;
    if (!condition) {
        ++g_failures;
        std::cout << "[FAIL] " << what << std::endl;
    } else {
        std::cout << "[ok]   " << what << std::endl;
    }
}

bool messageContains(const char* needle) {
    const char* message = lmr_last_error_message();
    return message != nullptr && std::strstr(message, needle) != nullptr;
}

bool setEnv(const char* name, const char* value) {
#ifdef _WIN32
    // _putenv_s() requires a non-null value; an empty string removes the variable.
    return _putenv_s(name, value != nullptr ? value : "") == 0;
#else
    if (value == nullptr || value[0] == '\0') return unsetenv(name) == 0;
    return setenv(name, value, 1) == 0;
#endif
}

void expectCreateError(const char* engine_path, int input_w, int input_h, int model_out_w,
                       int model_out_h, int expected_code, const char* expected_text,
                       const std::string& what) {
    LmrContext* ctx = lmr_create(engine_path, input_w, input_h, model_out_w, model_out_h, 0.5f);
    check(ctx == nullptr, what + ": returns NULL");
    if (ctx != nullptr) lmr_destroy(ctx);
    check(lmr_last_error() == expected_code,
          what + ": error code == " + std::to_string(expected_code) + " (got " +
              std::to_string(lmr_last_error()) + ")");
    check(messageContains(expected_text),
          what + ": message mentions '" + expected_text + "' (got '" + lmr_last_error_message() + "')");
}

}  // namespace

int main(int argc, char** argv) {
    const char* engine_path = (argc > 1) ? argv[1] : nullptr;
    const int input_size = (argc > 2) ? std::atoi(argv[2]) : 672;

    std::cout << "=== P4 deployment guard test ===" << std::endl;
    std::cout << "engine: " << (engine_path != nullptr ? engine_path : "<none, engine tests skipped>")
              << ", input_size=" << input_size << std::endl;

    // ------------------------------------------------------------------
    // 1) Argument validation (no engine needed).
    // ------------------------------------------------------------------
    {
        LmrContext* ctx = lmr_create(nullptr, 672, 672, 672, 672, 0.5f);
        check(ctx == nullptr, "create(NULL path): returns NULL");
        if (ctx != nullptr) lmr_destroy(ctx);
        check(lmr_last_error() == LMR_ERR_INVALID_ARG, "create(NULL path): LMR_ERR_INVALID_ARG");
        check(messageContains("engine_path"), "create(NULL path): message names engine_path");
    }
    expectCreateError("dummy.engine", 0, 672, 672, 672, LMR_ERR_INVALID_ARG, "positive",
                      "create(input_w=0)");
    expectCreateError("dummy.engine", 672, -3, 672, 672, LMR_ERR_INVALID_ARG, "positive",
                      "create(input_h=-3)");
    expectCreateError("dummy.engine", 20000, 672, 672, 672, LMR_ERR_INVALID_ARG, "16384",
                      "create(input_w=20000)");
    expectCreateError("dummy.engine", 672, 672, 0, 672, LMR_ERR_INVALID_ARG, "positive",
                      "create(model_out_w=0)");
    expectCreateError("dummy.engine", 672, 672, 672, 20000, LMR_ERR_INVALID_ARG, "16384",
                      "create(model_out_h=20000)");

    check(lmr_infer(nullptr, nullptr, 64, 64, nullptr, nullptr, nullptr) == -1,
          "lmr_infer(NULL args): returns -1");
    check(lmr_last_error() == LMR_ERR_INVALID_ARG, "lmr_infer(NULL args): LMR_ERR_INVALID_ARG");
    check(lmr_preprocess_debug(nullptr, nullptr, 64, 64, nullptr) == -1,
          "lmr_preprocess_debug(NULL args): returns -1");

    if (engine_path == nullptr) {
        std::cout << "SKIP: engine-dependent checks (no engine path given)" << std::endl;
        std::cout << "RESULT: " << ((g_failures == 0) ? "PASS" : "FAIL") << " (" << g_checks
                  << " checks, " << g_failures << " failures)" << std::endl;
        return g_failures == 0 ? 0 : 1;
    }

    const int out_size = input_size;

    // ------------------------------------------------------------------
    // 2) Engine contract validation.
    // ------------------------------------------------------------------
    // Wrong input size: the engine input is [1,3,H,W]; a different H/W must be
    // rejected (ENGINE_LOAD when the engine layer refuses to load the plan for
    // the requested size, ENGINE_MISMATCH if it loads and the I/O check trips).
    // Either way the returned message must name the requested size.
    {
        const int wrong = (input_size == 224) ? 672 : 224;
        LmrContext* ctx = lmr_create(engine_path, wrong, wrong, out_size, out_size, 0.5f);
        check(ctx == nullptr, "create(wrong input size): returns NULL");
        if (ctx != nullptr) lmr_destroy(ctx);
        const int code = lmr_last_error();
        check(code == LMR_ERR_ENGINE_MISMATCH || code == LMR_ERR_ENGINE_LOAD,
              "create(wrong input size): ENGINE_MISMATCH or ENGINE_LOAD (got " +
                  std::to_string(code) + ")");
        check(messageContains("input") && messageContains(std::to_string(wrong).c_str()),
              "create(wrong input size): message names the requested size");
    }
    // Wrong model_out size: anomaly_map is [1,1,S,S]; a different S is a tensor
    // contract violation (5).
    {
        const int wrong = (out_size == 224) ? 672 : 224;
        LmrContext* ctx = lmr_create(engine_path, input_size, input_size, wrong, wrong, 0.5f);
        check(ctx == nullptr, "create(wrong model_out): returns NULL");
        if (ctx != nullptr) lmr_destroy(ctx);
        check(lmr_last_error() == LMR_ERR_TENSOR_CONTRACT,
              "create(wrong model_out): LMR_ERR_TENSOR_CONTRACT (got " +
                  std::to_string(lmr_last_error()) + ")");
        check(messageContains("model_out"), "create(wrong model_out): message names model_out");
    }
    // A corrupt/absent engine must map to ENGINE_LOAD (4).
    {
        LmrContext* ctx = lmr_create("Z:\\nonexistent\\p4_no_such.engine", input_size, input_size,
                                     out_size, out_size, 0.5f);
        check(ctx == nullptr, "create(corrupt path): returns NULL");
        if (ctx != nullptr) lmr_destroy(ctx);
        check(lmr_last_error() == LMR_ERR_ENGINE_LOAD,
              "create(corrupt path): LMR_ERR_ENGINE_LOAD (got " +
                  std::to_string(lmr_last_error()) + ")");
    }

    // ------------------------------------------------------------------
    // 3) Backend-selection grammar: every accepted spelling must produce a
    //    working context (the chosen backend is printed by lmr_create()).
    // ------------------------------------------------------------------
    struct BackendCase {
        const char* primary;
        const char* legacy;
        const char* label;
    };
    const BackendCase cases[] = {
        {nullptr, nullptr, "unset/unset -> cuda"},
        {"", "", "empty/empty -> cuda"},
        {"0", nullptr, "LMR_NPP_RESIZE=0 -> cuda"},
        {"cuda", nullptr, "LMR_NPP_RESIZE=cuda -> cuda"},
        {"1", nullptr, "LMR_NPP_RESIZE=1 -> npp"},
        {"npp", nullptr, "LMR_NPP_RESIZE=npp -> npp"},
        {"true", nullptr, "LMR_NPP_RESIZE=true -> npp"},
        {"not-a-backend", nullptr, "invalid -> warn + cuda"},
        {nullptr, "npp", "legacy LMR_PREPROCESS_BACKEND=npp -> npp"},
        {nullptr, "0", "legacy LMR_PREPROCESS_BACKEND=0 -> cuda"},
        {"1", "0", "primary wins over legacy"},
    };
    for (const BackendCase& item : cases) {
        setEnv("LMR_NPP_RESIZE", item.primary);
        setEnv("LMR_PREPROCESS_BACKEND", item.legacy);
        LmrContext* ctx = lmr_create(engine_path, input_size, input_size, out_size, out_size, 0.5f);
        check(ctx != nullptr, std::string("backend ") + item.label + ": context created");
        if (ctx != nullptr) lmr_destroy(ctx);
        check(lmr_last_error() == LMR_ERR_NONE,
              std::string("backend ") + item.label + ": no error recorded");
    }
    setEnv("LMR_NPP_RESIZE", "");
    setEnv("LMR_PREPROCESS_BACKEND", "");

    // ------------------------------------------------------------------
    // 4) Positive path: debug preprocess + inference still work after the
    //    checked launches, with sane values.
    // ------------------------------------------------------------------
    LmrContext* ctx = lmr_create(engine_path, input_size, input_size, out_size, out_size, 0.5f);
    check(ctx != nullptr, "valid create: context created");
    check(lmr_last_error() == LMR_ERR_NONE, "valid create: no error recorded");
    if (ctx != nullptr) {
        const int frame_w = 64, frame_h = 64;
        std::vector<uint8_t> bgr((size_t)frame_w * frame_h * 3);
        for (int y = 0; y < frame_h; ++y) {
            for (int x = 0; x < frame_w; ++x) {
                const size_t i = ((size_t)y * frame_w + x) * 3;
                bgr[i + 0] = (uint8_t)(x * 255 / (frame_w - 1));  // B
                bgr[i + 1] = (uint8_t)(y * 255 / (frame_h - 1));  // G
                bgr[i + 2] = 128;                                 // R
            }
        }
        std::vector<float> tensor((size_t)input_size * input_size * 3, -1.0f);
        const int debug_rc = lmr_preprocess_debug(ctx, bgr.data(), frame_w, frame_h, tensor.data());
        check(debug_rc == 0, "lmr_preprocess_debug: rc == 0");
        bool finite = true, in_range = true;
        for (float value : tensor) {
            if (!std::isfinite(value)) { finite = false; break; }
            if (value < 0.0f || value > 1.0f) in_range = false;
        }
        check(finite, "preprocess debug output: all finite");
        check(in_range, "preprocess debug output: RGB01 in [0,1] (skip_normalization)");

        std::vector<uint8_t> mask((size_t)out_size * out_size, 0xEE);
        float score = -1.0f;
        int label = -1;
        const int infer_rc = lmr_infer(ctx, bgr.data(), frame_w, frame_h, mask.data(), &score, &label);
        check(infer_rc == 0, "lmr_infer: rc == 0");
        check(std::isfinite(score), "lmr_infer: score is finite");
        check(label == 0 || label == 1, "lmr_infer: label is 0/1");
        bool mask_valid = true;
        for (size_t i = 0; i < 512 && i < mask.size(); ++i) {
            if (mask[i] != 0 && mask[i] != 1) { mask_valid = false; break; }
        }
        check(mask_valid, "lmr_infer: mask values are 0/1");
        lmr_destroy(ctx);
    } else {
        std::cout << "[SKIP] positive-path checks (create failed)" << std::endl;
    }

    std::cout << "RESULT: " << ((g_failures == 0) ? "PASS" : "FAIL") << " (" << g_checks
              << " checks, " << g_failures << " failures)" << std::endl;
    return g_failures == 0 ? 0 : 1;
}
