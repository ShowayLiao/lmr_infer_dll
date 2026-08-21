#include "limr/lmr_infer.h"
#include <cstdio>
#include <cstdint>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::printf("usage: test_limr_dll <path_to.engine>\n");
        return 2;
    }
    const char* engine = argv[1];
    LmrContext* ctx = lmr_create(engine, 224, 224, 224, 224, 0.5f);
    if (!ctx) { std::printf("FAIL: lmr_create returned NULL\n"); return 1; }

    const int W = 224, H = 224;
    std::vector<uint8_t> bgr((size_t)W * H * 3, 0);
    for (int y = 80; y < 140; ++y)
        for (int x = 80; x < 140; ++x) {
            const size_t i = ((size_t)y * W + x) * 3;
            bgr[i] = 255; bgr[i + 1] = 255; bgr[i + 2] = 255;
        }
    std::vector<uint8_t> mask((size_t)224 * 224);
    float score = 0; int label = 0;
    const int rc = lmr_infer(ctx, bgr.data(), W, H, mask.data(), &score, &label);
    std::printf("rc=%d score=%f label=%d mask[0..3]=%u,%u,%u,%u\n",
                rc, score, label, mask[0], mask[1], mask[2], mask[3]);
    lmr_destroy(ctx);
    if (rc != 0) { std::printf("FAIL: lmr_infer rc=%d\n", rc); return 1; }
    std::printf("PASS: create->infer->destroy OK, mask size=%zu\n", mask.size());
    return 0;
}
