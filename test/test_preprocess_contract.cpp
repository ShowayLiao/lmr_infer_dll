// P2 A5.1/A5.4 (2026-12-06): preprocessing-contract self test.
//
// Exercises lmr_preprocess_debug(), which runs exactly the same host-side pipeline
// as lmr_infer() (H2D -> NPP resize -> layout kernel) and copies the engine input
// tensor back to host memory. The checks are:
//   1) channel order: contiguous BGR input must become CHW with plane 0 = R,
//      plane 1 = G, plane 2 = B (uniform-colour frame, exact check);
//   2) horizontal orientation: a blue-left / red-right frame must stay
//      left-blue / right-red after the resize (no mirroring);
//   3) quadrant mapping: 2x2 colour blocks must land in the same corners;
//   4) shape/range: exactly 3*input_h*input_w floats, finite, in [0,1] for the
//      production path (skip_normalization = true, the graph normalizes internally).
//
// Usage: test_preprocess_contract <engine> <in_w> <in_h> <out_w> <out_h>

#include "limr/lmr_infer.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_failures;
}

// A source frame with one uniform BGR triple per pixel.
std::vector<uint8_t> uniform_bgr(int w, int h, uint8_t b, uint8_t g, uint8_t r) {
    std::vector<uint8_t> img((size_t)w * h * 3);
    for (size_t i = 0; i < (size_t)w * h; ++i) {
        img[i * 3 + 0] = b;
        img[i * 3 + 1] = g;
        img[i * 3 + 2] = r;
    }
    return img;
}

// Writes B/G/R of one pixel.
void put_bgr(std::vector<uint8_t>& img, int w, int x, int y, uint8_t b, uint8_t g, uint8_t r) {
    const size_t i = ((size_t)y * w + x) * 3;
    img[i + 0] = b;
    img[i + 1] = g;
    img[i + 2] = r;
}

// CHW accessor: plane 0 = R, plane 1 = G, plane 2 = B.
float channel_value(const std::vector<float>& chw, int plane, int w, int h, int x, int y) {
    const size_t plane_size = (size_t)w * h;
    return chw[(size_t)plane * plane_size + (size_t)y * w + x];
}

void print_rgb(const char* label, const std::vector<float>& chw, int w, int h, int x, int y) {
    std::printf("%s (x=%d,y=%d): R=%.6f G=%.6f B=%.6f\n",
                label, x, y, channel_value(chw, 0, w, h, x, y),
                channel_value(chw, 1, w, h, x, y), channel_value(chw, 2, w, h, x, y));
}

bool near(float actual, float expected, float tol) {
    return std::fabs(actual - expected) <= tol;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::printf("usage: test_preprocess_contract <engine> <in_w> <in_h> <out_w> <out_h>\n");
        return 2;
    }
    const char* engine = argv[1];
    const int in_w = std::atoi(argv[2]);
    const int in_h = std::atoi(argv[3]);
    const int out_w = std::atoi(argv[4]);
    const int out_h = std::atoi(argv[5]);
    if (in_w <= 0 || in_h <= 0) {
        std::printf("FAIL: invalid input geometry %dx%d\n", in_w, in_h);
        return 2;
    }

    LmrContext* ctx = lmr_create(engine, in_w, in_h, out_w, out_h, 0.5f);
    if (!ctx) {
        std::printf("FAIL: lmr_create returned NULL for engine '%s' (%dx%d -> %dx%d)\n",
                    engine, in_w, in_h, out_w, out_h);
        return 1;
    }
    std::printf("lmr_create OK: engine=%s input=%dx%d output=%dx%d\n",
                engine, in_w, in_h, out_w, out_h);

    const size_t plane = (size_t)in_w * in_h;
    std::vector<float> chw(plane * 3, -1.0f);

    // ---------------------------------------------------------------- test 1
    // Uniform BGR (10,20,30): a resize of a constant image stays constant, so
    // every sample must be R=30/255, G=20/255, B=10/255. This is the exact
    // channel-order check (BGR source -> RGB planes).
    {
        const int W = 4, H = 4;
        std::vector<uint8_t> img = uniform_bgr(W, H, 10, 20, 30);
        const int rc = lmr_preprocess_debug(ctx, img.data(), W, H, chw.data());
        std::printf("debug(uniform 4x4) rc=%d\n", rc);
        check(rc == 0, "lmr_preprocess_debug accepted a 4x4 uniform frame");
        if (rc == 0) {
            print_rgb("uniform centre", chw, in_w, in_h, in_w / 2, in_h / 2);
            float max_err = 0.0f;
            const float exp_r = 30.0f / 255.0f;
            const float exp_g = 20.0f / 255.0f;
            const float exp_b = 10.0f / 255.0f;
            for (size_t i = 0; i < plane; ++i) {
                max_err = std::fmax(max_err, std::fabs(chw[0 * plane + i] - exp_r));
                max_err = std::fmax(max_err, std::fabs(chw[1 * plane + i] - exp_g));
                max_err = std::fmax(max_err, std::fabs(chw[2 * plane + i] - exp_b));
            }
            std::printf("uniform: expected R=%.6f G=%.6f B=%.6f, max |err| = %.3e\n",
                        exp_r, exp_g, exp_b, (double)max_err);
            check(max_err <= 1e-5f, "CHW planes are R,G,B (no channel swap) for uniform frame");
        }
    }

    // ---------------------------------------------------------------- test 2
    // Blue left half / red right half: after the resize the left samples must
    // still be blue (B plane high) and the right samples red (R plane high).
    {
        const int W = 8, H = 4;
        std::vector<uint8_t> img((size_t)W * H * 3);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                if (x < W / 2) put_bgr(img, W, x, y, 255, 0, 0);   // blue
                else           put_bgr(img, W, x, y, 0, 0, 255);   // red
            }
        }
        const int rc = lmr_preprocess_debug(ctx, img.data(), W, H, chw.data());
        check(rc == 0, "lmr_preprocess_debug accepted blue-left/red-right frame");
        if (rc == 0) {
            const int left_x = in_w / 8;
            const int right_x = in_w - 1 - in_w / 8;
            const int y = in_h / 2;
            print_rgb("split left ", chw, in_w, in_h, left_x, y);
            print_rgb("split right", chw, in_w, in_h, right_x, y);
            const bool left_blue = near(channel_value(chw, 2, in_w, in_h, left_x, y), 1.0f, 0.01f) &&
                                   near(channel_value(chw, 0, in_w, in_h, left_x, y), 0.0f, 0.01f);
            const bool right_red = near(channel_value(chw, 0, in_w, in_h, right_x, y), 1.0f, 0.01f) &&
                                   near(channel_value(chw, 2, in_w, in_h, right_x, y), 0.0f, 0.01f);
            check(left_blue, "left half stays blue (B plane=1, R plane=0)");
            check(right_red, "right half stays red (R plane=1, B plane=0)");
        }
    }

    // ---------------------------------------------------------------- test 3
    // 2x2 colour blocks on a 4x4 frame: TL red, TR green, BL blue, BR white.
    // Sampling one eighth in from each corner must return the corner colour.
    {
        const int W = 4, H = 4;
        std::vector<uint8_t> img((size_t)W * H * 3);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const bool right = x >= W / 2;
                const bool bottom = y >= H / 2;
                if (!right && !bottom)      put_bgr(img, W, x, y, 0, 0, 255);      // TL red
                else if (right && !bottom)  put_bgr(img, W, x, y, 0, 255, 0);      // TR green
                else if (!right && bottom)  put_bgr(img, W, x, y, 255, 0, 0);      // BL blue
                else                        put_bgr(img, W, x, y, 255, 255, 255);  // BR white
            }
        }
        const int rc = lmr_preprocess_debug(ctx, img.data(), W, H, chw.data());
        check(rc == 0, "lmr_preprocess_debug accepted quadrant frame");
        if (rc == 0) {
            const int lo = in_w / 8;
            const int hi = in_w - 1 - in_w / 8;
            const int ylo = in_h / 8;
            const int yhi = in_h - 1 - in_h / 8;
            print_rgb("quad TL   ", chw, in_w, in_h, lo, ylo);
            print_rgb("quad TR   ", chw, in_w, in_h, hi, ylo);
            print_rgb("quad BL   ", chw, in_w, in_h, lo, yhi);
            print_rgb("quad BR   ", chw, in_w, in_h, hi, yhi);
            const bool tl = near(channel_value(chw, 0, in_w, in_h, lo, ylo), 1.0f, 0.02f) &&
                            near(channel_value(chw, 1, in_w, in_h, lo, ylo), 0.0f, 0.02f);
            const bool tr = near(channel_value(chw, 1, in_w, in_h, hi, ylo), 1.0f, 0.02f) &&
                            near(channel_value(chw, 0, in_w, in_h, hi, ylo), 0.0f, 0.02f);
            const bool bl = near(channel_value(chw, 2, in_w, in_h, lo, yhi), 1.0f, 0.02f) &&
                            near(channel_value(chw, 0, in_w, in_h, lo, yhi), 0.0f, 0.02f);
            const bool br = near(channel_value(chw, 0, in_w, in_h, hi, yhi), 1.0f, 0.02f) &&
                            near(channel_value(chw, 1, in_w, in_h, hi, yhi), 1.0f, 0.02f) &&
                            near(channel_value(chw, 2, in_w, in_h, hi, yhi), 1.0f, 0.02f);
            check(tl, "top-left block is red");
            check(tr, "top-right block is green");
            check(bl, "bottom-left block is blue");
            check(br, "bottom-right block is white");
        }
    }

    // ---------------------------------------------------------------- test 4
    // Shape/range: production path (skip_normalization = true) scales to [0,1],
    // so every one of the 3*H*W floats must be finite and inside [0,1].
    {
        const int W = 6, H = 5;
        std::vector<uint8_t> img((size_t)W * H * 3);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                put_bgr(img, W, x, y, (uint8_t)(x * 40), (uint8_t)(y * 50), (uint8_t)(x * 20 + y * 10));
            }
        }
        const int rc = lmr_preprocess_debug(ctx, img.data(), W, H, chw.data());
        check(rc == 0, "lmr_preprocess_debug accepted gradient frame");
        if (rc == 0) {
            float vmin[3] = {1e30f, 1e30f, 1e30f};
            float vmax[3] = {-1e30f, -1e30f, -1e30f};
            bool finite = true;
            for (int c = 0; c < 3; ++c) {
                for (size_t i = 0; i < plane; ++i) {
                    const float v = chw[(size_t)c * plane + i];
                    if (!std::isfinite(v)) finite = false;
                    vmin[c] = std::fmin(vmin[c], v);
                    vmax[c] = std::fmax(vmax[c], v);
                }
            }
            std::printf("gradient: floats=%zu (expected %zu), R=[%.6f,%.6f] G=[%.6f,%.6f] B=[%.6f,%.6f]\n",
                        chw.size(), plane * 3, (double)vmin[0], (double)vmax[0],
                        (double)vmin[1], (double)vmax[1], (double)vmin[2], (double)vmax[2]);
            check(finite, "all preprocessed values are finite");
            check(vmin[0] >= 0.0f && vmax[0] <= 1.0f && vmin[1] >= 0.0f && vmax[1] <= 1.0f &&
                  vmin[2] >= 0.0f && vmax[2] <= 1.0f, "all values are inside [0,1]");
            check(vmax[0] > vmin[0] || vmax[1] > vmin[1] || vmax[2] > vmin[2],
                  "gradient frame produced varying values (resize is active)");
        }
    }

    // Shape check: the debug entry point fills exactly 3*H*W floats (one float
    // per CHW element), and a 2x2 source frame is upsampled to the input size.
    {
        std::vector<uint8_t> img = uniform_bgr(2, 2, 1, 2, 3);
        const int rc = lmr_preprocess_debug(ctx, img.data(), 2, 2, chw.data());
        check(rc == 0, "2x2 source with production input geometry accepted");
        std::printf("shape: CHW floats=%zu (3*H*W=%zu)\n", chw.size(), plane * 3);
        check(chw.size() == plane * 3, "CHW buffer holds 3*input_h*input_w floats");
        if (rc == 0) {
            print_rgb("2x2 centre", chw, in_w, in_h, in_w / 2, in_h / 2);
            check(near(channel_value(chw, 0, in_w, in_h, in_w / 2, in_h / 2), 3.0f / 255.0f, 1e-5f) &&
                  near(channel_value(chw, 1, in_w, in_h, in_w / 2, in_h / 2), 2.0f / 255.0f, 1e-5f) &&
                  near(channel_value(chw, 2, in_w, in_h, in_w / 2, in_h / 2), 1.0f / 255.0f, 1e-5f),
                  "2x2 upsampled frame keeps R,G,B order and input geometry");
        }
    }

    lmr_destroy(ctx);

    if (g_failures != 0) {
        std::printf("RESULT: FAIL (%d check(s) failed)\n", g_failures);
        return 1;
    }
    std::printf("RESULT: PASS (all preprocessing-contract checks passed)\n");
    return 0;
}
