// P1–P3 测试共用的 CPU reference 实现（仅测试使用，不进入生产 DLL）。
//
// reference 与 GPU Kernel 共用 include/limr/tile_geometry.h 中的同一套坐标数学，
// 只在内存布局与循环顺序上各自展开；用于验证 GPU 端 Batch 索引 / NCHW / Padding /
// 覆盖区间 / Max Fusion 的接线是否正确。
#pragma once

#include <cfloat>
#include <cstddef>
#include <cstdint>

#include "limr/tile_geometry.h"

namespace limr_test {

using limr::tiling::TileAxisSpan;
using limr::tiling::TileInfo;

// 单个切片的模型输入 reference：[3, model_h, model_w] NCHW，已 /255。
inline void preprocessTileReference(const uint8_t* src, int src_w, int src_h, int src_pitch,
                                    const TileInfo& tile, int model_w, int model_h, float* dst) {
    using namespace limr::tiling;
    const int per_image = model_h * model_w;
    const bool exact = (tile.tile_width == model_w && tile.tile_height == model_h);
    for (int my = 0; my < model_h; ++my) {
        for (int mx = 0; mx < model_w; ++mx) {
            for (int c = 0; c < 3; ++c) {
                float value = 0.0f;
                if (exact) {
                    const int ix = clampInt(tile.x + mx, 0, src_w - 1);
                    const int iy = clampInt(tile.y + my, 0, src_h - 1);
                    value = (float)src[(size_t)iy * (size_t)src_pitch + (size_t)ix * 3 + c] *
                            (1.0f / 255.0f);
                } else {
                    const float tx = modelToTileCoord((float)mx, model_w, tile.tile_width);
                    const float ty = modelToTileCoord((float)my, model_h, tile.tile_height);
                    const float image_x = tileToImageCoord(tx, tile.x, src_w);
                    const float image_y = tileToImageCoord(ty, tile.y, src_h);
                    value = sampleImageBilinear(src, src_pitch, src_w, src_h, image_x, image_y, c);
                }
                dst[(size_t)c * per_image + (size_t)my * model_w + mx] = value;
            }
        }
    }
}

// 一个 batch 的拼接 reference：把 tile_maps[0..batch_size) 按 Max Fusion 融合进 full_map。
inline void stitchBatchReference(const float* tile_maps, int map_w, int map_h,
                                 const TileInfo* tiles, int batch_size, int cols,
                                 const TileAxisSpan* cover_x, const TileAxisSpan* cover_y,
                                 int image_w, int image_h, float* full_map) {
    using namespace limr::tiling;
    for (int y = 0; y < image_h; ++y) {
        for (int x = 0; x < image_w; ++x) {
            const TileAxisSpan cx = cover_x[x];
            const TileAxisSpan cy = cover_y[y];
            float best = -FLT_MAX;
            for (int s = 0; s < batch_size; ++s) {
                const TileInfo tile = tiles[s];
                const int ti = tile.tile_id % cols;
                const int tj = tile.tile_id / cols;
                if (ti < cx.begin || ti >= cx.end || tj < cy.begin || tj >= cy.end) {
                    continue;
                }
                int lx = x - tile.x;
                int ly = y - tile.y;
                lx = clampInt(lx, tile.pad_left, tile.pad_left + tile.valid_width - 1);
                ly = clampInt(ly, tile.pad_top, tile.pad_top + tile.valid_height - 1);
                const float map_x = tileToModelCoord(lx, tile.tile_width, map_w);
                const float map_y = tileToModelCoord(ly, tile.tile_height, map_h);
                const float* map = tile_maps + (size_t)s * (size_t)map_h * (size_t)map_w;
                const float value = sampleMapBilinear(map, map_w, map_h, map_x, map_y);
                best = value > best ? value : best;
            }
            if (best > -FLT_MAX) {
                const size_t out_idx = (size_t)y * (size_t)image_w + x;
                const float previous = full_map[out_idx];
                full_map[out_idx] = best > previous ? best : previous;
            }
        }
    }
}

}  // namespace limr_test
