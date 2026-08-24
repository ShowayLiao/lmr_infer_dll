#pragma once

#include <cstddef>

namespace trt {

struct InputShape {
    int batch;
    int channels;
    int height;
    int width;

    bool isConcrete() const {
        return batch > 0 && channels > 0 && height > 0 && width > 0;
    }

    bool isDynamicSpatial() const {
        return height < 0 || width < 0;
    }

    std::size_t elementCount() const {
        return static_cast<std::size_t>(batch) * channels * height * width;
    }
};

// The only supported input spatial resolutions for the deployed LiMR model.
// These two values are the single source of truth shared by the TensorRT
// optimization-profile bounds (buildFromOnnx) and the runtime shape gate
// (setInputShape), so the magic numbers can never drift apart.
constexpr int minSupportedSpatialSize() { return 224; }
constexpr int maxSupportedSpatialSize() { return 448; }

inline bool isSupportedDynamicSpatialShape(const InputShape& shape) {
    return shape.batch == 1 && shape.channels == 3 &&
           shape.height == shape.width &&
           (shape.height == minSupportedSpatialSize() ||
            shape.height == maxSupportedSpatialSize());
}

} // namespace trt
