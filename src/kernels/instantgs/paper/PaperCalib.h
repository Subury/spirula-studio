#pragma once
#include "common/batch.h"
#include <cstdint>

namespace launch_graph { class List; }
namespace spirula::paper {
struct Calib {
    float *params=nullptr, *grad=nullptr, *hess=nullptr;
    void* warped=nullptr; // the photo as the loss reads it. Without params only masked
    int n=0;
    float step=0.5f, smooth=0.05f;
};
struct CalibBatch {
    int views=0, width=0, height=0;
    int indices[kMaxBatchViews]{};
    float fx[kMaxBatchViews]{}, fy[kMaxBatchViews]{};
    const uint8_t* targets[kMaxBatchViews]{};
    const uint8_t* masks[kMaxBatchViews]{}; // 0 where a photo is ignored, or null
    const void *corrected=nullptr, *gradient=nullptr;
};
void calib_forward(launch_graph::List&, Calib, CalibBatch);
void calib_backward(launch_graph::List&, Calib, CalibBatch);
} // namespace spirula::paper
