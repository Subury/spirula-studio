#pragma once
#include "common/batch.h"

namespace instantgs { struct TrainingState; }
namespace launch_graph { class List; }

namespace spirula::paper {
struct Input;

// All pointers are stable across a run, including overflow replays. params
// aliases the engine's no_crf_no_vig table [training images, 9].
struct PPISP {
    float *params = nullptr, *accum = nullptr, *grad = nullptr;
    int images = 0;
    float lr = 0.1f, exposure_reg = 1.f, color_reg = 1.f;
    bool arithmetic = true;
};

// Each image is [3, ceil(H/2), W] of vertical half2 pairs. Loss sees
// corrected, the raster VJP needs rgb unchanged, gradient is rewritten.
struct PPISPBatch {
    int views = 0, width = 0, height = 0;
    int indices[kMaxBatchViews]{};
    const void* rgb = nullptr;
    void *corrected = nullptr, *gradient = nullptr;
};

void bind_ppisp(instantgs::TrainingState&, const Input&);
void ppisp_forward(launch_graph::List&, PPISP, PPISPBatch);
void ppisp_backward(launch_graph::List&, PPISP, PPISPBatch);
} // namespace spirula::paper
