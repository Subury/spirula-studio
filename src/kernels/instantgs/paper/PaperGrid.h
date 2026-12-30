#pragma once
#include "PaperPPISP.h"

namespace spirula::paper {
struct Grid {
    float *params=nullptr, *grad=nullptr, *accum=nullptr;
    void* output=nullptr;
    float lr=0.04f, tv=10.f;
    int images=0;
};
void grid_forward(launch_graph::List&, Grid, PPISPBatch);
void grid_backward(launch_graph::List&, Grid, PPISPBatch);
} // namespace spirula::paper
