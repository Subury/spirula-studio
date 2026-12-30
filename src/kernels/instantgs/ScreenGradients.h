#pragma once

struct Mean2DConicColorGrad;

namespace spirula::instantgs_optim {
// The two kernels run on the training thread's stream. The raster pool owns
// the gradients until the immediately following projection and Adam step.
struct Gradients {
    const Mean2DConicColorGrad* packed;
    const float* opacity;
    const float* screen;
    int views, n;
};
inline thread_local Gradients pending{};
}  // namespace spirula::instantgs_optim
