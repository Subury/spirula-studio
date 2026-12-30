#include "engine/InstantGsRaster.h"
#include "engine/InstantGsOptim.h"

namespace spirula::instantgs_raster {
int64_t forward(const Input&, const Output&) {
    throw std::runtime_error("InstantGS raster requires CUDA 12+ and a build targeting only SM 80 or newer");
}

void backward(const Input&, const Output&, const Grad&) {
    throw std::logic_error("InstantGS raster unavailable in this build");
}
}  // namespace spirula::instantgs_raster

void spirula::instantgs_optim::update(const Input&, const OptimConfig&) {
    throw std::runtime_error("InstantGS optimizer unavailable in this CUDA build");
}
