#pragma once

#include "primitives/Primitive.cuh"
#include "shaders/screen_layout.h"

namespace spirula::instantgs_raster {

// ForwardCache::macro_log2 tags the owner of the bins through backward.
inline constexpr int kCustomBins = -1;

struct Input {
    int views, n, width, height;
    float kernel_cut;
    const uint2* aabb;
    const float* depths;  // sorting depths, forward only
    const float* screen;  // [views * n, SCR2_STRIDE]
};

struct Output {
    float3* rgb;
    float* transmittance;
    int32_t* last_ids;
};

struct Grad {
    const float3* rgb;
    const float* transmittance;
    const float* weight_map;
    DensifyAccumMode mode;
    float* screen;
    float* accum_weight;  // Avg has a second planar lane at +n
    float* max_weight;
    float max_weight_scale;
    bool direct_optimizer = false;  // screen carries the opacity plane only
};

int64_t forward(const Input&, const Output&);
void backward(const Input&, const Output&, const Grad&);

}  // namespace spirula::instantgs_raster
