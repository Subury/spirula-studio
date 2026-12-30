#pragma once

// Rebuild the combined list in one pass so neither dead nor low-cost splats
// get priority when the split budget truncates it. The first pass already
// checked geometry, visibility, age and opacity for the dead mask.
static __global__ void refine_relocation_mask_kernel(
    int64_t n, const float* __restrict__ costs, const float* __restrict__ cut,
    bool* __restrict__ live, int32_t* __restrict__ count, int32_t* __restrict__ destinations
) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (live[i]) {
        const float threshold = *cut;
        if (!(threshold > 0.0f && isfinite(threshold) && costs[i] < threshold)) return;
        live[i] = false;
    }
    destinations[atomicAdd(count, 1)] = static_cast<int32_t>(i);
}
