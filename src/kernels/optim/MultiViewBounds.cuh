#pragma once

#include "core/Common.cuh"
#include "core/InstantGs.h"
#include "core/Tensor.h"
#include "shaders/packed_mask.h"

// lower_bound over the sorted list, one thread per OUTPUT slot. Filling the
// gaps from the input side makes one thread walk every id a sub-batch never
// saw: 478 ms/call at N=20M, nnz=0.8M against ~2 ms here.
static __global__ void camera_id_bounds_kernel(
    int64_t nnz,
    int64_t N,
    const int32_t* __restrict__ gaussian_ids,  // [nnz]
    int32_t* __restrict__ camera_id_bounds  // [N+1]
) {
    int64_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k > N)
        return;

    int32_t lo = 0, hi = (int32_t)nnz;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        if (gaussian_ids[mid] < (int32_t)k) lo = mid + 1;
        else hi = mid;
    }
    camera_id_bounds[k] = lo;
}

// Each packed forward writes one bit per (Gaussian, camera) and scans block
// popcounts. The row where Gaussian g starts is the rank of bit g*C, including
// when that bit is clear. Reuse the projection instead of searching nnz per row.
static __global__ void multiview_bounds_kernel(
    uint32_t n, uint32_t cameras, int32_t nnz, const uint32_t* __restrict__ mask,
    const int32_t* __restrict__ scan, int32_t* __restrict__ bounds
) {
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n) {
        if (g == n) bounds[n] = nnz;
        return;
    }
    const uint32_t bit = g * cameras, block = bit / SS_PMASK_BLOCK;
    const uint32_t word = (bit % SS_PMASK_BLOCK) / 32;
    const uint32_t below = (1u << (bit & 31)) - 1;
    int32_t rank = block == 0 ? 0 : scan[block - 1];
    #pragma unroll
    for (unsigned k = 0; k < SS_PMASK_WORDS; ++k) {
        const uint32_t keep = k < word ? ~0u : (k == word ? below : 0u);
        rank += __popc(mask[block * SS_PMASK_WORDS + k] & keep);
    }
    bounds[g] = rank;
}

// Only the matching native packed-projection buffers own this bitmask. External
// ID lists and other projections retain the sorted-ID lower_bound implementation.
static inline bool multiview_bounds(
    int64_t n, uint32_t cameras, const DeviceVector<int32_t>& camera_ids,
    const DeviceVector<int32_t>& gaussian_ids, int32_t* bounds
) {
    if (n <= 0 || cameras == 0 || n > INT32_MAX / (int64_t)cameras ||
        !spirula::instantgs_on("INSTANTGS_VIEWS")) return false;
    const int64_t nnz = camera_ids.size();
    if (nnz <= 0 || nnz > n * cameras || gaussian_ids.size() != nnz) return false;
    const size_t blocks = (n * cameras + SS_PMASK_BLOCK - 1) / SS_PMASK_BLOCK;
    auto lookup = [](PoolSlot slot, size_t words) -> const void* {
        void* p = nullptr;
        size_t bytes = 0;
        return DevicePool::global().lookup(slot, kSubMain, p, bytes) &&
               bytes == words * sizeof(uint32_t) ? p : nullptr;
    };
    if (lookup(PoolSlot::ProjGaussianIds, nnz) != gaussian_ids.data_ptr() ||
        lookup(PoolSlot::ProjCameraIds, nnz) != camera_ids.data_ptr()) return false;
    const auto* mask = static_cast<const uint32_t*>(lookup(PoolSlot::ProjMask, blocks * SS_PMASK_WORDS));
    const auto* scan = static_cast<const int32_t*>(lookup(PoolSlot::ProjScan, blocks));
    if (!mask || !scan) return false;
    multiview_bounds_kernel<<<(n + 256) / 256, 256>>>(
        (uint32_t)n, cameras, (int32_t)nnz, mask, scan, bounds);
    CHECK_DEVICE_ERROR(cudaGetLastError());
    static thread_local bool reported = false;
    if (!reported && spirula::env_on("INSTANTGS_TRACE")) {
        std::fprintf(stderr, "[instantgs] shared projection ranks, %u views\n", cameras);
        reported = true;
    }
    return true;
}
