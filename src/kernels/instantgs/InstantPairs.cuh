#pragma once

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

// Include after InstantGS's kernels.h, tile_walk.cuh and the caller's igScratch.
struct IgPairs {
    uint2* ranges;
    uint32_t* point_list;
    int count;
};

// Both launch paths must quantize the projected row identically. The fused
// path keeps p in registers for counting and publishes it once for emission.
static __device__ __forceinline__ Mean2DConicOpacity igPackRow(
    uint32_t row, const uint2* boxes, const float* screen, RGBOpacity* colors
) {
    if (aabb16_is_empty(boxes[row])) return {};
    const float* s = screen + size_t(row) * SCR2_STRIDE;
    const float2 xy = make_float2(s[SCR2_XY] - .5f, s[SCR2_XY+1] - .5f);
    const float3 q = make_float3(s[SCR2_CONIC], s[SCR2_CONIC+1], s[SCR2_CONIC+2]);
    const __half a = __float2half_rn(fminf(s[SCR2_OPAC], kMaxAlpha));
    colors[row] = {__floats2half2_rn(s[SCR2_RGB], s[SCR2_RGB+1]),
                   __floats2half2_rn(s[SCR2_RGB+2], log2f(fmaxf(__half2float(a), 1.e-8f)))};
    return packConicOpacity(xy, q, a);
}

template<bool Pack>
static __global__ void igCountPairs(
    uint32_t rows, Mean2DConicOpacity* projected, const float* depths,
    dim3 grid, float compact, float2 last_pixel, uint64_t* counts,
    const uint2* boxes, const float* screen, RGBOpacity* colors
) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    uint32_t n = 0;
    const float z = depths[row];
    if (z > 0.f && isfinite(z)) {
        Mean2DConicOpacity p;
        if constexpr (Pack) {
            p = igPackRow(row, boxes, screen, colors);
            projected[row] = p;
        } else p = projected[row];
        const float4 c = negatedConicOpacity(p);
        if (c.w > 0.f && isfinite(p.xy.x) && isfinite(p.xy.y)) {
            const auto g = prepareTileWalk(p.xy, c, grid, compact, last_pixel);
            if (g.valid) n = processTiles<Count>(g, c, p.xy, grid, PairKeyEmit{});
        }
    }
    counts[row] = n;
}

static __global__ void igEmitPairs(
    uint32_t rows, Divisor per_view, const Mean2DConicOpacity* projected, const float* depths,
    dim3 grid, float compact, float2 last_pixel, const uint64_t* offsets, uint64_t* keys,
    float depth_scale, int begin_bit
) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const uint32_t first = row ? (uint32_t)offsets[row - 1] : 0u;
    const uint32_t n = (uint32_t)offsets[row] - first;
    if (!n) return;
    const uint32_t base = divide(row, per_view) * (grid.x * grid.y);
    const Mean2DConicOpacity p = projected[row];
    writePairKeys(p.xy, negatedConicOpacity(p), grid, compact, last_pixel,
                  PairKeyEmit{keys, first, row, base, n, depths[row], depth_scale,
                              begin_bit, packedKeyEndBit(begin_bit)});
}

static __global__ void igPairRanges(
    uint32_t count, uint32_t tiles, uint32_t mask, const uint64_t* keys,
    uint2* ranges, uint32_t* point_list
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint64_t key = keys[i];
    const uint32_t hi = (uint32_t)(key >> 32);
    const uint32_t tile = hi & mask;
    const uint32_t prev = i ? (uint32_t)(keys[i - 1] >> 32) & mask : tiles;
    // The packed sentinel has tile == mask, strictly outside the image grid.
    if (prev != tile) {
        if (prev < tiles) ranges[prev].y = i;
        if (tile < tiles) ranges[tile].x = i;
    }
    if (i + 1 == count && tile < tiles) ranges[tile].y = count;
    point_list[i] = (hi & ~mask) | ((uint32_t)key & mask);
}

static inline IgPairs igBuildPairs(
    int B, int P, int W, int H, Mean2DConicOpacity* projected, const float* depths,
    cudaStream_t stream, const uint2* boxes, const float* screen, RGBOpacity* colors,
    float compact_box_mult = 1.f, float depth_scale = 1.f
) {
    static_assert(BLOCK_X == 16 && BLOCK_Y == 8 && kPairKeyDepthBudget == 32);
    if (B <= 0 || P < 0 || W <= 0 || H <= 0 || (int64_t)B * P > INT32_MAX ||
        (P && (!projected || !depths)) || !(compact_box_mult > 0.f && compact_box_mult <= FLT_MAX) ||
        !(depth_scale > 0.f && depth_scale <= FLT_MAX))
        throw std::invalid_argument("InstantGS: invalid projected batch or tile parameters");
    const dim3 grid((uint32_t)horizontalTiles((int64_t)W), (uint32_t)verticalTiles((int64_t)H));
    constexpr uint32_t tile_limit = 1u << (kPairKeyDepthBudget - kTieDepthBits);
    if ((uint64_t)grid.x * grid.y > (tile_limit - 1u) / (uint32_t)B)
        throw std::overflow_error("InstantGS: too many tiles for packed keys");
    const uint32_t tiles = grid.x * grid.y * B;
    auto* ranges = igScratch<uint2>("ig_pair_ranges", tiles);
    requireCuda(cudaMemsetAsync(ranges, 0, sizeof(uint2) * tiles, stream), "clear pair ranges");
    if (!P) return {ranges, nullptr, 0};

    constexpr uint32_t block = 256;
    const uint32_t rows = B * P;
    const uint32_t blocks = (rows + block - 1) / block;
    const float2 last = lastPixelCentre(W, H);
    // A 32-bit scan can wrap before the host can check allocation bounds.
    auto* offsets = igScratch<uint64_t>("ig_pair_offsets", rows);
    if (screen)
        igCountPairs<true><<<blocks, block, 0, stream>>>(
            rows, projected, depths, grid, compact_box_mult, last, offsets, boxes, screen, colors);
    else
        igCountPairs<false><<<blocks, block, 0, stream>>>(
            rows, projected, depths, grid, compact_box_mult, last, offsets, nullptr, nullptr, nullptr);
    requireCuda(cudaGetLastError(), "count tile pairs");
    size_t bytes = 0;
    auto scan = [&](void* tmp) {
        requireCuda(cub::DeviceScan::InclusiveSum(tmp, bytes, offsets, offsets, (int)rows, stream),
                    "scan tile pairs");
    };
    scan(nullptr);
    scan(igScratch<uint8_t>("ig_pair_scan", bytes ? bytes : 1));
    uint64_t total = 0;
    requireCuda(cudaMemcpyAsync(&total, offsets + rows - 1, sizeof(total),
                                cudaMemcpyDeviceToHost, stream), "read tile pair count");
    requireCuda(cudaStreamSynchronize(stream), "wait for tile pair count");
    if (!total) return {ranges, nullptr, 0};
    if (total > INT32_MAX) throw std::overflow_error("InstantGS: tile pair count exceeds int32");

    int begin_bit = 0;
    for (uint32_t n = tiles; n; n >>= 1) ++begin_bit;
    auto* a = igScratch<uint64_t>("ig_pair_keys_a", total);
    auto* b = igScratch<uint64_t>("ig_pair_keys_b", total);
    igEmitPairs<<<blocks, block, 0, stream>>>(
        rows, divisor(P), projected, depths, grid, compact_box_mult, last, offsets, a,
        depth_scale, begin_bit);
    requireCuda(cudaGetLastError(), "emit tile pairs");

    // Sort all depth bits including the tie field. Stable input order already
    // breaks equal-depth ties by the dense row id (view * P + gaussian).
    const int count = (int)total;
    cub::DoubleBuffer<uint64_t> keys(a, b);
    auto sort = [&](void* tmp) {
        requireCuda(cub::DeviceRadixSort::SortKeys(tmp, bytes, keys, count,
                    begin_bit, packedKeyEndBit(begin_bit), stream), "sort tile pairs");
    };
    bytes = 0;
    sort(nullptr);
    keys.selector = 0;
    sort(igScratch<uint8_t>("ig_pair_sort", bytes ? bytes : 1));
    // The other radix buffer is dead until the next call.
    auto* point_list = reinterpret_cast<uint32_t*>(keys.Alternate());
    igPairRanges<<<((uint32_t)count + block - 1) / block, block, 0, stream>>>(
        count, tiles, (1u << begin_bit) - 1u, keys.Current(), ranges, point_list);
    requireCuda(cudaGetLastError(), "unpack tile ranges");
    return {ranges, point_list, count};
}
