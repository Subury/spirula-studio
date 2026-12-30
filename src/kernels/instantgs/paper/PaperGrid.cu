// Native PPISP bilateral grids on InstantGS's planar vertical half pairs.
#include "kernels/instantgs/paper/PaperGrid.h"
#include "kernels/bilagrid/BilagridConfig.cuh"
#include "kernels/bilagrid/BilagridPpispMathBwd.cuh"
#include "common/formats.h"
#include "common/launch_graph.h"
#include "common/overflow.cuh"
#include <cuda_fp16.h>

REGISTER_PAIR_OVERFLOW_TU

namespace spirula::paper {
namespace {
constexpr int kSide = 16, kLevels = 8, kChannels = 9;
constexpr int kIntervals = kSide - 1;
constexpr int kPlane = kSide * kSide * kChannels;
constexpr int kRow = kPlane * kLevels;
constexpr int kSlice = 4 * kChannels;
constexpr int kTile = kLevels * kSlice;
constexpr int kStripes = 8, kStride = kTile + 1;
constexpr int kThreads = 256;

// A tile covers one spatial grid interval and all eight luminance levels.
// The last interval owns the endpoint. Singleton axes sample vertex zero.
__device__ __forceinline__ int boundary(int i, int size)
{
    if (size == 1) return i > 0;
    return i == kIntervals ? size : int((int64_t(i) * (size - 1) + kIntervals - 1) / kIntervals);
}

__device__ __forceinline__ int cellOffset(int i)
{
    const int cell = i / kChannels;
    return (cell / 4) * kPlane + ((cell / 2) & 1) * kSide * kChannels
        + (cell & 1) * kChannels + i % kChannels;
}

__device__ __forceinline__ float blend(float a, float b, float t)
{
    return a * (1.f - t) + b * t;
}

__device__ __forceinline__ float bilinear(const float* p, float x, float y)
{
    return blend(blend(p[0], p[kChannels], x), blend(p[2*kChannels], p[3*kChannels], x), y);
}

__device__ __forceinline__ float3 readPixel(const void* p, int64_t i, int stride)
{
    const __half* a = static_cast<const __half*>(p) + i;
    return {__half2float(a[0]), __half2float(a[stride]), __half2float(a[2*stride])};
}

__device__ __forceinline__ __half finiteHalf(float x, float fallback)
{
    return __float2half_rn(isfinite(x) ? fminf(kHalfMaxFinite, fmaxf(-kHalfMaxFinite, x)) : fallback);
}

__device__ __forceinline__ void writePixel(void* p, int64_t i, int stride, float3 v, float fallback)
{
    __half* a = static_cast<__half*>(p) + i;
    a[0] = finiteHalf(v.x, fallback);
    a[stride] = finiteHalf(v.y, fallback);
    a[2*stride] = finiteHalf(v.z, fallback);
}

template<bool Backward>
__device__ __forceinline__ float3 transform(const float* tile, float* sums, float x, float y,
                                             float3 rgb, float3 grad)
{
    using namespace bilagrid_ppisp;
    if constexpr (Backward)
        if (grad.x == 0.f && grad.y == 0.f && grad.z == 0.f) return {};

    const float luma = kC2G_r * rgb.x + kC2G_g * rgb.y + kC2G_b * rgb.z;
    const float z = fminf(1.f, fmaxf(0.f, luma)) * (kLevels - 1);
    const int lo = int(z), hi = min(lo + 1, kLevels - 1);
    const float f = z - lo;
    float p[kChannels];
    [[maybe_unused]] float dz[kChannels];
#pragma unroll
    for (int c = 0; c < kChannels; ++c) {
        const float a = bilinear(tile + lo * kSlice + c, x, y);
        const float b = bilinear(tile + hi * kSlice + c, x, y);
        p[c] = blend(a, b, f);
        if constexpr (Backward) dz[c] = b - a;
    }
    const ColorPPISPParams colors{{p[1],p[2]}, {p[3],p[4]}, {p[5],p[6]}, {p[7],p[8]}};
    float3 exposed;
    apply_exposure(rgb, p[0], exposed);
    float3 out;
    if constexpr (!Backward) {
        apply_color_correction_ppisp(exposed, &colors, out);
    } else {
        ColorPPISPParams dc{};
        float de;
        apply_color_correction_ppisp_bwd(exposed, &colors, grad, grad, &dc);
        apply_exposure_bwd(rgb, p[0], grad, grad, de);
        const float g[kChannels] = {de,dc.b.x,dc.b.y,dc.r.x,dc.r.y,dc.g.x,dc.g.y,dc.n.x,dc.n.y};
        float d = 0.f;
#pragma unroll
        for (int c = 0; c < kChannels; ++c)
            d += g[c] * dz[c];
        d = (luma >= 0.f && luma <= 1.f) ? d * (kLevels - 1) : 0.f;
        grad.x += kC2G_r * d;
        grad.y += kC2G_g * d;
        grad.z += kC2G_b * d;

        // Independent lane stripes avoid serializing a warp on one vertex.
        float* stripe = sums + (threadIdx.x % kStripes) * kStride;
#pragma unroll
        for (int corner = 0; corner < 8; ++corner) {
            const float w = ((corner & 1) ? x : 1.f - x) * ((corner & 2) ? y : 1.f - y)
                          * ((corner & 4) ? f : 1.f - f);
            if (w == 0.f) continue;
            float* v = stripe + ((corner & 4) ? hi : lo) * kSlice + (corner & 3) * kChannels;
#pragma unroll
            for (int c = 0; c < kChannels; ++c)
                if (isfinite(g[c])) atomicAdd(v + c, g[c] * w);
        }
        out = grad;
    }
    return out;
}

template<bool Backward>
__global__ void gridPixels(Grid grid, PPISPBatch batch, int plane)
{
    if constexpr (Backward)
        if (pair_overflow::overflowed()) return;
    const int gx = blockIdx.y % kIntervals, gy = blockIdx.y / kIntervals;
    const int view = blockIdx.z;
    const int x0 = boundary(gx, batch.width), y0 = boundary(gy, batch.height);
    const int w = boundary(gx + 1, batch.width) - x0, h = boundary(gy + 1, batch.height) - y0;
    const int begin = blockIdx.x * kThreads;
    if (begin >= w * h) return;
    const int base = (gy * kSide + gx) * kChannels;
    const float* params = grid.params + int64_t(batch.indices[view]) * kRow + base;
    __shared__ float tile[kTile];
    __shared__ float sums[Backward ? kStripes * kStride : 1];
    for (int i = threadIdx.x; i < kTile; i += kThreads)
        tile[i] = params[cellOffset(i)];
    if constexpr (Backward)
        for (int i = threadIdx.x; i < kStripes * kStride; i += kThreads)
            sums[i] = 0.f;
    __syncthreads();

    const int j = begin + threadIdx.x;
    if (j < w * h) {
        const int x = x0 + j % w, y = y0 + j / w;
        const float fx = batch.width > 1 ? float(x) / (batch.width - 1) * kIntervals - gx : 0.f;
        const float fy = batch.height > 1 ? float(y) / (batch.height - 1) * kIntervals - gy : 0.f;
        // Separate half stores allow neighboring tiles to split a vertical pair.
        const int64_t i = int64_t(view) * 3 * plane + 2 * ((y >> 1) * batch.width + x) + (y & 1);
        const float3 rgb = readPixel(batch.corrected, i, plane);
        float3 v{};
        if constexpr (Backward) v = readPixel(batch.gradient, i, plane);
        const float3 out = transform<Backward>(tile, sums, fx, fy, rgb, v);
        void* dst = Backward ? batch.gradient : grid.output;
        writePixel(dst, i, plane, out, Backward ? 0.f : 0.5f);
        if (!(y & 1) && y == batch.height - 1)
            writePixel(dst, i + 1, plane, {}, 0.f);
    }
    if constexpr (Backward) {
        __syncthreads();
        for (int i = threadIdx.x; i < kTile; i += kThreads) {
            float sum = 0.f;
            for (int s = 0; s < kStripes; ++s)
                sum += sums[s * kStride + i];
            if (sum != 0.f) atomicAdd(grid.grad + view * kRow + base + cellOffset(i), sum);
        }
    }
}

// One block owns an entire row. Hold the old z neighbors in registers and
// share the current plane so TV never observes a partially updated neighbor.
__global__ void gridAdaGrad(Grid grid, PPISPBatch batch, float inverseScale)
{
    if (pair_overflow::overflowed()) return;
    const int image = blockIdx.x;
    unsigned mask = 0;
    for (int v = 0; v < batch.views; ++v)
        if (batch.indices[v] == image) mask |= 1u << v;
    const float s = grid.tv / (6.f * grid.images);
    const float xy = s / (kLevels * kSide * (kSide - 1));
    const float zz = s / ((kLevels - 1) * kSide * kSide);
    const auto base = int64_t(image) * kRow;
    float* p = grid.params + base;
    float* accum = grid.accum + base;
    __shared__ float plane[kPlane];
    constexpr int n = kPlane / kThreads;
    static_assert(n * kThreads == kPlane);
    float prev[n], cur[n];
#pragma unroll
    for (int k = 0; k < n; ++k)
        prev[k] = cur[k] = p[threadIdx.x + k * kThreads];
#pragma unroll 1
    for (int z = 0; z < kLevels; ++z) {
#pragma unroll
        for (int k = 0; k < n; ++k)
            plane[threadIdx.x + k * kThreads] = cur[k];
        __syncthreads();
#pragma unroll
        for (int k = 0; k < n; ++k) {
            const int j = threadIdx.x + k * kThreads;
            const int i = z * kPlane + j;
            const int x = (j / kChannels) % kSide, y = j / (kChannels * kSide);
            const float a = cur[k];
            const float next = z + 1 < kLevels ? p[i + kPlane] : a;
            float tv = 0.f;
            if (grid.tv > 0.f) {
                if (x > 0)         tv += (a - plane[j - kChannels]) * xy;
                if (x + 1 < kSide) tv += (a - plane[j + kChannels]) * xy;
                if (y > 0)         tv += (a - plane[j - kChannels * kSide]) * xy;
                if (y + 1 < kSide) tv += (a - plane[j + kChannels * kSide]) * xy;
                tv += (a - prev[k]) * zz;
                tv += (a - next) * zz;
            }
            float imageGrad = 0.f;
            for (unsigned m = mask; m; m &= m - 1) {
                float* entry = grid.grad + (__ffs(m) - 1) * kRow + i;
                imageGrad += *entry;
                *entry = 0.f;
            }
            const float g = imageGrad * inverseScale + tv;
            if (g != 0.f && isfinite(g)) {
                const float h = accum[i] + g * g;
                accum[i] = h;
                p[i] = a - grid.lr * g / (sqrtf(h) + 1e-15f);
            }
            prev[k] = a;
            cur[k] = next;
        }
        __syncthreads();
    }
}

template<bool Backward>
void addPixels(launch_graph::List& list, Grid g, PPISPBatch b)
{
    const int w = (b.width - 1) / kIntervals + 1, h = (b.height - 1) / kIntervals + 1;
    const dim3 blocks((w * h + kThreads - 1) / kThreads, kIntervals * kIntervals, b.views);
    list.add(gridPixels<Backward>, blocks, dim3(kThreads), 0, g, b, 2 * pixel2Rows(b.height) * b.width);
}
} // namespace

void grid_forward(launch_graph::List& list, Grid g, PPISPBatch b)
{
    addPixels<false>(list, g, b);
}

void grid_backward(launch_graph::List& list, Grid g, PPISPBatch b)
{
    addPixels<true>(list, g, b);
    const float scale = float(b.views) * pixelGradientScale(b.width * b.height);
    list.add(gridAdaGrad, dim3(g.images), dim3(kThreads), 0, g, b, 1.f / scale);
}
} // namespace spirula::paper
