// The paper rasterizer stores vertical FP16 pairs, whereas Spirula's
// appearance chain uses interleaved RGB. Share its generated transforms and
// derivatives directly, without converting the whole image to float32.
#include "PaperPPISP.h"
#include "common/formats.h"
#include "common/launch_graph.h"
#include "common/overflow.cuh"
#include <cuda_fp16.h>
#include "generated/slang.cuh"

namespace SlangPPISP {
#include "generated/set_namespace.cuh"
#include "generated/ppisp.cuh"
}

REGISTER_PAIR_OVERFLOW_TU

namespace spirula::paper {
namespace {
constexpr int kParams = 9;
constexpr int kThreads = 128;
using Params = FixedArray<float, kParams>;

__device__ __forceinline__ Params loadParams(const PPISP& p, int image)
{
    Params x;
#pragma unroll
    for (int i = 0; i < kParams; ++i)
        x[i] = p.params[image * kParams + i];
    return x;
}

struct Pair {
    float3 lo, hi;
};

__device__ __forceinline__ Pair readPair(const void* image, int offset, int plane)
{
    const auto* src = static_cast<const __half2*>(image) + offset;
    const float2 r = __half22float2(src[0]);
    const float2 g = __half22float2(src[plane]);
    const float2 b = __half22float2(src[2 * plane]);
    return {make_float3(r.x, g.x, b.x), make_float3(r.y, g.y, b.y)};
}

__device__ __forceinline__ void writePair(void* image, int offset, int plane, const Pair& out)
{
    auto* dst = static_cast<__half2*>(image) + offset;
    dst[0] = __floats2half2_rn(out.lo.x, out.hi.x);
    dst[plane] = __floats2half2_rn(out.lo.y, out.hi.y);
    dst[2 * plane] = __floats2half2_rn(out.lo.z, out.hi.z);
}

// No vignette or response curve. Pixel coordinates and principal point
// are unused and the unclamped output matches no_crf_no_vig.
__device__ __forceinline__ float3 correct(float3 rgb, const Params& x)
{
    return SlangPPISP::apply_ppisp_no_crf_no_vig(rgb, {}, {}, {}, x, false);
}

__device__ __forceinline__ float3 correctVjp(float3 rgb, const Params& x, float3 upstream, Params& sum)
{
    float3 v_rgb{};
    if (upstream.x != 0.f || upstream.y != 0.f || upstream.z != 0.f) {
        Params v_x;
        SlangPPISP::apply_ppisp_no_crf_no_vig_vjp(
            rgb, {}, {}, {}, x, false, upstream, &v_rgb, &v_x);
#pragma unroll
        for (int i = 0; i < kParams; ++i)
            sum[i] += isfinite(v_x[i]) ? v_x[i] : 0.f;
    }
    return v_rgb;
}

// One lane per parameter returns the corresponding block sum. All lanes
// participate in both reductions, including the tail of the last block.
template<int Threads>
__device__ __forceinline__ float reduceParams(const Params& x)
{
    static_assert(Threads % 32 == 0);
    __shared__ float sums[Threads / 32][kParams];
#pragma unroll
    for (int i = 0; i < kParams; ++i) {
        float v = x[i];
#pragma unroll
        for (int delta = 16; delta; delta >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, delta);
        if ((threadIdx.x & 31) == 0)
            sums[threadIdx.x / 32][i] = v;
    }
    __syncthreads();
    float result = 0.f;
    if (threadIdx.x < kParams) {
#pragma unroll
        for (int warp = 0; warp < Threads / 32; ++warp)
            result += sums[warp][threadIdx.x];
    }
    return result;
}

template<bool Backward>
__global__ void ppisp_pixels(PPISP p, PPISPBatch batch, int plane, float inverse_scale)
{
    if constexpr (Backward)
        if (pair_overflow::overflowed()) return;
    const int view = blockIdx.y;
    const int image = batch.indices[view];
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    Params local{};
    if (pixel < plane) {
        const int offset = view * 3 * plane + pixel;
        const bool both = !(batch.height & 1) || pixel < plane - batch.width;
        const Params x = loadParams(p, image);
        const Pair raw = readPair(batch.rgb, offset, plane);
        Pair out{};
        if constexpr (Backward) {
            const Pair grad = readPair(batch.gradient, offset, plane);
            out.lo = correctVjp(raw.lo, x, grad.lo, local);
            if (both) out.hi = correctVjp(raw.hi, x, grad.hi, local);
            writePair(batch.gradient, offset, plane, out);
        } else {
            out.lo = correct(raw.lo, x);
            if (both) out.hi = correct(raw.hi, x);
            writePair(batch.corrected, offset, plane, out);
        }
    }
    if constexpr (Backward) {
        // The raster backward expects the scaled FP16 gradients unchanged.
        // Only the PPISP parameter gradient goes back to mean-loss units.
        const float g = reduceParams<kThreads>(local);
        if (threadIdx.x < kParams && g != 0.f)
            atomicAdd(p.grad + image * kParams + threadIdx.x, g * inverse_scale);
    }
}

// One block reduces regularizers across the *whole* image table, then
// updates all rows in place. The grid barrier here is just __syncthreads.
constexpr int kUpdateThreads = 256;
__global__ void ppisp_adagrad(PPISP p)
{
    if (pair_overflow::overflowed()) return;
    Params local{};
    for (int image = threadIdx.x; image < p.images; image += kUpdateThreads) {
        Params raw;
        SlangPPISP::compute_raw_ppisp_no_crf_no_vig_regularization_loss(
            loadParams(p, image), p.arithmetic, &raw);
#pragma unroll
        for (int i = 0; i < kParams; ++i)
            local[i] += isfinite(raw[i]) ? raw[i] : 0.f;
    }
    __shared__ Params total, v_total;
    const float sum = reduceParams<kUpdateThreads>(local);
    if (threadIdx.x < kParams)
        total[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        FixedArray<float, 6> weights{}, upstream;
        weights[0] = p.exposure_reg;
        weights[4] = p.color_reg;
#pragma unroll
        for (int i = 0; i < 6; ++i)
            upstream[i] = 1.f;
        SlangPPISP::compute_ppisp_no_crf_no_vig_regularization_loss_vjp(
            total, p.images, p.arithmetic, weights, upstream, &v_total);
    }
    __syncthreads();
    for (int image = threadIdx.x; image < p.images; image += kUpdateThreads) {
        const Params x = loadParams(p, image);
        Params v_reg;
        SlangPPISP::compute_raw_ppisp_no_crf_no_vig_regularization_loss_vjp(
            x, p.arithmetic, v_total, &v_reg);
#pragma unroll
        for (int i = 0; i < kParams; ++i) {
            const int j = image * kParams + i;
            float v = p.grad[j] + (isfinite(v_reg[i]) ? v_reg[i] : 0.f);
            p.grad[j] = 0.f;
            // Match FusedAppearanceOptim.cu's finite recovery and epsilon.
            if (!isfinite(v)) v = 0.f;
            float prev = p.accum[j];
            if (!isfinite(prev)) prev = 0.f;
            float a = prev + v * v;
            if (!isfinite(a)) a = prev;
            const float next = x[i] - p.lr * v / (sqrtf(a) + 1e-15f);
            if (isfinite(next)) p.params[j] = next;
            p.accum[j] = a;
        }
    }
}
} // namespace

void ppisp_forward(launch_graph::List& list, PPISP p, PPISPBatch b)
{
    const int plane = pixel2Rows(b.height) * b.width;
    const dim3 grid((plane + kThreads - 1) / kThreads, b.views);
    list.add(ppisp_pixels<false>, grid, dim3(kThreads), 0, p, b, plane, 1.f);
}

void ppisp_backward(launch_graph::List& list, PPISP p, PPISPBatch b)
{
    const int plane = pixel2Rows(b.height) * b.width;
    const dim3 grid((plane + kThreads - 1) / kThreads, b.views);
    const float scale = float(b.views) * pixelGradientScale(b.height * b.width);
    list.add(ppisp_pixels<true>, grid, dim3(kThreads), 0, p, b, plane, 1.f / scale);
    list.add(ppisp_adagrad, dim3(1), dim3(kUpdateThreads), 0, p);
}
} // namespace spirula::paper
