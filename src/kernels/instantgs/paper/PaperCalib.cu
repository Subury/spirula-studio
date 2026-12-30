// Specialization of pixelwise/CalibWarp.cu for the paper trainer's RGB images and 2-D control grids. The raster's color and gradient are vertical
// pairs, while both the source and the resampled target are ordinary CHW.
#include "PaperCalib.h"
#include "common/cuda.cuh"
#include "common/overflow.cuh"

REGISTER_PAIR_OVERFLOW_TU

namespace spirula::paper {
namespace {
constexpr int kThreads = 256;
constexpr float kEps = .03f, kDamping = .1f, kPrior = .01f, kMaxStepPx = 1.5f;

struct Cell {
    int i, j;
    float weights[4];
};

__device__ __forceinline__ Cell cellAt(int x, int y, int W, int H, int n)
{
    const float u = (x + .5f) * (n - 1) / W, v = (y + .5f) * (n - 1) / H;
    const int i = min(max(int(floorf(u)), 0), n - 2), j = min(max(int(floorf(v)), 0), n - 2);
    const float a = u - i, b = v - j;
    return {i, j, {(1.f - a) * (1.f - b), a * (1.f - b), (1.f - a) * b, a * b}};
}

__device__ __forceinline__ int corner(int i, int j, int k, int n)
{
    return (j + (k >> 1)) * n + i + (k & 1);
}

__device__ __forceinline__ float2 flow(const float* params, const Cell& c, int n, float sx, float sy)
{
    float dx = 0.f, dy = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float* p = params + 2 * corner(c.i, c.j, k, n);
        dx += c.weights[k] * p[0];
        dy += c.weights[k] * p[1];
    }
    return make_float2(dx * sx, dy * sy);
}

__device__ __forceinline__ void catmullRom(float t, float w[4])
{
    const float t2 = t * t, t3 = t2 * t;
    w[0] = .5f * (-t3 + 2.f * t2 - t);
    w[1] = .5f * (3.f * t3 - 5.f * t2 + 2.f);
    w[2] = .5f * (-3.f * t3 + 4.f * t2 + t);
    w[3] = .5f * (t3 - t2);
}

// Offset in half elements, including the final padded row for odd heights.
__device__ __forceinline__ int pairedIndex(int view, int x, int y, int W, int plane)
{
    return view * 3 * plane + 2 * ((y >> 1) * W + x) + (y & 1);
}

// Whether the photo has pixels to compare at (sx,sy): inside it, and no mask over any
// texel the bicubic reads.
__device__ __forceinline__ bool photoAt(const uint8_t* mask, float sx, float sy, int W, int H)
{
    if (!(sx >= 0 && sx <= W - 1 && sy >= 0 && sy <= H - 1)) return false;
    if (!mask) return true;
    const int x0 = int(floorf(sx)), y0 = int(floorf(sy));
    if (sx == x0 && sy == y0) return mask[y0 * W + x0] != 0;
    bool all = true;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            all &= mask[min(max(y0 - 1 + j, 0), H - 1) * W + min(max(x0 - 1 + i, 0), W - 1)] != 0;
    return all;
}

// Where there is no photo the render is its own target, which leaves no loss.
__global__ void warpTarget(Calib c, CalibBatch b)
{
    const int W = b.width, H = b.height, plane = W * H, v = blockIdx.y;
    const int pixel = blockIdx.x * blockDim.x + threadIdx.x;
    if (pixel >= plane) return;
    const int x = pixel % W, y = pixel / W;
    float2 d = make_float2(0.f, 0.f);
    if (c.params)
        d = flow(c.params + size_t(b.indices[v]) * c.n * c.n * 2, cellAt(x, y, W, H, c.n), c.n,
                 1e-3f * b.fx[v], 1e-3f * b.fy[v]);
    const float sx = x + d.x, sy = y + d.y;
    auto* dst = static_cast<__half*>(c.warped) + size_t(v) * 3 * plane + pixel;
    if (!photoAt(b.masks[v], sx, sy, W, H)) {
        const int stride = (H + (H & 1)) * W;
        const auto* rgb = static_cast<const __half*>(b.corrected) + pairedIndex(v, x, y, W, stride);
#pragma unroll
        for (int ch = 0; ch < 3; ++ch)
            dst[ch * plane] = rgb[ch * stride];
        return;
    }
    const uint8_t* src = b.targets[v];
    if (sx == x && sy == y) {
#pragma unroll
        for (int ch = 0; ch < 3; ++ch)
            dst[ch * plane] = __float2half_rn(byteToNormalized(src[ch * plane + pixel]));
        return;
    }
    const int x0 = int(floorf(sx)), y0 = int(floorf(sy));
    float wx[4], wy[4];
    catmullRom(sx - x0, wx);
    catmullRom(sy - y0, wy);
    float sum[3]{}, lo[3] = {1.f, 1.f, 1.f}, hi[3]{};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int ty = min(max(y0 - 1 + j, 0), H - 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tx = min(max(x0 - 1 + i, 0), W - 1);
            const float w = wx[i] * wy[j];
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                const float a = byteToNormalized(src[ch * plane + ty * W + tx]);
                sum[ch] += w * a;
                if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                    lo[ch] = fminf(lo[ch], a);
                    hi[ch] = fmaxf(hi[ch], a);
                }
            }
        }
    }
#pragma unroll
    for (int ch = 0; ch < 3; ++ch)
        dst[ch * plane] = __float2half_rn(fminf(fmaxf(sum[ch], lo[ch]), hi[ch]));
}

__device__ __forceinline__ float warpSum(float x)
{
#pragma unroll
    for (int d = 16; d; d >>= 1)
        x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}

// One block per chunk of a grid cell. Exactly one cell owns a pixel, with
// four weighted contributions to its neighbors' 2-vector and symmetric 2x2.
__global__ void accumulate(Calib c, CalibBatch b, int blocks, int chunk, float v_scale)
{
    if (pair_overflow::overflowed()) return;
    const int v = blockIdx.y, W = b.width, H = b.height, n = c.n;
    const int cell = blockIdx.x / blocks, first = (blockIdx.x % blocks) * chunk;
    const int i = cell % (n - 1), j = cell / (n - 1);
    const int x0 = max(0, int(floorf(float(i) * W / (n - 1))) - 1);
    const int x1 = min(W, int(ceilf(float(i + 1) * W / (n - 1))) + 1);
    const int y0 = max(0, int(floorf(float(j) * H / (n - 1))) - 1);
    const int y1 = min(H, int(ceilf(float(j + 1) * H / (n - 1))) + 1);
    const int bw = x1 - x0, end = min(bw * (y1 - y0), first + chunk);
    const float scx = 1e-3f * b.fx[v], scy = 1e-3f * b.fy[v];
    const auto* row = c.params + size_t(b.indices[v]) * n * n * 2;
    const int plane = H * W, stride = (H + (H & 1)) * W;
    const auto* target = static_cast<const __half*>(c.warped) + size_t(v) * 3 * plane;
    float sums[20]{};
    for (int idx = first + int(threadIdx.x); idx < end; idx += kThreads) {
        const int x = x0 + idx % bw, y = y0 + idx / bw;
        if (x < 1 || x > W - 2 || y < 1 || y > H - 2) continue;
        const Cell cell_xy = cellAt(x, y, W, H, n);
        if (cell_xy.i != i || cell_xy.j != j) continue;
        const float2 d = flow(row, cell_xy, n, scx, scy);
        const float sx = x + d.x, sy = y + d.y;
        if (!(sx >= 1 && sx <= W - 2 && sy >= 1 && sy <= H - 2) || !photoAt(b.masks[v], sx, sy, W, H)) continue;
        const int p = pairedIndex(v, x, y, W, stride);
        float rr = 0.f, gx = 0.f, gy = 0.f, xx = 0.f, xy = 0.f, yy = 0.f;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            const auto* t = target + ch * plane + y * W + x;
            const float dx = (__half2float(t[1]) - __half2float(t[-1])) * (.5f * scx);
            const float dy = (__half2float(t[W]) - __half2float(t[-W])) * (.5f * scy);
            const float r = __half2float(*t) -
                __half2float(static_cast<const __half*>(b.corrected)[p + ch * stride]);
            const float g = -v_scale * __half2float(static_cast<const __half*>(b.gradient)[p + ch * stride]);
            rr += r * r;
            gx += dx * g;
            gy += dy * g;
            xx += dx * dx;
            xy += dx * dy;
            yy += dy * dy;
        }
        const float rho = kEps * rsqrtf(rr * (1.f / 3.f) + kEps * kEps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float w = cell_xy.weights[k];
            sums[k * 5] += w * gx;
            sums[k * 5 + 1] += w * gy;
            sums[k * 5 + 2] += w * (rho * xx);
            sums[k * 5 + 3] += w * (rho * xy);
            sums[k * 5 + 4] += w * (rho * yy);
        }
    }
    __shared__ float partial[kThreads / 32][20];
#pragma unroll
    for (int q = 0; q < 20; ++q) {
        const float sum = warpSum(sums[q]);
        if ((threadIdx.x & 31) == 0) partial[threadIdx.x >> 5][q] = sum;
    }
    __syncthreads();
    if (threadIdx.x < 20) {
        float a = 0.f;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) a += partial[w][threadIdx.x];
        if (a != 0.f && isfinite(a)) {
            const int q = threadIdx.x % 5, point = v * n * n + corner(i, j, threadIdx.x / 5, n);
            if (q < 2) atomicAdd(c.grad + point * 2 + q, a);
            else atomicAdd(c.hess + point * 3 + q - 2, a);
        }
    }
}

__global__ void update(Calib c, CalibBatch b)
{
    if (pair_overflow::overflowed()) return;
    const int v = blockIdx.x, k = threadIdx.x, n = c.n, count = n * n;
    const bool active = k < count;
    float* params = c.params + size_t(b.indices[v]) * count * 2;
    float* grad = c.grad + v * count * 2;
    float* hess = c.hess + v * count * 3;
    float g[2], h[3], old[2];
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        g[q] = active ? grad[k * 2 + q] : 0.f;
        old[q] = active ? params[k * 2 + q] : 0.f;
    }
#pragma unroll
    for (int q = 0; q < 3; ++q) h[q] = active ? hess[k * 3 + q] : 0.f;
    __shared__ float scratch[kThreads / 32];
    const float trace = warpSum(h[0] + h[2]);
    if ((k & 31) == 0) scratch[k >> 5] = trace;
    __syncthreads();
    float tau = 0.f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) tau += scratch[w];
    tau /= 2.f * count;
    float delta[2]{};
    bool ok = active && tau > 0.f;
    if (ok) {
        const int x = k % n, y = k / n;
        const int neighbors[4] = {k - 1, k + 1, k - n, k + n};
        const bool valid[4] = {x > 0, x + 1 < n, y > 0, y + 1 < n};
        float lap[2]{};
        int degree = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!valid[j]) continue;
            ++degree;
#pragma unroll
            for (int q = 0; q < 2; ++q) lap[q] += old[q] - params[neighbors[j] * 2 + q];
        }
        float rhs[2];
#pragma unroll
        for (int q = 0; q < 2; ++q)
            rhs[q] = g[q] + c.smooth * tau * lap[q] + kPrior * tau * old[q];
        const float diagonal = tau * (2.f * c.smooth * degree + kPrior + kDamping);
        const float a = h[0] + diagonal, off = h[1], d = h[2] + diagonal;
        const float det = a * d - off * off;
        ok = det > 0.f;
        if (ok) {
            delta[0] = (d * rhs[0] - off * rhs[1]) / det;
            delta[1] = (a * rhs[1] - off * rhs[0]) / det;
            const float len = sqrtf(delta[0] * delta[0] + delta[1] * delta[1]);
            const float cap = kMaxStepPx / (1e-3f * fmaxf(b.fx[v], b.fy[v]));
            ok = isfinite(len);
            if (len > cap) {
                const float scale = cap / len;
                delta[0] *= scale;
                delta[1] *= scale;
            }
        }
    }
    __syncthreads(); // Jacobi neighbors must see the previous grid.
    if (active) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            if (ok) params[k * 2 + q] = old[q] - c.step * delta[q];
            grad[k * 2 + q] = 0.f;
        }
#pragma unroll
        for (int q = 0; q < 3; ++q) hess[k * 3 + q] = 0.f;
    }
}
} // namespace

void calib_forward(launch_graph::List& list, Calib c, CalibBatch b)
{
    list.add(warpTarget, dim3((b.width * b.height + kThreads - 1) / kThreads, b.views),
             dim3(kThreads), 0, c, b);
}

void calib_backward(launch_graph::List& list, Calib c, CalibBatch b)
{
    const int cells = c.n - 1;
    const int64_t bw = (b.width + cells - 1) / cells + 3;
    const int64_t bh = (b.height + cells - 1) / cells + 3;
    const int blocks = int((bw * bh + 2047) / 2048);
    const int chunk = int((bw * bh + blocks - 1) / blocks);
    // The paper loss stores scaled half gradients. Undo only that scale
    // before using EngineCalibWarp's robust residual units.
    const float scale = float(b.views) * pixelGradientScale(b.height * b.width);
    const float v_scale = 3.f * float(int64_t(b.views) * b.height * b.width) * kEps / scale;
    list.add(accumulate, dim3(cells * cells * blocks, b.views), dim3(kThreads), 0,
             c, b, blocks, chunk, v_scale);
    list.add(update, dim3(b.views), dim3(kThreads), 0, c, b);
}
} // namespace spirula::paper
