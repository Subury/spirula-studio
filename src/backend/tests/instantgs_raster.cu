// Compare the native InstantGS entry points with an independent FP32 compositor.
#include <cuda_runtime.h>

#include "engine/InstantGsRaster.h"
#include "shaders/aabb16.h"
#include "shaders/screen_layout.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

namespace raster = spirula::instantgs_raster;
using Mode = DensifyAccumMode;
using Floats = std::vector<float>;
constexpr int small_count = 5, split_count = 289;
enum class Fixture { Small, Split, Empty };
constexpr float peak_scale = 1.75f;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
struct Buffer {
    T* ptr = nullptr;
    size_t size;
    explicit Buffer(const std::vector<T>& v) : size(v.size()) {
        check(cudaMalloc(&ptr, size * sizeof(T)));
        check(cudaMemcpy(ptr, v.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    std::vector<T> read() const {
        std::vector<T> host(size);
        check(cudaMemcpy(host.data(), ptr, size * sizeof(T), cudaMemcpyDeviceToHost));
        return host;
    }
};

struct Scene {
    int w, h, pixels, n;
    Fixture fixture;
    Floats screen, depths, vT, weight;
    std::vector<float3> vRGB;

    Scene(int width, int height, bool t_only, Fixture kind, int B)
        : w(width), h(height), pixels(B * w * h),
          n(kind == Fixture::Split ? split_count : small_count), fixture(kind),
          screen(B * n * SCR2_STRIDE), depths(B * n), vT(pixels), weight(pixels), vRGB(pixels) {
        // Half-pixel centers and dyadic coefficients avoid any samples close
        // to the alpha threshold. Sort the three overlapping splats differently
        // in the two views. The edge splats exercise partial and empty pixels.
        const float4 shape[small_count] = {{6, 3, 11, .625f}, {8, -2, 8, .5f}, {7, 2, 7, .75f},
                                 {12, -3, 12, .375f}, {12, 2, 8, .5625f}};
        const float depth[2][small_count] = {{3, 1, 2, 5, 4}, {1, 3, 2, 4, 5}};
        for (int v = 0; v < B; ++v) {
            const float2 xy[small_count] = {{w * .5f - 1 + v, h * .5f + .5f},
                                  {w * .5f + 1, h * .5f - v},
                                  {w * .5f + v, h * .5f - .5f},
                                  {.5f + v, 1.f}, {w - 1.f, h - .5f - v}};
            for (int g = 0; g < n; ++g) {
                const int id = v * n + g;
                float* s = screen.data() + id * SCR2_STRIDE;
                if (kind == Fixture::Split) {
                    // One 16x8 tile per view. Interleave eight footprints in
                    // depth so the same pixels receive all three 128-row
                    // segments. Sigma is a multiple of 1/8, away from ln(255/32).
                    s[SCR2_XY] = 1.5f + 4 * ((g + v) % 4);
                    s[SCR2_XY + 1] = 1.5f + 4 * ((g / 4 + v) % 2);
                    s[SCR2_CONIC] = s[SCR2_CONIC + 2] = .5f;
                    s[SCR2_CONIC + 1] = (g / 8 + v) % 2 ? -.125f : .125f;
                    s[SCR2_OPAC] = 1.f / 32;
                    s[SCR2_DEPTH] = depths[id] = 1.f + (v ? n - 1 - g : g) / 128.f;
                    s[SCR2_RGB] = (1 + (g / 8) % 7) / 8.f;
                    s[SCR2_RGB + 1] = (2 + (g + 3 * v) % 5) / 8.f;
                    s[SCR2_RGB + 2] = (1 + (g / 32 + v) % 7) / 8.f;
                    continue;
                }
                s[SCR2_XY] = xy[g].x;
                s[SCR2_XY + 1] = xy[g].y;
                s[SCR2_CONIC] = shape[g].x / 32;
                s[SCR2_CONIC + 1] = shape[g].y / 32;
                s[SCR2_CONIC + 2] = shape[g].z / 32;
                s[SCR2_OPAC] = shape[g].w;
                s[SCR2_DEPTH] = depths[id] = depth[v][g];
                s[SCR2_RGB] = (g + 1.f) / 8;
                s[SCR2_RGB + 1] = (6.f - g + v) / 8;
                s[SCR2_RGB + 2] = (1.f + (g * 3 + v) % 7) / 8;
            }
            for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
                const int p = (v * h + y) * w + x;
                if (!t_only)
                    vRGB[p] = {(x + 2.f) / 256, -(y + 3.f) / 128, (v + 1.f) / 16};
                vT[p] = (v ? -.0625f : .03125f) + (x - y) / 1024.f;
                weight[p] = (8 + (x + y * 3 + v * 7) % 23) / 32.f;
                if (w == 8) weight[p] *= 131072.f;
            }
        }
    }
};

struct Result {
    std::vector<float3> rgb;
    Floats T, grad, accum, peak;
    explicit Result(const Scene& a)
        : rgb(a.pixels), T(a.pixels, 1.f), grad(a.screen.size()), accum(2 * a.n), peak(a.n) {}
};

Result reference(const Scene& a, Mode mode) {
    Result r(a);
    if (a.fixture == Fixture::Empty) return r;
    const int N = a.n;
    struct Hit { int id; float dx, dy, vis, alpha, before; };
    std::vector<Hit> hits(N);
    const int B = a.pixels / (a.w * a.h);
    for (int v = 0; v < B; ++v) {
        std::vector<int> order(N);
        for (int g = 0; g < N; ++g) order[g] = v * N + g;
        std::stable_sort(order.begin(), order.end(),
                         [&](int i, int j) { return a.depths[i] < a.depths[j]; });
        for (int y = 0; y < a.h; ++y) for (int x = 0; x < a.w; ++x) {
            const int p = (v * a.h + y) * a.w + x;
            int used = 0;
            float& T = r.T[p];
            for (int id : order) {
                const float* s = &a.screen[id * SCR2_STRIDE];
                const float* c = s + SCR2_CONIC;
                const float dx = s[SCR2_XY] - (x + .5f), dy = s[SCR2_XY + 1] - (y + .5f);
                const float sigma = .5f * (c[0] * dx * dx + c[2] * dy * dy) + c[1] * dx * dy;
                const float vis = std::exp(-sigma);
                const float alpha = s[SCR2_OPAC] * vis;
                if (alpha <= 1.f / 255) continue;
                if (T * (1 - alpha) <= 1e-4f) break;
                hits[used++] = {id, dx, dy, vis, alpha, T};
                const float w = T * alpha;
                r.rgb[p].x += w * s[SCR2_RGB];
                r.rgb[p].y += w * s[SCR2_RGB + 1];
                r.rgb[p].z += w * s[SCR2_RGB + 2];
                T *= 1 - alpha;
                const int g = id % N;
                r.peak[g] = std::max(r.peak[g], peak_scale * w);
                if (mode == Mode::Max)
                    r.accum[g] = std::max(r.accum[g], w * a.weight[p]);
                else if (mode != Mode::None) {
                    r.accum[g] += w * a.weight[p];
                    if (mode == Mode::Avg) r.accum[N + g] += w;
                }
            }

            // Differentiate sum_p (dot(vRGB, RGB) + vT * T), retaining the
            // forward prefix rather than recovering it by dividing the final T.
            const float3 dc = a.vRGB[p];
            float dt = a.vT[p];
            while (used) {
                const Hit q = hits[--used];
                const float* s = &a.screen[q.id * SCR2_STRIDE];
                const float* c = s + SCR2_CONIC;
                float* d = &r.grad[q.id * SCR2_STRIDE];
                const float dot_rgb = dc.x * s[SCR2_RGB] + dc.y * s[SCR2_RGB + 1] +
                                      dc.z * s[SCR2_RGB + 2];
                const float da = q.before * (dot_rgb - dt);
                dt += q.alpha * (dot_rgb - dt);
                const float ds = -da * q.alpha;
                d[SCR2_OPAC] += da * q.vis;
                d[SCR2_XY] += ds * (c[0] * q.dx + c[1] * q.dy);
                d[SCR2_XY + 1] += ds * (c[1] * q.dx + c[2] * q.dy);
                d[SCR2_CONIC] += .5f * ds * q.dx * q.dx;
                d[SCR2_CONIC + 1] += ds * q.dx * q.dy;
                d[SCR2_CONIC + 2] += .5f * ds * q.dy * q.dy;
                d[SCR2_RGB] += q.before * q.alpha * dc.x;
                d[SCR2_RGB + 1] += q.before * q.alpha * dc.y;
                d[SCR2_RGB + 2] += q.before * q.alpha * dc.z;
            }
        }
    }
    return r;
}

struct Error {
    float worst = 0, actual = 0, expected = 0;
    int index = -1;
    void add(int i, float got, float ref) {
        if (!std::isfinite(got) || !std::isfinite(ref)) throw std::runtime_error("nonfinite value");
        if (index < 0 || std::abs(got - ref) > worst) {
            worst = std::abs(got - ref);
            actual = got;
            expected = ref;
            index = i;
        }
    }
    bool report(const char* name, float tolerance) const {
        std::printf("  %-14s max_abs=%.7g [%d] CUDA=%.7g FP32=%.7g tol=%.6g%s\n",
                    name, worst, index, actual, expected, tolerance, worst > tolerance ? " FAIL" : "");
        return index >= 0 && worst <= tolerance;
    }
};

bool run(int w, int h, Mode mode, bool t_only = false, Fixture fixture = Fixture::Small, int B = 2) {
    const Scene a(w, h, t_only, fixture, B);
    const int N = a.n;
    const bool empty = fixture == Fixture::Empty, split = fixture == Fixture::Split;
    const Result ref = reference(a, mode);
    constexpr uint32_t full = SS_AABB16_PACK(0u, 65535u);
    // The empty case still supplies positive depths and opacities. Empty
    // AABBs alone must suppress the rows, including any stale split scratch.
    Buffer<uint2> boxes(std::vector<uint2>(B * N, empty ? uint2{} : uint2{full, full}));
    Buffer<float> depths(a.depths), screen(a.screen), vT(a.vT), weight(a.weight);
    Buffer<float3> vRGB(a.vRGB), rgb(std::vector<float3>(a.pixels, float3{-1, -1, -1}));
    Buffer<float> T(Floats(a.pixels, -1)), grad(Floats(ref.grad.size(), 0));
    Buffer<int32_t> last(std::vector<int32_t>(a.pixels, -1));
    Buffer<float> accum(Floats(2 * N, 0)), peak(Floats(N, 0));
    const raster::Input in{B, N, w, h, 0.f, boxes.ptr, depths.ptr, screen.ptr};
    const raster::Output out{rgb.ptr, T.ptr, last.ptr};
    const raster::Grad upstream{vRGB.ptr, vT.ptr, mode == Mode::None ? nullptr : weight.ptr,
                                mode, grad.ptr, mode == Mode::None ? nullptr : accum.ptr,
                                peak.ptr, peak_scale};
    const auto pairs = raster::forward(in, out);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    if (empty ? pairs != 0 : pairs <= 0) throw std::runtime_error("unexpected tile pair count");
    if (split && (w > 16 || h > 8 || N <= 256 || pairs != B * N))
        throw std::runtime_error("missing dense tile intersections");
    const auto got_rgb = rgb.read();
    const auto got_t = T.read();
    raster::backward(in, out, upstream);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    const auto got_grad = grad.read(), got_accum = accum.read(), got_peak = peak.read();
    std::printf("B=%d N=%d %dx%d mode=%d T_only=%d pairs=%lld\n", B, N, w, h, int(mode), int(t_only),
                (long long)pairs);
    Error color, trans, scores, maxima;
    for (int p = 0; p < a.pixels; ++p) {
        color.add(3 * p, got_rgb[p].x, ref.rgb[p].x);
        color.add(3 * p + 1, got_rgb[p].y, ref.rgb[p].y);
        color.add(3 * p + 2, got_rgb[p].z, ref.rgb[p].z);
        trans.add(p, got_t[p], ref.T[p]);
    }
    // FP16 blend and reverse recurrences. Bound each channel independently,
    // allowing a larger absolute reduction error only for the large gradients.
    const float pixel_tol = empty ? 0.f : split ? .005f : .0025f;
    bool ok = color.report("RGB", pixel_tol);
    ok &= trans.report("T", pixel_tol);
    const char* channels[] = {"d_mean.x", "d_mean.y", "d_conic.xx", "d_conic.xy", "d_conic.yy",
                              "d_opacity", "d_depth", "d_red", "d_green", "d_blue"};
    for (int k = 0; k < SCR2_STRIDE; ++k) {
        Error e;
        float scale = 0;
        for (int i = 0; i < B * N; ++i) {
            int j = i * SCR2_STRIDE + k;
            e.add(i, got_grad[j], ref.grad[j]);
            scale = std::max(scale, std::abs(ref.grad[j]));
        }
        const float tol = split ? .00012f + .02f * scale : .0015f + .012f * scale;
        ok &= e.report(channels[k], empty ? 0.f : tol);
    }
    for (int g = 0; g < N; ++g) {
        scores.add(g, got_accum[g], ref.accum[g]);
        maxima.add(g, got_peak[g], ref.peak[g]);
    }
    ok &= scores.report("weight_map", empty ? 0.f : split ? .004f :
                        mode == Mode::Max ? .003f * (w == 8 ? 131072.f : 1.f) : .036f);
    if (mode == Mode::Avg) {
        Error den;
        for (int g = 0; g < N; ++g) den.add(g, got_accum[N + g], ref.accum[N + g]);
        ok &= den.report("avg_denom", empty ? 0.f : split ? .006f : .055f);
    }
    ok &= maxima.report("max_weight", empty ? 0.f : split ? .0006f : .004f);
    return ok;
}

}  // namespace

int main() {
    try {
        bool ok = run(25, 13, Mode::Avg);
        ok &= run(8, 4, Mode::Max);
        ok &= run(25, 13, Mode::Sum, true);
        ok &= run(9, 7, Mode::None);
        ok &= run(15, 7, Mode::Avg, false, Fixture::Split);
        ok &= run(15, 7, Mode::Avg, true, Fixture::Split, 1);
        ok &= run(15, 7, Mode::Avg, false, Fixture::Empty);
        std::puts(ok ? "instantgs_raster PASS" : "instantgs_raster FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "instantgs_raster: %s\n", e.what());
        return 1;
    }
}
