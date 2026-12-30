// Projection VJP + compressed Adam. Inject deterministic raster gradients so
// that projection, view reduction and per-lane reset errors remain observable.
#include <cuda_runtime.h>
#include "engine/InstantGsOptim.h"
#include "kernels/instantgs/vendor/rasterizer/rasterizer.h"
#include "kernels/instantgs/vendor/training/adam.h"
#include "kernels/instantgs/vendor/common/quantization.cuh"
#include "kernels/instantgs/ScreenGradients.h"
#include "shaders/aabb16.h"
#include "shaders/screen_layout.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace ig = spirula::instantgs_optim;
constexpr int n = 35, capacity = 43, sh = 15, W = 128, H = 96;
static_assert(ig::moment_bytes(capacity) == 2 * sizeof(IgAdamWarp));
constexpr float beta1 = .6f, beta2 = .9985f, epsilon = 1e-8f;
constexpr uint32_t full = SS_AABB16_PACK(0u, 65535u);

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

struct Arena {
    std::vector<void*> owned;
    template<class T> T* allocate(int count) {
        T* p = nullptr;
        check(cudaMallocManaged(&p, sizeof(T) * count));
        owned.push_back(p);
        std::fill_n(p, count, T{});
        return p;
    }
    ig::Splats splats() {
        return {allocate<float3>(capacity), allocate<float4>(capacity), allocate<float3>(capacity),
                allocate<float>(capacity), allocate<float3>(capacity), allocate<float3>(capacity * sh)};
    }
    ~Arena() { for (auto* p : owned) cudaFree(p); }
};

void expect_near(const char* field, int lane, float actual, float expected, float tol) {
    if (std::isfinite(actual) && std::abs(actual - expected) <= tol) return;
    std::fprintf(stderr, "%s lane=%d actual=%.9g expected=%.9g tol=%.8g\n",
                 field, lane, actual, expected, tol);
    throw std::runtime_error("Adam mismatch");
}

struct Snapshot {
    float3 mean, scale, dc;
    float4 quat;
    float opacity;
    float3 rest[sh];

    Snapshot(const ig::Splats& w, int i)
        : mean(w.means[i]), scale(w.scales[i]), dc(w.dc[i]),
          quat(w.quats[i]), opacity(w.opacities[i]) {
        std::copy_n(w.sh + i * sh, sh, rest);
    }
    void unchanged(const ig::Splats& w, int i) const {
        if (std::memcmp(&mean, w.means + i, sizeof(mean)) ||
            std::memcmp(&scale, w.scales + i, sizeof(scale)) ||
            std::memcmp(&dc, w.dc + i, sizeof(dc)) ||
            std::memcmp(&quat, w.quats + i, sizeof(quat)) ||
            std::memcmp(rest, w.sh + i * sh, sizeof(rest)) || opacity != w.opacities[i])
            throw std::runtime_error("inactive or padding lane changed: " + std::to_string(i));
    }
};

// Real SH basis in Spirula's row order, evaluated at world mean - camera center.
float basis(int k, float3 m, float translation) {
    const float X = m.x + translation;
    const float inv = 1.f / std::sqrt(X*X + m.y*m.y + m.z*m.z);
    const float x = X*inv, y = m.y*inv, z = m.z*inv, d = x*x - y*y;
    const float table[16] = {
        .2820947918f, -.4886025119f*y, .4886025119f*z, -.4886025119f*x,
        1.092548431f*x*y, -1.092548431f*y*z, .3153915653f*(3*z*z-1),
        -1.092548431f*x*z, .5462742153f*d,
        -.5900435899f*y*(3*x*x-y*y), 2.890611443f*x*y*z, .4570457995f*y*(1-5*z*z),
        .3731763326f*z*(5*z*z-3), .4570457995f*x*(1-5*z*z), 1.445305721f*z*d,
        -.5900435899f*x*(x*x-3*y*y)};
    return table[k];
}

// Decode E4M3 on the host without using InstantGS or CUDA's FP8 conversion.
float decode(unsigned bits, unsigned exponent) {
    const int e = (bits >> 3) & 15, m = bits & 7;
    if (e == 15 && m == 7) throw std::runtime_error("invalid E4M3 moment");
    const int bias = int(exponent & 255) - ((exponent & 128) ? 256 : 0);
    const float val = std::ldexp(float(e ? 8 + m : m), (e ? e - 10 : -9) + bias);
    return (bits & 128) ? -val : val;
}

// Compare raw bits, including the sign of zero. Keep the decode input
// independent of the encoder so a packing error cannot cancel on round-trip.
__global__ void compare_fp8(const float2* pairs, int count, uint2* encoded,
                            const uint32_t* words, int nwords, uint2* decoded) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float2 p = pairs[i];
        encoded[i] = make_uint2(ADAM::e4m3::quantizePairRne(p.x, p.y),
            __nv_cvt_float2_to_fp8x2(p, __NV_SATFINITE, __NV_E4M3));
    }
    if (i < nwords) {
        const uint32_t word = words[i];
        float got[4];
        ADAM::e4m3::dequantizeWord(word, 0, got);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 ref = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
                (__nv_fp8x2_storage_t)(word >> (16 * j)), __NV_E4M3)));
            decoded[4*i+2*j] = make_uint2(__float_as_uint(got[2*j]), __float_as_uint(ref.x));
            decoded[4*i+2*j+1] = make_uint2(__float_as_uint(got[2*j+1]), __float_as_uint(ref.y));
        }
    }
}

void test_fp8() {
    std::vector<float2> cases;
    auto both = [&](float x) {
        cases.push_back({x, -x});
        cases.push_back({-x, x});
    };
    for (unsigned code = 0; code <= 126; ++code) {
        const float x = decode(code, 0);
        both(x);
        // 464 is the halfway point between 448 and the next magnitude
        // (reserved for NaN). Saturating conversion must stop at 448.
        const float mid = code == 126 ? 464.f : .5f * (x + decode(code+1, 0));
        both(std::nextafter(mid, 0.f));
        both(mid);
        both(std::nextafter(mid, 512.f));
    }
    both(std::numeric_limits<float>::denorm_min());
    both(std::nextafter(std::numeric_limits<float>::min(), 0.f));
    both(std::numeric_limits<float>::min());
    both(480.f);
    both(std::numeric_limits<float>::max());
    uint32_t seed = 0x3c7d2a91u;
    auto random_finite = [&]() {
        do {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
        } while ((seed & 0x7f800000u) == 0x7f800000u);
        float x;
        std::memcpy(&x, &seed, sizeof(x));
        return x;
    };
    for (int i = 0; i < 32768; ++i)
        cases.push_back({random_finite(), random_finite()});

    Arena mem;
    const int count = (int)cases.size();
    auto* pairs = mem.allocate<float2>(count);
    std::copy(cases.begin(), cases.end(), pairs);
    auto* encoded = mem.allocate<uint2>(count);
    constexpr int nwords = 254;
    auto* words = mem.allocate<uint32_t>(nwords);
    auto* decoded = mem.allocate<uint2>(4*nwords);
    // Each byte position visits all 254 finite codes, skipping 0x7f and 0xff.
    for (int i = 0; i < nwords; ++i) for (int j = 0; j < 4; ++j) {
        const unsigned k = (i + 67*j) % nwords;
        words[i] |= (k + (k >= 127)) << (8*j);
    }
    compare_fp8<<<(count+255)/256, 256>>>(pairs, count, encoded, words, nwords, decoded);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    for (int i = 0; i < count; ++i) if (encoded[i].x != encoded[i].y) {
        std::fprintf(stderr, "FP8 encode (%a,%a) got=%08x CUDA=%08x\n",
                     pairs[i].x, pairs[i].y, encoded[i].x, encoded[i].y);
        throw std::runtime_error("FP8 RNE mismatch");
    }
    for (int i = 0; i < 4*nwords; ++i) if (decoded[i].x != decoded[i].y) {
        std::fprintf(stderr, "FP8 decode word=%08x lane=%d got=%08x CUDA=%08x\n",
                     words[i/4], i%4, decoded[i].x, decoded[i].y);
        throw std::runtime_error("FP8 decode mismatch");
    }
    std::printf("FP8 E4M3 PASS: %d pairs, %d finite codes x 4 lanes\n", count, nwords);
}

// RGB uses a common second moment equal to the mean of three squared gradients.
// Feed the observed quantized values back into the next host Adam step, so
// stochastic rounding does not require a loose tolerance on parameter updates.
struct ColorAdam {
    float3 m{};
    float v = 0;
    float3 step(float3 g, int age, float lr) {
        if (age == 1) *this = {};
        m = {beta1*m.x + (1-beta1)*g.x, beta1*m.y + (1-beta1)*g.y, beta1*m.z + (1-beta1)*g.z};
        v = beta2*v + (1-beta2)*(g.x*g.x + g.y*g.y + g.z*g.z)/3;
        const float factor = lr / ((1-std::pow(beta1, age)) *
            (std::sqrt(v/(1-std::pow(beta2, age))) + epsilon));
        return {factor*m.x, factor*m.y, factor*m.z};
    }
    void check_storage(const IgAdamWarp& warp, int i, int k) {
        const unsigned word = warp.sh[k][i & 31], exponents = warp.sh_exponents[k];
        const float want[] = {m.x, m.y, m.z, std::sqrt(v)};
        float got[4];
        for (int c = 0; c < 4; ++c) {
            got[c] = decode(word >> (8*c), exponents >> (8*c));
            // One stochastic interval for the root, half an interval for m.
            expect_near("E4M3 moment", i, got[c], want[c],
                 (c == 3 ? .126f : .063f) * std::abs(want[c]) + 1.e-7f);
        }
        m = {got[0], got[1], got[2]};
        v = got[3] * got[3];
    }
};

bool visible(int i, int camera) {
    return i != 1 && i != 32 && (i != 3 || camera == 1) && (i != 4 || camera == 0);
}

void run(int views) {
    Arena mem;
    const auto w = mem.splats();
    auto* boxes = mem.allocate<uint2>(n * views);
    auto* screen = mem.allocate<float>(n * views * SCR2_STRIDE);
    auto* grad = mem.allocate<Mean2DConicColorGrad>(n * views);
    auto* opacity = mem.allocate<float>(n * views);
    auto* mats = mem.allocate<float4>(4 * views);
    auto* intr = mem.allocate<float4>(views);
    auto* coeff = mem.allocate<float>(views * kCameraDistortionParams);
    auto* radii = mem.allocate<float>(capacity);
    auto* age = mem.allocate<int32_t>(capacity);
    auto* visits = mem.allocate<uint32_t>(capacity);
    auto* scores = mem.allocate<float>(capacity);
    const auto distortion = views == 2 ? CameraDistortionType::OpenCV : CameraDistortionType::None;
    ig::Input in{views, n, capacity, W, H, 3, sh, 1, w, mem.splats(), mem.splats(), {},
                 boxes, screen, mats, intr, CameraModelType::PINHOLE, distortion,
                 coeff, radii, age, visits, scores, {}};
    OptimConfig cfg{};
    cfg.sh_value_bits = cfg.sh_optim_bits = cfg.non_sh_optim_bits = cfg.image_bits = 32;
    cfg.use_fused_proj_bwd_optim = cfg.use_per_splat_bias_correction = true;
    cfg.write_densify_world_grad_score = true;
    cfg.lr_means = .0005f;
    cfg.lr_scales = cfg.lr_quats = .001f;
    cfg.lr_opacities = .005f;
    cfg.lr_features_dc = .005f;
    cfg.lr_features_sh = .001f;
    for (int v = 0; v < views; ++v) {
        mats[4*v] = {1, 0, 0, v ? -.125f : 0.f};
        mats[4*v+1] = {0, 1, 0, 0};
        mats[4*v+2] = {0, 0, 1, 0};
        mats[4*v+3] = {0, 0, 0, 1};
        intr[v] = {96.f + 7*v, 98.f - 4*v, 64, 48};
        if (views == 2) {
            const float d[] = {.015625f, -.00390625f, .0009765625f, -.001953125f};
            std::copy_n(d, 4, coeff + v*kCameraDistortionParams);
        }
    }
    for (int i = 0; i < capacity; ++i) {
        w.means[i] = {.4375f + .001f*i, -.125f, 3.f};
        w.quats[i] = {1, 0, 0, 0};
        w.scales[i] = {-2.f, -2.5f, -3.f};
        w.opacities[i] = -.25f;
        w.dc[i] = {.25f, .125f, -.25f};
        radii[i] = 4.f;
    }
    ColorAdam ref[n][sh+1]{};
    for (int step = 1; step <= 3; ++step) {
        const float sign = step == 2 ? -1.f : 1.f;
        std::vector<Snapshot> before;
        for (int i = 0; i < capacity; ++i) {
            before.emplace_back(w, i);
            // Relocate a middle lane and the incomplete warp's final lane.
            age[i] = (i == 7 || i == n-1) && step > 1 ? step-1 : step;
        }
        for (int v = 0; v < views; ++v) for (int i = 0; i < n; ++i) {
            const int j = v*n + i;
            boxes[j] = visible(i, v) ? uint2{full, full} : uint2{};
            float* p = screen + j*SCR2_STRIDE;
            p[SCR2_XY] = 78.f - 3*v;
            p[SCR2_XY+1] = 44.f;
            p[SCR2_CONIC] = .05f;
            p[SCR2_CONIC+2] = .125f;
            p[SCR2_OPAC] = .4375f;
            p[SCR2_DEPTH] = 3.f;
            p[SCR2_RGB] = p[SCR2_RGB+1] = p[SCR2_RGB+2] = .5f;
            // Keep a visible lane at zero. Invalid rows have large nonzero
            // cotangents, so processing one by mistake fails the checks.
            const float f = i == 2 ? 0.f : sign * (visible(i, v) ? 1.f : 4.f);
            grad[j].dL_dmean2D = {f*W*.125f, -f*H*.0625f};
            grad[j].dL_dconic2D = {.25f*f, -.125f*f, .5f*f};
            grad[j].dL_dcolors = v ? float3{-.25f*f, f, .5f*f} : float3{f, -.5f*f, .25f*f};
            opacity[j] = .75f*f;
        }
        in.step = step;
        ig::pending = {grad, opacity, screen, views, n};
        ig::update(in, cfg);
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        if (ig::pending.packed) throw std::runtime_error("stale pending gradient");
        std::vector<IgAdamWarp> states((capacity+31)/32);
        const auto bytes = states.size() * sizeof(IgAdamWarp);
        const void* moments = ig::moments(capacity);
        check(cudaMemcpy(states.data(), moments, bytes, cudaMemcpyDeviceToHost));
        float worst = 0;
        for (int i = 0; i < capacity; ++i) {
            const auto& old = before[i];
            const auto& state = states[i >> 5];
            if (i >= n || i == 2 || (!visible(i, 0) && (views == 1 || !visible(i, 1)))) {
                old.unchanged(w, i);
                if (visits[i] != (i < n ? uint32_t(step) << 16 : 0u) || scores[i] != 0.f ||
                    state.sh[0][i & 31] || state.opacity.words[0][i & 31])
                    throw std::runtime_error("inactive visit or moment mismatch");
                continue;
            }
            if (visits[i] != uint32_t(step) || !std::isfinite(scores[i]) || scores[i] <= 0)
                throw std::runtime_error("active visit or gradient score mismatch");
            const float root = decode(state.opacity.words[0][i & 31] >> 8, state.opacity.exponents.y);
            if (root <= 0.f) throw std::runtime_error("missing opacity moment");
            expect_near("opacity moment2", i, in.g2.opacities[i], root * root, 1e-10f);
            if (age[i] == 1) {
                expect_near("mean.x", i, old.mean.x - w.means[i].x, sign*cfg.lr_means, 2e-6f);
                expect_near("mean.y", i, old.mean.y - w.means[i].y, -sign*cfg.lr_means, 2e-6f);
                expect_near("opacity", i, old.opacity - w.opacities[i], sign*cfg.lr_opacities, 2e-6f);
                if (old.scale.x == w.scales[i].x || !std::memcmp(&old.quat, w.quats+i, sizeof(float4)))
                    throw std::runtime_error("missing scale or rotation update");
            }
            for (int k = 0; k <= sh; ++k) {
                float3 g{};
                for (int v = 0; v < views; ++v) if (visible(i, v)) {
                    const float b = basis(k, old.mean, mats[4*v].w);
                    const float3 c = grad[v*n + i].dL_dcolors;
                    g.x += b*c.x; g.y += b*c.y; g.z += b*c.z;
                }
                const float lr = k ? cfg.lr_features_sh : cfg.lr_features_dc;
                const float3 expected = ref[i][k].step(g, age[i], lr);
                const float3 a = k ? old.rest[k-1] : old.dc;
                const float3 b = k ? w.sh[i*sh+k-1] : w.dc[i];
                if (!std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.z))
                    throw std::runtime_error("nonfinite color coefficients");
                const float error = std::max({std::abs(a.x-b.x-expected.x), std::abs(a.y-b.y-expected.y),
                                              std::abs(a.z-b.z-expected.z)}) / lr;
                expect_near(k ? "SH (lr units)" : "DC (lr units)", i, error, 0.f, .001f);
                ref[i][k].check_storage(state, i, k);
                worst = std::max(worst, error);
            }
        }
        std::printf("views=%d OpenCV=%d n=%d step=%d max RGB error/lr=%.6g\n",
                    views, views == 2, n, step, worst);
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        test_fp8();
        if (argc == 2 && std::strcmp(argv[1], "--fp8") == 0) return 0;
        run(1);
        freeAllDeviceMemory();
        run(2);
        std::puts("instantgs_adam PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "instantgs_adam: %s\n", e.what());
        return 1;
    }
}
