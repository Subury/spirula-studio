// CUDA InstantGS SSIM vs. direct double precision windows and finite differences.
#include "kernels/loss/FusedSSIM.cuh"
#include "kernels/loss/PerPixelLoss.cuh"
#include "core/HalfFloat.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef SS_BACKEND_VULKAN
int main() {
    std::puts("Skipping InstantGS SSIM check (CUDA only)");
    return 0;
}
#else
namespace {

using backend::MemcpyKind;
constexpr int B = 2, H = 17, W = 19, n = B * H * W;
constexpr float scale = -0.37f, map_weight = 0.6f, grad_base = 0.0001f, map_base = 0.125f;

template<class T>
T* upload(const std::vector<T>& v) {
    auto* p = static_cast<T*>(backend::device_malloc_checked(v.size() * sizeof(T)));
    backend::memcpy_sync(p, v.data(), v.size() * sizeof(T), MemcpyKind::HostToDevice);
    return p;
}

void enable(bool active) {
#ifdef _WIN32
    int err = _putenv_s("SS_INSTANTGS_SSIM", active ? "1" : "0");
#else
    int err = setenv("SS_INSTANTGS_SSIM", active ? "1" : "0", 1);
#endif
    if (err) std::abort();
}

struct Output {
    float mean;
    std::vector<float> grad, map;
};

struct Inputs {
    std::vector<float> x, y;
    std::vector<uint8_t> bytes;
    Inputs() : x(3*n), y(3*n), bytes(3*n) {
        for (int i = 0; i < 3*n; ++i) {
            x[i] = float((i * 31 + i / 27 + 3) % 127) / 128.0f;
            bytes[i] = uint8_t((i * 73 + i / 17 + 4) % 256);
            y[i] = bytes[i] / 255.0f;
        }
    }

    // Independent Gaussian normalization and zero padding at image boundaries.
    double window(int p, int channel, int mode, int perturbed = -1, double delta = 0) const {
        const double side = std::exp(-1.0 / (2.0 * 1.5 * 1.5));
        const double z = (1 + 2 * side) * (1 + 2 * side);
        double mx = 0, my = 0, xx = 0, yy = 0, xy = 0;
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                if (unsigned(p / W % H + j) >= H || unsigned(p % W + k) >= W) continue;
                double w = (j ? side : 1) * (k ? side : 1) / z;
                const int i = 3 * (p + j * W + k) + channel;
                double a = double(x[i]) + (i == perturbed ? delta : 0.0), t = y[i];
                mx += w * a; my += w * t;
                xx += w * a * a; yy += w * t * t; xy += w * a * t;
            }
        }
        double vx = xx - mx * mx, vy = yy - my * my, d = 2 * (xy - mx * my) + 0.0009;
        if (mode == int(SsimLossMapMode::SsimStr))
            return d / (2 * std::sqrt(std::max(vx, 0.0) * std::max(vy, 0.0)) + 0.0009);
        double cs = d / (vx + vy + 0.0009);
        if (mode == int(SsimLossMapMode::SsimCs)) return cs;
        return cs * (2 * mx * my + 0.0001) / (mx * mx + my * my + 0.0001);
    }

    double derivative(int i, float weight = scale, float initial = grad_base) const {
        constexpr double eps = 1e-5;
        double diff = 0;
        const int p = i / 3;
        // Only the nine windows overlapping the perturbed pixel can change.
        for (int j = -1; j <= 1; ++j) {
            for (int k = -1; k <= 1; ++k) {
                if (unsigned(p / W % H + j) >= H || unsigned(p % W + k) >= W) continue;
                int q = p + j * W + k;
                diff += window(q, i % 3, 1, i, eps) - window(q, i % 3, 1, i, -eps);
            }
        }
        return initial + weight * diff / (2 * eps * 3 * n);
    }

    Output run(int mode, bool u8, bool masked = false, float sat = -1, float blur = 0) const {
        auto* a = upload(x);
        void* t = u8 ? static_cast<void*>(upload(bytes)) : static_cast<void*>(upload(y));
        std::vector<uint8_t> mask(n, 1);
        mask[W - 1] = 0;
        auto* keep = masked ? upload(mask) : nullptr;
        Output out{0, std::vector<float>(3 * n, grad_base), std::vector<float>(n, map_base)};
        float* g = upload(out.grad);
        float* m = upload(out.map);
        // Coverage, blurred RGB, normalizer and RGB adjoint.
        constexpr size_t plane = n * sizeof(float);
        pool_begin_phase(PoolPhase::Loss, DevicePool::arena_span({plane, 3*plane, plane, 3*plane}));
        out.mean = fused_ssim_inplace(
            BufferView<4>(a, 4, {B,H,W,3}), BufferView<4>(t, u8 ? 1 : 4, {B,H,W,3}),
            BufferView<4>(keep, 1, {B,H,W,1}), scale, BufferView<4>(g, 4, {B,H,W,3}),
            true, BufferView<4>(m, 4, {B,H,W,1}), map_weight, mode, sat, blur, nullptr);
        backend::memcpy_sync(out.grad.data(), g, out.grad.size() * sizeof(float), MemcpyKind::DeviceToHost);
        backend::memcpy_sync(out.map.data(), m, out.map.size() * sizeof(float), MemcpyKind::DeviceToHost);
        backend::device_free(m);
        backend::device_free(g);
        if (keep) backend::device_free(keep);
        backend::device_free(t);
        backend::device_free(a);
        return out;
    }
};

double error(double a, double b) {
    return std::isfinite(a) && std::isfinite(b) ? std::abs(a - b) : 1e10;
}

// Check overwrite semantics, including the two partial 16x16 tile edges.
bool check_fused(uint32_t render_bytes, uint32_t ref_bytes, SsimLossMapMode mode,
                 bool write_rgb, float l2, bool with_map = true) {
    constexpr float lambda = 0.2f, sentinel = -7.25f;
    const float l1 = 1.f - lambda - l2;
    Inputs in;
    auto image = [](std::vector<float>& values, uint32_t bytes, const std::vector<uint8_t>& u8) -> void* {
        if (bytes == 1) return upload(u8);
        if (bytes == 4) return upload(values);
        const float* table = spirula::half_to_float_table();
        std::vector<uint16_t> fp16(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            fp16[i] = uint16_t(0x3000 + int(3072 * values[i]));
            values[i] = table[fp16[i]];
        }
        return upload(fp16);
    };
    // An exact RGB match exercises sign(0). Only PSNR clips the last pixel's MSE.
    for (int c = 0; c < 3; ++c) {
        in.x[c] = in.y[c] = in.bytes[c] = 0;
        if (render_bytes == 4) in.x[3 * (n - 1) + c] = 2.25f;
    }
    void* x = image(in.x, render_bytes, in.bytes);
    void* y = image(in.y, ref_bytes, in.bytes);
    constexpr int nr = (int)RawLossIndex::length;
    std::vector<float> grad(3*n + 16, sentinel), map(n + 16, sentinel), raw(nr + 16, 0.f);
    auto* g = upload(grad);
    auto* m = upload(map);
    auto* r = upload(raw);
    pool_begin_phase(PoolPhase::Loss);
    AsyncReadout<float> readout(1);
    instantgs_fused_rgb_ssim_async(
        {x, render_bytes, {B,H,W,3}}, {y, ref_bytes, {B,H,W,3}}, l1, l2, -lambda,
        {g, 4, {B,H,W,3}}, with_map ? BufferView<4>(m, 4, {B,H,W,1}) : BufferView<4>{},
        write_rgb, lambda, int(mode), r, readout);
    const float* score = readout.read_previous();
    auto download = [](float* p, std::vector<float>& host) {
        backend::memcpy_sync(host.data(), p, host.size() * sizeof(float), MemcpyKind::DeviceToHost);
        backend::device_free(p);
    };
    download(g, grad);
    download(m, map);
    download(r, raw);
    backend::device_free(y);
    backend::device_free(x);

    double ssim = 0, rgb = 0, clipped = 0, max_map = 0, max_grad = 0;
    for (int p = 0; p < n; ++p) {
        double absolute = 0, squared = 0, mapped = 0;
        for (int c = 0; c < 3; ++c) {
            const int i = 3 * p + c;
            const double d = double(in.x[i]) - in.y[i];
            absolute += std::abs(d);
            squared += d * d;
            ssim += in.window(p, c, int(SsimLossMapMode::SsimFull));
            mapped += in.window(p, c, int(mode));
            const double derivative = (l1 * ((d > 0) - (d < 0)) + 2 * l2 * d) / (3 * n);
            max_grad = std::max(max_grad, error(grad[i], derivative + in.derivative(i, -lambda, 0)));
        }
        const double loss = (l1 * absolute + l2 * squared) / 3;
        rgb += loss;
        clipped += std::min(1.0, squared / 3);
        const double expected = (write_rgb ? loss : 0) + (int(mode) ? lambda * (1 - mapped / 3) : 0);
        max_map = std::max(max_map, error(map[p], with_map ? expected : sentinel));
    }
    const double ssim_err = score ? error(*score, ssim / (3*n)) : 1e10;
    const double rgb_err = error(raw[(int)RawLossIndex::RgbLoss], rgb) / n;
    const double mse_err = error(raw[(int)RawLossIndex::RgbL2], clipped) / n;
    bool valid = raw[(int)RawLossIndex::PixelsTotal] == n && raw[(int)RawLossIndex::MaskTotal] == n;
    for (int i = 0; i < 16; ++i)
        valid &= grad[3*n+i] == sentinel && map[n+i] == sentinel && raw[nr+i] == 0.f;
    std::printf("fused %u/%u B%d %dx%d mode=%d map=%d: SSIM %.3g RGB %.3g MSE %.3g "
                "max gradient %.3g map %.3g totals/tail %s\n", render_bytes, ref_bytes,
                B, W, H, int(mode), int(with_map), ssim_err, rgb_err, mse_err, max_grad, max_map,
                valid ? "ok" : "failed");
    return valid && ssim_err < 2e-6 && rgb_err < 2e-6 && mse_err < 2e-6 &&
           max_grad < 2e-7 && max_map < 8e-6;
}

void benchmark(int width, int height, int iters) {
    using Clock = std::chrono::steady_clock;
    const size_t pixels = size_t(width) * height;
    std::vector<float> pred(3 * pixels);
    std::vector<uint8_t> target(pred.size());
    for (size_t i = 0; i < pred.size(); ++i) {
        target[i] = uint8_t((i * 73 + i / 17 + 4) % 256);
        pred[i] = 0.75f * target[i] / 255.f + 0.25f * ((i * 31 + i / 27) % 127) / 128.f;
    }
    float* x = upload(pred);
    uint8_t* y = upload(target);
    float* grad = upload(std::vector<float>(3 * pixels));
    float* map = upload(std::vector<float>(pixels));
    const BufferView<4> render(x, 4, {1,height,width,3}), ref(y, 1, {1,height,width,3});
    const BufferView<4> g(grad, 4, {1,height,width,3}), m(map, 4, {1,height,width,1});
    pool_begin_phase(PoolPhase::Loss);
    AsyncReadout<float> readout(1);
    auto one = [&]() {
        return fused_ssim_inplace_async(
            render, ref, {}, -0.2f, g, m, 0.2f, int(SsimLossMapMode::SsimCs),
            -1.f, 0.f, readout, nullptr);
    };
    double times[2][3]{};
    float scores[2]{};
    for (int round = 0; round < 3; ++round) {
        for (int side = 0; side < 2; ++side) {
            int fast = side ^ (round & 1);
            enable(fast != 0);
            backend::memset_async(grad, 0, 3 * pixels * sizeof(float));
            backend::memset_async(map, 0, pixels * sizeof(float));
            for (int i = 0; i < 8; ++i) one();
            backend::device_synchronize();
            const auto start = Clock::now();
            for (int i = 0; i < iters; ++i) scores[fast] = one();
            backend::device_synchronize();
            times[fast][round] = std::chrono::duration<double, std::milli>(
                Clock::now() - start).count() / iters;
        }
    }
    for (auto& t : times) std::sort(t, t + 3);
    std::printf("SSIM grad + CS map + async scalar, F32/U8 %dx%d, median of 3 x %d calls\n",
                width, height, iters);
    std::printf("11x11 %.4f ms (SSIM %.6f), 3x3 %.4f ms (SSIM %.6f), %.2fx\n",
                times[0][1], scores[0], times[1][1], scores[1], times[0][1] / times[1][1]);
    backend::device_free(map);
    backend::device_free(grad);
    backend::device_free(y);
    backend::device_free(x);
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && (std::strcmp(argv[1], "--bench") != 0 || argc > 5)) {
        std::fprintf(stderr, "Usage: %s [--bench [width [height [iterations]]]]\n", argv[0]);
        return 2;
    }
    const int width = argc > 2 ? std::atoi(argv[2]) : 1536;
    const int height = argc > 3 ? std::atoi(argv[3]) : 864;
    const int iters = argc > 4 ? std::atoi(argv[4]) : 100;
    if (width <= 0 || height <= 0 || iters <= 0 || int64_t(width) * height > 100000000)
        return 2;
    const Inputs input;
    bool ok = true;
    std::vector<double> reference(3*n);
    for (int i = 0; i < 3*n; ++i) reference[i] = input.derivative(i);
    enable(true);
    for (int mode = 0; mode <= 3; ++mode) {
        const Output out = input.run(mode, mode % 2 == 0);
        double mean = 0, max_grad = 0, max_map = 0;
        for (int p = 0; p < n; ++p) {
            double mapped = 0;
            for (int c = 0; c < 3; ++c) {
                mean += input.window(p, c, 1);
                mapped += input.window(p, c, mode);
                int i = p * 3 + c;
                max_grad = std::max(max_grad, error(out.grad[i], reference[i]));
            }
            double expected = map_base + (mode ? map_weight * (1 - mapped / 3) : 0);
            max_map = std::max(max_map, error(out.map[p], expected));
        }
        double mean_error = error(out.mean, mean / (3 * n));
        std::printf("mode %d: mean %.3g, max map %.3g, max gradient %.3g\n",
                    mode, mean_error, max_map, max_grad);
        ok &= mean_error < 2e-6 && max_map < 8e-6 && max_grad < 2e-7;
    }

    for (int kind = 0; kind < 3; ++kind) {
        auto run = [&]() {
            return input.run(2, false, kind == 0, kind == 1 ? 0.95f : -1.0f, kind == 2 ? 1.5f : 0.f);
        };
        enable(false);
        const Output before = run();
        enable(true);
        const Output after = run();
        bool same = error(before.mean, after.mean) < 2e-6 &&
                    before.grad == after.grad && before.map == after.map;
        std::printf("fallback %d: %s\n", kind, same ? "ok" : "failed");
        ok &= same;
    }
    ok &= check_fused(4, 1, SsimLossMapMode::SsimCs, false, 0.f);
    ok &= check_fused(2, 1, SsimLossMapMode::SsimCs, false, 0.f);
    ok &= check_fused(4, 4, SsimLossMapMode::SsimFull, true, 0.25f);
    ok &= check_fused(2, 2, SsimLossMapMode::SsimStr, false, 0.25f);
    ok &= check_fused(4, 1, SsimLossMapMode::SsimNone, false, 0.f);
    ok &= check_fused(4, 1, SsimLossMapMode::SsimNone, false, 0.f, false);
    if (ok && argc > 1) benchmark(width, height, iters);
    freeAllDeviceMemory();
    return ok ? 0 : 1;
}
#endif
