// CUDA tile-sort parity against stable CPU lists. Pass --bench for GPU-resident timing.
#include <cstdio>

#ifdef SS_BACKEND_VULKAN
int main() {
    std::puts("instantgs_tile: skipped (CUDA-only packed keys)");
    return 0;
}
#else

#include <cuda_runtime.h>
#include "kernels/tile/IntersectTile.cuh"
#include "shaders/aabb16.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Ids = std::vector<int32_t>;

void set_option(const char* key, const char* value) {
#ifdef _WIN32
    const int err = _putenv_s(key, value);
#else
    const int err = setenv(key, value, 1);
#endif
    if (err) throw std::runtime_error(key);
}

void set_sort(bool enabled) {
    set_option("SS_INSTANTGS_SORT", enabled ? "1" : "0");
    if (spirula::env_on("INSTANTGS_SORT") != enabled)
        throw std::runtime_error("Cannot set SS_INSTANTGS_SORT");
}

void check_cuda(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template<class T>
auto upload(const std::vector<T>& host) {
    const size_t bytes = host.size() * sizeof(T);
    std::unique_ptr<T, decltype(&backend::device_free)> device(
        bytes ? static_cast<T*>(backend::device_malloc_checked(bytes)) : nullptr,
        &backend::device_free);
    if (bytes) check_cuda(cudaMemcpy(device.get(), host.data(), bytes, cudaMemcpyHostToDevice));
    return device;
}

void compare(const char* name, const int32_t* p, int64_t count, const Ids& expected) {
    if (count != (int64_t)expected.size())
        throw std::runtime_error(std::string(name) + " size " + std::to_string(count) +
                                 ", expected " + std::to_string(expected.size()));
    if (!count) return;
    Ids actual((size_t)count);
    check_cuda(cudaMemcpy(actual.data(), p, actual.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < actual.size(); ++i)
        if (actual[i] != expected[i])
            throw std::runtime_error(std::string(name) + "[" + std::to_string(i) + "] = " +
                                     std::to_string(actual[i]) + ", expected " +
                                     std::to_string(expected[i]));
}

// Integer pixel bounds stay away from the intersector's half-pixel thresholds.
struct Row {
    int view, x0, y0, x1, y1;
    float depth;
};

uint32_t axis(int lo, int hi, int extent) {
    const auto a = (uint32_t)std::floor(lo * 65535.0 / extent);
    const auto b = (uint32_t)std::ceil(hi * 65535.0 / extent);
    return SS_AABB16_PACK(a, b);
}

struct Grid {
    int w, h, views, macro;
    bool packed = true;
    bool by_tile_only = false;
    int tw() const { return (w - 1) / bin_tile_x(macro) + 1; }
    int th() const { return (h - 1) / bin_tile_y(macro) + 1; }
};

struct Lists {
    Ids offsets, flat;
};

Lists reference(Grid g, const std::vector<Row>& rows, const Ids& live, int dropped) {
    const int tx = bin_tile_x(g.macro), ty = bin_tile_y(g.macro);
    std::vector<Ids> bins(g.views * g.th() * g.tw());
    std::vector<uint32_t> depth(rows.size());
    for (int i = 0; i < (int)rows.size(); ++i) {
        const Row& r = rows[i];
        if (r.x0 >= r.x1 || r.y0 >= r.y1) continue;
        const float z = std::fabs(r.depth);
        std::memcpy(&depth[i], &z, sizeof(z));
        depth[i] >>= dropped;
        for (int y = r.y0 / ty; y <= r.y1 / ty; ++y)
            for (int x = r.x0 / tx; x <= r.x1 / tx; ++x) {
                const int tile = (r.view * g.th() + y) * g.tw() + x;
                if (live.empty() || live[tile]) bins[tile].push_back(i);
            }
    }
    Lists result;
    for (auto& ids : bins) {
        result.offsets.push_back((int32_t)result.flat.size());
        if (!g.by_tile_only)
            std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return depth[a] < depth[b]; });
        result.flat.insert(result.flat.end(), ids.begin(), ids.end());
    }
    return result;
}

void run(const char* name, Grid g, const std::vector<Row>& rows, const Ids& live = {},
         int dropped = 0, bool bench = false) {
    std::vector<uint2> boxes;
    std::vector<float> depths;
    Ids cameras;
    for (const auto& r : rows) {
        boxes.push_back({axis(r.x0, r.x1, g.w), axis(r.y0, r.y1, g.h)});
        depths.push_back(r.depth);
        cameras.push_back(r.view);
    }
    auto d_boxes = upload(boxes);
    auto d_depths = upload(depths);
    auto d_cameras = upload(cameras);
    auto d_live = upload(live);
    auto d_intr = upload(std::vector<float4>(g.views, float4{500, 500, g.w * .5f, g.h * .5f}));
    const int64_t count = (int64_t)rows.size();
    const int64_t dim0 = g.packed ? count : g.views;
    const int64_t dim1 = g.packed ? 1 : count / g.views;
    DeviceVector<int32_t> image_ids(d_cameras.get(), count);
    ProjEllipseView ellipse;
    ellipse.training_3dgs = true;
    ellipse.by_tile_only = g.by_tile_only;
    auto launch = [&] {
        int macro = g.macro;
        auto out = do_intersect_tile_generic(
            {d_boxes.get(), dim0, dim1}, {d_depths.get(), dim0, dim1},
            ellipse, FootprintView{}, g.views, {d_intr.get(), g.views},
            g.w, g.h, g.packed ? &image_ids : nullptr, d_live.get(), macro);
        if (macro != g.macro) throw std::runtime_error("Unexpected bin coarsening");
        return out;
    };
    const Lists ref = reference(g, rows, live, 0);
    const Lists quant = dropped ? reference(g, rows, live, dropped) : Lists{};
    if (dropped && ref.flat == quant.flat)
        throw std::runtime_error("Fixture failed to distinguish sort modes");

    // Check each result before the next launch reuses the pool's output buffers.
    for (bool enabled : {false, true, false, true}) {
        set_sort(enabled);
        try {
            auto [keys, flat, offsets] = launch();
            check_cuda(cudaDeviceSynchronize());
            if (offsets.size<0>() != g.views || offsets.size<1>() != g.th() ||
                offsets.size<2>() != g.tw()) throw std::runtime_error("Wrong offsets shape");
            compare("offsets", offsets.data_ptr(), offsets.numel(), ref.offsets);
            compare("flatten_ids", flat.data_ptr(), flat.size(),
                    enabled && dropped ? quant.flat : ref.flat);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string(name) + " SS_INSTANTGS_SORT=" +
                                     (enabled ? "1: " : "0: ") + e.what());
        }
    }
    std::printf("PASS %-20s %zu tiles, %zu pairs\n", name, ref.offsets.size(), ref.flat.size());
    if (!bench) return;
    for (bool enabled : {false, true}) {
        set_sort(enabled);
        for (int i = 0; i < 5; ++i) launch();
        check_cuda(cudaDeviceSynchronize());
        const auto start = std::chrono::steady_clock::now();
        constexpr int iters = 40;
        for (int i = 0; i < iters; ++i) launch();
        check_cuda(cudaDeviceSynchronize());
        const auto elapsed = std::chrono::steady_clock::now() - start;
        std::printf("SS_INSTANTGS_SORT=%d  %.3f ms/intersect  (%d calls)\n", (int)enabled,
                    std::chrono::duration<double, std::milli>(elapsed).count() / iters, iters);
    }
}

void check_buckets() {
    // 65,537 indices and 66,306 tiles each need 17 bits, leaving 30 for depth.
    const Grid g{257 * 8, 129 * 8, 2, 0};
    std::vector<Row> rows(65537);
    constexpr float ulp = 0x1p-23f;
    const int delta[] = {8, 4, 0, 8, 4, 0};
    for (int i = 0; i < 6; ++i)
        rows[i] = {1, 2049, 1025, 2055, 1031, (i & 1 ? -1.f : 1.f) * (1.f + delta[i] * ulp)};
    rows[6] = {0, 1, 1, 6, 6, 16.f};  // Tile ids on both sides of key bit 63.
    rows.back() = {1, 2049, 1025, 2055, 1031, 1.f + 4 * ulp};
    run("adjacent buckets", g, rows);
    // A reversed pair inside one bucket proves that the switch is re-read.
    rows[2].depth = 1.f + 3 * ulp;
    rows[5].depth = -(1.f + ulp);
    run("same bucket", g, rows, {}, 2);
}

void check_compact() {
    const float radius = 18.5f, q = 2.f * std::log(1.f / ALPHA_THRESHOLD) / (radius * radius);
    const uint32_t side = axis(13, 51, 64);
    auto boxes = upload(std::vector<uint2>(2, uint2{side, side}));
    auto z = upload(std::vector<float>{1.f, 1.f});
    auto intr = upload(std::vector<float4>(2, float4{50, 50, 32, 32}));
    auto screen = upload(std::vector<float>{32,32,q,0,q,1, 32,32,q,0,q,1});
    ProjEllipseView ellipse{screen.get(), 6, 0, 2, 5};
    for (bool train : {false, true}) {
        ellipse.training_3dgs = train;
        const float r = train ? radius * .5f : radius;
        Ids offsets, flat;
        for (int v = 0; v < 2; ++v) for (int y = 0; y < 8; ++y) for (int x = 0; x < 8; ++x) {
            offsets.push_back((int)flat.size());
            int dx = std::max({0, x * 8 - 32, 32 - x * 8 - 8});
            int dy = std::max({0, y * 8 - 32, 32 - y * 8 - 8});
            if (dx*dx + dy*dy < r*r) flat.push_back(v);
        }
        int macro = 0;
        auto [keys, ids, starts] = do_intersect_tile_generic(
            {boxes.get(), 2, 1}, {z.get(), 2, 1}, ellipse, FootprintView{}, 2,
            {intr.get(), 2}, 64, 64, nullptr, nullptr, macro);
        compare("ellipse", ids.data_ptr(), ids.size(), flat);
        compare("ellipse offsets", starts.data_ptr(), starts.numel(), offsets);
        std::printf("PASS %s, %zu pairs\n", train ? "compact training" : "uncut evaluation", flat.size());
    }
}

void benchmark() {
    const Grid g{1536, 864, 2, 1};
    std::mt19937 rng(81283);
    std::vector<Row> rows(250000);
    for (auto& row : rows) {
        const int x = (int)(rng() % (g.w - 1)), y = (int)(rng() % (g.h - 1));
        const int span = 2 + (int)(rng() % 49);
        row = {(int)(rng() & 1u), x, y, std::min(g.w - 1, x + span),
               std::min(g.h - 1, y + span), 1.f + (rng() % 1024) * .25f};
    }
    run("benchmark", g, rows, {}, 0, true);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Grid g{53, 37, 2, 1};
        const std::vector<Row> rows{
            {1, 15, 15, 17, 18, -4}, {0, 1, 1, 47, 34, 8},
            {1, 13, 13, 19, 19, 2}, {0, 1, 1, 4, 4, -1},
            {1, 15, 15, 17, 18, -2}, {0, 2, 2, 17, 18, 1},
            {0, 0, 0, 0, 0, 1}, {1, 48, 32, 52, 36, 3},
        };
        run("empty input", g, {});
        run("zero index bits", {8, 8, 1, 0}, {{0, 1, 1, 7, 7, 1}});
        run("two views", g, rows);
        run("all culled", g, std::vector<Row>(19));
        run("one tile", {8, 8, 1, 0}, {{0, 0, 0, 7, 7, 4}, {0, 1, 1, 5, 6, -1}});
        run("tile order only", {53, 37, 2, 1, true, true}, rows);
        Ids live(g.views * g.tw() * g.th(), 1);
        live[0] = live[2] = live.back() = 0;
        run("masked", g, rows, live);
        run("all masked", g, rows, Ids(live.size(), 0));
        auto dense = rows;
        std::stable_sort(dense.begin(), dense.end(), [](Row a, Row b) { return a.view < b.view; });
        run("dense", {53, 37, 2, 1, false}, dense);
        check_buckets();
        set_option("SS_INSTANTGS_COMPACT", "0.25");
        check_compact();
        run("new tile shape", {53, 37, 2, 0}, rows);
        run("original shape", g, rows);
        if (argc == 2 && std::string(argv[1]) == "--bench") benchmark();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL instantgs_tile: %s\n", e.what());
        return 1;
    }
}

#endif
