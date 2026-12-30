#include "kernels/optim/MultiViewBounds.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

template<class T>
DeviceVector<T> upload(PoolSlot slot, const std::vector<T>& v) {
    DeviceVector<T> data;
    data.resize(slot, v.size());
    if (!v.empty())
        CHECK_DEVICE_ERROR(cudaMemcpy(data.data_ptr(), v.data(), v.size() * sizeof(T),
                                      cudaMemcpyHostToDevice));
    return data;
}

void check(int n, int views, int density, bool bench) {
    const int blocks = (n * views + SS_PMASK_BLOCK - 1) / SS_PMASK_BLOCK;
    std::vector<uint32_t> bits(blocks * SS_PMASK_WORDS);
    std::vector<int> scan(blocks), gauss, camera, expected(n + 1);
    for (int i = 0; i < n * views; ++i) {
        if (i % views == 0) expected[i / views] = (int)gauss.size();
        if ((i * 2654435761u >> 24) >= (unsigned)density) continue;
        gauss.push_back(i / views);
        camera.push_back(i % views);
        ++scan[i / SS_PMASK_BLOCK];
        bits[i / 32] |= 1u << (i & 31);
    }
    for (int i = 1; i < blocks; ++i) scan[i] += scan[i - 1];
    expected[n] = (int)gauss.size();
    auto gids = upload(PoolSlot::ProjGaussianIds, gauss);
    auto cids = upload(PoolSlot::ProjCameraIds, camera);
    upload(PoolSlot::ProjMask, bits);
    upload(PoolSlot::ProjScan, scan);
    int* out = nullptr;
    CHECK_DEVICE_ERROR(cudaMalloc(&out, (n + 1) * sizeof(int)));
    const auto run = [&](bool fast) {
        if (fast) {
            if (!multiview_bounds(n, views, cids, gids, out))
                throw std::runtime_error("rank kernel did not run");
        } else {
            camera_id_bounds_kernel<<<(n + 256) / 256, 256>>>(gids.size(), n, gids.data_ptr(), out);
            CHECK_DEVICE_ERROR(cudaGetLastError());
        }
    };
    if (multiview_bounds(n, views, gids, cids, out))
        throw std::runtime_error("accepted an unrelated ID list");
    for (bool fast : {false, true}) {
        CHECK_DEVICE_ERROR(cudaMemset(out, 0xff, (n + 1) * sizeof(int)));
        run(fast);
        std::vector<int> result(n + 1);
        CHECK_DEVICE_ERROR(cudaMemcpy(result.data(), out, result.size() * sizeof(int), cudaMemcpyDeviceToHost));
        if (result != expected) throw std::runtime_error("incorrect camera bounds");
        if (bench) {
            for (int i = 0; i < 8; ++i) run(fast);
            CHECK_DEVICE_ERROR(cudaDeviceSynchronize());
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 100; ++i) run(fast);
            CHECK_DEVICE_ERROR(cudaDeviceSynchronize());
            const auto delta = std::chrono::steady_clock::now() - start;
            std::printf("%s: %.4f ms (%d x %d, %d visible)\n", fast ? "ranks" : "search",
                        std::chrono::duration<double, std::milli>(delta).count() / 100,
                        n, views, expected[n]);
        }
    }
    CHECK_DEVICE_ERROR(cudaFree(out));
}

}  // namespace

int main(int argc, char**) {
#ifdef _WIN32
    _putenv_s("SS_INSTANTGS_VIEWS", "1");
#else
    setenv("SS_INSTANTGS_VIEWS", "1", 1);
#endif
    for (int n : {1, 31, 127, 128, 129, 256, 1031})
        for (int views : {1, 2, 3, 4, 8, 33, 129})
            for (int density : {1, 87, 256}) check(n, views, density, false);
    std::puts("147 projection bounds cases passed");
    if (argc > 1) check(3283373, 2, 97, true);
}
