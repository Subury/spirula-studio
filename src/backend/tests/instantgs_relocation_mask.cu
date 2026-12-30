// CUDA-only check for the post-quantile mask. Build with nvcc -std=c++17 -Isrc.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "kernels/densify/RelocationMask.cuh"

#define CHECK(call) do { \
    const cudaError_t err = (call); \
    if (err != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(err)); return 1; } \
} while (0)

int main() {
    constexpr int n = 1031;
    struct Buffers {
        bool live[n];
        float costs[n], cut;
        int32_t counts[2], ids[n + 1];
    };
    Buffers* device = nullptr;
    CHECK(cudaMalloc(&device, sizeof(Buffers)));
    for (int stride : {0, 1, 13}) {
        for (float cut : {0.0f, -1.0f, 3.0f, 9.0f, INFINITY, NAN}) {
            Buffers b{};
            b.cut = cut;
            b.ids[n] = -1;
            std::vector<int32_t> expected;
            for (int i = 0; i < n; ++i) {
                b.live[i] = stride == 0 || i % stride != 0;
                b.counts[0] += !b.live[i];
                b.costs[i] = i % 7 == 0 ? INFINITY : (i % 5 == 0 ? NAN : float(i % 8));
                if (!b.live[i] || (cut > 0 && std::isfinite(cut) && b.costs[i] < cut))
                    expected.push_back(i);
            }
            const int32_t dead = b.counts[0];
            CHECK(cudaMemcpy(device, &b, sizeof(b), cudaMemcpyHostToDevice));
            refine_relocation_mask_kernel<<<(n + 255) / 256, 256>>>(
                n, device->costs, &device->cut, device->live, device->counts + 1, device->ids);
            CHECK(cudaGetLastError());
            CHECK(cudaMemcpy(&b, device, sizeof(b), cudaMemcpyDeviceToHost));
            if (b.counts[0] != dead || b.counts[1] != int32_t(expected.size()) || b.ids[n] != -1)
                return 2;
            std::sort(b.ids, b.ids + b.counts[1]);
            if (!std::equal(expected.begin(), expected.end(), b.ids)) return 3;
            for (int i = 0; i < n; ++i)
                if (b.live[i] == std::binary_search(expected.begin(), expected.end(), i)) return 4;
        }
    }
    CHECK(cudaFree(device));
    std::puts("InstantGS relocation mask: 18 cases passed");
    return 0;
}
