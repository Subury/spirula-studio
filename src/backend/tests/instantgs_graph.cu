#include "core/InstantGsGraph.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#define CUDA_OK(call) do { if ((call) != cudaSuccess) throw std::runtime_error(#call); } while (0)

__global__ void current_pairs(int64_t* pairs, int k) {
    *pairs = k;
}

__global__ void advance(int* param, int step, const int* weight) {
    *param += step * (*weight);
}

int main() {
    int* param;
    int* weight;
    int64_t* pairs;
    CUDA_OK(cudaMalloc(&param, sizeof(int)));
    CUDA_OK(cudaMalloc(&weight, sizeof(int)));
    CUDA_OK(cudaMalloc(&pairs, sizeof(int64_t)));
    CUDA_OK(cudaMemset(param, 0, sizeof(int)));
    setenv("SS_INSTANTGS_GRAPH_PAIRS", "10", 1);
    int expected = 0;
    for (int k = 1; k <= 36; ++k) {
        const int w = k + 3, n = k % 12;
        int64_t actual = -1;
        const bool ran = spirula::graph::submit(k, 10, [&] {
            current_pairs<<<1,1>>>(pairs, n);
            spirula::graph::guard_pairs(pairs);
            CUDA_OK(cudaMemcpy(weight, &w, sizeof(int), cudaMemcpyHostToDevice));
            advance<<<1,1>>>(param, k, weight);
        }, actual);
        if (n <= 10) expected += k * w;
        int value = -1;
        CUDA_OK(cudaMemcpy(&value, param, sizeof(int), cudaMemcpyDeviceToHost));
        if (ran != (n <= 10) || actual != n || value != expected)
            throw std::runtime_error("changed parameters or overflow guard did not replay correctly");
    }
    CUDA_OK(cudaFree(param));
    CUDA_OK(cudaFree(weight));
    CUDA_OK(cudaFree(pairs));
    std::puts("PASS 36 graph steps: new parameters, empty/at capacity/overflow, exactly-once update");
}
