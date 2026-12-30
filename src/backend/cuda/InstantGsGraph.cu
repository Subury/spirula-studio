// The stream is private to capture. Execution always goes back onto stream 0,
// ordered after data setup and before the next step's camera upload.
#include "core/InstantGsGraph.h"
#include "core/Env.h"
#include "core/Tensor.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace spirula::graph {

struct Unsupported { const char* reason; };
[[noreturn]] void unsupported(const char* reason) { throw Unsupported{reason}; }

#ifndef SS_GRAPH_WRAP
bool submit(int, int64_t, const std::function<void()>&, int64_t&) {
    static thread_local bool warned = false;
    if (!warned)
        std::fprintf(stderr, "[instantgs] graph fallback: requires Linux, NVIDIA CUDA 13 and linker wrapping\n");
    warned = true;
    return false;
}
int32_t capacity() { return 0; }
void guard_pairs(const int64_t*) { unsupported("no CUDA graph support"); }
void stage(void*, const float*, int, Issue) { unsupported("no CUDA graph support"); }
#else

namespace {

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}

struct Pending {
    void* reader;
    const float* device;
    Issue issue;
};

struct State {
    cudaStream_t stream = nullptr;
    cudaGraphExec_t exec = nullptr;
    float* metrics = nullptr;
    int device = -1, commits = 0, updates = 0, overflows = 0, last = -1;
    uint64_t generation = 0;
    int64_t checked_limit = 0;
    bool disabled = false;
    ~State() {
        if (exec) cudaGraphExecDestroy(exec);
        if (stream) cudaStreamDestroy(stream);
        if (metrics) cudaFree(metrics);
    }
    void init() {
        int current;
        check(cudaGetDevice(&current), "graph device");
        if (device != -1 && current != device) unsupported("device changed");
        device = current;
        if (!stream)
            check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "graph stream");
        if (!metrics) check(cudaMalloc(&metrics, 4096), "graph metric staging");
    }
};

struct Capture;
thread_local Capture* active = nullptr;

struct Capture {
    State& state;
    int32_t limit;
    cudaGraph_t root = nullptr;
    cudaGraphConditionalHandle fits = 0;
    const int64_t* total = nullptr;
    std::array<Pending, 16> pending{};
    int readers = 0;
    int used = 0;
    bool capturing = false;
    bool retired = false;
    Capture(State& s, int32_t n) : state(s), limit(n) {}
    ~Capture() {
        active = nullptr;
        if (capturing) {
            cudaGraph_t ignored = nullptr;
            cudaStreamEndCapture(state.stream, &ignored);
        }
        if (root) cudaGraphDestroy(root);
    }
    void begin(cudaGraph_t graph) {
        check(cudaStreamBeginCaptureToGraph(state.stream, graph, nullptr, nullptr, 0,
                                            cudaStreamCaptureModeRelaxed), "begin step capture");
        capturing = true;
        active = this;
    }
    void end() {
        active = nullptr;
        cudaGraph_t ignored = nullptr;
        capturing = false;
        check(cudaStreamEndCapture(state.stream, &ignored), "end step capture");
    }
    void launch() {
        // The camera, learning rates, step, grid sizes and pool addresses can
        // all change. Update every node before using an executable again.
        if (state.exec) {
            cudaGraphExecUpdateResultInfo info{};
            cudaError_t e = cudaGraphExecUpdate(state.exec, root, &info);
            if (e == cudaErrorGraphExecUpdateFailure) {
                cudaGetLastError();
                check(cudaGraphExecDestroy(state.exec), "retire old step graph");
                state.exec = nullptr;
            } else {
                check(e, "update step graph");
                ++state.updates;
            }
        }
        if (!state.exec)
            check(cudaGraphInstantiate(&state.exec, root, 0), "instantiate step graph");
        check(cudaGraphLaunch(state.exec, nullptr), "launch step graph");
    }
};

// Pre-guard work only touches projection scratch. The IF body starts before
// scatter and includes every write to trainable state.
__global__ void check_pairs(cudaGraphConditionalHandle fits, const int64_t* count, int limit) {
    const int64_t total = *count;
    cudaGraphSetConditional(fits, total >= 0 && total <= limit);
}

// Ordinary steps upload only small arrays of indices and loss weights after
// camera setup. Snapshot their values before stack storage goes out of scope.
struct SmallUpload { unsigned char bytes[128]; };
__global__ void upload_bytes(unsigned char* dst, SmallUpload value, int size) {
    if (threadIdx.x < size) dst[threadIdx.x] = value.bytes[threadIdx.x];
}

}  // namespace

int32_t capacity() { return active ? active->limit : 0; }

void guard_pairs(const int64_t* total) {
    if (!active || active->total) unsupported("expected one intersection list");
    Capture& c = *active;
    c.total = total;
    check_pairs<<<1, 1, 0, c.state.stream>>>(c.fits, total, c.limit);
    check(cudaGetLastError(), "graph pair check");
    cudaStreamCaptureStatus status;
    const cudaGraphNode_t* deps = nullptr;
    size_t n = 0;
    check(cudaStreamGetCaptureInfo(c.state.stream, &status, nullptr, nullptr, &deps, nullptr, &n),
          "step graph dependencies");
    if (status != cudaStreamCaptureStatusActive || n != 1) unsupported("unexpected graph branch");
    const cudaGraphNode_t last = deps[0];
    c.end();
    cudaGraphNodeParams p{};
    p.type = cudaGraphNodeTypeConditional;
    p.conditional.handle = c.fits;
    p.conditional.type = cudaGraphCondTypeIf;
    p.conditional.size = 1;
    cudaGraphNode_t gate;
    check(cudaGraphAddNode(&gate, c.root, &last, nullptr, 1, &p), "graph pair guard");
    c.begin(p.conditional.phGraph_out[0]);
}

void stage(void* reader, const float* src, int size, Issue issue) {
    Capture& c = *active;
    if (size < 1 || size > 1024 - c.used || c.readers >= (int)c.pending.size())
        unsupported("metric staging limit");
    float* saved = c.state.metrics + c.used;
    check(cudaMemcpyAsync(saved, src, size * sizeof(float), cudaMemcpyDeviceToDevice,
                          c.state.stream), "stage graph metrics");
    c.pending[c.readers++] = {reader, saved, issue};
    c.used += size;
}

bool submit(int step, int64_t peak, const std::function<void()>& train, int64_t& actual) {
    static thread_local State state;
    if (step <= state.last || state.generation != async_readout_generation()) {
        if (state.exec) check(cudaGraphExecDestroy(state.exec), "release previous step graph");
        state.exec = nullptr;
        state.generation = async_readout_generation();
        state.checked_limit = 0;
        state.disabled = false;
        state.commits = state.updates = state.overflows = 0;
    }
    state.last = step;
    if (state.disabled || peak <= 0) return false;
    int64_t limit = (peak + peak / 8 + 65535) & ~int64_t(65535);
    if (const char* val = env("INSTANTGS_GRAPH_PAIRS")) {
        char* end = nullptr;
        limit = std::strtoll(val, &end, 10);
        if (*end || limit < 1 || limit > INT32_MAX)
            throw std::invalid_argument("invalid SS_INSTANTGS_GRAPH_PAIRS");
    }
    if (limit > INT32_MAX) return false;
    const bool trace = env_on("INSTANTGS_TRACE");
    try {
        state.init();
        if (limit > state.checked_limit) {
            // Budget double-buffered keys, output rows and sort scratch before
            // the pool releases its previous arena to grow for the graph.
            size_t free_bytes = 0, total_bytes = 0;
            check(cudaMemGetInfo(&free_bytes, &total_bytes), "graph memory budget");
            if (uint64_t(limit) * 28 + (256ull << 20) > free_bytes)
                unsupported("insufficient free memory for fixed sorting capacity");
            state.checked_limit = limit;
        }
        Capture c(state, (int32_t)limit);
        check(cudaGraphCreate(&c.root, 0), "create step graph");
        check(cudaGraphConditionalHandleCreate(&c.fits, c.root), "create graph guard");
        c.begin(c.root);
        train();
        c.end();
        if (!c.total) unsupported("missing GPU intersection count");
        // A scratch arena may have moved after earlier nodes captured it.
        if (c.retired) {
            if (trace) std::fprintf(stderr, "[instantgs] graph pool growth, eager step=%d\n", step);
            return false;
        }
        c.launch();
        // This is the only host decision. No wait between projection, binning,
        // rendering, backward and Adam. Failed launches must never be retried.
        check(cudaMemcpy(&actual, c.total, sizeof(actual), cudaMemcpyDeviceToHost),
              "read completed graph count");
        if (actual < 0) throw std::runtime_error("negative graph intersection count");
        if (actual > limit) {
            ++state.overflows;
            if (trace && state.overflows <= 3)
                std::fprintf(stderr, "[instantgs] graph overflow step=%d count=%lld limit=%lld\n",
                             step, (long long)actual, (long long)limit);
            return false;
        }
        for (int i = 0; i < c.readers; ++i) {
            const auto& p = c.pending[i];
            p.issue(p.reader, p.device);
        }
        ++state.commits;
        if (trace && (state.commits <= 4 || state.commits % 100 == 0))
            std::fprintf(stderr, "[instantgs] graph launch step=%d commits=%d updates=%d "
                         "overflows=%d count=%lld capacity=%lld\n", step, state.commits,
                         state.updates, state.overflows, (long long)actual, (long long)limit);
        return true;
    } catch (const Unsupported& why) {
        std::fprintf(stderr, "[instantgs] graph fallback at step=%d: %s\n", step, why.reason);
        state.disabled = true;
        return false;
    }
}

// The CUDA 13 NVIDIA compiler uses __cudaLaunchKernel even for launches
// emitted from CUB. Wrapping is Linux-only and scoped to the training thread.
extern "C" cudaError_t __real___cudaLaunchKernel(cudaKernel_t, dim3, dim3, void**, size_t, cudaStream_t);
extern "C" cudaError_t __real_cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind);
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __real_cudaMemset(void*, int, size_t);
extern "C" cudaError_t __real_cudaMemsetAsync(void*, int, size_t, cudaStream_t);
extern "C" cudaError_t __real_cudaFree(void*);

static cudaStream_t selected(cudaStream_t stream) {
    if (!active) return stream;
    if (stream && stream != active->state.stream) unsupported("non-default training stream");
    return active->state.stream;
}

extern "C" cudaError_t __wrap___cudaLaunchKernel(cudaKernel_t k, dim3 grid, dim3 block,
                                                 void** args, size_t bytes, cudaStream_t stream) {
    return __real___cudaLaunchKernel(k, grid, block, args, bytes, selected(stream));
}

extern "C" cudaError_t __wrap_cudaFree(void* ptr) {
    if (active && ptr) active->retired = true;
    return __real_cudaFree(ptr);
}

extern "C" cudaError_t __wrap_cudaMemsetAsync(void* ptr, int v, size_t n, cudaStream_t stream) {
    return __real_cudaMemsetAsync(ptr, v, n, selected(stream));
}

extern "C" cudaError_t __wrap_cudaMemset(void* ptr, int v, size_t n) {
    if (!active) return __real_cudaMemset(ptr, v, n);
    return __real_cudaMemsetAsync(ptr, v, n, selected(nullptr));
}

static cudaError_t captured_copy(void* dst, const void* src, size_t n,
                                 cudaMemcpyKind kind, cudaStream_t stream) {
    if (!n) return cudaSuccess;
    if (kind == cudaMemcpyDefault) {
        cudaPointerAttributes from{}, to{};
        check(cudaPointerGetAttributes(&from, src), "capture source");
        check(cudaPointerGetAttributes(&to, dst), "capture destination");
        if (to.type != cudaMemoryTypeDevice) unsupported("host destination in graph");
        kind = from.type == cudaMemoryTypeDevice ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    }
    if (kind == cudaMemcpyDeviceToDevice)
        return __real_cudaMemcpyAsync(dst, src, n, kind, stream);
    if (kind != cudaMemcpyHostToDevice || n > sizeof(SmallUpload))
        unsupported("host transfer inside graph");
    SmallUpload data{};
    std::memcpy(data.bytes, src, n);
    upload_bytes<<<1, 128, 0, stream>>>(static_cast<unsigned char*>(dst), data, (int)n);
    return cudaGetLastError();
}

extern "C" cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind kind) {
    if (!active) return __real_cudaMemcpy(dst, src, n, kind);
    return captured_copy(dst, src, n, kind, selected(nullptr));
}

extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, size_t n,
                                              cudaMemcpyKind kind, cudaStream_t stream) {
    if (!active) return __real_cudaMemcpyAsync(dst, src, n, kind, stream);
    return captured_copy(dst, src, n, kind, selected(stream));
}

#endif
}  // namespace spirula::graph
