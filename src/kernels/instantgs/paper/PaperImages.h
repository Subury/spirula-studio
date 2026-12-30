// Training images for InstantGS, read on worker threads in the order they are drawn.
#pragma once
#include "kernels/instantgs/paper/PaperApi.h"

#include <cuda_runtime_api.h>

#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace spirula::paper::detail {

struct FreeDevice { void operator()(uint8_t* p) const { cudaFree(p); } };
struct FreePinned { void operator()(uint8_t* p) const { cudaFreeHost(p); } };
using DeviceBytes = std::unique_ptr<uint8_t, FreeDevice>;
using PinnedBytes = std::unique_ptr<uint8_t, FreePinned>;

DeviceBytes deviceBytes(size_t bytes);

inline size_t pixelCount(const Camera& camera) { return size_t(camera.width) * camera.height; }
// The three colors, then the mask where there is one.
inline size_t imageBytes(const Input& in, const Camera& camera) { return pixelCount(camera) * (3 + in.masked); }

// Readers fill pinned rows, one thread copies them ahead of the caller, and
// the caller consumes them from its own stream.
class ImageStream {
public:
    // `rows` index in.cameras, in the order next() returns them. `in` outlives this.
    ImageStream(const Input& in, std::vector<uint32_t> rows, int batch);
    ~ImageStream();
    ImageStream(const ImageStream&) = delete;
    ImageStream& operator=(const ImageStream&) = delete;

    // Interleaved RGB, then any mask, on the device. Launch what reads it, then release().
    const uint8_t* next();
    void release();
    double waited() const { return wait_seconds; }

private:
    static constexpr size_t kEmpty = size_t(-1);
    struct HostSlot { PinnedBytes data; size_t row = kEmpty; };
    struct DeviceSlot { DeviceBytes data; cudaEvent_t used = nullptr; };

    void readImages();
    void copyImages(int device);
    void fail();
    void shutdown();

    const Input& in;
    const std::vector<uint32_t> rows;
    std::vector<HostSlot> host;
    std::vector<DeviceSlot> slots;
    std::mutex mutex;
    std::condition_variable room, filled;
    size_t claimed = 0, copied = 0, taken = 0;
    bool stop = false;
    std::exception_ptr error;
    double wait_seconds = 0;
    std::vector<std::thread> threads;
};

}  // namespace spirula::paper::detail
