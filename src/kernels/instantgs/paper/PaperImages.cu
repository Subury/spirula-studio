#include "kernels/instantgs/paper/PaperImages.h"
#include "kernels/instantgs/paper/PaperBuffer.h"

#include <algorithm>
#include <chrono>

namespace spirula::paper::detail {

DeviceBytes deviceBytes(size_t bytes) {
    void* p = nullptr;
    IG_CUDA(cudaMalloc(&p, bytes));
    return DeviceBytes(static_cast<uint8_t*>(p));
}

ImageStream::ImageStream(const Input& input, std::vector<uint32_t> order, int batch)
    : in(input), rows(std::move(order)) {
    size_t largest = 0;
    for (const auto& camera : in.cameras) largest = std::max(largest, imageBytes(in, camera));
    const size_t readers = std::max(1, in.read_threads);
    try {
        host.resize(std::min(rows.size(), std::max(2 * readers, size_t(2 * batch))));
        for (auto& slot : host) {
            void* p = nullptr;
            IG_CUDA(cudaHostAlloc(&p, largest, cudaHostAllocDefault));
            slot.data.reset(static_cast<uint8_t*>(p));
        }
        slots.resize(std::min(rows.size(), size_t(batch + 4)));
        for (auto& slot : slots) {
            slot.data = deviceBytes(largest);
            IG_CUDA(cudaEventCreateWithFlags(&slot.used, cudaEventBlockingSync | cudaEventDisableTiming));
        }
        threads.emplace_back(&ImageStream::copyImages, this, igbuf::device_index());
        for (size_t i = 0; i < std::min(readers, rows.size()); ++i)
            threads.emplace_back(&ImageStream::readImages, this);
    } catch (...) {
        shutdown();
        throw;
    }
}

ImageStream::~ImageStream() { shutdown(); }

void ImageStream::shutdown() {
    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
    }
    room.notify_all();
    filled.notify_all();
    for (auto& thread : threads) thread.join();
    threads.clear();
    cudaDeviceSynchronize();
    for (auto& slot : slots)
        if (slot.used) cudaEventDestroy(slot.used);
    slots.clear();
}

void ImageStream::fail() {
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (!error) error = std::current_exception();
        stop = true;
    }
    room.notify_all();
    filled.notify_all();
}

void ImageStream::readImages() try {
    for (;;) {
        size_t i;
        {
            std::unique_lock<std::mutex> lock(mutex);
            room.wait(lock, [&] {
                return stop || claimed == rows.size() || claimed < copied + host.size();
            });
            if (stop || claimed == rows.size()) return;
            i = claimed++;
        }
        auto& slot = host[i % host.size()];
        in.read_image(rows[i], slot.data.get());
        {
            std::lock_guard<std::mutex> lock(mutex);
            slot.row = i;
        }
        filled.notify_all();
    }
} catch (...) {
    fail();
}

void ImageStream::copyImages(int device) try {
    struct Queue {
        cudaStream_t stream = nullptr;
        cudaEvent_t copied = nullptr;
        ~Queue() {
            if (copied) cudaEventDestroy(copied);
            if (stream) cudaStreamDestroy(stream);
        }
    } queue;
    IG_CUDA(cudaSetDevice(device));
    IG_CUDA(cudaStreamCreateWithFlags(&queue.stream, cudaStreamNonBlocking));
    IG_CUDA(cudaEventCreateWithFlags(&queue.copied, cudaEventBlockingSync | cudaEventDisableTiming));
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& source = host[i % host.size()];
        const auto& slot = slots[i % slots.size()];
        {
            std::unique_lock<std::mutex> lock(mutex);
            filled.wait(lock, [&] { return stop || (source.row == i && i < taken + slots.size()); });
            if (stop) return;
        }
        // The caller's last launch on this slot may still be queued.
        IG_CUDA(cudaEventSynchronize(slot.used));
        IG_CUDA(cudaMemcpyAsync(slot.data.get(), source.data.get(), imageBytes(in, in.cameras[rows[i]]),
                                cudaMemcpyHostToDevice, queue.stream));
        IG_CUDA(cudaEventRecord(queue.copied, queue.stream));
        IG_CUDA(cudaEventSynchronize(queue.copied));
        {
            std::lock_guard<std::mutex> lock(mutex);
            ++copied;
        }
        room.notify_one();
        filled.notify_all();
    }
} catch (...) {
    fail();
}

const uint8_t* ImageStream::next() {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    std::unique_lock<std::mutex> lock(mutex);
    filled.wait(lock, [&] { return stop || copied > taken; });
    if (error) std::rethrow_exception(error);
    IG_ENSURE(copied > taken, "InstantGS image stream is closed");
    wait_seconds += std::chrono::duration<double>(Clock::now() - start).count();
    return slots[taken % slots.size()].data.get();
}

void ImageStream::release() {
    IG_CUDA(cudaEventRecord(slots[taken % slots.size()].used, cudaStream_t{}));
    {
        std::lock_guard<std::mutex> lock(mutex);
        ++taken;
    }
    filled.notify_all();
}

}  // namespace spirula::paper::detail
