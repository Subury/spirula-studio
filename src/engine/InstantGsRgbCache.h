#pragma once

#ifndef SS_BACKEND_VULKAN

#include "core/InstantGs.h"
#include "core/Tensor.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace spirula::instantgs_rgb {

// The engine is process-global. Only the managed training call that owns this
// exact host view may use its row IDs. Consume the binding on upload, so a
// later preview, validation fetch or direct engine call cannot use them.
struct Binding {
    const BufferView<4>& src;
    const std::vector<int32_t>& ids;
    int divisor;
    static inline thread_local const Binding* current = nullptr;

    Binding(bool active, const BufferView<4>& view,
            const std::vector<int32_t>& indices, int scale)
        : src(view), ids(indices), divisor(scale) {
        current = active ? this : nullptr;
    }
    ~Binding() { current = nullptr; }
    Binding(const Binding&) = delete;
    Binding& operator=(const Binding&) = delete;
};

// Never checkpoint these bytes. Dynamic pool slots participate in VRAM
// accounting and are also freed by engine_reset, even after an exception.
class Cache {
    static constexpr size_t MiB = 1u << 20;
    static constexpr const char* prefix = "eng.instantgs.rgb.";
    size_t budget = 0, image_count = 0, train_count = 0;
    bool trace = false;
    uint64_t generation = 0;
    int divisor = 0;
    int64_t width = 0, height = 0;
    size_t stride = 0, limit = 0, filled = 0, allocated = 0;
    uint8_t* next = nullptr;
    std::vector<uint8_t*> rows;
    size_t hits = 0, misses = 0, batches = 0, pool_limit = 0;

    void report(const char* reason) const {
        if (trace)
            std::fprintf(stderr,
                "[instantgs] RGB cache %s %lldx%lld resident=%zu/%zu MiB=%.1f "
                "hits=%zu misses=%zu saved_H2D_MiB=%.1f\n",
                reason, (long long)width, (long long)height, filled, train_count,
                double(allocated * stride) / MiB, hits, misses, double(hits) * stride / MiB);
    }

    void clear_stage() {
        if (hits || misses) report("summary");
        if (allocated) DevicePool::global().free_dynamic_prefix(prefix);
        rows.clear();
        next = nullptr;
        limit = allocated = filled = hits = misses = batches = pool_limit = 0;
        divisor = 0;
    }

    // Grow in slabs as new training views arrive, leaving room for the
    // optimizer and raster workspace. Never allocate or synchronize on a hit.
    bool grow() {
        const auto m = backend::memory_usage();
        const size_t reserve = std::max<size_t>(2048 * MiB, m.total_bytes / 6);
        const size_t available = m.has_total && m.has_used && m.total_bytes > m.used_bytes
            ? m.total_bytes - m.used_bytes : 0;
        const size_t count = std::min({limit - allocated, std::max<size_t>(1, 128 * MiB / stride),
                                       available > reserve ? (available - reserve) / stride : 0});
        if (!count) {
            report("VRAM limit");
            return false;
        }
        // If later densification eats into half this safety margin, drop
        // the cache. Checking the pool counter needs no driver call.
        pool_limit = DevicePool::global().totalAllocBytes() + available - reserve / 2;
        try {
            next = static_cast<uint8_t*>(DevicePool::global().acquire_dynamic(
                VramCategory::Other, prefix + std::to_string(allocated), count * stride));
        } catch (const std::runtime_error& e) {
            // The pool consumes the allocation error. Do not hide other GPU failures.
            if (!std::strstr(e.what(), "out of memory")) throw;
            report("allocation failed");
            return false;
        }
        allocated += count;
        return true;
    }

public:
    void reset() {
        clear_stage();
        *this = Cache{};
    }

    void configure(size_t images, size_t training) {
        image_count = images;
        train_count = training;
        trace = env_on("INSTANTGS_TRACE");
        generation = async_readout_generation();
        const char* value = env("INSTANTGS_CACHE_MB");
        if (!value || !*value) return;
        const char* end = value + std::strlen(value);
        size_t mb = 0;
        const auto parsed = std::from_chars(value, end, mb);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !mb || mb > SIZE_MAX / MiB) return;
        budget = mb * MiB;
    }

    bool enabled() {
        if (!train_count || generation != async_readout_generation()) return false;
        if (!budget && instantgs_options.cache_mb > 0)
            budget = size_t(instantgs_options.cache_mb) * MiB;
        return budget != 0;
    }

    bool upload(const BufferView<4>& src, void* dst) {
        const Binding* b = Binding::current;
        if (!b || src.data != b->src.data || src.shape != b->src.shape) return false;
        Binding::current = nullptr;
        if (!enabled() || src.elem_size != 1 || src.shape[3] != 3 ||
            src.shape[0] != (int64_t)b->ids.size() || b->ids.empty() ||
            src.shape[1] <= 0 || src.shape[2] <= 0 || b->divisor < 1) return false;
        for (int32_t id : b->ids)
            if ((size_t)id >= image_count) return false;

        // A prefetched coarse step may finish late. Do not evict the finer stage.
        if (divisor && b->divisor > divisor) return false;
        if (divisor != b->divisor) {
            clear_stage();
            divisor = b->divisor;
            height = src.shape[1];
            width = src.shape[2];
            stride = src.bytes() / b->ids.size();
            limit = std::min(train_count, budget / stride);
            if (limit) rows.assign(image_count, nullptr);
            report("start");
        }
        if (!limit || height != src.shape[1] || width != src.shape[2]) return false;
        if (++batches % 64 == 0 && allocated &&
            DevicePool::global().totalAllocBytes() > pool_limit) {
            report("VRAM pressure, disabling");
            reset();
            return false;
        }

        // Keep the single host transfer for all-miss batches, including
        // the first epoch. Mixed batches copy only their missing rows.
        const bool cold = std::none_of(b->ids.begin(), b->ids.end(),
                                       [&](int32_t id) { return rows[id] != nullptr; });
        if (cold) {
            if (filled == limit) {
                misses += b->ids.size();
                return false;
            }
            backend::memcpy_sync(dst, src.data, src.bytes(), backend::MemcpyKind::HostToDevice);
        }

        // Keep a fixed subset when the budget is smaller than an epoch.
        // LRU would evict useful images throughout each shuffled pass.
        for (size_t j = 0; j < b->ids.size(); ++j) {
            auto* out = static_cast<uint8_t*>(dst) + j * stride;
            auto*& row = rows[b->ids[j]];
            if (row) {
                if (cold) { ++misses; continue; }  // repeated ID in this batch
                backend::memcpy_async(out, row, stride, backend::MemcpyKind::DeviceToDevice);
                if (++hits == 1) report("first hit");
                continue;
            }
            ++misses;
            if (!cold) {
                // Host storage is recyclable. Populate the cache only from
                // the persistent GtRgb buffer on the training stream.
                const auto* in = static_cast<const uint8_t*>(src.data) + j * stride;
                backend::memcpy_sync(out, in, stride, backend::MemcpyKind::HostToDevice);
            }
            if (filled == limit) continue;
            if (filled == allocated && !grow()) {
                limit = filled;
                continue;
            }
            row = next;
            next += stride;
            ++filled;
            backend::memcpy_async(row, out, stride, backend::MemcpyKind::DeviceToDevice);
        }
        return true;
    }
};

inline Cache cache;

}  // namespace spirula::instantgs_rgb

#endif
