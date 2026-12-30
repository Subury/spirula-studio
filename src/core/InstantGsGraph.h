#pragma once

#include <cstdint>
#include <functional>

namespace spirula::graph {

// Return true only when this step committed its optimizer update.
bool submit(int step, int64_t peak, const std::function<void()>& train,
            int64_t& actual);
int32_t capacity();
[[noreturn]] void unsupported(const char* reason);
void guard_pairs(const int64_t* total);

using Issue = void (*)(void*, const float*);
void stage(void* reader, const float* src, int size, Issue issue);

// Readout ring rotation must not happen when the GPU rejects a step.
template <class Reader>
void issue(Reader& reader, const float* src) {
    if (capacity()) {
        stage(&reader, src, reader.n_elems(), [](void* p, const float* data) {
            static_cast<Reader*>(p)->issue(data);
        });
    } else {
        reader.issue(src);
    }
}

}  // namespace spirula::graph
