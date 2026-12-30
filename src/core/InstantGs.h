#pragma once

#include "core/Env.h"

namespace spirula {

// A managed step dispatches on its caller's thread. Never carry the training
// profile over to evaluation, the viewer or another run on the same thread.
struct InstantGsOptions {
    bool enabled = false;
    float compact = 1.0f;
    bool graph = false;
    int cache_mb = 0;
};

inline thread_local InstantGsOptions instantgs_options;

class InstantGsStep {
    InstantGsOptions previous;
public:
    InstantGsStep(bool enabled, float compact, bool graph, int cache_mb)
        : previous(instantgs_options) {
        instantgs_options = {enabled, enabled ? compact : 1.0f, graph, cache_mb};
    }
    ~InstantGsStep() { instantgs_options = previous; }
    InstantGsStep(const InstantGsStep&) = delete;
    InstantGsStep& operator=(const InstantGsStep&) = delete;
};

// Per-kernel switches let the test binaries exercise the launchers directly.
inline bool instantgs_on(const char* suffix) {
    if (const char* v = env(suffix))
        return v[0] && !(v[0] == '0' && v[1] == '\0');
    return instantgs_options.enabled;
}

}  // namespace spirula
