#pragma once

#include "core/Env.h"
#include "core/ProjectiveDepthState.h"
#include "engine/EngineConfig.h"

namespace spirula::instantgs_optim {

inline bool requested() { return spirula::env_on("INSTANTGS_OPTIM"); }

inline constexpr int kMomentVersion = 1;
inline constexpr size_t kMomentBlockBytes = 2848;
inline constexpr size_t moment_bytes(int64_t capacity) {
    return kMomentBlockBytes * ((size_t(capacity) + 31) / 32);
}

// Accessed while the engine is locked. A pool reset invalidates the binding.
struct MomentBinding {
    void* data;
    int64_t capacity;
    uint64_t generation;
};
inline MomentBinding bound{};

inline void* moments(int64_t capacity) {
    void* ptr = DevicePool::global().acquire_dynamic(
        VramCategory::Splat, "ig_adam_moments", moment_bytes(capacity));
    bound = {ptr, capacity, async_readout_generation()};
    return ptr;
}

inline void* current_moments(int64_t capacity) {
    return bound.capacity == capacity && bound.generation == async_readout_generation()
        ? bound.data : nullptr;
}

struct Splats {
    float3* means;
    float4* quats;
    float3* scales;
    float* opacities;
    float3 *dc, *sh;  // sh is [capacity, num_sh]
};

struct Input {
    int views, n, capacity, width, height, sh_degree, num_sh, step;
    Splats world, g1, g2, aux;
    const uint2* aabb;
    const float* screen;  // projected [views * n, SCR2_STRIDE]
    const float4 *viewmats, *intrins;
    CameraModelType model;
    CameraDistortionType distortion;
    float* dist_coeffs;
    const float* radii;
    const int32_t* steps;  // one-based, 1 resets both moments for this splat
    uint32_t* visit;
    float* densify_score;
    ProjectiveDepthOptim depth;
};

// The rasterizer retains its gradients. Grad.screen carries only dL/dopacity
// in this mode for the engine's projective-depth and visit observations.
void update(const Input&, const OptimConfig&);

}  // namespace spirula::instantgs_optim
