// Warp Adam bridge for InstantGS on Spirula's FP32 parameters.
// See vendor/NOTICE and LICENSE for the upstream implementation.
#pragma once

#include "training/adam.cuh"

// A reset clears one Gaussian, preserving the shared scales of its neighbors.
__device__ __forceinline__ void igAdamClearLane(IgAdamWarp* states, int idx)
{
    IgAdamWarp& warp = states[idx >> 5];
    const int lane = idx & 31;
    #pragma unroll
    for (int c = 0; c < ADAM::sh_rest::kStateRows; ++c)
        warp.sh[c][lane] = 0;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        warp.xyz.words[k][lane] = 0;
        warp.scale.words[k][lane] = 0;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        warp.rotation.words[k][lane] = 0;
    warp.opacity.words[0][lane] = 0;
}

__device__ __forceinline__ float igOpacityMoment2(IgAdamWarp* states, int idx)
{
    const auto& op = states[idx >> 5].opacity;
    float m, root;
    ADAM::main_groups::dequantize(op.words[0][idx & 31], op.exponents, 0, m, root);
    return __fmul_rn(root, root);
}

__device__ __forceinline__ float3 igScaleRoot(IgAdamWarp* states, int idx)
{
    const auto& scale = states[idx >> 5].scale;
    float m, root[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k)
        ADAM::main_groups::dequantize(scale.words[k][idx & 31], scale.exponents, k, m, root[k]);
    return make_float3(root[0], root[1], root[2]);
}

// All 32 lanes must enter together, including the incomplete final warp.
// Parameter pointers are array bases, gradient pointers are local to this lane.
__device__ __forceinline__ void igAdamGeometry(IgAdamWarp* states, const IgAdamStep& s,
    int idx, int P, bool update, float* xyz, float* quat, float* logscale, float* opacity,
    const float* g_xyz, const float* g_quat, const float* g_scale, float g_opacity, const float* g_xyz_den)
{
    const bool live = idx < P;
    update = live && update;
    if (!__any_sync(kFullMask, update)) return;
    __syncwarp();
    IgAdamWarp& warp = states[idx >> 5];
    using ADAM::main_groups::mainAdamStepWarpGaussians;
    mainAdamStepWarpGaussians(s, xyz, warp.xyz, idx, live, update, g_xyz, s.xyz_step, kAdamStreamXyz, g_xyz_den);
    mainAdamStepWarpGaussians(s, quat, warp.rotation, idx, live, update, g_quat, s.rotation_step, kAdamStreamRotation);
    mainAdamStepWarpGaussians(s, logscale, warp.scale, idx, live, update, g_scale, s.scale_step, kAdamStreamScale);
    mainAdamStepWarpGaussians(s, opacity, warp.opacity, idx, live, update, &g_opacity, s.opacity_step, kAdamStreamOpacity);
    __syncwarp();
}

// coeff is uniform across the warp. Zero selects DC [P,3]. For 1..15,
// param addresses the base of the full degree-three array [P,15,3].
__device__ __forceinline__ void igAdamRGB(IgAdamWarp* states, const IgAdamStep& s,
    int idx, int P, bool update, int coeff, float* param, const float* g)
{
    const bool live = idx < P;
    update = live && update;
    if (!__any_sync(kFullMask, update)) return;
    IgAdamWarp& warp = states[idx >> 5];
    const int lane = idx & 31;
    auto* word = &warp.sh[coeff][lane];
    const unsigned int exponents = warp.sh_exponents[coeff];
    const bool dc = coeff == 0;
    const long long offset = dc ? idx : (long long)idx * kShRestCoefficients + coeff - 1;
    const int stream = dc ? kAdamStreamDc : kAdamStreamShRoot + (coeff - 1) * kAdamRgbStreamStride;
    const float gradients[3] = {update ? g[0] : 0.0f, update ? g[1] : 0.0f, update ? g[2] : 0.0f};
    float delta[3];
    const unsigned int next = ADAM::e4m3::sharedSecondMomentStep(
        update ? param + 3 * offset : nullptr, word, live ? *word : 0u, exponents,
        gradients, live, update, s.beta1, s.beta2, ADAM::e4m3::meanSquareMomentWeight(s.beta2),
        s.eps, dc ? s.dc_step : s.sh_step, s.inv_bias_correction2_sqrt, s.step, idx, stream, delta);
    if (lane == 0 && next != exponents)
        warp.sh_exponents[coeff] = next;
}
