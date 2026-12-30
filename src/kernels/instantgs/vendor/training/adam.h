// Adapted from InstantGS training/adam.h. See vendor/NOTICE and LICENSE.
// Spirula stores one complete exponent block with its compressed moments.
#pragma once

#include "common/formats.h"
#include <cuda_runtime.h>

constexpr int kAdamStreamShRoot = 0;
constexpr unsigned int kAdamRgbStreamStride = 3;
constexpr int kAdamStreamXyz = 64;
constexpr int kAdamStreamDc = 72;
constexpr int kAdamStreamOpacity = 80;
constexpr int kAdamStreamScale = 88;
constexpr int kAdamStreamRotation = 96;

using IgAdamWord = std::make_unsigned_t<STORAGE::AdamElementWord>;

template<int Components>
struct IgAdamGroup
{
	IgAdamWord words[Components][kExponentBlockGaussians];
	uint2 exponents;
};

// Zero the entire allocation before its first step. Reordering across warps
// requires reblocking the moments or resetting them together with their exponents.
struct IgAdamWarp
{
	STORAGE::AdamRgbBits sh[ADAM::sh_rest::kStateRows][kExponentBlockGaussians];
	STORAGE::AdamRgbBits sh_exponents[ADAM::sh_rest::kStateRows];
	IgAdamGroup<3> xyz;
	IgAdamGroup<4> rotation;
	IgAdamGroup<3> scale;
	IgAdamGroup<1> opacity;
};
static_assert(kExponentBlockGaussians == 32 && sizeof(IgAdamWarp) == 2848);

// Each rate includes 1/(1-beta1^step). The second moment stores sqrt(v).
struct IgAdamStep
{
	float beta1, beta2, eps, inv_bias_correction2_sqrt;
	unsigned int step;
	float xyz_step, rotation_step, scale_step, opacity_step, dc_step, sh_step;
};
