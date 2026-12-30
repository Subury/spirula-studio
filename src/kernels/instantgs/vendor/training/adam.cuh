// Adapted from InstantGS training/adam.cuh. See vendor/NOTICE and LICENSE.
// The lane owns the whole Gaussian. Geometry moments use component rows so
// the same warp reductions work directly from Spirula's per-lane gradients.
#pragma once

#include "training/adam.h"
#include "common/quantization.cuh"
#include "common/math.cuh"

__device__ __forceinline__ void storeParamIfChanged(float& param, const float old, const float x)
{
	if (__float_as_uint(x) != __float_as_uint(old))
		param = x;
}

namespace ADAM
{
namespace e4m3
{
__device__ __forceinline__ float meanSquareMomentWeight(const float beta2)
{
	return __fmul_rn(1.0f - beta2, 1.0f / 3.0f);
}

__device__ __forceinline__ unsigned int sharedSecondMomentStep(float* __restrict__ param,
	unsigned int* __restrict__ word_address, const unsigned int word, const unsigned int exponents,
	const float (&gradients)[3], const bool live, const bool update,
	const float beta1, const float beta2, const float moment2_weight, const float eps,
	const float step_size, const float inv_bias_correction2_sqrt,
	const unsigned int step, const int gaussian, const int stream, float (&delta)[3])
{
	float old_value[4];
	dequantizeWord(word, exponents, old_value);
	const float square_sum = __fmaf_rn(gradients[2], gradients[2],
		__fmaf_rn(gradients[1], gradients[1], __fmul_rn(gradients[0], gradients[0])));
	const float root = update
		? sqrtApprox(__fmaf_rn(moment2_weight, square_sum, __fmul_rn(__fmul_rn(old_value[3], old_value[3]), beta2)))
		: old_value[3];
	const float inv_denominator = rcpApprox(__fmaf_rn(root, inv_bias_correction2_sqrt, eps));
	const int root_exponent = blockExponent(warpMaxAbsLive(root, live));
	const float root_scaled = roundStochasticNonNegative(__fmul_rn(root, pow2(-root_exponent)),
		roundingUniform(step, stream, gaussian));

	float scaled_m1[3];
	int m1_exponent[3];
	#pragma unroll
	for (int k = 0; k < 3; ++k)
	{
		const float next_m1 = __fmaf_rn(1.0f - beta1, gradients[k], __fmul_rn(old_value[k], beta1));
		delta[k] = update ? __fmul_rn(__fmul_rn(step_size, next_m1), inv_denominator) : 0.0f;
		if (param != nullptr && live && update)
		{
			const float old_param = param[k];
			storeParamIfChanged(param[k], old_param, __fsub_rn(old_param, delta[k]));
		}
		const float stored = update ? next_m1 : old_value[k];
		m1_exponent[k] = blockExponent(warpMaxAbsLive(stored, live));
		scaled_m1[k] = __fmul_rn(stored, pow2(-m1_exponent[k]));
	}
	const unsigned int next_word = quantizePairRne(scaled_m1[0], scaled_m1[1])
		| (quantizePairRne(scaled_m1[2], root_scaled) << 16);
	if (live && next_word != word)
		*word_address = next_word;
	return packExponents(m1_exponent[0], m1_exponent[1], m1_exponent[2], root_exponent);
}
}

namespace main_groups
{
template<int COMPONENTS>
__device__ __forceinline__ void mainAdamStepWarpGaussians(const IgAdamStep& step,
	float* __restrict__ param, IgAdamGroup<COMPONENTS>& group,
	const int gaussian, const bool live, const bool update,
	const float* gradient, const float step_size, const int stream,
	const float* variance_gradient = nullptr)
{
	static_assert(COMPONENTS >= 1 && COMPONENTS <= kMaxComponents);
	const int lane = gaussian & 31;
	const uint2 record = group.exponents;
	unsigned int m1_exponents = 0;
	unsigned int root_exponents = 0;
	#pragma unroll
	for (int k = 0; k < COMPONENTS; ++k)
	{
		const IgAdamWord old_word = live ? group.words[k][lane] : 0;
		float moment1, root;
		dequantize(old_word, record, k, moment1, root);
		if (update)
		{
			const float g = gradient[k];
			moment1 = __fmaf_rn(1.0f - step.beta1, g, __fmul_rn(moment1, step.beta1));
			const float moment2 = __fmul_rn(root, root);
			const float v = variance_gradient ? variance_gradient[k] : g;
			root = sqrtApprox(__fmaf_rn(1.0f - step.beta2, __fmul_rn(v, v), __fmul_rn(moment2, step.beta2)));
			const float inv_denominator = rcpApprox(__fmaf_rn(root, step.inv_bias_correction2_sqrt, step.eps));
			const long long index = (long long)gaussian * COMPONENTS + k;
			const float old_raw = param[index];
			const float next = __fsub_rn(old_raw, __fmul_rn(__fmul_rn(step_size, moment1), inv_denominator));
			storeParamIfChanged(param[index], old_raw, next);
		}
		// An inactive live lane still needs to adopt the warp's new exponents.
		const int m1_exponent = e4m3::blockExponent(warpMaxAbsLive(moment1, live));
		const int root_exponent = e4m3::blockExponent(warpMaxNonNegative(kFullMask, live ? root : 0.0f));
		m1_exponents |= (unsigned int)(m1_exponent & 0xff) << (8 * k);
		root_exponents |= (unsigned int)(root_exponent & 0xff) << (8 * k);
		if (live)
		{
			const float root_scaled = e4m3::roundStochasticNonNegative(
				__fmul_rn(root, e4m3::pow2(-root_exponent)),
				roundingUniform(step.step, stream + k, gaussian));
			const IgAdamWord word = quantize(moment1, m1_exponent, root_scaled);
			if (word != old_word)
				group.words[k][lane] = word;
		}
	}
	if (lane == 0 && (m1_exponents != record.x || root_exponents != record.y))
		group.exponents = make_uint2(m1_exponents, root_exponents);
}
}
}
