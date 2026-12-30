// Adapted from InstantGS common/quantization.cuh. See vendor/NOTICE and LICENSE.
// Spirula training keeps SH parameters in float, so only moment codecs are used.
#pragma once

#include "common/cuda.cuh"
#include <cuda_fp8.h>

__device__ __forceinline__ float hashUniform(const unsigned int h)
{
	return (float)(h >> 8) * 5.9604644775390625e-8f;
}

__device__ __forceinline__ float roundingUniform(const unsigned int step, const unsigned int stream,
	const unsigned int gaussian)
{
	return hashUniform(pcgHash(step) + gaussian * 2882110345u + stream * 2360945575u);
}

namespace ADAM
{
namespace e4m3
{
__device__ __forceinline__ float pow2(const int exponent)
{
	return __int_as_float((kFloatExponentBias + exponent) << kFloatExponentShift);
}

__device__ __forceinline__ int blockExponent(const float amax)
{
	const unsigned int bits = __float_as_uint(amax);
	const int e = (int)(bits >> kFloatExponentShift) - kFloatExponentBias;
	return max((bits & kFloatMantissaMask) <= kExponentMantissaCutoff ? e - 8 : e - 7, kMinBlockExponent);
}

__device__ __forceinline__ int exponentByte(const unsigned int word, const int c)
{
	const int s = (int)(STORAGE::AdamExponent)(unsigned char)(word >> (8 * c));
	return max(s, kMinBlockExponent);
}

__device__ __forceinline__ unsigned int packExponents(const int s0, const int s1, const int s2, const int s3)
{
	return ((unsigned int)(s0 & 0xff)) | ((unsigned int)(s1 & 0xff) << 8)
		| ((unsigned int)(s2 & 0xff) << 16) | ((unsigned int)(s3 & 0xff) << 24);
}

// On Ampere, reinterpret the finite E4M3 significand as a half with an
// eight-bit exponent bias difference. Half subnormals use the same mapping.
__device__ __forceinline__ float2 decodePair(const unsigned int pair)
{
#if __CUDA_ARCH__ >= 890
	return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3)));
#else
	const unsigned int a = ((pair & 127u) << 7) | ((pair & 128u) << 8);
	const unsigned int b = ((pair & 0x7f00u) >> 1) | (pair & 0x8000u);
	return make_float2(__half2float(__ushort_as_half(a)) * 256.f, __half2float(__ushort_as_half(b)) * 256.f);
#endif
}

__device__ __forceinline__ void dequantizeWord(const unsigned int word, const unsigned int exponents, float (&value)[4])
{
	const float2 lo = decodePair(word);
	const float2 hi = decodePair(word >> 16);
	value[0] = __fmul_rn(lo.x, pow2(exponentByte(exponents, 0)));
	value[1] = __fmul_rn(lo.y, pow2(exponentByte(exponents, 1)));
	value[2] = __fmul_rn(hi.x, pow2(exponentByte(exponents, 2)));
	value[3] = __fmul_rn(hi.y, pow2(exponentByte(exponents, 3)));
}

// Retain three significand bits with round-to-nearest-even. Below 2^-6
// every bin is 2^-9, the spacing between FP32 values starting at 2^14.
__device__ __forceinline__ unsigned int encodeFinite(float x)
{
	const unsigned int bits = __float_as_uint(x);
	const unsigned int mag = bits & 0x7fffffffu;
	const unsigned int norm = ((mag + 0x7ffffu + ((mag >> 20) & 1u)) >> 20) - 960u;
	const unsigned int sub = __float_as_uint(__fadd_rn(fabsf(x), 16384.f)) - 0x46800000u;
	const unsigned int code = mag < 0x3c800000u ? sub : min(norm, 126u);
	return ((bits >> 24) & 128u) | (mag > 0x7f800000u ? 127u : code);
}

__device__ __forceinline__ unsigned int quantizePairRne(const float x, const float y)
{
#if __CUDA_ARCH__ >= 890
	return (unsigned int)__nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3);
#else
	return encodeFinite(x) | (encodeFinite(y) << 8);
#endif
}

__device__ __forceinline__ float keepNonZero(const float q, const float y)
{
	return y > 0.0f ? fmaxf(q, kMinSubnormal) : q;
}

__device__ __forceinline__ float roundStochasticNonNegative(const float y, const float u)
{
	const int e = max((int)(__float_as_uint(y) >> 23) - 127, -6);
	return keepNonZero(fminf(__fmul_rn(floorf(__fmaf_rd(y, pow2(3 - e), u)), pow2(e - 3)), kMaxFinite), y);
}

}

namespace main_groups
{
using e4m3::packExponents;

__device__ __forceinline__ void dequantize(const std::make_unsigned_t<STORAGE::AdamElementWord> word, const uint2 record,
	const int k, float& moment1, float& root)
{
	const float2 value = e4m3::decodePair(word);
	moment1 = __fmul_rn(value.x, e4m3::pow2(e4m3::exponentByte(record.x, k)));
	root = __fmul_rn(value.y, e4m3::pow2(e4m3::exponentByte(record.y, k)));
}

__device__ __forceinline__ std::make_unsigned_t<STORAGE::AdamElementWord> quantize(const float moment1,
	const int m1_exponent, const float root_scaled)
{
	return (std::make_unsigned_t<STORAGE::AdamElementWord>)(e4m3::quantizePairRne(
		__fmul_rn(moment1, e4m3::pow2(-m1_exponent)), root_scaled) & 0xffffu);
}
}
}
