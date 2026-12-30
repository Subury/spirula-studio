// Adapted from InstantGS for Spirula CUDA training. See vendor/NOTICE and LICENSE.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <tuple>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "common/formats.h"

namespace launch_graph { class List; }
struct AdamStep;
struct ShAdamState;
struct LoadScratch;

struct __align__(8) RGBOpacity
{
	__half2 rg;
	__half2 bo;
};
static_assert(sizeof(RGBOpacity) == 8, "RGBOpacity must stay an 8B record");

struct __align__(16) Mean2DConicOpacity
{
	float2 xy;
	__half2 conic_ab;
	__half2 conic_c_opacity;
};
static_assert(sizeof(Mean2DConicOpacity) == 16, "Mean2DConicOpacity must stay a 16B record");

struct __align__(16) Mean2DConicColorGrad
{
	float2 dL_dmean2D;
	float3 dL_dconic2D;
	float3 dL_dcolors;
};
static_assert(sizeof(Mean2DConicColorGrad) == 32, "Mean2DConicColorGrad must stay a 32B record");
