#pragma once
#include "PaperBuffer.h"
#include <array>
#include <cstdint>
#include "common/formats.h"

namespace instantgs {
struct GaussianParameters;
constexpr igbuf::ScalarType renderImageDtype(FORWARD::Variant variant)
{
	return variant == FORWARD::Variant::kRenderFP16 ? igbuf::kHalf : igbuf::kByte;
}

struct Camera;
struct ForwardScratch;

using RenderForward = igbuf::Tensor(const igbuf::Tensor& background, const GaussianParameters& parameters,
	const Camera& camera, int degree, float compact_box_mult,
	ForwardScratch& scratch, const igbuf::Tensor& out, float depth_scale);

template <FORWARD::Variant VARIANT>
RenderForward renderForward;
}

void ReserveStateBufferCUDA(igbuf::Tensor& buffer, const int64_t n, const char* field);
int64_t StateBufferBytesCUDA();
