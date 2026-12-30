// Adapted from InstantGS for Spirula CUDA training. See vendor/NOTICE and LICENSE.
#pragma once

#include <cstddef>
#include <cuda_runtime.h>
#include "common/cuda.h"
#include "rasterizer/rasterizer.h"
constexpr int kMinBucketShift = 4;
constexpr int kMidBucketShift = 5;
constexpr int kMaxBucketShift = 6;
constexpr int kBucketWarpsPerBlock = 1;

__host__ __device__ __forceinline__ int packedKeyEndBit(int packed_begin_bit)
{
	return kPairKeyDepthBudget + packed_begin_bit;
}

constexpr float kFilterVariance = 0.1f;

namespace FORWARD
{
	// The direct path stores each final training pixel once, in Spirula's
	// unpadded HWC layout. The backward pass consumes these same three arrays.
	struct NativeImage
	{
		float3* rgb;
		float* transmittance;
		int32_t* last;
	};
	struct TileSplitPixels
	{
		__half* tile_split_local_T;
		uint2* tile_split_exit;
		uint32_t* tile_split_last;
	};

	struct TileSplit
	{
		const uint32_t* tile_split_first;
		const uint32_t* tile_split_list;
		const uint32_t* tile_split_count;
		uint32_t* render_work_counter;
		TileSplitPixels pixels;
		uint32_t* tile_split_local_T_ready;
		uint32_t* tile_split_color_ready;
		const uint2* image_plan;
		int num_workers;
		uint32_t tile_split_cap;
		NativeImage native;
	};
	struct TileOrderTable
	{
		const uint32_t* order[kMaxBatchViews];
		Divisor cameras;
		uint32_t tiles_per_camera;
	};
	// An unsplit tile stores kNoTileSplit with the bucket shift in the low bits.
	constexpr int kBucketShiftBits = 4;
	constexpr uint32_t kBucketShiftMask = (1u << kBucketShiftBits) - 1u;
	constexpr uint32_t kNoTileSplit = ~kBucketShiftMask;

	template <typename Integer>
	constexpr Integer tileSplitCount(Integer depth, Integer tile_split_len)
	{
		return (depth + tile_split_len - Integer{1}) / tile_split_len;
	}

	template <typename Integer>
	constexpr Integer bucketSpan(int shift) { return Integer{1} << shift; }

	template <typename Integer>
	constexpr Integer bucketWordShift(Integer word)
	{
		return word & static_cast<Integer>(kBucketShiftMask);
	}
	static_assert(kNoTileSplit == 0xFFFFFFF0u, "kNoTileSplit keeps the low kBucketShiftBits bits free");

	// Training stores FP16 pixel pairs; render stores CHW RGB8 or CHW FP16.
	void render(const dim3 grid, dim3 block, Variant variant, const TileSplit& tile_split, const uint2* ranges,
		const uint32_t* point_list, const uint32_t* per_tile_bucket_offset, uint32_t* bucket_to_tile,
		uint2* sampled_T_ar, int W, int H, const Mean2DConicOpacity* means2D_conic_opacity,
		const RGBOpacity* rgb_opacity, uint32_t* n_contrib, uint32_t* max_contrib, const float* bg_color,
		void* out_color, const TileOrderTable& tile_order, cudaStream_t stream,
			launch_graph::List* record);

	int trainingResidentBlocks(int B);
}

enum class RenderVariant
{
	kPlain, kAbsMean, kStatistics, kPlainBackground, kAbsMeanBackground, kStatisticsBackground
};
constexpr int kRenderVariantsWithoutBackground = static_cast<int>(RenderVariant::kPlainBackground);
inline RenderVariant renderVariant(const bool abs_grad, const bool statistics)
{
	return statistics ? RenderVariant::kStatistics : abs_grad ? RenderVariant::kAbsMean : RenderVariant::kPlain;
}
constexpr RenderVariant withBackground(const RenderVariant variant)
{
	return (int)variant < kRenderVariantsWithoutBackground
		? (RenderVariant)((int)variant + kRenderVariantsWithoutBackground) : variant;
}
static_assert(withBackground(RenderVariant::kPlain) == RenderVariant::kPlainBackground);
static_assert(withBackground(RenderVariant::kAbsMean) == RenderVariant::kAbsMeanBackground);
static_assert(withBackground(RenderVariant::kStatistics) == RenderVariant::kStatisticsBackground);
constexpr RenderVariant withoutBackground(const RenderVariant variant)
{
	return (int)variant < kRenderVariantsWithoutBackground
		? variant : (RenderVariant)((int)variant - kRenderVariantsWithoutBackground);
}

namespace BACKWARD
{
	struct BucketQueue
	{
		const uint32_t* total;
		const uint32_t* order;
		const uint32_t* order_base;
		const uint2* image_plan;
		uint32_t* work_counter;
		uint32_t cap;
		// Spirula loss and densification fields, in vertical pixel pairs.
		const __half2* grad_T;
		const float2* weight_map;
		float* accum;
		float* maximum;
		float max_scale;
		int points, mode;
		FORWARD::NativeImage native;
		const float3* native_grad;
		const float* native_grad_T;
		const float* native_weight;
		float grad_scale;
	};
	void render(int B, const uint2* ranges, const uint32_t* point_list,
		int W, int H, const BucketQueue& buckets, int max_shift, int gaussians_per_camera,
		const uint32_t* per_tile_bucket_offset, const uint32_t* bucket_to_tile, const uint2* sampled_T_ar,
		const Mean2DConicOpacity* means2D_conic_opacity, const RGBOpacity* rgb_opacity, const uint32_t* n_contrib,
		const uint32_t* max_contrib, const __half2* out_color, const uint32_t* dL_dpixels_px2,
		Mean2DConicColorGrad* dL_dmean2D_conic_color, float2* dL_dmean2D_abs, float* dL_dopacity, float* cov2D_depth,
		RenderVariant variant, int resident_blocks, uint32_t freq_transmittance_gate,
		cudaStream_t stream, launch_graph::List* record);

	cudaError_t queryBucketOccupancy(int B, RenderVariant variant, int shift, int& per_sm, bool native = false);
}
struct TileSplitPlan
{
	uint32_t* tile_split_first;
	uint32_t* tile_split_list;
	uint32_t* tile_split_count;
	uint32_t* tile_split_local_T_ready;
	uint32_t* tile_split_color_ready;
	uint32_t cap;
	uint2* image_plan;
};

constexpr double kLightBucketWaves = 1.0;
constexpr double kHeavyBucketWaves = 8.0;

struct ImageTileSplitRule
{
	const unsigned int* d_count;
	unsigned int cap;
	uint32_t tile_split_min;
	uint32_t pairs_per_tile_split;
	double depth_factor;
	uint32_t light_pairs;
	uint32_t heavy_pairs;
};

struct ImageTileSplitPlan
{
	uint32_t tile_split_len;
	uint32_t tile_split_depth;
	int bucket_shift;
};
__host__ __device__ __forceinline__ ImageTileSplitPlan imageTileSplitPlan(const uint32_t pairs,
	const ImageTileSplitRule& r)
{
	ImageTileSplitPlan p;
	const uint32_t m = (uint32_t)BLOCK_SIZE * r.pairs_per_tile_split;
	const uint32_t blocks = pairs / m + (pairs % m + (uint32_t)(BLOCK_SIZE - 1) * r.pairs_per_tile_split) / m;
	const uint32_t len = blocks * (uint32_t)BLOCK_SIZE;
	p.tile_split_len = len > r.tile_split_min ? len : r.tile_split_min;
	p.tile_split_depth = (uint32_t)(r.depth_factor * (double)p.tile_split_len);
	p.bucket_shift = pairs < r.light_pairs ? kMinBucketShift : pairs >= r.heavy_pairs ? kMaxBucketShift
		: kMidBucketShift;
	return p;
}

constexpr int kBucketOffsetThreads = 256;
constexpr int kBucketOffsetItems = 4;
constexpr int kBucketOffsetTiles = kBucketOffsetThreads * kBucketOffsetItems;
inline unsigned int bucketOffsetBlocks(int T)
{
	return ((unsigned int)T + kBucketOffsetTiles - 1u) / kBucketOffsetTiles;
}
struct BucketStatusTail
{
	unsigned long long block_counter;
	uint32_t tile_split_count, render_work_counter;
	uint2 image_plan;
	uint32_t backward_work_counter, order_base;
};
static_assert(sizeof(BucketStatusTail) == 4 * sizeof(unsigned long long) && alignof(BucketStatusTail) == 8
	&& offsetof(BucketStatusTail, tile_split_count) == 8 && offsetof(BucketStatusTail, render_work_counter) == 12
	&& offsetof(BucketStatusTail, image_plan) == 16 && offsetof(BucketStatusTail, backward_work_counter) == 24
	&& offsetof(BucketStatusTail, order_base) == 28, "the bucket status tail is four 64-bit words");
constexpr unsigned int kBucketStatusTail = sizeof(BucketStatusTail) / sizeof(unsigned long long);
inline unsigned int bucketScanStatusWords(int T)
{
	return 2u * (bucketOffsetBlocks(T) + kBucketStatusTail);
}
inline BucketStatusTail* bucketStatusTail(unsigned long long* status, int T)
{
	return reinterpret_cast<BucketStatusTail*>(status + bucketOffsetBlocks(T));
}

constexpr int kWorkOrderThreads = 1024;
constexpr uint32_t kWorkOrderIdsPerThread = 8u;
constexpr uint32_t kWorkOrderWindow = kWorkOrderThreads * kWorkOrderIdsPerThread;
