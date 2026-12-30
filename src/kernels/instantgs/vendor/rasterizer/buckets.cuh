// Adapted from InstantGS for Spirula CUDA training. See vendor/NOTICE and LICENSE.
#pragma once
#include <cub/block/block_scan.cuh>
template <bool OFFSETS>
__global__ void __launch_bounds__(kBucketOffsetThreads) countTileBucketsCUDA(
	const int T, const uint2* __restrict__ ranges, uint32_t* __restrict__ bucket_offsets,
	const ImageTileSplitRule rule, const TileSplitPlan plan, unsigned long long* __restrict__ status)
{
	using BlockScan = cub::BlockScan<uint32_t, kBucketOffsetThreads>;
	__shared__ typename BlockScan::TempStorage scan_storage;
	__shared__ uint32_t block_s, before_s, tile_split_len_s, tile_split_depth_s;
	__shared__ int shift_s;
	if (OFFSETS && threadIdx.x == 0)
		block_s = atomicAdd(reinterpret_cast<unsigned int*>(status + gridDim.x), 1u);
	else if (threadIdx.x == 32)
	{
		const unsigned int count = rule.d_count == nullptr ? rule.cap : clampedCount(rule.d_count, rule.cap);
		const ImageTileSplitPlan image_plan = imageTileSplitPlan(count, rule);
		tile_split_len_s = image_plan.tile_split_len;
		tile_split_depth_s = image_plan.tile_split_depth;
		shift_s = image_plan.bucket_shift;
		if (blockIdx.x == 0)
			*plan.image_plan = make_uint2(image_plan.tile_split_len, (uint32_t)image_plan.bucket_shift);
	}
	__syncthreads();
	const uint32_t block = OFFSETS ? block_s : blockIdx.x;
	const int bucket_shift = shift_s;
	const uint32_t tile_split_len = tile_split_len_s;
	const uint32_t tile_split_depth = tile_split_depth_s;
	const uint32_t first = block * kBucketOffsetTiles + threadIdx.x * kBucketOffsetItems;
	uint32_t count[kBucketOffsetItems];
	uint32_t run = 0;
	#pragma unroll
	for (int k = 0; k < kBucketOffsetItems; ++k)
	{
		const uint32_t idx = first + k;
		count[k] = 0u;
		if (idx >= (uint32_t)T)
			continue;
		const uint2 range = ranges[idx];
		const uint32_t num_splats = range.y - range.x;
		count[k] = (num_splats + FORWARD::bucketSpan<uint32_t>(bucket_shift) - 1u) >> bucket_shift;
		run += count[k];
		uint32_t first_split = FORWARD::kNoTileSplit;
		if (num_splats > tile_split_depth)
		{
			const uint32_t n = FORWARD::tileSplitCount(num_splats, tile_split_len);
			const uint32_t base = atomicAdd(plan.tile_split_count, n);
			if ((uint64_t)base + n <= (uint64_t)plan.cap)
				first_split = base;
			if (first_split != FORWARD::kNoTileSplit)
				for (uint32_t q = 0; q < n; ++q)
				{
					plan.tile_split_list[first_split + q] = idx;
					plan.tile_split_local_T_ready[first_split + q] = 0u;
					plan.tile_split_color_ready[first_split + q] = 0u;
				}
		}
		plan.tile_split_first[idx] = first_split == FORWARD::kNoTileSplit ? first_split | (uint32_t)bucket_shift
			: first_split;
	}
	if constexpr (!OFFSETS)
		return;
	uint32_t offset, aggregate;
	BlockScan(scan_storage).ExclusiveSum(run, offset, aggregate);
	if (threadIdx.x == 0)
	{
		constexpr unsigned long long empty = 0ull, partial = 1ull, inclusive = 2ull;
		constexpr int status_shift = 32;
		uint32_t before = 0;
		if (block > 0)
		{
			atomicExch(status + block, (partial << status_shift) | aggregate);
			for (int j = (int)block - 1; j >= 0; --j)
			{
				unsigned long long word;
				do
					word = *reinterpret_cast<volatile unsigned long long*>(status + j);
				while ((word >> status_shift) == empty);
				before += (uint32_t)word;
				if ((word >> status_shift) == inclusive)
					break;
			}
		}
		atomicExch(status + block, (inclusive << status_shift) | (before + aggregate));
		before_s = before;
	}
	__syncthreads();
	offset += before_s;
	#pragma unroll
	for (int k = 0; k < kBucketOffsetItems; ++k)
	{
		const uint32_t idx = first + k;
		if (idx >= (uint32_t)T)
			break;
		offset += count[k];
		bucket_offsets[idx] = offset;
	}
}

constexpr uint32_t kFillCountBits = 14u;
constexpr uint32_t kFillCountMask = (1u << kFillCountBits) - 1u;
static_assert(kWorkOrderWindow <= kFillCountMask && 2u * kFillCountBits <= 32u, "two class counts per 32-bit word");
__global__ void __launch_bounds__(kWorkOrderThreads) bucketWorkOrderCUDA(
	const int T, const uint2* __restrict__ ranges, const uint32_t* __restrict__ bucket_offsets,
	const uint2* __restrict__ image_plan, const uint32_t cap, uint32_t* __restrict__ work_order,
	uint32_t* __restrict__ order_base)
{
	using BlockScan = cub::BlockScan<uint32_t, kWorkOrderThreads>;
	__shared__ typename BlockScan::TempStorage scan_storage;
	enum BucketFill : uint32_t { Full, HalfOrMore, Short, Inactive };
	constexpr int kClasses = Inactive;
	const uint32_t len = 1u << image_plan->y;
	const uint32_t total = min(bucket_offsets[T - 1], cap);
	const uint32_t window = min(kWorkOrderWindow, total);
	const uint32_t base = total - window;
	const uint32_t first = threadIdx.x * kWorkOrderIdsPerThread;
	__shared__ uint32_t coarse_s[kWorkOrderThreads];
	static_assert((kWorkOrderThreads & (kWorkOrderThreads - 1)) == 0, "the stretch search halves a power of two");
	const int stride = (T + kWorkOrderThreads - 1) / kWorkOrderThreads;
	coarse_s[threadIdx.x] = bucket_offsets[min((int)(threadIdx.x + 1u) * stride, T) - 1];
	__syncthreads();
	uint32_t cls[kWorkOrderIdsPerThread];
	uint32_t packed = 0u;
	int lo = 0;
	if (first < window)
	{
		const uint32_t b = base + first;
		int stretch = 0;
		#pragma unroll
		for (int step = kWorkOrderThreads / 2; step > 0; step >>= 1)
			stretch += coarse_s[stretch + step - 1] <= b ? step : 0;
		lo = stretch * stride;
		int hi = min(lo + stride, T) - 1;
		while (lo < hi)
		{
			const int mid = (lo + hi) >> 1;
			if (bucket_offsets[mid] > b)
				hi = mid;
			else
				lo = mid + 1;
		}
	}
	#pragma unroll
	for (uint32_t k = 0; k < kWorkOrderIdsPerThread; ++k)
	{
		cls[k] = Inactive;
		if (first + k >= window)
			continue;
		const uint32_t b = base + first + k;
		if (bucket_offsets[lo] <= b)
		{
			int hi = lo + 1;
			for (int step = 1; hi < T - 1 && bucket_offsets[hi] <= b; step <<= 1)
			{
				lo = hi;
				hi = min(hi + step, T - 1);
			}
			++lo;
			while (lo < hi)
			{
				const int mid = (lo + hi) >> 1;
				if (bucket_offsets[mid] > b)
					hi = mid;
				else
					lo = mid + 1;
			}
		}
		uint32_t predicted = len;
		if (b + 1u == bucket_offsets[lo])
		{
			const uint2 range = ranges[lo];
			predicted = ((range.y - range.x - 1u) & (len - 1u)) + 1u;
		}
		cls[k] = predicted >= len ? Full : predicted >= len / 2u ? HalfOrMore : Short;
		packed += cls[k] == Full ? 1u : cls[k] == HalfOrMore ? 1u << kFillCountBits : 0u;
	}
	uint32_t packed_at, packed_sum;
	BlockScan(scan_storage).ExclusiveSum(packed, packed_at, packed_sum);
	const uint32_t sum0 = packed_sum & kFillCountMask;
	const uint32_t at0 = packed_at & kFillCountMask;
	const uint32_t at1 = packed_at >> kFillCountBits;
	uint32_t at[kClasses] = {at0, sum0 + at1, sum0 + (packed_sum >> kFillCountBits) + min(first, window) - at0 - at1};
	if (threadIdx.x == 0)
		*order_base = base;
	#pragma unroll
	for (uint32_t k = 0; k < kWorkOrderIdsPerThread; ++k)
	{
		#pragma unroll
		for (int c = 0; c < kClasses; ++c)
			if (cls[k] == (uint32_t)c)
				work_order[at[c]++] = base + first + k;
	}
}
