#pragma once

#include "common/cuda.cuh"
#include "common/gaussian.cuh"
#include "rasterizer/rasterizer.h"

// Upstream drops everything nearer than 0.2, whatever the size of the scene. Spirula
// draws all of it, so training has to see it too. This only keeps 1/z finite.
constexpr float kNearPlane = 1e-6f;

__forceinline__ __device__ bool inFrontOfNearPlane(const float3& p_orig, const float* viewmatrix, float3& p_view)
{
	p_view.z = transformPoint4x3Z(p_orig, viewmatrix);
	if (!(p_view.z > kNearPlane))
		return false;
	const float2 xy = transformPoint4x3XY(p_orig, viewmatrix);
	p_view.x = xy.x;
	p_view.y = xy.y;
	return true;
}

constexpr float kFrustumGuard = 1.3f;

struct ViewIntrinsics
{
	float focal_x, focal_y, cx, cy;
	float inv_tan_fovx, inv_tan_fovy;
	float min_x, max_x, min_y, max_y;
	float k1, k2, p1, p2;
	int distorted;
	float prism[4];
	bool has_prism;
};

inline ViewIntrinsics viewIntrinsics(const int W, const int H, const instantgs::Calibration& c)
{
	// InstantGS places pixel centres at integers. Translate the principal
	// point once, and keep the covariance guard centred on the actual image.
	const float px = (kFrustumGuard - 1.f) * .5f * W;
	const float py = (kFrustumGuard - 1.f) * .5f * H;
	return {c.fx, c.fy, c.cx - .5f, c.cy - .5f, 2.f * c.fx / W, 2.f * c.fy / H,
		(-px - c.cx) / c.fx, (W + px - c.cx) / c.fx,
		(-py - c.cy) / c.fy, (H + py - c.cy) / c.fy,
		c.k1, c.k2, c.p1, c.p2, c.fisheye ? 2 : c.k1 != 0.f || c.k2 != 0.f || c.p1 != 0.f || c.p2 != 0.f,
		{c.prism[0], c.prism[1], c.prism[2], c.prism[3]},
		c.fisheye && (c.prism[0] != 0.f || c.prism[1] != 0.f || c.prism[2] != 0.f || c.prism[3] != 0.f)};
}

// The Brown-Conrady distortion Jacobian is symmetric for OPENCV's four
// coefficients. Coordinates and derivatives here are in normalized units.
struct LensJacobian { float xx, xy, yy; };
struct ProjectionJacobian { float xx, xy, xz, yx, yy, yz; };

#include "rasterizer/fisheye.cuh"

__device__ __forceinline__ LensJacobian lensJacobian(float2 r, const ViewIntrinsics& c)
{
	if (!c.distorted) return {1.f, 0.f, 1.f};
	const float x = r.x, y = r.y, r2 = x*x + y*y;
	const float s = 1.f + r2 * (c.k1 + r2 * c.k2);
	const float b = 2.f * c.k1 + 4.f * c.k2 * r2;
	return {s + b*x*x + 2.f*c.p1*y + 6.f*c.p2*x,
		b*x*y + 2.f*(c.p1*x + c.p2*y),
		s + b*y*y + 6.f*c.p1*y + 2.f*c.p2*x};
}

__device__ __forceinline__ bool projectToPixel(const float3 p, const float inv_z,
	const ViewIntrinsics& c, float2& pixel)
{
	if (c.distorted==2) {
        if (!fishVisible(p)) return false;
        bool valid;
        const auto a=fishRadial(p,c,&valid);
        const float2 t=c.has_prism ? FishPrism(p,c).shift() : float2{0.f,0.f};
        pixel={c.focal_x*(p.x*a.k+t.x)+c.cx,c.focal_y*(p.y*a.k+t.y)+c.cy};
        return valid;
    }
    if (!c.distorted) {
		pixel = {fmaf(c.focal_x * p.x, inv_z, c.cx), fmaf(c.focal_y * p.y, inv_z, c.cy)};
		return true;
	}
	const float x = p.x * inv_z, y = p.y * inv_z, r2 = x*x + y*y;
	const float s = 1.f + r2 * (c.k1 + r2 * c.k2);
	const float u = x*s + 2.f*c.p1*x*y + c.p2*(r2 + 2.f*x*x);
	const float v = y*s + 2.f*c.p2*x*y + c.p1*(r2 + 2.f*y*y);
	// Match Spirula's is_valid_distortion guard against folded projections.
	const LensJacobian d = lensJacobian({x, y}, c);
	const float m = fminf(d.xx*d.yy - d.xy*d.xy, fminf(d.xx, d.yy));
	if (!(m > .25f && m < 4.f && x*u + y*v >= 0.f)) return false;
	pixel = {c.focal_x*u + c.cx, c.focal_y*v + c.cy};
	return true;
}

struct ProjectedCov
{
	vec3 T0, T1, u0, u1;

	__device__ __forceinline__ float3 entries() const
	{
		return {dot(u0, u0), dot(u0, u1), dot(u1, u1)};
	}
};

__device__ __forceinline__ float2 perspectiveRatios(const float3 t, const float inv_tz)
{
	return {t.x * inv_tz, t.y * inv_tz};
}

__device__ __forceinline__ float2 clampCovarianceRatios(const float2 ratios, const ViewIntrinsics& intrinsics)
{
	return {min(intrinsics.max_x, max(intrinsics.min_x, ratios.x)),
		min(intrinsics.max_y, max(intrinsics.min_y, ratios.y))};
}



__device__ __forceinline__ ProjectionJacobian projectionJacobian(
	const float2 clamped, const float inv_z, const ViewIntrinsics& c, float3 p)
{
    if (c.distorted==2) return fishJacobian(p,c);
	const LensJacobian d = lensJacobian(clamped, c);
	const float fx = c.focal_x * inv_z, fy = c.focal_y * inv_z;
	const float a = fx*d.xx, b = fx*d.xy, e = fy*d.xy, f = fy*d.yy;
	return {a, b, -(a*clamped.x + b*clamped.y), e, f, -(e*clamped.x + f*clamped.y)};
}

__device__ __forceinline__ vec3 projectAxis(const vec3 scale, const mat3& R, const vec3 axis)
{
	return scale * (R[0] * axis.x + R[1] * axis.y + R[2] * axis.z);
}

__device__ __forceinline__ ProjectedCov projectCov(const float2 clamped, const float inv_tz,
	const ViewIntrinsics& intrinsics, const vec3 scale, const mat3& R, const float* view, float3 p)
{
	const ProjectionJacobian j = projectionJacobian(clamped, inv_tz, intrinsics, p);
	const vec3 X(view[0], view[4], view[8]), Y(view[1], view[5], view[9]), Z(view[2], view[6], view[10]);
	const vec3 T0 = X*j.xx + Y*j.xy + Z*j.xz;
	const vec3 T1 = X*j.yx + Y*j.yy + Z*j.yz;
	return {T0, T1, projectAxis(scale, R, T0), projectAxis(scale, R, T1)};
}

constexpr int kMinAlphaExponent = 8;
constexpr float kMinAlphaLog2 = -kMinAlphaExponent;
constexpr int kInverseMinAlpha = 1 << kMinAlphaExponent;
constexpr float kMaxAlpha = (kInverseMinAlpha - 1.0f) / kInverseMinAlpha;
constexpr float kStopTransmittance = kHalfColorScale / 8192.0f;

__device__ __forceinline__ uint32_t packHalves(const __half lo, const __half hi)
{
	return (uint32_t)__half_as_ushort(lo) | ((uint32_t)__half_as_ushort(hi) << 16);
}

__device__ __forceinline__ uint2 packBucketState(const uint2 sampled_T_ar, const float3 color)
{
	return make_uint2((sampled_T_ar.x & 0xffffu)
		| ((uint32_t)__half_as_ushort(__float2half_rn(color.x)) << 16),
		packHalves(__float2half_rn(color.y), __float2half_rn(color.z)));
}

__device__ __forceinline__ uint2 packBucketState(const __half T, const float3 color)
{
	return packBucketState(make_uint2((uint32_t)__half_as_ushort(T), 0u), color);
}

__device__ __forceinline__ uint32_t bucketStateIndex(const uint32_t i)
{
	static_assert((BLOCK_X & (BLOCK_X - 1)) == 0 && BLOCK_SIZE % (2 * BLOCK_X) == 0,
		"two-row groups of a power-of-two width");
	return (i & ~(2u * BLOCK_X - 1u)) | ((i << 1) & (2u * BLOCK_X - 2u)) | ((i / BLOCK_X) & 1u);
}

__device__ __forceinline__ void unpackBucketState(const uint2 sampled_T_ar, __half& T, __half* prefix)
{
	T = __ushort_as_half((unsigned short)(sampled_T_ar.x & 0xffffu));
	prefix[0] = __ushort_as_half((unsigned short)(sampled_T_ar.x >> 16));
	prefix[1] = __ushort_as_half((unsigned short)(sampled_T_ar.y & 0xffffu));
	prefix[2] = __ushort_as_half((unsigned short)(sampled_T_ar.y >> 16));
}

constexpr int kContributorBits = 17;
constexpr uint32_t kContributorMask = (1u << kContributorBits) - 1u;
__device__ __forceinline__ uint32_t packContributor(const uint32_t last, const __half T)
{
	return min(last, kContributorMask) | ((uint32_t)__half_as_ushort(T) << kContributorBits);
}

constexpr float kConicLog2Scale = -0.5f * kLog2e;

__device__ __forceinline__ Mean2DConicOpacity packConicOpacity(const float2 xy, const float3 conic,
	const __half opacity)
{
	return { xy, __floats2half2_rn(kConicLog2Scale * conic.x, kConicLog2Scale * conic.y),
		__halves2half2(__float2half_rn(kConicLog2Scale * conic.z), opacity) };
}

__device__ __forceinline__ float4 unpackConicOpacity(const Mean2DConicOpacity mean2D_conic_opacity)
{
	return { __low2float(mean2D_conic_opacity.conic_ab), __high2float(mean2D_conic_opacity.conic_ab),
		__low2float(mean2D_conic_opacity.conic_c_opacity), __high2float(mean2D_conic_opacity.conic_c_opacity) };
}

__device__ __forceinline__ float4 negatedConicOpacity(const Mean2DConicOpacity mean2D_conic_opacity)
{
	const float4 c = unpackConicOpacity(mean2D_conic_opacity);
	return { -c.x, -c.y, -c.z, c.w };
}

struct ConicCholesky
{
	float s, w, t;
};

constexpr float kMinCholeskyPivot = 5.9604644775390625e-08f;

__device__ __forceinline__ ConicCholesky conicCholesky(const float4 conic)
{
	const float a = fmaxf(-conic.x, kMinCholeskyPivot);
	const float inv_s = rsqrtApprox(a);
	const float w = -conic.y * inv_s;
	return { a * inv_s, w, sqrtApprox(fmaxf(fmaf(-w, w, -conic.z), 0.0f)) };
}

struct TileGrid
{
	Divisor horizontal_blocks, tiles_per_image;
};

inline TileGrid tileGrid(const int W, const int H)
{
	const uint32_t horizontal_blocks = horizontalTiles(W);
	return {divisor(horizontal_blocks), divisor(horizontal_blocks * verticalTiles(H))};
}

inline float2 lastPixelCentre(const int W, const int H)
{
	return make_float2((float)(W - 1), (float)(H - 1));
}

struct TileCamera
{
	uint32_t cam, tile_x, tile_y;
};

template<bool CAMERA_BATCH>
__device__ __forceinline__ TileCamera tileCamera(const uint32_t tile_id, const TileGrid tiles)
{
	TileCamera tile = {0u, 0u, 0u};
	uint32_t local_tile = tile_id;
	if constexpr (CAMERA_BATCH)
		tile.cam = divide(tile_id, tiles.tiles_per_image, local_tile);
	tile.tile_y = divide(local_tile, tiles.horizontal_blocks, tile.tile_x);
	return tile;
}

__device__ __forceinline__ uint32_t firstBucket(const uint32_t* __restrict__ per_tile_bucket_offset,
	const uint32_t tile_id)
{
	return tile_id == 0 ? 0 : per_tile_bucket_offset[tile_id - 1];
}

constexpr uint32_t kDeadBucket = 0xffffffffu;
