// CUDA bridge from Spirula's dense screen projection to InstantGS training.
#include "engine/InstantGsRaster.h"
#include "kernels/instantgs/ScreenGradients.h"
#include "core/AabbQuant.cuh"
#include "core/InstantGs.h"
#include "shaders/screen_layout.h"

#include <cub/device/device_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <algorithm>
#include <cstdint>

#include "rasterizer/kernels.h"
#include "rasterizer/tile_walk.cuh"
#include "rasterizer/buckets.cuh"

namespace {
template<class T>
T* igScratch(const char* name, size_t count) {
    if (count > SIZE_MAX / sizeof(T))
        throw std::overflow_error("InstantGS scratch size overflow");
    return static_cast<T*>(DevicePool::global().acquire_dynamic(
        VramCategory::SplatXPix, name, std::max<size_t>(1, count) * sizeof(T)));
}
#include "kernels/instantgs/InstantPairs.cuh"
}

namespace spirula::instantgs_raster {
namespace {

constexpr int threads = 256;
int blocks(int n) { return 1 + (n - 1) / threads; }

__global__ void packScreen(Input in, Mean2DConicOpacity* projected, RGBOpacity* colors) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in.views * in.n) return;
    projected[i] = igPackRow(i, in.aabb, in.screen, colors);
}

__global__ void unpackImage(int W, int H, int views, const __half* rgb,
                            const uint32_t* last, Output out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= views * H * W) return;
    int row = i / W, x = i - row * W, b = row / H, y = row - b * H;
    int plane = 2 * W * pixel2Rows(H);
    int j = 2 * ((y / 2) * W + x) + (y & 1);
    const uint2 v = reinterpret_cast<const uint2*>(last)[b * plane + j];
    out.transmittance[i] = __half2float(__ushort_as_half((unsigned short)v.y)) * kHalfColorInvScale;
    if (out.last_ids) out.last_ids[i] = int(v.x);
    const __half* c = rgb + 3 * plane * b + j;
    out.rgb[i] = make_float3(__half2float(c[0]), __half2float(c[plane]), __half2float(c[2*plane]));
}

__global__ void packLoss(int W, int H, int views, Grad g, __half2* rgb, __half2* T, float2* scores) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int plane = W * pixel2Rows(H);
    if (i >= views * plane) return;
    int b = i / plane, j = i - b * plane;
    int row = 2 * (j / W);
    int p = b * W * H + j + row / 2 * W;
    bool valid = row + 1 < H;
    float scale = pixelGradientScale(W * H);
    float3 a = g.rgb[p], c = valid ? g.rgb[p + W] : float3{};
    rgb += b * plane * 3 + j;
    rgb[0] = __floats2half2_rn(a.x * scale, c.x * scale);
    rgb[plane] = __floats2half2_rn(a.y * scale, c.y * scale);
    rgb[2*plane] = __floats2half2_rn(a.z * scale, c.z * scale);
    T[i] = g.transmittance ? __floats2half2_rn(g.transmittance[p] * scale,
        valid ? g.transmittance[p + W] * scale : 0.f) : __float2half2_rn(0.f);
    if (scores) scores[i] = make_float2(g.weight_map[p], valid ? g.weight_map[p+W] : 0.f);
}

__global__ void unpackGrad(Input in, const Mean2DConicColorGrad* grads, const float* opacity, float* screen) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in.views * in.n) return;
    const auto g = grads[i];
    float* s = screen + size_t(i) * SCR2_STRIDE;
    // InstantGS uses NDC mean derivatives and one entry per symmetric matrix element.
    s[SCR2_XY] = g.dL_dmean2D.x * (2.f / in.width);
    s[SCR2_XY+1] = g.dL_dmean2D.y * (2.f / in.height);
    s[SCR2_CONIC] = g.dL_dconic2D.x;
    s[SCR2_CONIC+1] = 2.f * g.dL_dconic2D.y;
    s[SCR2_CONIC+2] = g.dL_dconic2D.z;
    s[SCR2_OPAC] = opacity[i];
    s[SCR2_DEPTH] = 0.f;
    s[SCR2_RGB] = g.dL_dcolors.x;
    s[SCR2_RGB+1] = g.dL_dcolors.y;
    s[SCR2_RGB+2] = g.dL_dcolors.z;
}

struct State {
    Mean2DConicOpacity* projected;
    RGBOpacity* colors;
    IgPairs pairs;
    uint32_t *offsets, *bucket_tiles, *order, *last, *max_contrib;
    uint2* samples;
    BucketStatusTail* counters;
    __half* image;
    FORWARD::NativeImage native;
    int tiles, shift, cap, workers;
    const float* screen;
    const float3* output;
};
thread_local State state;
}

int64_t forward(const Input& in, const Output& out) {
    const int B = in.views, P = in.n, W = in.width, H = in.height;
    const int64_t plane64 = 2LL * W * pixel2Rows((int64_t)H);
    if (B < 1 || B > kMaxBatchViews || P < 1 || P > INT32_MAX/B || W < 1 || H < 1 ||
        plane64 > INT32_MAX/(3*B) || in.kernel_cut != 0.f)
        throw std::invalid_argument("InstantGS requires a nonempty dense RGB batch and an uncut Gaussian kernel");
    const int plane = (int)plane64;
    cudaStream_t stream = nullptr;
    auto& s = state;
    s = {};
    int dev;
    requireCuda(cudaGetDevice(&dev), "query training device");
    int major;
    requireCuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "query compute capability");
    if (major < 8) throw std::runtime_error("InstantGS CUDA requires SM 80 or newer");
    s.projected = igScratch<Mean2DConicOpacity>("ig_projection", B*P);
    s.colors = igScratch<RGBOpacity>("ig_colors", B*P);
    const bool direct = env_on("INSTANTGS_OPTIM");
    instantgs_optim::pending = {};
    if (direct) {
        s.native = {out.rgb, out.transmittance, out.last_ids ? out.last_ids :
            igScratch<int32_t>("ig_native_last", B*H*W)};
    } else {
        packScreen<<<blocks(B*P),threads>>>(in, s.projected, s.colors);
        requireCuda(cudaGetLastError(), "pack projected Gaussians");
    }
    s.pairs = igBuildPairs(B, P, W, H, s.projected, in.depths, stream,
                           in.aabb, direct ? in.screen : nullptr, s.colors);
    const int tiles = s.tiles = B * horizontalTiles(W) * verticalTiles(H);
    const unsigned pairs = s.pairs.count;

    int active = 0;
    requireCuda(BACKWARD::queryBucketOccupancy(B, RenderVariant::kPlain, kMaxBucketShift, active, direct),
                "InstantGS backward occupancy");
    const int sms = multiprocessorCount(dev);
    s.workers = sms * requireResidentBlocks(active, "InstantGS backward");
    const unsigned target = 16u * sms;
    auto threshold = [&](int waves) { return 32u * std::max(0, waves * s.workers - tiles); };
    ImageTileSplitRule rule{nullptr, pairs, BLOCK_SIZE, target, 2., threshold(1), threshold(8)};
    const auto plan = imageTileSplitPlan(pairs, rule);
    s.shift = plan.bucket_shift;
    s.cap = tiles + (pairs >> s.shift);
    if ((uint64_t)s.cap * BLOCK_SIZE > UINT32_MAX)
        throw std::overflow_error("InstantGS bucket sample index overflow");
    // Splits require depth > 2*len, so ceil(depth/len) <= 1.5*depth/len.
    const unsigned splits = (unsigned)(1.5 * pairs / plan.tile_split_len) + 1u;
    const size_t split_pixels = size_t(splits) * BLOCK_SIZE;
    const int split_workers = std::min<int>(splits, FORWARD::trainingResidentBlocks(B) * sms);
    s.offsets = igScratch<uint32_t>("ig_offsets", tiles);
    s.bucket_tiles = igScratch<uint32_t>("ig_bucket_tiles", s.cap);
    s.samples = igScratch<uint2>("ig_samples", size_t(s.cap) * BLOCK_SIZE);
    s.order = igScratch<uint32_t>("ig_order", kWorkOrderWindow);
    // Dense tiles can exceed InstantGS's original 17-bit contributor limit.
    s.max_contrib = igScratch<uint32_t>("ig_max_contrib", tiles);
    float* bg = nullptr;
    if (!direct) {
        s.last = igScratch<uint32_t>("ig_last", 2*B*plane);
        s.image = igScratch<__half>("ig_image", B*plane*3);
        bg = igScratch<float>("ig_black", 3);
        requireCuda(cudaMemsetAsync(bg, 0, 3*sizeof(float), stream), "initialize black background");
        if (H & 1) {
            requireCuda(cudaMemsetAsync(s.image, 0, 3*B*plane*sizeof(__half), stream), "pad odd image height");
            requireCuda(cudaMemsetAsync(s.last, 0, B*plane*sizeof(uint2), stream), "pad contributor row");
        }
    }

    const size_t status_n = bucketOffsetBlocks(tiles) + kBucketStatusTail;
    auto* status = igScratch<unsigned long long>("ig_status", status_n);
    requireCuda(cudaMemsetAsync(status, 0, status_n * sizeof(*status), stream), "initialize bucket scan");
    auto* tail = s.counters = bucketStatusTail(status, tiles);
    TileSplitPlan sp{igScratch<uint32_t>("ig_first", tiles), igScratch<uint32_t>("ig_split_list", splits),
        &tail->tile_split_count, igScratch<uint32_t>("ig_t_ready", splits),
        igScratch<uint32_t>("ig_color_ready", splits), splits, &tail->image_plan};
    FORWARD::TileSplit split{sp.tile_split_first, sp.tile_split_list, sp.tile_split_count,
        &tail->render_work_counter, {igScratch<__half>("ig_local_t", split_pixels),
        igScratch<uint2>("ig_split_exit", split_pixels), igScratch<uint32_t>("ig_split_last", split_pixels)},
        sp.tile_split_local_T_ready, sp.tile_split_color_ready, sp.image_plan, split_workers, splits, s.native};
    countTileBucketsCUDA<true><<<bucketOffsetBlocks(tiles), kBucketOffsetThreads>>>(
        tiles, s.pairs.ranges, s.offsets, rule, sp, status);
    requireCuda(cudaGetLastError(), "count InstantGS buckets");
    bucketWorkOrderCUDA<<<1, kWorkOrderThreads>>>(tiles, s.pairs.ranges, s.offsets, sp.image_plan, s.cap,
                                                 s.order, &tail->order_base);
    requireCuda(cudaGetLastError(), "order InstantGS buckets");
    auto variant = B > 1 ? FORWARD::Variant::kTrainingBatch : FORWARD::Variant::kTraining;
    FORWARD::render(dim3(tiles + split_workers), dim3(BLOCK_X, BLOCK_Y), variant, split,
        s.pairs.ranges, s.pairs.point_list, s.offsets, s.bucket_tiles, s.samples, W, H,
        s.projected, s.colors, s.last, s.max_contrib, bg, s.image, {}, stream, nullptr);
    if (!direct)
        unpackImage<<<blocks(B*W*H),threads>>>(W, H, B, s.image, s.last, out);
    requireCuda(cudaGetLastError(), "write InstantGS RGB and transmittance");
    s.screen = in.screen;
    s.output = out.rgb;
    static thread_local bool traced = false;
    if (!traced && env_on("INSTANTGS_TRACE")) {
        fprintf(stderr, "[instantgs] raster forward B=%d P=%d %dx%d pairs=%u tiles=%d bucket=%d direct=%d\n",
                B, P, W, H, pairs, tiles, 1<<s.shift, int(direct));
        traced = true;
    }
    return pairs;
}

void backward(const Input& in, const Output& out, const Grad& g) {
    auto& s = state;
    if (!s.screen || in.screen != s.screen || out.rgb != s.output)
        throw std::logic_error("InstantGS backward without matching forward");
    s.screen = nullptr;
    const int B = in.views, P = in.n, W = in.width, H = in.height;
    const int pixels2 = B * W * pixel2Rows(H);
    cudaStream_t stream = nullptr;
    const bool direct = s.native.rgb != nullptr;
    auto* rgb = direct ? nullptr : igScratch<__half2>("ig_drgb", pixels2*3);
    auto* dT = direct ? nullptr : igScratch<__half2>("ig_dt", pixels2);
    auto* scores = !direct && g.weight_map ? igScratch<float2>("ig_weight", pixels2) : nullptr;
    auto* grads = igScratch<Mean2DConicColorGrad>("ig_grad", B*P);
    if (g.direct_optimizer && (!direct || !g.screen))
        throw std::logic_error("InstantGS optimizer requires a direct opacity gradient");
    auto* opacity = g.direct_optimizer ? g.screen : igScratch<float>("ig_dopacity", B*P);
    requireCuda(cudaMemsetAsync(grads, 0, B*P*sizeof(*grads), stream), "clear projected gradients");
    requireCuda(cudaMemsetAsync(opacity, 0, B*P*sizeof(float), stream), "clear opacity gradients");
    if (!direct) {
        packLoss<<<blocks(pixels2),threads>>>(W,H,B,g,rgb,dT,scores);
        requireCuda(cudaGetLastError(), "pack InstantGS loss");
    }
    auto* tail = s.counters;
    BACKWARD::BucketQueue q{s.offsets + s.tiles - 1, s.order, &tail->order_base,
        &tail->image_plan, &tail->backward_work_counter, (unsigned)s.cap, dT, scores,
        g.accum_weight, g.max_weight, g.max_weight_scale, P, int(g.mode),
        s.native, g.rgb, g.transmittance, g.weight_map, pixelGradientScale(W * H)};
    // A zero opacity stride keeps each camera's opacity derivative separate for FPBO.
    BACKWARD::render(B, s.pairs.ranges, s.pairs.point_list, W, H, q, s.shift, 0,
        s.offsets, s.bucket_tiles, s.samples, s.projected, s.colors, s.last, s.max_contrib,
        reinterpret_cast<const __half2*>(s.image), reinterpret_cast<const uint32_t*>(rgb),
        grads, nullptr, opacity, nullptr, RenderVariant::kPlain, s.workers, 0, stream, nullptr);
    if (g.direct_optimizer) {
        instantgs_optim::pending = {grads, opacity, in.screen, B, P};
    } else {
        unpackGrad<<<blocks(B*P),threads>>>(in, grads, opacity, g.screen);
        requireCuda(cudaGetLastError(), "convert InstantGS screen gradients");
    }
    static thread_local bool traced = false;
    if (!traced && env_on("INSTANTGS_TRACE")) {
        fprintf(stderr, "[instantgs] raster backward B=%d P=%d workers=%d mode=%d max=%d direct=%d\n",
                B, P, s.workers, int(g.mode), int(g.max_weight != nullptr), int(direct));
        traced = true;
    }
}
}  // namespace spirula::instantgs_raster
