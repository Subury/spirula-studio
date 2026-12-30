// Native training loop adapted from InstantGS train.py and scene/gaussian_model.py.
// The caller owns the calibrated image stack and the final FP32 model.
#include "kernels/instantgs/paper/PaperApi.h"
#include "kernels/instantgs/paper/PaperCameras.cuh"
#include "kernels/instantgs/paper/PaperPPISP.h"
#include "common/quantization.cuh"
#include "training/knn.h"
#include "tensors.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace spirula::paper {
namespace {

using Clock = std::chrono::steady_clock;

class PoolThreshold {
    cudaMemPool_t pool{};
    uint64_t original = 0;
public:
    PoolThreshold() {
        IG_CUDA(cudaDeviceGetMemPool(&pool, igbuf::device_index()));
        IG_CUDA(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &original));
        uint64_t keep = std::max<uint64_t>(original, 2ull << 30);
        IG_CUDA(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep));
    }
    PoolThreshold(const PoolThreshold&) = delete;
    PoolThreshold& operator=(const PoolThreshold&) = delete;
    ~PoolThreshold() {
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &original);
    }
};

float deviceMiB() {
    size_t available, total;
    IG_CUDA(cudaMemGetInfo(&available, &total));
    return float(double(total - available) / (1024.0 * 1024.0));
}

void validate(const Input& in) {
    IG_ENSURE(in.n >= 4 && in.n <= in.capacity && in.capacity <= INT32_MAX / kMaxBatchViews,
              "Invalid InstantGS input size ", in.n, " or output capacity ", in.capacity);
    IG_ENSURE(in.steps >= 2 && in.steps < INT32_MAX && in.batch >= 0 && in.batch <= kMaxBatchViews &&
              in.degree >= 0 && in.degree <= kShMaxDegree, "Invalid InstantGS step, batch or SH degree");
    IG_ENSURE(in.extent > 0.f && std::isfinite(in.extent) && in.compact > 0.f && std::isfinite(in.compact)
              && in.ssim >= 0.f && in.ssim <= 1.f, "Invalid InstantGS extent, compactness or SSIM weight");
    IG_ENSURE(in.reach > 0.f && std::isfinite(in.reach), "Invalid InstantGS scene reach");
    IG_ENSURE(in.xyz && in.dc && in.sh && in.opacity && in.scale && in.rotation && in.out_count,
              "Missing InstantGS model buffers");
    IG_ENSURE(in.read_image && in.read_threads > 0, "Missing InstantGS image reader");
    IG_ENSURE(!in.cameras.empty() && in.cameras.size() <= INT32_MAX, "No usable training cameras");
    IG_ENSURE(!in.use_ppisp || (in.ppisp && in.image_count > 0), "Missing InstantGS PPISP parameters");
    const int batch = detail::earlyBatch(in);
    for (const auto& camera : in.cameras) {
        IG_ENSURE(camera.width > 0 && camera.height > 0 &&
                  int64_t(camera.width) * camera.height <= INT32_MAX / (3 * batch) &&
                  camera.fx > 0.f && camera.fy > 0.f, "Invalid InstantGS training camera");
        IG_ENSURE(!in.use_ppisp || (camera.image_id >= 0 && camera.image_id < in.image_count),
                  "Invalid PPISP training image index ", camera.image_id);
    }
}

__global__ void pointColors(int n, const float* dc, float* colors) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < 3 * n) colors[i] = fmaf(0.28209479177387814f, dc[i], 0.5f);
}

instantgs::GaussianParameters fromPointCloud(const Input& in) {
    const int n = in.n;
    auto xyz = igbuf::from_blob(in.xyz, {n, 3}, igbuf::kFloat);
    auto distances = igbuf::empty({n}, igbuf::kFloat);
    igbuf::Tensor scratch;
    auto allocate = [&](size_t bytes) {
        scratch = igbuf::empty({int64_t(bytes)}, igbuf::kByte);
        return scratch.data_ptr<char>();
    };
    SimpleKNN::knn(n, reinterpret_cast<const float3*>(in.xyz), distances.data_ptr<float>(), allocate, nullptr);
    auto colors = igbuf::empty({n, 3}, igbuf::kFloat);
    pointColors<<<(3 * n + 255) / 256, 256>>>(n, in.dc, colors.data_ptr<float>());
    IG_CUDA(cudaGetLastError());
    // The least squared spacing, for cameras about a unit apart. A scene in smaller
    // units would start with every point too large and lose its detail.
    const double nearest = 1e-7 * std::min(1.0, double(in.extent) * in.extent);
    auto attr = STORAGE::CreateFromPcdCUDA(colors, distances, nearest, 0.2, 0.28209479177387814);
    return {xyz, attr.opacity_logits, attr.scales, attr.rotations, attr.features_dc,
            attr.sh_rest.slice(0, 0, n)};
}

__global__ void reachOf(int n, const float* xyz, int cameras, const float3* centers, float3 center,
                        float inv_reach, float inv_extent, float* reach) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const auto distance2 = [&](const float3& c) {
        const float x = xyz[3*i] - c.x, y = xyz[3*i+1] - c.y, z = xyz[3*i+2] - c.z;
        return x*x + y*y + z*z;
    };
    const float outward = sqrtf(distance2(center)) * inv_reach;
    float nearest = INFINITY;
    for (int k = 0; k < cameras; ++k) nearest = fminf(nearest, distance2(centers[k]));
    reach[i] = outward > 1.f ? outward : fminf(1.f, fmaxf(0.002f, powf(nearest * inv_extent * inv_extent, 0.35f)));
}

// How far a step moves each Gaussian, as a share of a step sized for the whole scene. It
// grows with the distance to the nearest camera (power 0.7): next to one a full step throws
// a Gaussian across the image, and close ground ends up large and faint.
class PositionReach {
public:
    explicit PositionReach(const Input& in) : in(in), factors(igbuf::empty({in.capacity}, igbuf::kFloat)) {
        std::vector<std::array<float,3>> places;
        for (const auto& cam : in.cameras) {
            const auto& m = cam.w2c;
            std::array<float,3> c;
            for (int r = 0; r < 3; ++r) c[r] = -(m[r] * m[3] + m[4+r] * m[7] + m[8+r] * m[11]);
            places.push_back(c);
        }
        std::sort(places.begin(), places.end());
        places.erase(std::unique(places.begin(), places.end()), places.end()); // The faces of a panorama
        count = int(places.size());
        centers = igbuf::empty({count, 3}, igbuf::kFloat);
        IG_CUDA(cudaMemcpy(centers.data_ptr<float>(), places.data(), places.size() * sizeof(places[0]),
                           cudaMemcpyHostToDevice));
    }
    const float* data() const { return factors.data_ptr<float>(); }
    // After anything that adds, removes or reorders Gaussians.
    void update(const igbuf::Tensor& xyz) {
        const int n = int(xyz.size(0));
        reachOf<<<(n + 255) / 256, 256>>>(n, xyz.data_ptr<float>(), count,
            reinterpret_cast<const float3*>(centers.data_ptr<float>()),
            make_float3(in.center[0], in.center[1], in.center[2]), 1.f / in.reach, 1.f / in.extent,
            factors.data_ptr<float>());
        IG_CUDA(cudaGetLastError());
    }

private:
    const Input& in;
    igbuf::Tensor centers, factors;
    int count = 0;
};

bool keepImages(const Input& in) {
    if (in.stream_images >= 0) return in.stream_images == 0;
    size_t bytes = 0, available, total;
    for (const auto& camera : in.cameras) bytes += detail::imageBytes(in, camera);
    IG_CUDA(cudaMemGetInfo(&available, &total));
    return bytes <= available / 8;
}

std::shared_ptr<instantgs::TrainingState> prepare(const Input& in, const detail::ResidentImages* resident) {
    auto schedule = detail::compileSchedule(in);
    const auto& density = schedule.density;
    const bool quality = in.quality != 0;
    const instantgs::RetainedStatistics retain{density.structure_stats_until_iter >= 0,
                                               density.densification_stats_until_iter >= 0};
    const instantgs::StorageSettings settings{density.structure.probe_split_ratio_threshold,
                                             0.6, 0.9985, 1e-8, 0.0025, 0.00065, 0.05};
    const auto position = detail::learningRates(in, 0.00016 * in.extent,
                                               (quality ? 0.000001 : 0.000005) * in.extent);
    const auto scale = detail::learningRates(in, quality ? 0.02 : 0.04, quality ? 0.005 : 0.01);
    const auto rotation = detail::learningRates(in, 0.004, 0.002);
    auto storage = instantgs::createTrainingStorage(fromPointCloud(in), settings, retain,
        std::min(in.capacity, 2000000), in.capacity, position, scale, rotation);
    instantgs::addInitialGaussians(*storage, 0, true, {});
    instantgs::TrainingInputs task{};
    task.storage = std::move(storage);
    task.sh_degree = std::make_shared<instantgs::ActiveShDegree>();
    task.background = igbuf::zeros({3}, igbuf::kFloat);
    task.bg_color = {0.f, 0.f, 0.f};
    task.extent = in.extent;
    task.compact_box_mult = in.compact;
    task.freq_transmittance_threshold = 0.9;
    // Quality's published 50 all but silences SSIM: over a long run fine texture averages out.
    task.loss = {0.0001f, 0.0009f, 1.f - in.ssim, in.ssim, !quality ? 6.f : in.steps <= 1600 ? 50.f : 5.f};
    task.freq = {0.4, 0.1 * density.structure.selection.structure_grad_threshold, 0.75, 0.1, 1.0};
    task.schedule = std::move(schedule);
    task.seed = in.seed;
    detail::prepareCameras(in, task, resident);
    // The calibration warp waits for the last prune, as it does at the published steps.
    const detail::Stretch at = detail::stretch(in);
    const int warpStart = at.factor > 1.0 ? std::max(in.warp_start, at(1000)) : in.warp_start;
    size_t views = 0, full = 0, warps = 0;
    for (const auto& draw : task.batches) {
        views += draw.second.size();
        full += task.schedule.divisors[draw.first]==1;
        warps += in.warp_params && draw.first>=warpStart;
    }
    const char* preset = in.steps==80001 ? "long80k" : in.steps>1600 ? "long" : quality ? "quality" : "default";
    std::fprintf(stderr, "[instantgs-paper] preset=%s updates=%d views=%zu camera-levels=%zu "
                 "initial=%lld L1=%g SSIM=%g L2=%g stretch=%.2f\n", preset, in.steps - 1,
                 views, task.cameras.size(), (long long)task.storage->gaussian_count,
                 task.loss.lambda_l1, task.loss.lambda_dssim, task.loss.lambda_l2, at.factor);
    auto state = instantgs::prepareTrainingState(std::move(task));
    std::fprintf(stderr, "[instantgs-paper] full_updates=%zu warp_updates=%zu grid=%d\n",
                 full, warps, int(in.grid_params!=nullptr));
    if (in.use_ppisp) {
        IG_CUDA(cudaMemsetAsync(in.ppisp, 0, size_t(in.image_count) * 9 * sizeof(float)));
        bind_ppisp(*state, in);
    }
    if (in.warp_params || in.masked) state->warp_target=igbuf::empty_like(state->buffers.color);
    if (in.warp_params) {
        if (!in.use_ppisp) {
            for (const auto& cam:in.cameras) {
                IG_ENSURE(cam.image_id>=0 && cam.image_id<in.image_count, "Calibration image ID out of range");
                state->ppisp_image_ids.push_back(cam.image_id);
            }
        }
        const int nn=in.warp_n*in.warp_n;
        state->warp_start=std::max(1, warpStart);
        state->warp_grad=igbuf::zeros({kMaxBatchViews,nn,2},igbuf::kFloat);
        state->warp_hess=igbuf::zeros({kMaxBatchViews,nn,3},igbuf::kFloat);
        state->warp={in.warp_params,state->warp_grad.data_ptr<float>(),state->warp_hess.data_ptr<float>(),
                     state->warp_target.data_ptr(),in.warp_n,in.warp_step,in.warp_smooth};
    }
    if (in.grid_params) {
        IG_ENSURE(in.use_ppisp, "RGB grid input must be PPISP corrected");
        state->grid_grad=igbuf::zeros({kMaxBatchViews,8,16,16,9},igbuf::kFloat);
        state->grid_accum=igbuf::zeros({in.image_count,8,16,16,9},igbuf::kFloat);
        state->grid_output=igbuf::empty_like(state->buffers.color);
        state->grid={in.grid_params,state->grid_grad.data_ptr<float>(),state->grid_accum.data_ptr<float>(),
                     state->grid_output.data_ptr(),in.grid_lr,in.grid_tv,in.image_count};
    }
    return state;
}

struct ExportView {
    const float *xyz, *dc, *scale, *opacity, *rotation;
    float3* sh;
    int* counts;
};

__global__ void decodeSH(int n, const signed char* rest, ExportView view) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    bool valid = isfinite(view.opacity[i]) && isfinite(view.rotation[4*i+3]);
    float largest = view.scale[3*i];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int k = 3*i+j;
        valid &= isfinite(view.xyz[k]) && isfinite(view.dc[k]) && isfinite(view.scale[k])
              && isfinite(view.rotation[4*i+j]);
        largest = fmaxf(largest, view.scale[k]);
    }
    const ShRestReader reader(rest, i);
    #pragma unroll
    for (int k = 0; k < kShRestCoefficients; ++k) {
        const vec3 value = reader[k];
        valid &= isfinite(value.x) && isfinite(value.y) && isfinite(value.z);
        view.sh[int64_t(i) * kShRestCoefficients + k] = make_float3(value.x, value.y, value.z);
    }
    // Count rows excluded by the native PLY writer without changing evaluation.
    if (!valid) atomicAdd(view.counts, 1);
    else if (view.opacity[i] < -5.5373f) atomicAdd(view.counts+1, 1);
    else if (largest <= -40.0f) atomicAdd(view.counts+2, 1);
}

void exportModel(const Input& in, const instantgs::TrainingState& state) {
    const auto& model = state.parameters;
    const int64_t n = model.xyz.size(0);
    IG_ENSURE(n > 0 && n == state.storage.gaussian_count, "InstantGS model view out of date");
    IG_ENSURE(n <= in.capacity, "InstantGS needs ", n, " output rows, capacity is ", in.capacity);
    const auto copy = [n](float* dst, const igbuf::Tensor& source, int channels) {
        const size_t bytes = size_t(n) * channels * sizeof(float);
        IG_ENSURE(source.nbytes() == bytes, "Invalid InstantGS output layout");
        IG_CUDA(cudaMemcpyAsync(dst, source.data_ptr<float>(), bytes, cudaMemcpyDeviceToDevice));
    };
    copy(in.xyz, model.xyz, 3);
    copy(in.dc, model.dc, 3);
    copy(in.scale, model.scaling, 3);
    copy(in.opacity, model.opacity, 1);
    copy(in.rotation, model.rotation, 4);
    auto counts = igbuf::zeros({3}, igbuf::kInt);
    ExportView view{in.xyz, in.dc, in.scale, in.opacity, in.rotation,
                    reinterpret_cast<float3*>(in.sh), counts.data_ptr<int>()};
    decodeSH<<<(n + 255) / 256, 256>>>(int(n), model.sh_rest.data_ptr<int8_t>(), view);
    IG_CUDA(cudaGetLastError());
    int skipped[3]{};
    IG_CUDA(cudaMemcpyAsync(skipped, view.counts, sizeof(skipped), cudaMemcpyDeviceToHost));
    IG_CUDA(cudaStreamSynchronize(nullptr));
    std::fprintf(stderr, "[instantgs-paper] PLY exclusions nonfinite=%d opacity=%d scale=%d\n",
                 skipped[0], skipped[1], skipped[2]);
    IG_ENSURE(!skipped[0], "Non-finite InstantGS model rows ", skipped[0]);
    *in.out_count = int(n);
}

}  // namespace

void train(const Input& in) {
    validate(in);
    *in.out_count = 0;
    PoolThreshold pool;
    const auto begin = Clock::now();
    std::unique_ptr<detail::ResidentImages> resident;
    if (keepImages(in)) resident = std::make_unique<detail::ResidentImages>(in);
    std::fprintf(stderr, "[instantgs-paper] images=%s threads=%d upload=%.4f\n", resident ? "resident" : "streamed",
                 in.read_threads, std::chrono::duration<double>(Clock::now() - begin).count());
    auto state = prepare(in, resident.get());
    PositionReach reach(in);
    reach.update(state->parameters.xyz);
    state->storage.adam.reach = reach.data();
    IG_CUDA(cudaDeviceSynchronize());
    float sampled = deviceMiB();
    const auto start = Clock::now();
    // As in train.py, steps is the exclusive endpoint. The last update is steps-1.
    for (int i = 1; i < in.steps; ++i) {
        // Fisheye splats near the camera are wide: settle them as the renderer draws them, uncut.
        if (in.quality && in.wide && i == in.steps * 4 / 5)
            state->scene_args.compact_box_mult = std::max(state->scene_args.compact_box_mult, 1.f);
        state->train_step(i);
        if (const auto& event = state->camera_batches[i]->density_event) {
            state->densify_and_prune(i);
            if (event->plan.moves_gaussians) reach.update(state->parameters.xyz);
        }
        if (in.steps==80001 && i%5000==0) {
            IG_CUDA(cudaDeviceSynchronize());
            std::fprintf(stderr, "[instantgs-paper] completed=%d elapsed_s=%.3f points=%lld\n",
                         i, std::chrono::duration<double>(Clock::now()-start).count(),
                         (long long)state->storage.gaussian_count);
        }
    }
    state->finalize_training();
    const auto stop = Clock::now();
    const double elapsed = std::chrono::duration<double>(stop - start).count();
    const double setup = std::chrono::duration<double>(start - begin).count();
    sampled = std::max(sampled, deviceMiB());
    if (in.train_seconds) *in.train_seconds = elapsed;
    if (in.peak_mib) *in.peak_mib = sampled;
    std::fprintf(stderr, "[instantgs-paper] prepare=%.6f structure=%.6f training=%.6f "
                 "sampled_device_MiB=%.1f points=%lld\n", setup, state->structure_tensor_time_sec,
                 elapsed, sampled, (long long)state->storage.gaussian_count);
    if (state->images)
        std::fprintf(stderr, "[instantgs-paper] image wait=%.3f s\n", state->images->waited());
    state->release_buffers();
    exportModel(in, *state);
}

}  // namespace spirula::paper
