// InstantGS camera packing adapted from interface/camera.cpp and scene/cameras.py.
#pragma once
#include "kernels/instantgs/paper/PaperImages.h"
#include "kernels/instantgs/paper/PaperSchedule.h"
#include "common/cuda.cuh"

#include <set>
#include <tuple>

namespace spirula::paper::detail {

// The mask, when there is one, is a plane of its own on both sides.
static __global__ void planarRgb(const uint8_t* source, uint8_t* target, int n, bool masked) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    for (int c = 0; c < 3; ++c) target[size_t(c) * n + i] = source[3 * size_t(i) + c];
    if (masked) target[size_t(3) * n + i] = source[size_t(3) * n + i];
}

inline void toPlanar(const uint8_t* rgb, uint8_t* target, const Input& in, const Camera& camera) {
    const int n = camera.width * camera.height;
    planarRgb<<<(n + 255) / 256, 256>>>(rgb, target, n, in.masked);
    requireCuda(cudaGetLastError(), "InstantGS RGB planes");
}

struct FilterSpan {
    float center, scale;
    int first, last;

    __device__ FilterSpan(int i, int src, int dst) {
        const float radius = float(src) / dst;
        center = radius * (i + 0.5f);
        scale = 1.f / radius;
        first = max(0, int(center - radius + 0.5f));
        last = min(src, int(center + radius + 0.5f));
    }

    __device__ float weight(int j) const {
        return fmaxf(0.f, 1.f - fabsf((j + 0.5f - center) * scale));
    }
};

// Antialiased bilinear sampling, align_corners=false. Normalize each clipped
// filter independently and round the final value to the closest byte. A mask leaves its
// texels out of the average, and the pixel out where they are half of it or more.
static __global__ void downscale(const uint8_t* source, const uint8_t* mask, uint8_t* target,
                                 uint8_t* target_mask, int W, int H, int w, int h) {
    const int x = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = int(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= w || y >= h) return;
    const FilterSpan xs(x, W, w), ys(y, H, h);
    float wx = 0.f, wy = 0.f;
    for (int j = xs.first; j < xs.last; ++j) wx += xs.weight(j);
    for (int j = ys.first; j < ys.last; ++j) wy += ys.weight(j);
    source += size_t(blockIdx.z) * W * H;
    float sum = 0.f, kept = 0.f;
    for (int sy = ys.first; sy < ys.last; ++sy) {
        float row = 0.f, row_kept = 0.f;
        for (int sx = xs.first; sx < xs.last; ++sx) {
            const size_t texel = size_t(sy) * W + sx;
            if (mask && !mask[texel]) continue;
            row += (xs.weight(sx) / wx) * byteToNormalized(source[texel]);
            row_kept += xs.weight(sx) / wx;
        }
        sum += row * (ys.weight(sy) / wy);
        kept += row_kept * (ys.weight(sy) / wy);
    }
    if (mask) {
        if (kept > 0.f) sum /= kept;
        if (blockIdx.z == 0) target_mask[size_t(y) * w + x] = kept > 0.5f;
    }
    target[(size_t(blockIdx.z) * h + y) * w + x] =
        uint8_t(fminf(1.f, fmaxf(0.f, sum)) * 255.f + 0.5f);
}

struct Level {
    int width, height;
    Level(const Camera& camera, int divisor)
        : width(std::max(1, int(std::nearbyint(double(camera.width) / divisor)))),
          height(std::max(1, int(std::nearbyint(double(camera.height) / divisor)))) {}
};

inline void toLevel(const uint8_t* source, const uint8_t* mask, uint8_t* target, uint8_t* target_mask,
                    const Camera& camera, const Level& level) {
    const dim3 grid((level.width + 31) / 32, (level.height + 7) / 8, 3);
    downscale<<<grid, dim3(32, 8)>>>(source, mask, target, target_mask, camera.width, camera.height, level.width, level.height);
    requireCuda(cudaGetLastError(), "InstantGS image pyramid");
}

// Every training image on the device, as planes. A mask is the fourth.
class ResidentImages {
public:
    explicit ResidentImages(const Input& in) {
        size_t total = 0;
        for (const auto& camera : in.cameras) total += imageBytes(in, camera);
        planes = deviceBytes(total);
        std::vector<uint32_t> rows(in.cameras.size());
        std::iota(rows.begin(), rows.end(), 0u);
        ImageStream stream(in, rows, kMaxBatchViews);
        uint8_t* target = planes.get();
        for (const auto& camera : in.cameras) {
            toPlanar(stream.next(), target, in, camera);
            stream.release();
            images.push_back(target);
            target += imageBytes(in, camera);
        }
    }
    uint8_t* operator[](size_t i) const { return images[i]; }

private:
    DeviceBytes planes;
    std::vector<uint8_t*> images;
};

// The images of one step at a time, for sets the device cannot hold.
class StreamedImages : public instantgs::ImageSource {
public:
    StreamedImages(const Input& in, const Batches& batches, std::vector<int> divisors, int batch)
        : in(in), divisors(std::move(divisors)), steps(in.steps), stream(in, order(batches, steps), batch) {}

    instantgs::StepImages load(int64_t step) override {
        const int divisor = divisors.at(step);
        instantgs::StepImages loaded;
        for (const uint32_t row : steps.at(step)) {
            const auto& camera = in.cameras[row];
            const int planes = 3 + in.masked;
            auto image = igbuf::empty({planes, camera.height, camera.width}, igbuf::kByte);
            toPlanar(stream.next(), image.data_ptr<uint8_t>(), in, camera);
            stream.release();
            if (divisor > 1) {
                const Level level(camera, divisor);
                auto reduced = igbuf::empty({planes, level.height, level.width}, igbuf::kByte);
                uint8_t *from = image.data_ptr<uint8_t>(), *to = reduced.data_ptr<uint8_t>();
                toLevel(from, in.masked ? from + 3 * pixelCount(camera) : nullptr, to,
                        to + size_t(3) * level.width * level.height, camera, level);
                image = reduced;
            }
            loaded.targets.push_back(image.slice(0, 0, 3));
            if (in.masked) loaded.masks.push_back(image.select(0, 3));
        }
        return loaded;
    }
    double waited() const override { return stream.waited(); }

private:
    static std::vector<uint32_t> order(const Batches& batches, std::vector<std::vector<uint32_t>>& steps) {
        std::vector<uint32_t> rows;
        for (const auto& [step, batch] : batches) {
            steps[step].assign(batch.begin(), batch.end());
            rows.insert(rows.end(), batch.begin(), batch.end());
        }
        return rows;
    }

    const Input& in;
    const std::vector<int> divisors;
    std::vector<std::vector<uint32_t>> steps;
    ImageStream stream;
};

inline igbuf::Tensor uploadTransforms(const std::vector<float>& host, int64_t count, int width) {
    auto result = igbuf::empty({count, width}, igbuf::kFloat);
    requireCuda(cudaMemcpy(result.data_ptr<float>(), host.data(), host.size() * sizeof(float),
                           cudaMemcpyHostToDevice), "upload camera transforms");
    return result;
}

// Without `resident` the cameras carry no pixels and task.images hands them out by step.
inline void prepareCameras(const Input& in, instantgs::TrainingInputs& task, const ResidentImages* resident) {
    const int64_t count = static_cast<int64_t>(in.cameras.size());
    std::vector<float> views(16 * count), centers(3 * count), rotations(9 * count);
    for (int64_t i = 0; i < count; ++i) {
        const auto& m = in.cameras[i].w2c;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                views[16 * i + 4 * c + r] = m[4 * r + c];
        for (int r = 0; r < 3; ++r) {
            centers[3 * i + r] = -(double(m[r]) * m[3] + double(m[4 + r]) * m[7] + double(m[8 + r]) * m[11]);
            for (int c = 0; c < 3; ++c)
                rotations[9 * i + 3 * r + c] = m[4 * r + c];
        }
    }
    task.stacked = {uploadTransforms(views, count, 16), uploadTransforms(centers, count, 3)};
    const auto axes = uploadTransforms(rotations, count, 9);
    task.batches = sampleBatches(in, task.schedule);
    if (!resident) {
        size_t largest = 0;
        for (const auto& draw : task.batches) largest = std::max(largest, draw.second.size());
        task.images = std::make_shared<StreamedImages>(in, task.batches, task.schedule.divisors, int(largest));
    }

    // Keep only levels that this run will actually draw. Views of one stack
    // share an allocation so the structure tensor pass can process them together.
    using Shape = std::tuple<int, int, int>;
    std::map<Shape, std::set<size_t>> levels;
    for (const auto& [step, batch] : task.batches) {
        const int divisor = task.schedule.divisors[step];
        for (const size_t i : batch) {
            const auto& cam = in.cameras[i];
            levels[{divisor, cam.width, cam.height}].insert(i);
        }
    }
    std::map<std::pair<int, size_t>, size_t> index;
    for (const auto& [shape, selected] : levels) {
        const auto [divisor, W, H] = shape;
        const auto [w, h] = Level(in.cameras[*selected.begin()], divisor);
        const float sx = float(w) / W, sy = float(h) / H;
        igbuf::Tensor stack, masks;
        if (resident && divisor > 1)
            stack = igbuf::empty({int64_t(selected.size()), 3, h, w}, igbuf::kByte);
        if (resident && divisor > 1 && in.masked)
            masks = igbuf::empty({int64_t(selected.size()), h, w}, igbuf::kByte);
        int64_t slot = 0;
        for (const size_t i : selected) {
            const auto& src = in.cameras[i];
            igbuf::Tensor image, mask;
            if (resident) {
                uint8_t* full_mask = in.masked ? (*resident)[i] + 3 * pixelCount(src) : nullptr;
                if (divisor == 1)
                    stack = igbuf::from_blob((*resident)[i], {1, 3, h, w}, igbuf::kByte);
                image = stack.select(0, slot);
                if (in.masked)
                    mask = divisor > 1 ? masks.select(0, slot) : igbuf::from_blob(full_mask, {h, w}, igbuf::kByte);
                if (divisor > 1)
                    toLevel((*resident)[i], full_mask, image.data_ptr<uint8_t>(),
                            in.masked ? mask.data_ptr<uint8_t>() : nullptr, src, Level(src, divisor));
            }
            const auto &d = src.distortion, &t = src.prism;
            const instantgs::Calibration k{sx * src.fx, sy * src.fy, sx * src.cx, sy * src.cy, d[0], d[1], d[2], d[3], int(src.fisheye),
                                            {t[0], t[1], t[2], t[3]}};
            index[{divisor, i}] = task.cameras.size();
            task.cameras.push_back({int64_t(i), h, w, task.stacked.first.select(0, i),
                task.stacked.second.select(0, i), axes.select(0, i), k, {stack, slot}, image, mask});
            if (divisor > 1) ++slot;
        }
    }
    for (auto& [step, batch] : task.batches) {
        const int divisor = task.schedule.divisors[step];
        for (auto& i : batch) i = index.at({divisor, i});
    }
}

}  // namespace spirula::paper::detail
