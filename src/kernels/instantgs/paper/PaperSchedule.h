// Adapted from InstantGS arguments/schedule.py, arguments/__init__.py,
// scene/cameras.py and full_eval.py. See the bundled InstantGS license.
#pragma once

#include "kernels/instantgs/paper/PaperApi.h"
#include "training/training.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <vector>

namespace spirula::paper::detail {

// The presets are tuned on images up to 1600 px wide. Much larger ones start with
// four views a step instead of eight and keep half size until the batch drops to
// two, so that 10M Gaussians fit a 24 GB device.
inline bool largeImages(const Input& in) {
    return std::any_of(in.cameras.begin(), in.cameras.end(), [](const Camera& camera) {
        return int64_t(camera.width) * camera.height > (int64_t(1) << 22);
    });
}

// The presets densify over 7200 views, only three passes over 2000 photos. Stretch
// that phase to 12.5 passes, within three quarters of the run. See
// docs/notes/instantgs-cuda.md.
struct Stretch {
    double factor = 1.0;
    int operator()(int step) const { return int(std::lround(step * factor)); }
};

inline int earlyBatch(const Input& in) {
    return in.batch > 0 ? in.batch : in.quality && !largeImages(in) ? 8 : 4;
}

inline Stretch stretch(const Input& in) {
    if (!in.quality) return {};
    const double views = std::max(7200.0, 12.5 * double(in.cameras.size()));
    return {std::max(1.0, std::min(views / (900.0 * earlyBatch(in)), 0.75 * in.steps / 1000.0))};
}

inline std::vector<double> learningRates(const Input& in, double first, double last) {
    const int steps = in.steps, settled = stretch(in)(1600);
    std::vector<double> result(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        // Extend Quality at its final rates, preserving its early densification.
        const double t = std::min(1.0, double(i) / std::min(steps, settled));
        result[i] = std::exp(std::log(first) * (1.0 - t) + std::log(last) * t);
    }
    return result;
}

inline instantgs::CompiledSchedule compileSchedule(const Input& in) {
    using namespace instantgs;
    const bool quality = in.quality != 0;
    const Stretch at = stretch(in);
    const int end = in.steps, denseEnd = quality ? 900 : 700;
    const int structureInterval = quality ? 100 : 200;
    const int batch = earlyBatch(in);
    const int switchBatch = at(quality ? 900 : 800);
    const int fullFrom = largeImages(in) ? switchBatch : at(quality ? 750 : 600);
    const double remove = quality ? 0.1 : 0.25;
    CompiledSchedule result{};
    auto& events = result.density_plan;
    events.steps.resize(end + 1);
    result.settings.steps.resize(end + 1);
    auto& density = result.density;
    // A fisheye spreads its pixels over half a sphere, so detail pulls less on each
    // Gaussian. At the thresholds of ordinary photos half the points it needs never grow.
    const double finer = quality && in.wide ? 0.25 : 1.0;
    density.structure = {{1e-5 * finer, 0.8, 0.8, 0.0002 * finer, 0.0002 * finer, 0.001 * in.extent, 0.5},
                         0.6, 0.7, 1.0, quality ? 0.5 : 1.0};
    density.long_axis = {0.0005 * (quality ? in.wide ? 0.46 : 1.15 : 1.5), quality ? 0.2 : 0.45,
                         quality ? 0.5 : 0.8, 1.0, 0.005};
    density.opacity_reset_decay = 0.9;
    density.prune_min_opacity = quality ? 0.01 : 0.05;
    density.prune_max_scale = 0.0;
    density.structure_stats_until_iter = density.densification_stats_until_iter = -1;
    result.ema_decay = 0.98;
    std::vector<double> entropy(end + 1, 0.0);
    result.divisors.resize(end + 1);
    for (int i = 0; i <= end; ++i)
        result.divisors[i] = i >= fullFrom ? 1 : quality ? (i < at(400) ? 8 : i < at(500) ? 4 : 2) : (i < at(400) ? 4 : 2);
    std::vector<int> published(end + 1, 0); // The preset's step at each stretched one.
    for (int step = 1; at(step) < end; ++step) published[at(step)] = step;
    int tail = at(denseEnd);
    bool usedLow = false;
    for (int i = 1; i < end; ++i) {
        const int step = published[i];
        const bool eligible = step > 60 && step < denseEnd;
        const bool structure = eligible && step % structureInterval == 0;
        const bool axis = eligible && !structure && step % 40 == 0;
        const bool decay = step < denseEnd && step - 50 > 60 && (step - 50) % structureInterval == 0;
        const bool prune = quality ? (step >= 400 && step <= 1000 && step % 50 == 0)
                                   : (step == 500 || step == 750);
        auto& event = events.steps[i];
        if (structure) {
            event.kind = DensityKind::StructureWithOptimizerPrune;
            event.optimizer_prune_fraction = remove;
            density.structure_stats_until_iter = events.last_optimizer_prune = i;
            for (int j = i + 1; j < end && j <= i + at(100); j += 2)
                entropy[j] = quality ? 0.001 : 0.03;
        } else if (axis) {
            event.kind = prune ? DensityKind::LongAxisWithOpacityGate : DensityKind::LongAxis;
        }
        if (structure || axis) density.densification_stats_until_iter = i;
        if (decay)
            event.opacity_decay_placement = structure ? OpacityDecayPlacement::AfterStructureCap :
                axis ? OpacityDecayPlacement::DuringLongAxisRebind : OpacityDecayPlacement::Standalone;
        if (prune) tail = std::max(tail, i);
        event.opacity_prune = prune;
        event.scheduled = structure || axis || prune || decay;
        event.moves_gaussians = structure || axis || prune;
        event.invalidates_tile_order = structure || prune;
        event.downscaled_target = result.divisors[i] != 1;
        event.reuse_morton_order_if_unchanged = structure || axis;
        if (event.scheduled && !event.downscaled_target && usedLow && !events.downscaled_release_iteration)
            events.downscaled_release_iteration = i;
        usedLow |= event.downscaled_target;
    }
    if (tail < end) {
        auto& event = events.steps[tail];
        event.ema_order = event.scheduled ? EmaOrder::AfterDensity : EmaOrder::AfterAdamWithoutDensity;
        events.window_steps = end - 1 - tail;
    }
    for (int i = 0; i <= end; ++i) {
        const int degree = quality ? (i >= at(50)) + (i >= at(150)) + (i >= at(300))
                                   : (i >= at(150)) + (i >= at(350)) + (i >= at(550));
        result.settings.steps[i] = {
            i < switchBatch ? batch : std::min(2, batch),
            i <= density.structure_stats_until_iter && i % 20 == 0,
            i <= density.densification_stats_until_iter, entropy[i], true,
            std::min(in.degree, degree), i <= at(denseEnd) ? 1e-7f : 0.0f};
    }
    return result;
}

using Batches = std::vector<std::pair<int64_t, std::vector<size_t>>>;

inline Batches sampleBatches(const Input& in, const instantgs::CompiledSchedule& schedule) {
    std::mt19937_64 rng(in.seed);
    std::vector<size_t> rows(in.cameras.size());
    std::iota(rows.begin(), rows.end(), size_t(0));
    std::vector<size_t> stack;
    std::map<std::pair<int, int>, size_t> counts;
    const auto shape = [&](size_t i) {
        return std::make_pair(in.cameras[i].height, in.cameras[i].width);
    };
    for (size_t i : rows) ++counts[shape(i)];
    // Draw the views cut from one picture near each other, among those of
    // source_window others, so that a pass decodes every picture once.
    std::vector<int> block(rows.size());
    const auto gather = [&] {
        std::fill(block.begin(), block.end(), -1);
        int seen = 0;
        for (size_t i : rows) {
            int& mine = block[in.cameras[i].source];
            if (mine < 0) mine = seen++ / in.source_window;
        }
        std::stable_sort(rows.begin(), rows.end(), [&](size_t a, size_t b) {
            return block[in.cameras[a].source] < block[in.cameras[b].source];
        });
    };
    const auto refill = [&] {
        std::shuffle(rows.begin(), rows.end(), rng);
        if (in.source_window > 0) gather();
        stack.insert(stack.begin(), rows.begin(), rows.end());
    };
    Batches batches;
    batches.reserve(in.steps - 1);
    for (int step = 1; step < in.steps; ++step) {
        if (stack.empty()) refill();
        std::vector<size_t> batch{stack.back()};
        stack.pop_back();
        const auto key = shape(batch.front());
        const size_t size = std::min<size_t>(counts.at(key), schedule.settings.steps[step].batch_size);
        while (batch.size() < size) {
            auto found = std::find_if(stack.rbegin(), stack.rend(), [&](size_t id) {
                return shape(id) == key && std::find(batch.begin(), batch.end(), id) == batch.end();
            });
            if (found == stack.rend()) {
                refill();
                continue;
            }
            batch.push_back(*found);
            *found = stack.back();
            stack.pop_back();
        }
        batches.emplace_back(step, std::move(batch));
    }
    return batches;
}

}  // namespace spirula::paper::detail
