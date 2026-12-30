#pragma once
#include <cstdint>
#include <vector>

struct PaperTimings {
    double seconds = 0;
    float sampled_mib = 0;
};
PaperTimings engine_train_paper(const std::vector<int32_t>& indices, int image_count,
    int steps, int seed, float compact, float ssim, bool ppisp, bool grid, float grid_lr, float grid_tv);
