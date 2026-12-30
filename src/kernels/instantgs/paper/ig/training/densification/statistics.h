#pragma once
#include "PaperBuffer.h"
#include "common/camera.h"
#include <array>
#include <cstdint>
#include <vector>

using FreqSeedHash = std::array<unsigned int, 2>;
FreqSeedHash freqSeedHash(uint64_t seed);

struct TrainingCall;

struct TrainingForwardStatistics;
namespace instantgs {
struct FreqCameras {
	std::vector<igbuf::Tensor> maps, view_rotations;
	std::vector<FreqSeedHash> seed_hashes;
};
struct FreqSettings;
struct GaussianParameters;
struct TrainingStatistics;
}

void UpdateFreqStatsCUDA(TrainingCall& call, const instantgs::FreqCameras& cameras,
	const std::vector<instantgs::Calibration>& calibration,
	const instantgs::FreqSettings& settings, const TrainingForwardStatistics& forward,
	const instantgs::GaussianParameters& parameters, const igbuf::Tensor& projected_grads,
	const igbuf::Tensor& pixel_gradient, const instantgs::TrainingStatistics& statistics, bool probes);
