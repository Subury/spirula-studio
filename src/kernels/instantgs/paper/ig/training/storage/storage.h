#pragma once
#include "PaperBuffer.h"
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>
#include "scene.h"
#include "training/optimizer.h"
#include "training/storage/storage_kernels.h"

constexpr igbuf::ScalarType kParamDtype = igbuf::TypeCode<STORAGE::Parameter>::value;
constexpr igbuf::ScalarType kShRestValueDtype = igbuf::TypeCode<STORAGE::ShRestValue>::value;
constexpr igbuf::ScalarType kAdamElementDtype = igbuf::TypeCode<STORAGE::AdamElementWord>::value;
constexpr igbuf::ScalarType kAdamRgbDtype = igbuf::TypeCode<STORAGE::AdamRgbWord>::value;
constexpr igbuf::ScalarType kAdamExponentDtype = igbuf::TypeCode<STORAGE::AdamExponent>::value;

inline const long long* int64Data(const igbuf::Tensor& t) { return (const long long*)t.data_ptr<int64_t>(); }

namespace instantgs { struct TrainingStorage; }

namespace STORAGE
{
struct InitialAttributes {
	igbuf::Tensor features_dc, sh_rest, scales, rotations, opacity_logits;
};
InitialAttributes CreateFromPcdCUDA(
	const igbuf::Tensor &colors, const igbuf::Tensor &dist2, const double min_dist2, const double opacity,
	const double sh_c0);
void AppendBboxFacesCUDA(igbuf::Tensor &xyz, igbuf::Tensor &features_dc, igbuf::Tensor &sh_rest,
	igbuf::Tensor &scaling, igbuf::Tensor &rotation, igbuf::Tensor &opacity, int64_t start,
	const std::vector<double> &low, const std::vector<double> &high, int64_t grid, double opacity_value);

void ZeroTensorsCUDA(const std::vector<igbuf::Tensor> &tensors);
using GatherTensors = std::pair<igbuf::Tensor, igbuf::Tensor>;

struct GatherCopy {
	GatherTensors tensors;
	GatherMode mode;
};
enum class MomentGroup { Xyz, Sh, Opacity, Scale, Rotation };
struct GatherState {
	MomentGroup group;
	GatherTensors moments, exponents;
};
struct GatherWave {
	std::vector<GatherCopy> copies;
	std::vector<GatherState> states;
};
struct GatherArgs {
	std::vector<GatherWave> waves;
	int64_t sh_rest_coefficients = 0, adam_coefficients = 0;
	unsigned int rounding_step = 0;
	bool moment_reset = false;
	igbuf::Tensor moment_reset_mask;
	int64_t moment_reset_from = 0;
};
void GatherGaussiansMappedCUDA(const GatherArgs& gather, const igbuf::Tensor &indices,
	const ShRestSourceMap &sh_rest_sources);
void CopyStorageRangeCUDA(const igbuf::Tensor &source, const igbuf::Tensor &destination, const int64_t elements,
	const bool zero_tail);
void CompactProbeTensorsCUDA(const std::vector<igbuf::Tensor> &sources, const std::vector<igbuf::Tensor> &destinations,
	igbuf::Tensor &slot, const int64_t n);
void DecayOpacityCUDA(igbuf::Tensor &opacity, const double decay, const std::vector<igbuf::Tensor> &moment_tensors);
void ResetOpacityCUDA(igbuf::Tensor &opacity, const double ceiling,
	const std::vector<igbuf::Tensor> &moment_tensors, igbuf::Tensor &slot);

void AssignProbeSlotsCUDA(igbuf::Tensor &slots, const int64_t first);

enum StorageTensor {
	kXyz, kDc, kRest, kOpacity, kScale, kRotation,
	kDensity, kFreqStats, kProbeCount, kProbeLossgrad, kProbeSlot,
	kXyzMoments, kXyzExponents, kShRest, kShExponents, kOpacityMoments, kOpacityExponents,
	kScaleMoments, kScaleExponents, kRotationMoments, kRotationExponents, kStorageTensorCount
};
using StorageTensors = std::array<igbuf::Tensor, kStorageTensorCount>;

inline bool probeSlotIndexed(StorageTensor slot)
{
	return slot == kProbeCount || slot == kProbeLossgrad;
}

// Gathers write only the active coefficients of the SH records, so every buffer of them starts as zeros.
inline bool shRecords(StorageTensor slot)
{
	return slot == kRest || slot == kShRest || slot == kShExponents;
}

struct StorageView {
	igbuf::Tensor view;
	StorageTensor tensor;
};

// A scratch buffer serves tensors that share a per-Gaussian shape, dtype and Adam state slot.
struct ScratchKey {
	std::vector<int64_t> shape;
	igbuf::ScalarType dtype;
	StorageTensor state_tensor;
	auto tied() const { return std::tie(shape, dtype, state_tensor); }
	bool operator<(const ScratchKey& other) const { return tied() < other.tied(); }
	bool operator==(const ScratchKey& other) const { return tied() == other.tied(); }
	bool operator!=(const ScratchKey& other) const { return tied() != other.tied(); }
};
using ScratchTensors = std::map<ScratchKey, igbuf::Tensor>;
ScratchKey scratchKey(std::vector<int64_t> shape, igbuf::ScalarType dtype,
	StorageTensor state_tensor = kStorageTensorCount);
ScratchKey scratchKey(const igbuf::Tensor& tensor, StorageTensor state_tensor = kStorageTensorCount);

struct GatherAdamField {
	MomentGroup group;
	bool moments;
};

struct GatherTensor {
	StorageTensor tensor;
	std::variant<GatherMode, GatherAdamField> field;
};

struct GatherGroup {
	ScratchKey scratch_key;
	std::vector<GatherTensor> tensors;
};

struct GatherStorageTensor {
	StorageTensor tensor;
	igbuf::Tensor source;
};

struct GatherRotation {
	ScratchKey scratch_key;
	igbuf::Tensor first;
	std::vector<GatherStorageTensor> tensors;
};

struct GatherRequest {
	const std::vector<GatherGroup>* groups;
	size_t waves;
	bool skip_moments;
	int64_t adam_coefficients, parameter_coefficients;
	bool moment_reset;
	igbuf::Tensor moment_reset_mask;
	int64_t moment_reset_from;
	unsigned int rounding_step;
};

struct PreparedGather {
	GatherArgs args;
	std::vector<GatherRotation> rotation;
};

PreparedGather prepareGather(const instantgs::TrainingStorage& storage, const GatherRequest& request,
	bool reblock_only);
void gatherGaussians(instantgs::TrainingStorage& storage, PreparedGather gather, const igbuf::Tensor& indices,
	const ShRestSourceMap& sh_rest_sources);
void compactProbeTensors(instantgs::TrainingStorage& storage, int64_t gaussian_count);

}

namespace instantgs {

struct RetainedStatistics {
	bool structure, densification;
};

struct TrainingStatistics {
	igbuf::Tensor densification_statistics, freq_stats, probe_count, probe_lossgrad_sum, probe_slot;
};

struct RasterModelBindings {
	GaussianParameters parameters;
	TrainingStatistics statistics;
	MainAdamTensors adam;
	ShAdamTensors sh;
};

struct TrainingGaussians {
	TrainingStorage& storage;
	const RasterModelBindings& model;
	MainAdamSteps& adam;
	int64_t live;
	bool probes;
};

struct GatherGroups {
	std::vector<STORAGE::GatherGroup> groups;
	size_t waves = 0;
};

struct TrainingStorage {
	STORAGE::StorageTensors tensors;
	STORAGE::ScratchTensors scratch;
	std::vector<STORAGE::StorageView> bindings;
	MainAdamSteps adam;
	igbuf::Tensor opacity, empty_indices;
	int64_t gaussian_count, capacity, probe_slots_used, moments_zeroed_step = 0;
	int64_t limit = 0; // Most Gaussians a density event may leave.
	RasterModelBindings raster_bindings;
	igbuf::Tensor optimizer_prune_workspace;
	bool probes;
	std::map<std::pair<bool, bool>, GatherGroups> gather_groups;

	const GatherGroups& gather(RetainedStatistics retain);
	void markOptimizerPrune(igbuf::Tensor prune, const igbuf::Tensor& parents, int64_t iteration, double prune_fraction,
		double min_opacity, float denominator_floor, bool release);
};

struct StorageSettings {
	double probe_split_ratio_threshold, adam_beta1, adam_beta2, adam_eps, feature_lr, feature_rest_lr, opacity_lr;
};

std::shared_ptr<TrainingStorage> createTrainingStorage(const GaussianParameters& model, const StorageSettings& settings,
		RetainedStatistics statistics, int64_t initial_capacity, int64_t limit, const std::vector<double>& xyz_lr,
		const std::vector<double>& scaling_lr, const std::vector<double>& rotation_lr);
void addInitialGaussians(TrainingStorage& storage, int degree, bool sample_bbox_faces, const igbuf::Tensor& points);
TrainingGaussians trainingGaussians(TrainingStorage& storage);
void releaseParameterScratch(TrainingStorage& storage);
int64_t growStorage(TrainingStorage& storage, int64_t old_capacity, int64_t need, int64_t gaussian_count,
		int64_t probe_slots_used);
void rebindGaussians(TrainingStorage& storage, int64_t live, int64_t probe_slots_used);
void rebindDensityGaussians(TrainingStorage& storage, int64_t live);
std::vector<igbuf::Tensor> momentTensors(const STORAGE::StorageTensors& tensors, int64_t gaussian_count);
STORAGE::GatherRequest historyGatherRequest(TrainingStorage& storage, RetainedStatistics retain, int64_t coefficients,
		int64_t iteration);

}
