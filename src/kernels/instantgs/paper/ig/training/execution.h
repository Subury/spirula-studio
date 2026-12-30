#pragma once
#include "PaperBuffer.h"
#include "PaperPPISP.h"
#include "PaperGrid.h"
#include "PaperCalib.h"
#include <array>
#include <cstdint>
#include <initializer_list>
#include <vector>
#include "common/batch.h"
#include "common/camera.h"
#include "common/formats.h"
#include "common/launch_graph.h"
#include "training/optimizer.h"
#include "training/densification/statistics_kernels.h"

// Tile-order state kinds; a state is slot | kind << 1.
constexpr int64_t kTileOrderNone = 0, kTileOrderStale = 1, kTileOrderReady = 2;

constexpr int64_t encodeTileOrder(int64_t kind, int64_t slot) { return slot | (kind << 1); }
constexpr int64_t tileOrderKind(int64_t state) { return state >> 1; }
constexpr int64_t tileOrderSlot(int64_t state) { return state & 1; }
constexpr int64_t tileOrderTargetSlot(int64_t state) { return tileOrderSlot(state) ^ 1; }

struct TileCacheStates
{
	std::array<int64_t, kMaxBatchViews> entries{};
};

struct PendingIteration
{
	int B = 0;
	std::vector<igbuf::Tensor> keep;
};

// The handles alias TrainingState's parameters and buffers: every writer rebinds them with set_, never assigns.
struct TrainingSceneArgs
{
	igbuf::Tensor means3D, opacity, scales, rotations, dc, sh_rest;
	igbuf::Tensor background;
	float compact_box_mult = 0.0f;
	igbuf::Tensor geomBuffer, binningBuffer, imgBuffer, sampleBuffer, projectedGradBuffer, cov2D_depth_buffer;
};

struct TrainingDrawArgs
{
	igbuf::Tensor viewmatrix, campos;
	std::vector<instantgs::Calibration> calibration;
	std::vector<int64_t> image_indices;
	int64_t single_uid = 0; // Single-view draws bypass the stacked transform index.
	int image_height = 0;
	int image_width = 0;
	int degree = 0;
	std::vector<igbuf::Tensor> tile_caches;
	igbuf::Tensor color_buffer;
	bool freq_statistics = false;
	bool abs_grad = false;
};

struct ForwardContext
{
	const TrainingSceneArgs& scene;
	const TrainingDrawArgs& draw;
	CameraImageIndices image_indices{};
	igbuf::Tensor cov2D_depth;
	int sort_capacity = 0;
	int bucket_word = 0;
	int pair_slot = -1;  // Pair readback sequence; -1 means no readback.
	int render_record = 0;
};

struct TrainingForwardStatistics
{
	igbuf::Tensor cov2D_depth, means2D_conic_opacity, visibility_filter_bits;
};

// Training-owned FP16 pixel2 views become readable after graph submission. The next draw reuses their storage.
struct TrainingForwardResult
{
	ForwardContext context;
	igbuf::Tensor projected_grads;
};

struct TrainingCall
{
	int64_t sequence = -1;
	OptimizerCheckpoint checkpoint;
	MainAdamBindArgs bind;
	TrainingSceneArgs* scene = nullptr;
	const TrainingDrawArgs* draw = nullptr;
	TileCacheStates tile_cache_states;
	launch_graph::Record loss;
	spirula::paper::PPISP ppisp;
	spirula::paper::PPISPBatch ppisp_batch;
	spirula::paper::Grid grid;
	spirula::paper::Calib warp;
	spirula::paper::CalibBatch warp_batch;
	std::vector<igbuf::Tensor> loss_targets;
	igbuf::Tensor packed_gradient, raster_gradient;
	int stats_records = 0;
	launch_graph::Record stats[kMaxFreqChunks];
	std::vector<igbuf::Tensor> stats_inputs;
};

struct ReplayLog
{
	static constexpr int kCalls = 8;
	TrainingCall calls[kCalls];
	TrainingCall* open = nullptr;
	int64_t next_sequence = 0;

	TrainingCall& at(const int64_t call) { return calls[call % kCalls]; }
};

struct Execution
{
	explicit Execution(float depth_scale, uint32_t freq_transmittance_gate)
		: depth_scale(depth_scale), freq_transmittance_gate(freq_transmittance_gate) {}
	~Execution();
	Execution(const Execution&) = delete;
	Execution& operator=(const Execution&) = delete;
	void abortReplay() noexcept;

	const float depth_scale;
	const uint32_t freq_transmittance_gate;
	int replay_device = -1;
	PendingIteration pending;
	launch_graph::List list;
	ReplayLog replay;
	launch_graph::Graph graph;
};

void DrainPairCountsCUDA(Execution& execution);
void SetPairOverflowReplayEnabledCUDA(Execution& execution, bool on);
enum class PairCountMode { CheckOnly, Consume };
void CheckPairOverflowCUDA(Execution& execution, Optimizer& optimizer, PairCountMode counts);
void logTrainingLoss(Execution& execution, TrainingCall& call, int loss_record,
	const std::vector<igbuf::Tensor>& targets, const std::vector<igbuf::Tensor>& masks,
	const igbuf::Tensor& packed_gradient, const igbuf::Tensor& raster_gradient);
void launchPendingIteration(Execution& execution);
void dropPendingIteration(Execution& execution);
void launchIteration(Execution& execution);
void launchRemainingLoss(Execution& execution);
void joinAfter(launch_graph::List& list, int first);
void recordPpispBackward(launch_graph::List& list, const TrainingCall& call);
void markForwardPending(Execution& execution, int B, std::initializer_list<const igbuf::Tensor*> owners,
	const std::vector<igbuf::Tensor>& tile_caches);
bool backwardJoinsPendingForward(Execution& execution, int B);
void launchStatistics(launch_graph::List& stats);

TrainingCall& bindTrainingStep(Execution& execution, Optimizer& optimizer, const MainAdamBindArgs& bind);
void completeTrainingStep(Execution& execution, Optimizer& optimizer);
void logTrainingStatistics(TrainingCall& call, const launch_graph::List& stats,
	std::initializer_list<const igbuf::Tensor*> inputs,
	std::initializer_list<const std::vector<igbuf::Tensor>*> camera_inputs);
void replayTrainingCalls(Execution& execution, Optimizer& optimizer, int64_t call);

TrainingForwardResult trainingForward(Execution& execution, TrainingCall& call, bool replay);
TrainingForwardStatistics geometryStatistics(const igbuf::Tensor& geomBuffer, const igbuf::Tensor& cov2D_depth, int B, int P);
igbuf::Tensor projectedGradTensor(const igbuf::Tensor& projected_grads, int64_t views, int64_t points);
void backwardAndApplyAdam(Execution& execution, const ForwardContext& c, const igbuf::Tensor& projected_grad_tensor,
	const igbuf::Tensor& raster_gradient, Optimizer& optimizer);
