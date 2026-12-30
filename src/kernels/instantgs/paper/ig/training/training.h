#pragma once
#include "PaperBuffer.h"
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>
#include "scene.h"
#include "training/densification/densification.h"
#include "training/densification/statistics.h"
#include "training/densification/structure_tensor.h"
#include "training/execution.h"

namespace instantgs {

struct CompiledSchedule {
  DensityPlan density_plan;
  IterationSettingsTable settings;
  DensitySettings density;
  double ema_decay;
  std::vector<int> divisors; // Image reduction by step.
};

struct TrainingPixels {
  // Raster views of color and gradient omit the batch axis for one camera.
  // Their packed aliases retain it for the loss.
  igbuf::Tensor color, color_px2, gradient, gradient_px2;
};

struct TileOrderState {
  int64_t slot = 0;
  bool assigned = false, ready = false;

  int64_t encodedOrder() const
  {
    return assigned ? encodeTileOrder(ready ? kTileOrderReady : kTileOrderStale, slot) : kTileOrderNone;
  }
};

struct TrainingCameraBatch {
  TrainingDrawArgs draw;
  std::vector<size_t> tile_indices;
  std::vector<igbuf::Tensor> targets, masks;
  TrainingPixels pixels;
  IterationSettings settings;
  std::unique_ptr<FreqCameras> freq_cameras;
  bool downscaled_target;
  std::optional<CompiledDensityEvent> density_event;
  EmaOrder ema_order;
};

struct TrainingLossSettings {
  float c1, c2, lambda_l1, lambda_dssim, lambda_l2;
};

struct StepImages {
  std::vector<igbuf::Tensor> targets, masks; // no masks where every pixel counts
};

// Images that are not kept on the device. Steps are loaded once, in order.
struct ImageSource {
  virtual ~ImageSource() = default;
  virtual StepImages load(int64_t iteration) = 0;
  virtual double waited() const = 0;
};

struct TrainingInputs {
  std::shared_ptr<TrainingStorage> storage;
  std::shared_ptr<ActiveShDegree> sh_degree;
  igbuf::Tensor background;
  std::array<float, 3> bg_color;
  double extent;
  float compact_box_mult;
  double freq_transmittance_threshold;
  TrainingLossSettings loss;
  FreqSettings freq;
  CompiledSchedule schedule;
  uint64_t seed;
  std::vector<std::pair<int64_t, std::vector<size_t>>> batches;
  std::vector<Camera> cameras;
  StackedCameraTransforms stacked;
  std::shared_ptr<ImageSource> images;
};

struct RasterBuffers : ForwardScratch {
  explicit RasterBuffers(const igbuf::TensorOptions& options);
  void reserve(const std::vector<CameraDraw>& draws, int64_t gaussian_count, bool freq_statistics);
  const TrainingPixels& pixels(const DrawShape& shape);

  igbuf::Tensor projected_grads, cov_buffer, color, gradient;
  std::map<DrawShape, TrainingPixels> views;
};

struct CameraTiles;
struct TrainingDrawPlan;

struct TrainingState {
  TrainingState(const TrainingInputs& inputs, const TrainingGaussians& gaussians,
      std::shared_ptr<const EmaSchedule> tail);
  TrainingState(const TrainingState&) = delete;
  TrainingState& operator=(const TrainingState&) = delete;

  void train_step(size_t iteration);
  void densify_and_prune(size_t iteration);
  void finalize_training();
  void release_buffers();

  RasterBuffers buffers;
  std::shared_ptr<TrainingStorage> storage_owner;
  TrainingStorage& storage;
  GaussianParameters parameters;
  TrainingStatistics statistics;
  FreqSettings freq_settings;
  const bool probes;
  DensitySettings density_settings;
  ShAdamTensors sh_adam;
  const MainAdamTensors& adam_tensors;
  MainAdamSteps& adam;
  TrainingSceneArgs scene_args;
  const TrainingLossSettings loss;
  int64_t downscaled_release_iteration;
  std::shared_ptr<const EmaSchedule> tail;
  std::vector<TileOrderState> tile_orders;
  std::vector<size_t> freq_draws;
  std::shared_ptr<ActiveShDegree> sh_degree;
  int final_sh_degree;
  double structure_tensor_time_sec;
  std::vector<std::optional<TrainingCameraBatch>> camera_batches;
  std::shared_ptr<ImageSource> images;
  StructureTensors structure_tensors;
  spirula::paper::PPISP ppisp;
  igbuf::Tensor ppisp_accum, ppisp_grad, ppisp_corrected;
  std::vector<int> ppisp_image_ids;
  spirula::paper::Calib warp;
  spirula::paper::Grid grid;
  int warp_start = 0;
  igbuf::Tensor warp_grad, warp_hess, warp_target;
  igbuf::Tensor grid_grad, grid_accum, grid_output;
  Optimizer optimizer;
  Execution execution;

  void prepareCameraBatches(const CameraTiles& layout, const TrainingDrawPlan& draws,
      const StructureTensorCache& cache, const DensityPlan& density_plan, uint64_t seed);
  TrainingCameraBatch makeCameraBatch(const CameraDraw& draw, const CameraTiles& layout,
      const TrainingDrawPlan& draws, const StructureTensorCache& cache, const DensityPlan& density_plan, uint64_t seed);
  void loadImages(size_t iteration, TrainingCameraBatch& camera_batch);
  TrainingForwardResult render(TrainingCall& call, const TrainingCameraBatch& camera_batch);
};

std::shared_ptr<TrainingState> prepareTrainingState(TrainingInputs inputs);

}
