#pragma once
#include "PaperBuffer.h"
#include "common/camera.h"
#include <tuple>
#include <utility>
#include <vector>

namespace instantgs {

using ImageStackIndex = std::pair<igbuf::Tensor, int64_t>;

struct Camera {
  int64_t uid;
  int image_height, image_width;
  igbuf::Tensor world_view_transform, camera_center, view_rotation;
  Calibration calibration;
  ImageStackIndex image_stack_index;
  igbuf::Tensor target;
  igbuf::Tensor mask; // [H,W], 0 where the photo is ignored, or empty
};

struct ForwardSettings {
  igbuf::Tensor background;
  float compact_box_mult;
};

struct ForwardScratch {
  igbuf::Tensor geom, binning, img, sample;

  explicit ForwardScratch(const igbuf::TensorOptions& options)
      : geom(igbuf::empty({0}, options.dtype(igbuf::kByte))),
        binning(igbuf::empty({0}, options.dtype(igbuf::kByte))),
        img(igbuf::empty({0}, options.dtype(igbuf::kByte))),
        sample(igbuf::empty({0}, options.dtype(igbuf::kByte))) {}
};

struct ActiveShDegree {
  int value = 0;
};

struct GaussianParameters {
  igbuf::Tensor xyz, opacity, scaling, rotation, dc, sh_rest;
};

struct IterationSettings {
  int batch_size;
  bool collect_frequency_stats, collect_densification_stats;
  double entropy_weight;
  bool use_sparse_adam;
  int sh_degree;
  float scale_reg;
};

struct IterationSettingsTable {
  std::vector<IterationSettings> steps;
};

using StackedCameraTransforms = std::pair<igbuf::Tensor, igbuf::Tensor>;

struct DrawShape {
  int batch, height, width;
  bool operator<(const DrawShape& other) const
  {
    return std::tie(batch, height, width) < std::tie(other.batch, other.height, other.width);
  }
};

struct CameraDraw {
  int64_t iteration;
  DrawShape shape;
  std::vector<size_t> cameras;
};

}
