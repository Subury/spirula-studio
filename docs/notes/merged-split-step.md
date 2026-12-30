# Merged split steps (`gpu_kernels instant`)

With `split_batch`, a step of several images renders them one at a time so that
only one image's rasterizer state is on the device. The `classic` kernels then
project every image's screen gradients back into per-splat accumulators
(quantized at `quantization_level` 1, so each image also requantizes them), and
sweep all splats once more to run Adam.

`gpu_kernels instant` still renders one image at a time, but leaves the screen
gradients where they are cheap to keep: one row per visible splat per image.
At the end of the step a single fused projection-backward + optimizer pass reads
every image's rows. There are no accumulators, and no requantization; the
gradient is the one the unsplit fused step computes.

Code: `engine/EngineMergedStep.cpp` keeps the rows, `core/FusedPassTable.h` is
their layout, and `kernels/optim/FusedProjectionBwdOptim.cu` holds
`fused_projection_bwd_keep_pass` and `fused_projection_bwd_optimizer_passes`.
The kernel walks one image's rows after another for each splat. With no kept
passes it runs as before.

## When it applies

`_resolve_split_vs_fpbo` (engine/EngineDataManager.cpp) decides per step. All of
these must hold, otherwise the step takes the classic path:

- the CUDA backend (Vulkan returns false from
  `fused_projection_bwd_passes_supported`);
- `split_batch`, `use_fused_proj_bwd_optim` and `packed`, with `3dgs` or `mip`;
- one camera model and distortion tier over the training images, because the
  update's kernel is compiled for one. Image sizes may differ. Images split into
  faces count as pinholes;
- a run that has not already left the fused optimizer layout, which includes one
  resumed from a checkpoint in the split layout.

## Memory

A kept row takes 44 bytes: 10 floats and a camera index. Each image also takes
4 bytes per splat for the index of its first row. The last image's gradients are
scaled where the rasterizer left them, so they are not copied.

The rows may take as much as the accumulators they replace (73 bytes per splat
at `quantization_level` 1 with SH degree 3). A step that goes over finishes, and
the run then uses the classic path for good, since the optimizer state converts
one way only (`engine_leave_fused_path`). `SS_MERGED_STEP_MB` sets another limit
in MiB, and `SS_MERGED_STEP_LOG=1` prints what every step kept.

`merged_step_bench` times both kinds of step on a synthetic 4K scene.
