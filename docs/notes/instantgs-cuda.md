# InstantGS training for CUDA 3DGS

The opt-in training profile adapts parts of [InstantGS](https://github.com/jonggul2/InstantGS)
to Spirula's camera models, loader, optimizer and image processing. It requires
the CUDA backend. The default command keeps the standard training profile.

```sh
./build/spirula train 3dgs --data /path/to/scene --instantgs 1 --train-batch-size 2
```

Keep the same iteration count, splat budget and refinement schedule when
comparing profiles. The switch sets joint batches and ordinary SSIM unless
the caller explicitly chooses other settings. It leaves the speed preset,
learning rates, growth, relocation budget, L1/L2 weights and SSIM weight alone.

## Paper presets

The separate paper backend is opt-in at build time and run time. It needs
Linux, CUDA 12 or newer, SM 80 or newer and VMM support. Training images
stay in VRAM when they need at most an eighth of what is free. Larger sets
are read, decoded and uploaded ahead of the steps that draw them.
`SS_INSTANTGS_STREAM=1` or `0` forces either. A set whose decoded pixels
outgrow RAM needs `--cache-images disk`. With CUDA 13, point SS_PAPER_CCCL at the
CUDA 12.9 include directory containing cub, thrust and cuda. The two
onesweep translation units use that version of the CUB dispatch interface.

```sh
cmake -S . -B build -DSS_IG_PAPER=ON -DSS_PAPER_CCCL=/path/to/cuda-12.9/include
cmake --build build --target spirula -j8
python3 tools/benchmark_instantgs_paper.py bucket-scene paper-repro --preset default
python3 tools/benchmark_instantgs_paper.py bucket-scene paper-repro-q --preset quality
python3 tools/benchmark_instantgs_paper.py bucket-scene long-off --preset long --bilateral-grid 0
python3 tools/benchmark_instantgs_paper.py bucket-scene long-on --preset long --bilateral-grid 1
python3 tools/benchmark_instantgs_paper.py bucket-scene stone80k --preset long80k --bilateral-grid 1
```

The wrapper sets `SS_INSTANTGS_PAPER=1`. It runs fresh headless SH3 3DGS
on RGB COLMAP views with per-view intrinsics, four OpenCV coefficients,
per-image PPISP. Default and Quality disable the grid and calibration warp. It
uses a 2.5 downscale before the schedule by default. Pass `--divisor`
to change that. The old `--instantgs-graph` switch stays off because
the paper trainer manages its own CUDA graphs, including PPISP updates,
and executes density events outside replay.

Default runs updates 1 through 999 with batches of 4 then 2. Quality runs
1 through 1599 with batches of 8 then 2. Both follow the upstream exclusive
iteration endpoint. The trainer samples up to 300k scene points for KNN
initialization. Background points, beyond both the cameras and half the cloud,
come first, up to half the sample: a dense object cloud would otherwise leave
them a few hundred. How far a step moves a Gaussian follows its distance:
from the center for one out there, since a step sized for the object barely
shifts it on screen, and from the nearest camera (to the power 0.7) for one
closer than the cameras are apart, which a full step would throw across the
image. The size that decides between cloning and splitting shrinks alike. The
trainer stores higher SH in block INT8 and decodes them once into
Spirula's FP32 buffers. `--capacity` is the most Gaussians a run may reach. Near
it, density events raise their gradient thresholds until the additions fit. Keep the model tar
alongside the PLY to retain per-image PPISP. Full optimizer resume,
depth supervision and the interactive viewer are outside these presets.

Equirectangular panoramas train as the six pinhole faces of the native
trainer, cut on the CPU from decoded pictures (`PanoramaFaces`), with one
PPISP per face. A streamed set draws the faces of a picture near each other, so
that a pass decodes it once. The log reads `accelerated panoramas=`. Other split
layouts select the native trainer.

When at least half the views are fisheyes, all presets but Default lower the
gradient thresholds of densification to a quarter, and the one for splits along
the long axis to 0.4. A fisheye has few pixels for each surface, and at the
thresholds of ordinary photos these scenes stop at half the points. Their last
fifth of the steps ignores `--instantgs-compact` and draws full footprints: a
splat near a 360 camera spans hundreds of pixels, and its cut rim is a faint
veil that only the final render shows.

Masks that only exclude pixels (`--mask-mode ignore`) are supported for every
camera. Where a mask is 0 the render is its own target, so the pixel has no
loss, and the structure tensor ignores it. Modes that learn opacity from the
mask select the native trainer.

Long performs exactly 5000 updates. The long80k preset performs 80000
from the same initialization, with a synchronized progress report every
5000 steps. Both keep Quality's transitions to full resolution at step 750
and two views at 900. The squared error weighs 5, not Quality's 50: at 50 it
all but silences SSIM, and in a long run asphalt, gravel and grass average out
to a flat color. Images past 4 Mpx start with four views, over twice as many
steps, and stay at half size until the batch drops to two. Densification ends at 900 and pruning ends at 1000.
The position, rotation and scale rates reach their final Quality values at
1600 and stay there. Extra updates refine the existing Gaussians.

Those steps draw 7200 views before densification ends: dozens of passes over a
small capture, three over 2000 photos. With more than 576 training photos,
Quality, Long and Long80k stretch every early step number by the same factor,
so that phase covers each photo 12.5 times. Learning rates, SH degrees, image
sizes, the batch switch, density events and the warp start all move together.
The last prune stays within the first three quarters of the run. The training
log prints the factor as `stretch`. A run needs 2.3 steps per photo with eight
views to fit the whole phase after stretching, or 4.6 with images past 4 Mpx.
Any step count from 1600 up is accepted.
The per-image 9 by 9 calibration warp starts at 1000. It resamples targets
in FP16 and uses the loss derivative before color backpropagation.
Parallax depth and geometry grids are disabled. When enabled, the 16 by
16 by 8 PPISP-type FP32 RGB grid runs after global PPISP and uses TV
regularization with AdaGrad. The checkpoint tar stores these corrections.
The PLY only contains the Gaussian model. Evaluation uses held-out images
without fitting a warp or image-specific color parameters to them.

By default a fisheye camera sends the entire scene through Spirula's
native initialization and training loop. The benchmark's optional
`--fisheye` flag sets `SS_INSTANTGS_FISHEYE=1` alongside
`SS_INSTANTGS_PAPER=1` for direct radial fisheye training, including
mixed pinhole and radial fisheye batches. The projection uses the angle
to the optical axis, up to four radial coefficients, two tangential and two
thin prism ones, as in `OPENCV_FISHEYE` and `THIN_PRISM_FISHEYE`. That covers
360 cameras stored as pairs of fisheyes, usually with masks. Splats are drawn in
the order of the compiled renderer, `z^4 + (x^2+y^2)^2/512` in
`src/generated/primitive_3dgs.cuh`, which `get_sorting_depth` in
`projection_utils.slang` does not match. Training in another order hides veils
that every other render shows, so `test_instantgs_fisheye_fast.py` fails when
the generated order changes. Unsupported
input warps still select the native trainer. Check the log for
`accelerated fisheye=` or `native camera fallback`.
For normal fisheye training use the existing native command
and settings. To compare a pre-change binary with a paper-enabled build, run
`python3 tools/test_instantgs_paper_fisheye.py check-fish --before /path/to/old/spirula`.
Repeat with `--native` and a fresh output name to test both binaries with
InstantGS disabled and native split batches enabled.
For a synthetic end-to-end check of direct projection, run
`python3 tools/test_instantgs_fisheye_fast.py check-fast --long`.
Use RGB images large enough for the first pyramid level. The structure
tensor filters in Quality and Long can reject very small downsampled images.

Use `summary.json` for training time, setup through transfer back into
Spirula and total process time. Wall time includes scene loading, evaluation,
PNG encoding and checkpoint output. The source and modifications are
described in [NOTICE](../../src/kernels/instantgs/paper/NOTICE).

## InstantGS training rasterizer

On a CUDA 12+ build targeting SM 80 or newer, opt in with this command.

```sh
SS_INSTANTGS_RASTER=1 SS_INSTANTGS_TRACE=1 ./build/spirula train 3dgs \
    --data /path/to/scene --instantgs 1 --instantgs-graph 0 \
    --train-batch-size 2 --split-batch 0 --packed 0 --instantgs-compact 1 \
    --viewer-kernel-fraction 0 --background-mode black --mask-mode off \
    --load-depths 0 --load-normals 0 --use-bilateral-grid 0 \
    --use-bilateral-grid-for-geometry 0 --use-ppisp 1
```

The switch applies to RGB 3DGS training. It also handles a final single
view. Disable the switch for other primitives, panoramas, masked losses,
depth, normal or distortion losses, learned splat scores and CUDA graphs.
The environment setting is process-local. Set it again to resume training.
The log prints `[instantgs] raster forward` and `[instantgs] raster backward`
once per training thread with tracing enabled.

Spirula projects the Gaussians for each OPENCV camera, including distortion
and spherical harmonics. The bridge converts pixel centers, conics, colors
and alpha to InstantGS format. The original ellipse walk emits packed
depth keys for 16×8 tiles. A CUB prefix scan and stable radix sort construct
the tile lists. One host read of the pair count sizes the buffers per step.
GPU scheduling partitions heavy tiles and chooses bucket sizes of 16,
32 or 64. Training uses the original half-precision compositing kernels
and the Tensor Core backward pass with added transmittance gradients and
Spirula contribution statistics. The native projection backward and
optimizer consume per-view screen gradients. PPISP stays downstream of the
renderer. Evaluation and the viewer keep the native path for both models.

The files in `src/kernels/instantgs/vendor` include InstantGS attribution,
license, source revision and details of the adaptations. The integration
requires neither PyTorch nor the upstream Python extension.

Build the `instantgs_raster` target with `SS_BUILD_BACKEND_TESTS=ON` to
compare forward pixels, screen gradients and densification statistics
against an independent CPU reference. To run the benchmark with a COLMAP
dataset containing `sparse/0` and `images`, choose a new output directory.

```sh
./build/instantgs_raster
python3 tools/benchmark_instantgs_raster.py ab-scene bench-1k --steps 1000
python3 tools/benchmark_instantgs_raster.py bucket-scene bench-5k \
    --profiles raster native --steps 5000 --cap 1000000 --cache-mb 9216
```

The three default profiles share PPISP. `grid` and `native` run the Spirula rasterizer
with and without the bilateral grid. `raster` switches the latter to InstantGS.
The script checks the saved settings and dispatch markers and saves the
held-out images, raw metrics and process timings.

## Direct CUDA gradients, sparse Adam and fused loss

Use a new output directory. This comparison keeps the dense projection,
PPISP, two images per step and both bilateral grids off in all four runs.

```sh
cmake --build build --target spirula instantgs_adam instantgs_raster instantgs_ssim
build/instantgs_adam
SS_INSTANTGS_OPTIM=1 build/instantgs_raster
build/instantgs_ssim
python3 tools/benchmark_instantgs_raster.py bucket-scene comparison-5k \
    --profiles raster optimizer fused calibrated --steps 5000 --cap 1000000 --cache-mb 9216
```

* `optimizer` adds `SS_INSTANTGS_OPTIM=1` to `SS_INSTANTGS_RASTER=1`.
  It sets `--quantization-level 0 --use-per-splat-bias-correction 1` to
  keep FP32 parameters and per-splat ages. It uses ordinary position Adam
  (`--use-scale-agnostic-mean 0`) and `--sh-relative-step 0`.
* `fused` adds `SS_INSTANTGS_FUSED_LOSS=1`. A 3×3 Gaussian SSIM pass also
  computes RGB L1/L2 gradients, error maps, PSNR statistics and the scalar
  loss after PPISP. Unsupported loss settings use the ordinary loss path.
  Look for `[instantgs] fused RGB + 3x3 SSIM` under `SS_INSTANTGS_TRACE=1`.
* `calibrated` restores Spirula's `--use-scale-agnostic-mean 1`. It uses
  the learned ellipsoid and projected radius to scale the two position
  moments separately. It keeps the original projective depth update.

The Adam kernel accepts one or two same-size PINHOLE or OpenCV views per
step, with separate intrinsics, distortion and poses. It needs RGB 3DGS,
SH degree 3 storage (including warmup), dense joint batches, fused projection
backward, no PCA neighbors, no SB lobes and graph capture disabled. The
session may contain more than two cameras. Evaluation keeps Spirula's native
renderer and metrics. The old standalone conversion kernels disappear from
training. Pair counting prepares the raster inputs, the rasterizer reads and
writes interleaved pixels, and projection backward consumes the compact
screen adjoints directly. Opacity adjoints also serve the visibility logic.

Each 32-splat block uses 2848 bytes for E4M3 moments with shared exponents,
stochastic rounding of square roots and a shared RGB variance per SH term.
The default betas are 0.6 and 0.9985, with epsilon 1e-8. On Ampere, the
finite FP8 codec is checked against CUDA by `instantgs_adam --fp8`. The
optimizer skips zero-gradient splats and clears relocated lanes using their
ages. Spirula controls refinement, learning rates, regularization and PPISP.

For resumption, pass `--save-full-checkpoint 1 --early-stop-restore-best 0`
and keep the same Adam environment, splat capacity and SH layout. Full
checkpoints include the quantized records, ages and opacity variance.
Use `--init-ply` to restart with a different optimizer. A PLY alone has
no Adam or PPISP state.

## Other training profile options

* Packed tile sorting puts the batch tile, the high bits of absolute depth
  and the projected row in one 64-bit key. Stable CUB sorting skips the row
  bits. Offset generation extracts the row and saves one 4-byte scratch
  value per sorted intersection. Depth keeps 20 to 32 bits. Close depths can
  tie and keep input order. Fewer than 20 bits selects the normal pair sort.
* `--instantgs-compact 1` keeps the full footprint. Values in [0.25, 1]
  scale the squared reach for tile selection on standard projected ellipses.
  At 0.25 the radius halves before tile rounding. This can discard useful
  contributions. Wraparound and exact-footprint paths keep their own bounds.
* By default joint batches use Spirula's fused projection backward and Adam update.
  Gaussian-to-view ranges use the existing projection bitmask and block
  prefix sums. External indices keep the sorted-ID search. Different image
  sizes, projection models, distortion tiers or image warps can force split
  batches. Different intrinsics alone are fine. A previously non-fused
  checkpoint keeps its SH and optimizer storage layout.
* The 3x3 SSIM kernel computes the training gradient, scalar and requested
  loss map together. Masks, saturation handling, blur tolerance and forward-only
  calls retain their original paths. Use `--perceptual-loss ssim_blur_tolerant`
  to keep the stock 3DGS perceptual loss.
* When relocation needs extra destinations, the threshold stays on the GPU
  and the first pass supplies its eligibility mask. The cost still comes
  from Spirula's existing Adam second moment.

Managed training scopes the switches to each step. Normal evaluation retains
the original sort, SSIM and footprint.

## Experimental CUDA Graph and image residency

On Linux with NVIDIA CUDA 13 and linker wrapping, try the following with a
uniform, unmasked 3DGS dataset. Choose a cache budget that leaves room for
densification. Both features are optional.

```sh
SS_INSTANTGS_TRACE=1 ./build/spirula train 3dgs --data /path/to/scene \
    --instantgs-graph 1 --instantgs-cache-mb 1024 --train-batch-size 2
```

* `--instantgs-graph 1` enables the profile, dense projection (`--packed 0`)
  and a default 16-pixel bin. Dense projection trades space for eliminating
  the visible-count readback. With many views or large scenes, check memory
  usage before increasing batch size.
* `--instantgs-cache-mb` is independent of graph mode. With `--instantgs 1`,
  it caches same-size 8-bit training images in device memory. Entries are
  scoped to the active dataset, resolution and pool generation. On a cache
  hit, the GT batch is assembled with device-to-device copies. The host data
  manager still schedules and prepares batches. Zero is the default. A small
  cache keeps a fixed subset to avoid thrashing as the sampler reshuffles.
* For ordinary steps, graph capture starts after camera and GT staging.
  Projection, intersection counting, fixed-capacity radix sorting, rendering,
  loss, backward, optimizer updates and the ordinary density statistics run
  in a single launch. Capture uses a private stream. The host records the
  current parameters each step and updates the executable with
  `cudaGraphExecUpdate`. A topology change can require re-instantiation.
* A CUDA conditional node guards the entire write path after counting.
  Unused sort slots contain maximal keys. A terminal tile offset holds the
  real count. The host checks one 64-bit count **after** the graph. Overflow
  skips the update and reruns the batch eagerly. The host still handles
  scheduling and scalar diagnostics. This path does not enqueue multiple
  steps ahead of the overflow check.
* Warm-up, timing samples, growth, pruning, changing layouts and incompatible
  batches keep the normal launch sequence. The graph needs joint FPBO, no
  image mask, no PCA, no learned score, no color-shift EMA and a standard
  black background. An incompatible sort or memory budget can disable graph
  replay. Check the trace for commits, updates, overflows and cache hits.

For a controlled Linux comparison with fixed bilateral-grid backward kernels,
use the same scene and a new output directory. The graph settings are
experimental. Fixed-capacity sorting and graph updates can cost more time
than the host waits they save.

```sh
SS_BILAGRID_BWD=off python3 tools/benchmark_instantgs.py /path/to/scene /path/to/fresh-run \
    --steps 500 --profiles packed dense graph resident cached cached resident graph dense packed
cmake --build build --target instantgs_graph
build/instantgs_graph
python3 tools/test_instantgs_graph.py /path/to/scene /path/to/graph-check
```

The end-to-end test requires NumPy and a two-intrinsics COLMAP fixture.
It compares ordinary, graph and forced-overflow steps from one shared checkpoint.
The graph unit test verifies changed parameters and exactly-once updates at
empty, full and overflowing capacity. `SS_INSTANTGS_GRAPH_PAIRS` is a diagnostic
override for these tests. Leave it unset for capacity planning from observed counts.

## Checking the profile

With a CUDA build and `SS_BUILD_BACKEND_TESTS=ON`, use the following targets.

```sh
cmake --build build --target spirula instantgs_tile instantgs_views instantgs_ssim instantgs_relocation_mask densify_parity
build/instantgs_tile --bench
SS_ISECT_BANDS=3 build/instantgs_tile
build/instantgs_views --bench
build/instantgs_ssim --bench
build/instantgs_relocation_mask
SS_INSTANTGS_PRUNE=0 build/densify_parity dump build/densify-ref.bin
SS_INSTANTGS_PRUNE=1 build/densify_parity compare build/densify-ref.bin
```

Set `SS_INSTANTGS_TRACE=1` to log the first launch of each applicable optimization.
For ablations, setting one of `SS_INSTANTGS_SORT`, `SS_INSTANTGS_VIEWS`,
`SS_INSTANTGS_SSIM` or `SS_INSTANTGS_PRUNE` to 0 disables that kernel path.
Leave the environment overrides unset for normal runs.

For a short Linux benchmark, choose a new output directory and a COLMAP
scene with `images` and `sparse/0`. Set a cap above its initial point count.

```sh
python3 tools/benchmark_instantgs.py /path/to/scene /path/to/new-output --steps 500 --cap 500000
```

The script runs stock 3DGS, joint batches with ordinary SSIM, the profile,
and the profile with compact footprints. It uses the same binary, data split,
seed, batch size and schedule. Read `results.jsonl` for timings, peak process
RSS, engine pool high-water mark and held-out metrics. Wall time includes
loading, saving and evaluation. Kernel timings alone do not predict training speed.
For a comparison that keeps the original perceptual loss, specify
`--profiles native preserve preserve native` with another output directory.
