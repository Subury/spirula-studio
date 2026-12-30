"""Compare CUDA rasterization, sparse Adam and fused RGB/SSIM on a COLMAP scene.

    python3 tools/benchmark_instantgs_raster.py ab-scene raster-check --binary build/spirula

The Linux runner records per-run logs, results.jsonl and held-out GT/render
pairs. The summary uses median training time, excluding final evaluation.
"""

import argparse
import json
import os
from pathlib import Path
import shlex
from statistics import median
import struct

import benchmark_instantgs as bench


PROFILES = ("grid", "native", "raster", "optimizer", "fused", "calibrated")
ADAM = ("optimizer", "fused", "calibrated")


def profile_flags(name, cache_mb):
    # The shared cached profile fixes dense projection, 16-pixel bins and
    # a 1024 MiB RGB cache. The grid toggles must cover depth and normals too.
    grid = "1" if name == "grid" else "0"
    flags = list(bench.PROFILES["cached"])
    flags[flags.index("--instantgs-cache-mb") + 1] = str(cache_mb)
    if name in ADAM:
        flags += ["--quantization-level", "0", "--use-scale-agnostic-mean", str(int(name == "calibrated")),
                  "--sh-relative-step", "0", "--use-per-splat-bias-correction", "1"]
    return [*flags, "--instantgs-graph", "0", "--use-ppisp", "1",
            "--use-bilateral-grid", grid, "--use-bilateral-grid-for-geometry", grid,
            "--viewer-kernel-fraction", "0", "--split-batch", "0", "--save-eval-images", "1"]


def raster_launcher(args, name):
    # bench.run clears SS_INSTANTGS_* before every process. Keep that isolation
    # and record the extra environment switches in a replayable launcher.
    path = args.output / f"{name}.sh"
    with path.open("x") as f:
        f.write("#!/bin/sh\nexport SS_INSTANTGS_RASTER=1\n")
        if name in ADAM:
            f.write("export SS_INSTANTGS_OPTIM=1\n")
        if name in ("fused", "calibrated"):
            f.write("export SS_INSTANTGS_FUSED_LOSS=1\n")
        f.write(f'exec {shlex.quote(str(args.binary))} "$@"\n')
    path.chmod(0o700)
    return path


def check_run(args, name, row):
    tag = row["tag"]
    traces = "\n".join(row["traces"])
    for direction in ("forward", "backward"):
        marker = f"[instantgs] raster {direction}"
        if (marker in traces) != (name in ("raster", *ADAM)):
            raise RuntimeError(f"Unexpected {direction} raster dispatch in {tag}.log")
    if ("[instantgs] sparse Adam" in traces) != (name in ADAM):
        raise RuntimeError(f"Unexpected optimizer dispatch in {tag}.log")
    if ("[instantgs] fused RGB + 3x3 SSIM" in traces) != (name in ("fused", "calibrated")):
        raise RuntimeError(f"Unexpected loss dispatch in {tag}.log")
    if name in ADAM and not all(
            any(f"[instantgs] {key}" in s and "direct=1" in s for s in row["traces"])
            for key in ("raster forward", "raster backward", "sparse Adam")):
        raise RuntimeError(f"Missing direct gradient path in {tag}.log")
    if "[instantgs] graph launch" in traces:
        raise RuntimeError(f"Unexpected graph launch in {tag}.log")
    if args.cache_mb and args.steps >= args.train_views and "RGB cache first hit" not in traces:
        raise RuntimeError(f"No RGB cache hits in {tag}.log")
    cfg = json.loads((args.output / tag / "config.json").read_text())
    expected = dict(use_bilateral_grid=name == "grid", use_bilateral_grid_for_geometry=name == "grid",
                    use_ppisp=True, instantgs_graph=False, packed=False, split_batch=False,
                    train_batch_size=2, viewer_kernel_fraction=0, instantgs_cache_mb=args.cache_mb)
    for key, value in expected.items():
        if cfg[key] != value:
            raise RuntimeError(f"Unexpected {key} in {tag} ({cfg[key]} vs {value})")
    if row["eval_views"] != args.eval_views or row["train_s"] <= 0:
        raise RuntimeError(f"Invalid split or timing for {tag}")
    for kind in ("gt", "render"):
        for i in range(args.eval_views):
            image = args.output / tag / f"eval-{kind}-{i:05d}.png"
            if not image.is_file() or not image.stat().st_size:
                raise RuntimeError(f"Missing evaluation image {image}")


def summarize(rows):
    data = {}
    for name, runs in rows.items():
        stats = {k: median(r[k] for r in runs)
                 for k in ("train_s", "wall_s", "rss_mib", "engine_mib", "psnr", "ssim", "splats")}
        stats["steps_per_s"] = runs[0]["steps"] / stats["train_s"]
        stats["runs"] = len(runs)
        data[name] = stats
    if "native" in data:
        base = data["native"]
        for stats in data.values():
            stats["speedup_vs_native"] = base["train_s"] / stats["train_s"]
            stats["delta_psnr"] = stats["psnr"] - base["psnr"]
            stats["delta_ssim"] = stats["ssim"] - base["ssim"]
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--binary", type=Path, default=Path("build/spirula"))
    p.add_argument("--profiles", nargs="+", choices=PROFILES, default=list(PROFILES[:3]))
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--cap", type=int, default=500000)
    p.add_argument("--cache-mb", type=int, default=1024)
    args = p.parse_args()
    if min(args.steps, args.repeat, args.cap) < 1:
        p.error("--steps, --repeat and --cap must be positive")
    args.scene, args.output, args.binary = args.scene.resolve(), args.output.resolve(), args.binary.resolve()
    args.divisor = 2.5
    if not args.binary.is_file() or not os.access(args.binary, os.X_OK):
        p.error(f"Cannot execute {args.binary}")
    with (args.scene / "sparse/0/images.bin").open("rb") as f:
        count, = struct.unpack("<Q", f.read(8))
    if count < 3 or args.cache_mb < 0:
        p.error("Need at least 3 views and a nonnegative cache budget")
    args.eval_views = (count + 7) // 8
    args.train_views = count - args.eval_views
    args.output.mkdir(parents=True, exist_ok=False)

    # The shared runner sanitizes modern switches. Remove legacy aliases too.
    for key in list(os.environ):
        if key.startswith("SSPLAT_INSTANTGS_"):
            del os.environ[key]
    bench.PROFILES.update({name: profile_flags(name, args.cache_mb) for name in PROFILES})
    launchers = {n: raster_launcher(args, n) for n in ("raster", *ADAM) if n in args.profiles}
    rows = {name: [] for name in args.profiles}
    # bench.run supplies batch 2, interval 8, seed 123, trace, the refinement
    # schedule and all measurements. Read each appended record exactly once.
    with (args.output / "results.jsonl").open("x+") as results:
        for index, name in enumerate(args.profiles * args.repeat, start=1):
            run_args = argparse.Namespace(**vars(args))
            if name in launchers:
                run_args.binary = launchers[name]
            bench.run(run_args, name, index)
            row = json.loads(results.readline())
            check_run(args, name, row)
            rows[name].append(row)
    summary = json.dumps(summarize(rows), indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
