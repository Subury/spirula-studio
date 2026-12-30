"""Run an InstantGS paper preset through Spirula's headless CUDA trainer."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
from typing import NamedTuple


class Preset(NamedTuple):
    steps: int
    updates: int
    batch: int
    capacity: int


# The two paper presets use an exclusive endpoint. Both long presets
# count actual updates and switch from 8 views to 2 in PaperSchedule.
PRESETS = {
    "default": Preset(1000, 999, 4, 6_000_000),
    "quality": Preset(1600, 1599, 8, 7_000_000),
    "long": Preset(5000, 5000, 8, 6_500_000),
    "long80k": Preset(80000, 80000, 8, 6_500_000),
}


def correction_trace(text, module):
    match = re.search(r"\[instantgs-paper\]\s+" + re.escape(module)
                      + r"\s+updated=(\d+)/(\d+)\s+norm=(\S+)", text)
    if not match:
        raise RuntimeError(f"Missing {module} update trace")
    updated, total, norm = int(match[1]), int(match[2]), float(match[3])
    if not (0 < updated <= total and math.isfinite(norm) and norm > 0):
        raise RuntimeError(f"Invalid {module} update trace: {match[0]}")
    return dict(updated=updated, total=total, norm=norm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/spirula"))
    parser.add_argument("--preset", choices=PRESETS, default="default")
    parser.add_argument("--capacity", "--cap-max", type=int, help="override the preset's Gaussian cap")
    parser.add_argument("--bilateral-grid", type=int, choices=(0, 1), default=0,
                        help="enable the RGB bilateral grid with --preset long or long80k")
    parser.add_argument("--divisor", type=float, default=2.5)
    parser.add_argument("--cache-images", choices=("cpu", "disk"), default="cpu",
                        help="disk decodes each view as it is drawn; use it when the decoded set outgrows RAM")
    parser.add_argument("--fisheye", action="store_true",
                        help="opt in to InstantGS radial fisheye projection on supported views")
    args = parser.parse_args()
    preset = PRESETS[args.preset]
    steps = preset.steps
    long_run = args.preset in ("long", "long80k")
    if args.bilateral_grid and not long_run:
        parser.error("--bilateral-grid 1 requires --preset long or long80k")
    if args.capacity is not None and args.capacity <= 0:
        parser.error("capacity must be positive")
    scene, out = args.scene.resolve(), args.output.resolve()
    binary = args.binary.resolve(strict=True)
    if not (scene / "sparse/0/images.bin").is_file():
        parser.error("expected a COLMAP scene under sparse/0")
    out.mkdir(parents=True, exist_ok=False)
    cmd = [
        str(binary), "train", "3dgs",
        "--data", str(scene),
        "--data-format", "colmap",
        "--image-dir", "images",
        "--colmap-recon-dir", "sparse/0",
        "--output-dir-prefix", str(out),
        "--output-dir-name", "model",
        "--train-resolution-divisor", str(args.divisor),
        "--train-batch-size", str(preset.batch),
        "--cache-images", args.cache_images,
        "--num-iterations", str(steps),
        "--steps-per-save", str(steps),
        "--cap-max", str(args.capacity or preset.capacity),
        "--eval-mode", "interval",
        "--eval-interval", "8",
        "--eval-lpips", "0",
        "--eval-align", "0",
        "--disable-viewer", "1",
        "--keep-viewer-alive", "0",
        "--cache-downscaled-images", "0",
        "--mask-mode", "off",
        "--progressive-resolution", "0",
        "--progressive-splat-budget", "0",
        "--sampling-seed", "123",
        "--instantgs", "1",
        "--instantgs-compact", "0.25",
        "--ssim-lambda", "0.65",
        "--packed", "0",
        "--quantization-level", "0",
        "--instantgs-graph", "0",
        "--use-ppisp", "1",
        "--use-bilateral-grid", str(args.bilateral_grid),
        "--use-bilateral-grid-for-geometry", "0",
        "--use-calib-warp", str(int(long_run)),
        "--viewer-kernel-fraction", "0",
        "--split-batch", "0",
        "--save-eval-images", "1",
    ]
    if long_run:
        cmd += ["--calib-warp-start-iter", "1000", "--calib-warp-grid", "9",
                "--calib-warp-parallax", "0", "--calib-warp-step", "0.5",
                "--calib-warp-smooth", "0.05"]
    if args.bilateral_grid:
        cmd += ["--bilagrid-type", "ppisp", "--bilagrid-shape", "16", "16", "8",
                "--bilagrid-tv-loss-weight", "10", "--use-adagrad-bilagrid-optim", "1",
                "--bilagrid-adagrad-lr", "0.04", "--apply-ppisp-before-bilagrid", "1"]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SS_INSTANTGS_", "SSPLAT_INSTANTGS_"))}
    env.update(SS_INSTANTGS_PAPER="1", SS_INSTANTGS_TRACE="1")
    if args.fisheye:
        env.update(SS_INSTANTGS_FISHEYE="1")
    path = out / "train.log"
    with path.open("x") as log:
        print(*(f"{k}={v}" for k, v in env.items() if k.startswith("SS_INSTANTGS_")),
              shlex.join(cmd), file=log, flush=True)
        started = time.perf_counter()
        with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env) as proc:
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        wall = time.perf_counter() - started
    text = path.read_text(errors="replace")
    if proc.returncode:
        raise RuntimeError(text[-1100:])
    if "[instantgs-paper] native camera fallback" in text:
        print("Spirula used its native camera path. See", path)
        return
    if (not re.search(rf"\[instantgs-paper\] preset={args.preset} updates={preset.updates}\b", text)
            or "PPISP=1" not in text
            or "PPISP updated=" not in text):
        raise RuntimeError("Missing paper training or PPISP trace. Build with SS_IG_PAPER enabled.")
    model = out / "model"
    stats = json.loads((model / "metrics.json").read_text())
    run = json.loads((model / "run.json").read_text())
    cfg = json.loads((model / "config.json").read_text())
    assert run["status"] == "completed" and run["final_step"] == steps
    if args.preset == "long80k":
        assert "[instantgs-paper] completed=80000 " in text
        # Images past 4 Mpx keep half size until step 900. More than 576 photos stretch both starts.
        full, warp = map(int, re.search(r"full_updates=(\d+) warp_updates=(\d+)", text).groups())
        if "stretch=1.00" in text:
            assert full in (79251, 79101) and warp == 79001
        else:
            assert 0 < warp < full < 79251
    assert cfg["use_ppisp"] and not cfg["use_bilateral_grid_for_geometry"]
    assert cfg["use_bilateral_grid"] == bool(args.bilateral_grid) and cfg["use_calib_warp"] == long_run
    if long_run:
        assert cfg["calib_warp_start_iter"] == 1000 and cfg["calib_warp_grid"] == 9
        assert not cfg["calib_warp_parallax"] and math.isclose(cfg["calib_warp_step"], .5)
        assert math.isclose(cfg["calib_warp_smooth"], .05, rel_tol=1e-6)
    if args.bilateral_grid:
        assert cfg["quantization_level"] == 0 and cfg["use_adagrad_bilagrid_optim"]
        assert cfg["bilagrid_type"] == "ppisp" and cfg["bilagrid_shape"] == [16, 16, 8]
        assert cfg["bilagrid_tv_loss_weight"] == 10 and cfg["apply_ppisp_before_bilagrid"]
        assert math.isclose(cfg["bilagrid_adagrad_lr"], .04, rel_tol=1e-6)
    for name in ("gt", "render"):
        assert len(list(model.glob(f"eval-{name}-*.png"))) == stats["num_eval_images"]
    def phase(name):
        return float(re.search(r"\b" + name + r"=([0-9.]+)", text).group(1))
    assert abs(phase("training") - stats["training_time"]) < .001
    summary = dict(preset=args.preset, updates=preset.updates, train_seconds=phase("training"),
                   setup_train_export_seconds=phase("including_setup_and_export"), wall_seconds=wall,
                   rss_mib=usage.ru_maxrss/1024, sampled_device_mib=phase("sampled_device_MiB"),
                   gaussians=run["num_splats"], validation_images=stats["num_eval_images"],
                   psnr=stats["avg_psnr"], ssim=stats["avg_ssim"], l1=stats["avg_l1"])
    if long_run:
        summary["use_bilateral_grid"] = bool(args.bilateral_grid)
        summary["calib_warp"] = correction_trace(text, "CalibWarp")
        if args.bilateral_grid:
            summary["bilateral_grid"] = correction_trace(text, "Bilagrid")
    assert math.isfinite(summary["psnr"]) and 0 < summary["ssim"] <= 1
    report = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(report+"\n")
    print(report)


if __name__ == "__main__":
    main()
