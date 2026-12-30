"""Compare CUDA 3DGS training profiles on the same COLMAP scene (Linux)."""

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


PROFILES = {
    "native": [],
    "joint": ["--split-batch", "0", "--perceptual-loss", "ssim"],
    "instant": ["--instantgs", "1"],
    "compact": ["--instantgs", "1", "--instantgs-compact", "0.25"],
    "preserve": ["--instantgs", "1", "--perceptual-loss", "ssim_blur_tolerant"],
    "packed": ["--instantgs", "1", "--bin-tile-size", "16"],
    "dense": ["--instantgs", "1", "--packed", "0", "--bin-tile-size", "16"],
    "cached": ["--instantgs", "1", "--packed", "0", "--bin-tile-size", "16",
               "--instantgs-cache-mb", "1024"],
    "graph": ["--instantgs-graph", "1"],
    "resident": ["--instantgs-graph", "1", "--instantgs-cache-mb", "1024"],
}


def run(args, name, index):
    tag = f"{index:02d}-{name}"
    out = args.output / tag
    if out.exists():
        raise FileExistsError(out)
    cmd = [
        str(args.binary), "train", "3dgs", "--data", str(args.scene),
        "--data-format", "colmap", "--image-dir", str(args.scene / "images"),
        "--colmap-recon-dir", "sparse/0", "--output-dir-prefix", str(args.output),
        "--output-dir-name", tag, "--train-resolution-divisor", str(args.divisor),
        "--train-batch-size", "2", "--cache-images", "cpu",
        "--num-iterations", str(args.steps), "--steps-per-save", str(args.steps),
        "--cap-max", str(args.cap), "--eval-mode", "interval", "--eval-interval", "8",
        "--eval-lpips", "0", "--eval-align", "0", "--disable-viewer", "1",
        "--keep-viewer-alive", "0", "--cache-downscaled-images", "0",
        "--mask-mode", "off", "--progressive-resolution", "0",
        "--progressive-splat-budget", "0", "--refine-start-iter", "100",
        "--refine-every", "50", "--refine-stop-iter", str(max(300, args.steps * 3 // 5)),
        "--refine-stop-num-iter", "100", "--min-relocate-fraction", "0.02",
        "--sampling-seed", "123", *PROFILES[name],
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SS_INSTANTGS_")}
    env["SS_INSTANTGS_TRACE"] = "1"
    log = args.output / f"{tag}.log"
    print(f"Running {tag} ({log})", flush=True)
    with log.open("x") as f:
        print(shlex.join(cmd), file=f, flush=True)
        start = time.perf_counter()
        with subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env) as proc:
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        wall = time.perf_counter() - start
    text = log.read_text(errors="replace")
    if proc.returncode:
        sys.exit(text[-2000:])
    record = json.loads((out / "run.json").read_text())
    metrics = json.loads((out / "metrics.json").read_text())
    row = dict(tag=tag, steps=record["final_step"], splats=record["num_splats"],
               train_s=metrics["training_time"], wall_s=round(wall, 3),
               rss_mib=round(usage.ru_maxrss / 1024, 1),
               engine_mib=metrics["engine_vram"], eval_views=metrics["num_eval_images"],
               psnr=metrics["avg_psnr"], ssim=metrics["avg_ssim"],
               traces=[s for s in text.splitlines() if "[instantgs]" in s])
    if name in ("graph", "resident") and "[instantgs] graph launch" not in text:
        raise RuntimeError(f"No graph launches in {log}")
    if name in ("cached", "resident") and "RGB cache first hit" not in text:
        raise RuntimeError(f"No RGB cache hits in {log}")
    if (row["steps"] != args.steps or row["splats"] <= 0 or row["eval_views"] <= 0
            or not all(math.isfinite(row[k]) for k in ("psnr", "ssim", "train_s"))):
        raise RuntimeError(row)
    print(json.dumps(row), flush=True)
    with (args.output / "results.jsonl").open("a") as f:
        print(json.dumps(row), file=f)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--binary", type=Path, default=Path("build/spirula"))
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--cap", type=int, default=500000)
    p.add_argument("--divisor", type=float, default=2.5)
    p.add_argument("--profiles", nargs="+", choices=PROFILES,
                   default=["native", "joint", "instant", "compact"])
    args = p.parse_args()
    args.scene, args.binary = args.scene.resolve(), args.binary.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(exist_ok=False, parents=True)
    for i, name in enumerate(args.profiles, start=1):
        run(args, name, i)


if __name__ == "__main__":
    main()
