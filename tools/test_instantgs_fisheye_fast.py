"""Exercise opt-in direct fisheye training on synthetic COLMAP views."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess

from test_instantgs_paper_fisheye import synthetic, FALLBACK


def check_sort_order(src=Path(__file__).resolve().parent.parent / "src"):
    """The trainer must draw a fisheye in the order the compiled renderer does."""
    generated = (src / "generated/primitive_3dgs.cuh").read_text()
    for lens in ("none", "opencv", "prism"):
        body = generated.split(f" projection_3dgs_fisheye_{lens}(", 1)[1].split("\ninline ", 1)[0]
        order = [x for x in re.findall(r"\*sorting_depth_\d+ = (.+);", body) if x != "0.0f"]
        pattern = r"(\w+) \* \1 \* \1 \* \1 \+ 0\.001953125f \* (\w+) \* \2"
        if len(order) != 1 or not re.fullmatch(pattern, order[0]):
            raise RuntimeError(f"Update fishSortDepth: the {lens} renderer now sorts by {order}")
    lens = (src / "kernels/instantgs/paper/ig/rasterizer/fisheye.cuh").read_text()
    if "sqrtf(sqrtf(z2*z2+0.001953125f*r2*r2))" not in lens:
        raise RuntimeError("fishSortDepth no longer matches src/generated/primitive_3dgs.cuh")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/spirula"))
    parser.add_argument("--long", action="store_true", help="5000 updates with RGB grid and calibration")
    args = parser.parse_args()
    check_sort_order()
    base = args.output.resolve()
    base.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SS_INSTANTGS_", "SSPLAT_INSTANTGS_"))}
    flags = dict(SS_INSTANTGS_PAPER="1", SS_INSTANTGS_FISHEYE="1", SS_INSTANTGS_TRACE="1")
    env.update(flags)
    report = {}
    for mixed in (False, True):
        label = "mixed" if mixed else "fisheye"
        root = base / label
        model = root / "sparse/0"
        model.mkdir(parents=True)
        # The first Quality pyramid level downsamples each axis by eight.
        synthetic(root, model, mixed, scale=2 if args.long else 1)
        steps = "5000" if args.long else "1000"
        cmd = [str(args.binary.resolve(strict=True)), "train", "3dgs", "--data", str(root),
               "--data-format", "colmap", "--colmap-recon-dir", "sparse/0", "--image-dir", "images",
               "--output-dir-prefix", str(root), "--output-dir-name", "model", "--train-resolution-divisor", "1",
               "--num-iterations", steps, "--steps-per-save", steps, "--cap-max", "1000000",
               "--train-batch-size", "8" if args.long else "4", "--eval-mode", "interval", "--eval-interval", "8",
               "--eval-lpips", "0", "--eval-align", "0", "--save-eval-images", "1", "--sampling-seed", "123",
               "--disable-viewer", "1", "--keep-viewer-alive", "0", "--cache-images", "cpu",
               "--cache-downscaled-images", "0", "--warp-to-pinhole", "0", "--mask-mode", "off",
               "--progressive-resolution", "0", "--progressive-splat-budget", "0", "--instantgs", "1",
               "--instantgs-compact", "0.25", "--ssim-lambda", "0.65", "--packed", "0", "--quantization-level", "0",
               "--instantgs-graph", "0", "--use-ppisp", "1", "--use-bilateral-grid", str(int(args.long)),
               "--use-bilateral-grid-for-geometry", "0", "--use-calib-warp", str(int(args.long)),
               "--viewer-kernel-fraction", "0", "--split-batch", "0"]
        path = root / "train.log"
        with path.open("x") as log:
            print(*(k+"="+v for k,v in flags.items()),shlex.join(cmd), file=log, flush=True)
            status = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=600)
        text = path.read_text(errors="replace")
        required = [f"accelerated fisheye={7 if mixed else 14}/14", "PPISP updated=14/14",
                    "updates=5000" if args.long else "updates=999"]
        if args.long:
            required += ["Bilagrid updated=14/14", "CalibWarp updated=14/14"]
        if status.returncode or FALLBACK in text or any(x not in text for x in required):
            raise RuntimeError(f"Expected accelerated training. See {path}\n{text[-1500:]}")
        m = json.loads((root / "model/metrics.json").read_text())
        run = json.loads((root / "model/run.json").read_text())
        assert run["status"] == "completed" and run["final_step"] == int(steps)
        assert run["num_splats"] > 0 and m["num_eval_images"] == 2
        assert all(math.isfinite(x) for x in m["psnr"] + m["ssim"])
        assert m["avg_ssim"] > 0 and m["avg_psnr"] > 10
        report[label] = dict(updates=5000 if args.long else 999, splats=run["num_splats"],
                             psnr=m["psnr"], ssim=m["ssim"], seconds=m["training_time"])
        print(label, report[label], flush=True)
    (base / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
