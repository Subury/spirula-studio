"""Compare native CUDA 3DGS eager training, graph replay and overflow recovery.

Run on Linux with a binary COLMAP scene containing multiple intrinsics:
    python tools/test_instantgs_graph.py ab-scene graph-check --binary build/spirula
"""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess

import numpy as np


STEPS = 32
INTERVAL = 8
CASES = {
    "eager": {},
    "graph": {"SS_INSTANTGS_GRAPH": "1"},
    "overflow": {"SS_INSTANTGS_GRAPH": "1", "SS_INSTANTGS_GRAPH_PAIRS": "1"},
}
# Floating point reductions need not be bitwise reproducible across processes.
METRIC_LIMIT = {"psnr": 0.05, "ssim": 0.001, "l1": 0.0006}
PLY_LIMIT = {"xyz": 0.0003, "f_dc": 0.002, "f_rest": 0.00025,
             "opacity": 0.008, "scale": 0.007, "rot": 0.001}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_scene(scene):
    model = scene / "sparse/0"
    # COLMAP binary model IDs, in the same order as ColmapParser.cpp.
    sizes = (3, 4, 4, 5, 8, 8, 12, 5, 4, 5, 12, 16, 4, 5, 3, 4, 6, 2)
    cameras = {}
    with (model / "cameras.bin").open("rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid, kind, _, _ = struct.unpack("<iiQQ", f.read(24))
            require(0 <= kind < len(sizes), f"Unsupported camera model {kind}")
            values = struct.unpack(f"<{sizes[kind]}d", f.read(8 * sizes[kind]))
            cameras[cid] = values[:3 if kind in (0, 2, 3, 8, 9, 12, 14) else 4]
    images = []
    with (model / "images.bin").open("rb") as f:
        for _ in range(struct.unpack("<Q", f.read(8))[0]):
            cid = struct.unpack_from("<i", f.read(64), 60)[0]
            name = bytearray()
            while (ch := f.read(1)) != b"\0":
                require(ch, "Truncated COLMAP image record")
                name.extend(ch)
            images.append((bytes(name), cid))
            f.seek(24 * struct.unpack("<Q", f.read(8))[0], 1)
    train = [cameras[c] for i, (_, c) in enumerate(sorted(images)) if i % INTERVAL]
    require(len(set(train)) >= 2, "Need different intrinsics in the training split")
    print(f"{len(train)} training images, {len(set(train))} intrinsics, "
          f"{len(images) - len(train)} evaluation images", flush=True)
    return len(images) - len(train)


def read_ply(path):
    props = []
    count = 0
    with path.open("rb") as f:
        require(f.readline().strip() == b"ply" and
                f.readline().strip() == b"format binary_little_endian 1.0", f"Bad PLY: {path}")
        for line in f:
            tokens = line.split()
            if tokens[:2] == [b"element", b"vertex"]:
                count = int(tokens[2])
            elif tokens[:1] == [b"property"]:
                require(tokens[1] == b"float", f"Unexpected PLY property: {line!r}")
                props.append(tokens[2].decode("ascii"))
            elif tokens == [b"end_header"]:
                break
        else:
            raise RuntimeError(f"Missing PLY header terminator: {path}")
        offset = f.tell()
    require(count > 0 and path.stat().st_size == offset + 4 * count * len(props),
            f"Empty or truncated PLY: {path}")
    values = np.memmap(path, dtype="<f4", mode="r", offset=offset, shape=(count, len(props)))
    require(np.isfinite(values).all(), f"Non-finite PLY attribute: {path}")
    return props, values


def check_trace(name, text, log):
    launches = [tuple(map(int, item)) for item in re.findall(
        r"\[instantgs\] graph launch step=(\d+) commits=(\d+) updates=(\d+)", text)]
    overflows = [tuple(map(int, item)) for item in re.findall(
        r"\[instantgs\] graph overflow step=(\d+) count=(\d+) limit=(\d+)", text)]
    require("[instantgs] graph fallback" not in text, f"Unsupported graph path: {log}")
    require(all(10 < step < STEPS and step % 10 for step, _, _ in launches + overflows),
            f"Graph ran on an eager-only step: {log}")
    if name == "eager":
        require(not launches and not overflows, f"Graph active in baseline: {log}")
    elif name == "graph":
        require(len(launches) >= 4 and launches[-1][1] >= 4 and launches[-1][2] >= 3,
                f"Insufficient graph updates: {launches} ({log})")
    else:
        require(not launches and overflows and all(n > limit == 1 for _, n, limit in overflows),
                f"Expected only forced graph overflow: {log}")
    return dict(launch_traces=len(launches), overflow_traces=len(overflows),
                traced_updates=launches[-1][2] if launches else None)


def run(args, name, settings, eval_count):
    out = args.output / name
    cmd = [
        str(args.binary), "train", "3dgs", "--data", str(args.scene),
        "--data-format", "colmap", "--image-dir", str(args.scene / "images"),
        "--colmap-recon-dir", "sparse/0", "--output-dir-prefix", str(args.output),
        "--output-dir-name", name, "--train-resolution-divisor", str(args.divisor),
        "--instantgs", "1", "--packed", "0", "--bin-tile-size", "16",
        "--train-batch-size", "2", "--cache-images", "cpu", "--sampling-seed", "123",
        "--num-iterations", str(STEPS), "--steps-per-save", str(STEPS),
        "--cap-max", str(args.cap), "--eval-mode", "interval", "--eval-interval", str(INTERVAL),
        "--eval-lpips", "0", "--eval-align", "0", "--disable-viewer", "1",
        "--keep-viewer-alive", "0", "--cache-downscaled-images", "0", "--mask-mode", "off",
        "--progressive-resolution", "0", "--progressive-splat-budget", "0",
        "--refine-start-iter", "100", "--refine-every", "50", "--refine-stop-iter", "300",
        "--refine-stop-num-iter", "100", "--min-relocate-fraction", "0.02",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SS_INSTANTGS_")
           and k not in ("SS_PROFILE", "SS_BILAGRID_PROFILE")}
    overrides = {"SS_BILAGRID_BWD": "off", "SS_INSTANTGS_TRACE": "1", **settings}
    # Share the seed and all optimizer moments. Independently initialized
    # 3DGS runs can drift even with the same image sampler seed.
    seed = args.output / "seed"
    if name == "eager":
        init = cmd.copy()
        init[init.index("--output-dir-name") + 1] = seed.name
        init[init.index("--num-iterations") + 1] = "8"
        init += ["--save-full-checkpoint", "1"]
        with (args.output / "seed.log").open("x") as f:
            subprocess.run(init, stdout=f, stderr=subprocess.STDOUT,
                           env={**env, **overrides}, check=True)
    cmd += ["--resume", str(seed)]
    log = args.output / f"{name}.log"
    print(f"Running {name} ({log})", flush=True)
    with log.open("x") as f:
        print(shlex.join([f"{k}={v}" for k, v in overrides.items()] + cmd), file=f, flush=True)
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={**env, **overrides})
    text = log.read_text(errors="replace")
    require(proc.returncode == 0, f"{name} exited {proc.returncode}: {log}\n{text[-2000:]}")
    trace = check_trace(name, text, log)

    record = json.loads((out / "run.json").read_text())
    metrics = json.loads((out / "metrics.json").read_text())
    cfg = json.loads((out / "config.json").read_text())
    require(record["start_step"] == 8 and record["backend"] == "cuda" and record["status"] == "completed"
            and record["final_checkpoint"] and record["final_step"] == STEPS,
            f"Incomplete CUDA run: {record}")
    require(cfg["instantgs"] and not cfg["packed"] and not cfg["split_batch"]
            and cfg["train_batch_size"] == 2 and cfg["bin_tile_size"] == 16
            and cfg["sampling_seed"] == 123 and cfg["refine_start_iter"] > STEPS,
            f"Unexpected resolved settings: {out / 'config.json'}")
    require(metrics["num_eval_images"] == eval_count, f"Wrong evaluation split: {out}")
    for key, value in metrics.items():
        require(np.isfinite(value).all(), f"Non-finite metric {key}: {out}")
    for key in METRIC_LIMIT:
        require(len(metrics[key]) == eval_count, f"Missing {key} views: {out}")
    props, ply = read_ply(out / f"{name}.ply")
    # The exporter can filter invalid or nearly transparent splats.
    require(0 < len(ply) <= record["num_splats"], f"Wrong PLY vertex count: {out}")
    row = dict(name=name, final_step=record["final_step"], splats=record["num_splats"],
               vertices=len(ply), eval_views=eval_count, training_s=metrics["training_time"],
               engine_mib=metrics["engine_vram"], **trace,
               **{k: metrics["avg_" + k] for k in METRIC_LIMIT})
    print(json.dumps(row), flush=True)
    return row, metrics, props, ply


def compare(reference, candidate):
    base, a, props, x = reference
    row, b, actual, y = candidate
    name = row["name"]
    require(base["splats"] == row["splats"] and props == actual and x.shape == y.shape,
            f"{name}: splat count or PLY layout differs from eager")
    errors = {}
    for key, limit in METRIC_LIMIT.items():
        mae = float(np.mean(np.abs(np.asarray(a[key]) - b[key])))
        errors[key] = max(mae, abs(base[key] - row[key]))
    # Without growth, rows stay in seed order. Check every property separately.
    sums = np.zeros(len(props), dtype=np.float64)
    for first in range(0, len(x), 32768):
        block = slice(first, first + 32768)
        sums += np.abs(x[block].astype(np.float64) - y[block]).sum(axis=0)
    for key in PLY_LIMIT:
        indexes = [i for i, p in enumerate(props)
                   if (p in ("x", "y", "z") if key == "xyz" else p == key or p.startswith(key + "_"))]
        require(indexes, f"Missing PLY attribute {key}")
        errors[key] = float(sums[indexes].max() / len(x))
    print(f"{name} vs eager, MAE: {json.dumps(errors)}", flush=True)
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--binary", type=Path, default=Path("build/spirula"))
    p.add_argument("--divisor", type=float, default=2.5)
    p.add_argument("--cap", type=int, default=500000)
    args = p.parse_args()
    args.scene = args.scene.resolve(strict=True)
    args.binary = args.binary.resolve(strict=True)
    args.output = args.output.resolve()
    eval_count = check_scene(args.scene)
    args.output.mkdir(parents=True, exist_ok=False)
    runs = {name: run(args, name, env, eval_count) for name, env in CASES.items()}
    errors = {k: compare(runs["eager"], v) for k, v in runs.items() if k != "eager"}
    limits = {**METRIC_LIMIT, **PLY_LIMIT}
    failed = [f"{name}/{k}: {v:.6g} > {limits[k]}" for name, row in errors.items()
              for k, v in row.items() if v > limits[k]]
    result = dict(runs=[run[0] for run in runs.values()], errors=errors, limits=limits, failed=failed)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    require(not failed, "\n".join(failed))
    print("PASS: graph replay and overflow recovery agree with eager training")


if __name__ == "__main__":
    main()
