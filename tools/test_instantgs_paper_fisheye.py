"""Compare native training before/after enabling the InstantGS paper backend.

    python3 tools/test_instantgs_paper_fisheye.py fisheye-check
    python3 tools/test_instantgs_paper_fisheye.py native-check --native
    python3 tools/test_instantgs_paper_fisheye.py ab-check --scene ab-scene

Default fixtures use real fisheye projections of a synthetic coloured surface.
With --scene we instead relabel cameras on private copies of the ab-scene
COLMAP model. That exercises dispatch and parity on real images, not lens
accuracy. The source images, reconstruction and training logs stay untouched.
"""

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import zlib


FALLBACK = "[instantgs-paper] native camera fallback"
OPENCV, FISHEYE, RADIAL_FISHEYE = 4, 5, 9
CAMERA = struct.Struct("<iiQQ8d")


def write_png(path, width, height, rows):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    pixels = b"".join(b"\0" + row for row in rows)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b""))


def synthetic(scene, model, mixed, scale=1):
    width, height = 256*scale, 192*scale
    images = scene / "images"
    images.mkdir()
    # RADIAL_FISHEYE and OPENCV share a distortion tier. The mixed scene
    # checks that all camera models are examined, including the second one.
    cameras = [(1, OPENCV if mixed else FISHEYE, 174., 167., 126., 95.),
               (2, RADIAL_FISHEYE if mixed else FISHEYE, 156., 156. if mixed else 164., 131., 98.)]
    cameras = [(cid, kind, fx*scale, fy*scale, cx*scale, cy*scale)
               for cid, kind, fx, fy, cx, cy in cameras]
    with (model / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(cameras)))
        for cid, kind, fx, fy, cx, cy in cameras:
            if kind == RADIAL_FISHEYE:
                f.write(struct.pack("<iiQQ5d", cid, kind, width, height, fx, cx, cy, -.025, .004))
            else:
                f.write(CAMERA.pack(cid, kind, width, height, fx, fy, cx, cy, -.025, .004, 0., 0.))
    points = [((i - 19.5) * .079, (j - 14.5) * .079, .14 * math.sin(.3*i + .4*j),
               45 + i*5, 40 + j*7, 205 if (i//4 + j//4) % 2 else 65)
              for j in range(30) for i in range(40)]
    with (model / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(points)))
        for i, point in enumerate(points, 1):
            f.write(struct.pack("<Q3d3BdQ", i, *point, 0., 0))
    with (model / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", 16))
        for i in range(16):
            cid, kind, fx, fy, cx, cy = cameras[i // 8]
            angle = math.tau * i / 16
            tx, ty, tz = .32*math.cos(angle), .23*math.sin(angle), 3.3 + .08*math.cos(2*angle)
            name = f"view-{i:02d}.png"
            f.write(struct.pack("<i7di", i+1, 1., 0., 0., 0., tx, ty, tz, cid))
            f.write(name.encode() + bytes(9))  # NUL and no point observations
            rows = [bytearray([18, 24, 31] * width) for _ in range(height)]
            for x, y, z, r, g, b in points:
                u, v = (x + tx)/(z + tz), (y + ty)/(z + tz)
                radius = math.hypot(u, v)
                a = radius if kind == OPENCV else math.atan(radius)
                d = (a/radius if radius else 1.) * (1 - .025*a*a + .004*a**4)
                px, py = int(cx + fx*u*d), int(cy + fy*v*d)
                margin = 2 * scale
                if margin <= px < width-margin and margin <= py < height-margin:
                    for row in rows[py-margin:py+margin]:
                        row[3*(px-margin):3*(px+margin)] = bytes((r, g, b)) * (2*margin)
            write_png(images / name, width, height, rows)
    return images, 16


def ab_scene(source, model, mixed):
    original = source / "sparse/0"
    with (original / "cameras.bin").open("rb") as f, (model / "cameras.bin").open("wb") as out:
        count, = struct.unpack("<Q", f.read(8))
        if count < 2:
            raise ValueError("ab-scene requires at least two OPENCV cameras")
        out.write(struct.pack("<Q", count))
        for i in range(count):
            cid, kind, w, h, *params = CAMERA.unpack(f.read(CAMERA.size))
            if kind != OPENCV:
                raise ValueError(f"Expected OPENCV camera {cid} in ab-scene")
            if not mixed or i:
                kind = FISHEYE
                params[4:] = [-.025, .004, 0., 0.]
            out.write(CAMERA.pack(cid, kind, w, h, *params))
    for name in ("images.bin", "points3D.bin"):
        shutil.copyfile(original / name, model / name)
    with (model / "images.bin").open("rb") as f:
        views, = struct.unpack("<Q", f.read(8))
    return source / "images", views


def train(args, scene, images, views, binary, new):
    tag = scene.name + ("-paper" if new else "-before")
    out = args.output / tag
    cmd = [
        str(binary), "train", "3dgs", "--data", str(scene), "--data-format", "colmap",
        "--colmap-recon-dir", "sparse/0", "--image-dir", str(images),
        "--output-dir-prefix", str(args.output), "--output-dir-name", tag,
        "--num-iterations", str(args.steps), "--steps-per-save", str(args.steps),
        "--train-resolution-divisor", "2.5" if args.scene else "1", "--train-batch-size", "2",
        "--eval-mode", "interval", "--eval-interval", "8", "--eval-lpips", "0",
        "--eval-align", "0", "--save-eval-images", "1", "--sampling-seed", "123",
        "--disable-viewer", "1", "--keep-viewer-alive", "0", "--cache-images", "cpu",
        "--cache-downscaled-images", "0", "--warp-to-pinhole", "0", "--mask-mode", "off",
        "--cap-max", "500000" if args.scene else "32768", "--refine-start-iter", "100",
        "--progressive-resolution", "0", "--progressive-splat-budget", "0",
        "--instantgs", "0" if args.native else "1", "--packed", "0",
        "--split-batch", "1" if args.native else "0", "--use-ppisp", "1",
        "--use-bilateral-grid", "0", "--use-bilateral-grid-for-geometry", "0",
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SS_INSTANTGS_", "SSPLAT_INSTANTGS_"))}
    if not args.native:
        env.update(SS_INSTANTGS_TRACE="1", SS_INSTANTGS_PAPER="1")
    log = args.output / f"{tag}.stderr"
    print(f"Running {tag}", flush=True)
    with log.open("x") as err, (args.output / f"{tag}.stdout").open("x") as stdout:
        print(shlex.join(cmd), file=stdout, flush=True)
        proc = subprocess.run(cmd, stderr=err, stdout=stdout, env=env, timeout=600)
    trace = log.read_text(errors="replace")
    if proc.returncode or (FALLBACK in trace) != (new and not args.native) or "[instantgs-paper] preset=" in trace:
        raise RuntimeError(f"{tag}: training or dispatch failed, see {log}\n{trace[-1500:]}")
    run = json.loads((out / "run.json").read_text())
    metrics = json.loads((out / "metrics.json").read_text())
    if (run["status"] != "completed" or run["final_step"] != args.steps or run["num_splats"] <= 0
            or metrics["num_eval_images"] != (views+7)//8):
        raise RuntimeError(f"{tag}: incomplete training/evaluation in {out}")
    for key in ("psnr", "ssim"):
        if (len(metrics[key]) != metrics["num_eval_images"]
                or not all(math.isfinite(x) for x in metrics[key] + [metrics["avg_" + key]])):
            raise RuntimeError(f"{tag}: invalid {key}")
    return dict(steps=run["final_step"], splats=run["num_splats"], fallback=FALLBACK in trace,
                psnr=metrics["psnr"], ssim=metrics["ssim"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for scenes, logs and training outputs")
    parser.add_argument("--scene", type=Path, help="optional two-camera binary COLMAP ab-scene")
    parser.add_argument("--before", type=Path, default=Path("build/spirula-before-paper"))
    parser.add_argument("--binary", type=Path, default=Path("build/spirula"))
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--native", action="store_true", help="test the normal Spirula path with all InstantGS flags off")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    for binary in (args.before, args.binary):
        if not binary.is_file() or not os.access(binary, os.X_OK):
            parser.error(f"Cannot execute {binary}")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    for mixed in (False, True):
        scene = args.output / ("mixed" if mixed else "fisheye")
        model = scene / "sparse/0"
        model.mkdir(parents=True)
        images, views = (ab_scene(args.scene.resolve(), model, mixed) if args.scene
                         else synthetic(scene, model, mixed))
        a = train(args, scene, images, views, args.before.resolve(), False)
        b = train(args, scene, images, views, args.binary.resolve(), True)
        # Compare individual views so the supported camera cannot mask errors
        # on the fisheye view. Allow small changes from CUDA atomic reductions.
        delta = {k: max(abs(x-y) for x, y in zip(a[k], b[k])) for k in ("psnr", "ssim")}
        passed = a["splats"] == b["splats"] and delta["psnr"] <= .05 and delta["ssim"] <= .002
        results[scene.name] = dict(before=a, paper=b, max_delta=delta, passed=passed)
        (args.output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print(f"{scene.name}: {delta} passed={passed}", flush=True)
    if not all(r["passed"] for r in results.values()):
        raise SystemExit("Native camera regression, see results.json")
    print("instantgs_paper_fisheye PASS")


if __name__ == "__main__":
    main()
