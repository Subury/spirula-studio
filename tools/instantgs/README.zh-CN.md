# spirula 2026.11.12-instantgs1

在原来的 2026.11.12 上加了加速训练。一个入口，两套程序：

| 命令 | 用哪个程序 | 和 2026.11.12 比 |
|---|---|---|
| `gui` `sfm` `sam` `geometry` `train` `dense` `mesh` `e57` `lidar` `encode` `partition` `marker` `export-bg` | `stock/`，官方 2026.11.12（Vulkan） | 完全相同，是同一个文件 |
| `fast` `fast-hq` | `fast/`，2026.12.15 源码 + InstantGS（CUDA） | 新增 |
| `export` `rosbag` | `fast/` | 新增 |

`mesh` 和 `export-bg` 处理加速训练的结果时，会自动改用 `fast/`，因为结果目录的结构不同。

老脚本不用改。想加速，就把训练那一行的 `train 3dgs`（或 `train 360-camera`）换成 `fast`，其他参数照旧：

```bash
docker exec spirula-dev /opt/spirula-versions/current/spirula fast \
    --data /data/<场景> --output-dir-prefix /output --output-dir-name <名字>
```

`fast-hq` 用法相同，步数是 3 倍，并校正颜色和镜头。

## 结果在哪

`/output/<名字>/<名字>.ply`。注意和原来的 `step-*.ckpt/splat.ply` 不同。

点的类型是 `mip`，文件头里有标明。

## 限制

- 只能在 NVIDIA 显卡上跑，按这台 3090 编译。
- 场景目录和 `train` 用的一样。测过的是 `spirula sfm` 输出的 COLMAP 格式（`images/` 加 `sparse/0/`）。
- 支持普通照片、鱼眼（含 360 双鱼眼）、拼接全景，遮罩只能用来排除像素。不支持的场景会直接报错，不会悄悄换成别的训练。
- 不能续训，没有网页查看器，没有深度/法线监督，也没有浮点抑制。需要这些请用 `train`。
- 加速训练里不起作用的选项，启动时会列出来。
- `fast` 的评估不算 LPIPS。

## 步数怎么定

不写 `--num-iterations` 时按 SfM 结果里的照片数算，最少 5000 步：

- 普通照片和鱼眼：每张 2.3 步，超过 400 万像素的每张 4.6 步。
- 全景：每张 13.8 步，因为会拆成 6 个面。

`fast-hq` 再乘 3。照片越多，时间按比例变长。

## 源码

`source/` 里是加速训练的完整源码包，以及相对 d147dab 移植版的补丁。编译（需要 CUDA 13.1）：

```bash
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DSS_BACKEND=cuda -DSS_BUILD_GUI=OFF -DSS_IG_PAPER=ON \
    -DSS_WARNINGS_AS_ERRORS=OFF -DSS_PAPER_CCCL=<CCCL 头文件目录> -DCMAKE_DISABLE_FIND_PACKAGE_Git=ON
ninja -C build spirula
```
