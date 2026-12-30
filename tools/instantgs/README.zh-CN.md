# 加速训练（InstantGS）

给 Spirula 加的可选 CUDA 训练程序，移植自 [InstantGS](https://github.com/jonggul2/InstantGS)（Apache-2.0）。
原理和细节见 [docs/notes/instantgs-cuda.md](../../docs/notes/instantgs-cuda.md)。

## 编译

需要 Linux、CUDA 12 或更新、RTX 30 系或更新的 NVIDIA 显卡。用 CUDA 13 时，`SS_PAPER_CCCL` 要指向 CUDA 12.9 的头文件目录
（里面有 `cub`、`thrust`、`cuda`）。实际测过的是 CUDA 13.1 和 RTX 3090。

```bash
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DSS_BACKEND=cuda -DSS_BUILD_GUI=OFF -DSS_IG_PAPER=ON \
    -DSS_WARNINGS_AS_ERRORS=OFF -DSS_PAPER_CCCL=<CUDA 12.9 的 include 目录>
ninja -C build spirula
```

默认只为本机的显卡型号编译，换型号要重新编译。这样编出来的程序不含 `gui`、`sfm`、`sam`、`geometry` 和 `encode`。

## 和原版放在一起用

`spirula-entry.sh` 是一个入口脚本：原有命令走官方程序，`fast` 和 `fast-hq` 走加速训练。目录这样放：

```
<版本目录>/
├── spirula                  spirula-entry.sh 改名而来
├── stock/spirula            官方发布的程序
└── fast/
    ├── spirula              上面编译出来的
    ├── libspirula_paper.so
    └── libcudart.so.13      来自 CUDA 安装目录的 lib64/
```

```bash
spirula fast    --data <场景目录> --output-dir-prefix <输出目录> --output-dir-name <名字>
spirula fast-hq --data <场景目录> ...    # 步数是 3 倍，并校正颜色和镜头
```

不写 `--num-iterations` 时按照片数算步数，最少 5000 步：普通照片和鱼眼每张 2.3 步，超过 400 万像素的每张 4.6 步，
全景每张 13.8 步。

入口脚本会先看照片放不放得进内存（最多用可用内存的一半），放得下就放内存，放不下才边训练边从硬盘读。
想自己定，加 `--cache-images cpu` 或 `--cache-images disk`。

## 限制

- 支持普通照片、鱼眼（含 360 双鱼眼）、拼接全景，遮罩只能用来排除像素。用入口脚本时，不支持的场景会直接报错。
- 不能续训，没有网页查看器、深度/法线监督和浮点抑制。
- 结果是 `<名字>/<名字>.ply`，点的类型是 `mip`，文件头里有标明。
