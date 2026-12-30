#!/usr/bin/env bash
# spirula 入口：原有命令走原版程序，fast / fast-hq 走加速训练。说明见 README.zh-CN.md
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
VERSION="$(basename "$HERE")"
STOCK="$HERE/stock/spirula"      # 官方 2026.11.12（Vulkan），原样未改
FAST="$HERE/fast/spirula"        # 2026.12.15 源码 + InstantGS（CUDA）

# 保留调用时的名字和参数，这样 pgrep / pkill -f 的老脚本照常能找到进程
run_stock() { exec -a "$0" "$STOCK" "$@"; }
run_fast()  { exec -a "$0" "$FAST" "$@"; }
note() { echo "[fast] $*" >&2; }
die()  { echo "[fast] 错误：$*" >&2; exit 2; }

fast_help() {
    cat <<'TXT'
加速训练（InstantGS）：

  spirula fast    --data <场景目录> [选项]    日常用，上千张照片约 1-2 分钟
  spirula fast-hq --data <场景目录> [选项]    步数是 3 倍，并校正颜色和镜头，画质更高

常用选项（其余和 spirula train 3dgs 相同，写在后面的会覆盖默认值）：
  --output-dir-prefix /output   结果放哪
  --output-dir-name <名字>      结果目录名
  --num-iterations <步数>       不写则按照片数量自动算
  --cap-max <点数>              最多多少个点，默认 3000000
  --cache-images cpu|disk       照片放内存还是从硬盘读，不写则看内存够不够自动选

支持普通照片、鱼眼（含 360 双鱼眼）、拼接全景，可带遮罩。
不支持续训、网页查看器和深度/法线监督；需要这些请用 spirula train。
TXT
}

num() { od -An -v -t "$1" -j "$2" -N "$3" "$4" | tr -d ' '; }   # 从二进制文件里读一个数

# 依次输出：第一个相机的类型、它的像素数、所有相机里最大的像素数。
# 每个相机的记录长度随类型变，遇到不认识的类型就没法往下读，最大像素数给 0。
read_cameras() {
    od -An -v -t u4 -w4 "$1" | awk '
        BEGIN {
            m = split("0:3 1:4 2:4 3:5 4:8 5:8 6:12 7:5 8:4 9:5 10:12 11:16 17:2", t, " ")
            for (i = 1; i <= m; i++) { split(t[i], kv, ":"); params[kv[1]] = kv[2] }
        }
        NR <= 2 || lost { next }
        { k++ }
        k == 2 { type = $1; if (first == "") first = type }
        k == 3 { w = $1 }
        k == 5 { px = w * $1; if (!px1) px1 = px; if (px > big) big = px; if (!(type in params)) lost = 1 }
        k > 5 && k == 6 + 2 * params[type] { k = 0 }
        END { printf "%d %.0f %.0f\n", first, px1, lost ? 0 : big }'
}

# 看场景有多少照片、多大，定出每张照片要训练几步（rate，单位 0.1 步）。
# 每张照片在加点阶段要看够 12.5 遍：普通照片 2.3 步，超过 400 万像素 4.6 步，全景拆成 6 个面，13.8 步。
# 照片数以 SfM 结果为准，图片目录里可能有没用上的。
scan_scene() {    # $1 场景目录  $2 图片子目录  $3 SfM 子目录
    local r="$1/$3" type=0 px1=0
    n=0 rate=46 kind="" px=0
    if [ -s "$r/images.bin" ] && [ -s "$r/cameras.bin" ]; then
        n=$(num u8 0 8 "$r/images.bin")
        [ "${n:-0}" -gt 0 ] || die "$r 里一张照片都没有，说明 SfM 没有成功。请先重跑 spirula sfm auto"
        read -r type px1 px < <(read_cameras "$r/cameras.bin")
        if [ "$type" = 17 ]; then rate=138 kind="全景"
        elif [ "$px1" -le 4000000 ]; then rate=23; fi
    elif [ -d "$1/$2" ]; then
        n=$(find -L "$1/$2" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l)
    fi
}

free_memory() {   # 还能用多少内存（字节）；容器限制了内存时，取两者里小的
    local host max used g=/sys/fs/cgroup
    host=$(awk '/^MemAvailable:/ { printf "%.0f", $2 * 1024 }' /proc/meminfo)
    max=$(cat $g/memory.max 2>/dev/null || true)
    if [[ "$max" =~ ^[0-9]+$ ]]; then
        # 读文件留下的缓存随时可以腾出来，不算已用
        used=$(( $(cat $g/memory.current) - $(awk '$1 == "inactive_file" { printf "%.0f", $2 }' $g/memory.stat) ))
        [ $(( max - used )) -ge "$host" ] || host=$(( max - used ))
    fi
    echo "$host"
}

# 照片放内存还是从硬盘读。放内存快很多，但最多只用可用内存的一半，给同一台机器上的其他程序留余地。
pick_cache() {    # $1 场景目录  $2 图片子目录
    local bytes=3 png need free gb=1000000000
    cache=disk
    if [ "$n" -eq 0 ] || [ "$px" -eq 0 ]; then note "看不出照片有多大，边训练边从硬盘读"; return; fi
    png=$(find -L "$1/$2" -type f -iname '*.png' -print -quit 2>/dev/null || true)
    if [ -n "$png" ] && [ "$(num u1 24 1 "$png")" = 16 ]; then bytes=6; fi     # 每通道 16 位
    [ ! -d "$1/masks" ]   || bytes=$(( bytes + 1 ))
    [ ! -d "$1/depths" ]  || bytes=$(( bytes + 2 ))
    [ ! -d "$1/normals" ] || bytes=$(( bytes + 3 ))
    need=$(( n * px * bytes + 2 * gb )) free=$(free_memory)      # 2 GB 是程序自己用的
    if [ "$need" -le $(( free / 2 )) ]; then
        cache=cpu
        note "照片放进内存，约用 $(( need / gb + 1 )) GB（可用 $(( free / gb )) GB）"
    else
        note "照片放进内存要约 $(( need / gb + 1 )) GB，超过可用内存（$(( free / gb )) GB）的一半，改为边训练边从硬盘读，会慢一些"
    fi
}

train_fast() {    # $1 = fast | fast-hq，其余是用户参数
    local mode="$1"; shift
    local data="" images="images" recon="sparse/0" steps="" cache="" n=0 px=0 rate=0 kind="" skip=0 eq=() args=() ignored=()
    # 允许照搬老命令里的预设名，如 fast 360-camera
    case "${1:-}" in ""|-*) ;; *) [ "$1" = 3dgs ] || note "预设 $1 改用加速训练自己的设置"; shift ;; esac
    while [ $# -gt 0 ]; do
        case "$1" in -h|--help) fast_help; exit 0 ;; esac
        skip=0
        case "$1" in --*=*) eq=("${1%%=*}" "${1#*=}"); shift; set -- "${eq[@]}" "$@" ;; esac
        case "$1" in
            --max-batch-per-epoch|--background-sh-degree)
                note "忽略 $1：新的训练程序已没有这个选项"; skip=1 ;;
            --primitive)
                case "${2:-}" in mip|3dgs) skip=1 ;; *) die "--primitive 只支持 mip 和 3dgs，不支持 ${2:-空}" ;; esac ;;
            --viewer-port|--keep-viewer-alive|--disable-viewer) skip=1 ;;
            --resume|--init-ply)
                die "不支持 $1，请用 spirula train" ;;
            --data) data="${2:-}" ;;
            --image-dir) images="${2:-}" ;;
            --colmap-recon-dir) recon="${2:-}" ;;
            --num-iterations) steps="${2:-}" ;;
            --cache-images) cache="${2:-}" ;;
            --floater-*|--distraction-*|--densify-*|--refine-*|--depth-*|--normal-*|--load-depths|--load-normals|\
            --loss-scale-*|--scale-reg*|--max-gauss-ratio|--view-sampling|--opacity-*)
                ignored+=("$1") ;;
        esac
        [ $skip = 1 ] || args+=("$1")
        shift
        if [ $# -gt 0 ] && [[ "$1" != --* ]]; then [ $skip = 1 ] || args+=("$1"); shift; fi
    done
    [ -n "$data" ] || { fast_help; exit 2; }
    [ -d "$data" ] || die "找不到场景目录 $data"
    [ ${#ignored[@]} -eq 0 ] || note "这些选项在加速训练里不起作用：${ignored[*]}"

    scan_scene "$data" "$images" "$recon"
    if [ -z "$steps" ]; then
        steps=$(( n * rate / 10 )); [ "$steps" -ge 5000 ] || steps=5000
        [ "$mode" = fast ] || steps=$(( steps * 3 ))
        note "$kind照片 $n 张，训练 $steps 步"
    fi
    [ -n "$cache" ] || pick_cache "$data" "$images"

    local preset=(--train-resolution-divisor 1 --train-batch-size 8 --cache-images "$cache" --cap-max 3000000
        --cache-downscaled-images 0 --progressive-resolution 0 --progressive-splat-budget 0
        --instantgs 1 --instantgs-compact 0.25 --instantgs-graph 0 --ssim-lambda 0.65
        --packed 0 --quantization-level 0 --split-batch 0 --viewer-kernel-fraction 0
        --use-ppisp 1 --use-bilateral-grid-for-geometry 0
        --num-iterations "$steps" --steps-per-save "$steps")
    if [ "$mode" = fast ]; then preset+=(--use-bilateral-grid 0 --use-calib-warp 0)
    else                        preset+=(--use-bilateral-grid 1 --use-calib-warp 1); fi

    export SS_INSTANTGS_PAPER=1 SS_INSTANTGS_FISHEYE=1 SS_INSTANTGS_STRICT=1
    run_fast train 3dgs "${preset[@]}" "${args[@]}" --disable-viewer 1 --keep-viewer-alive 0
}

from_fast() {     # 参数里有没有加速训练出来的模型：只有它的结果目录里有 run.json
    local a
    for a in "$@"; do
        [ -e "$a" ] || continue
        if [ -d "$a" ]; then [ ! -f "$a/run.json" ] || return 0
        else [ ! -f "$(dirname "$a")/run.json" ] || return 0; fi
    done
    return 1
}

case "${1:-}" in
    fast|fast-hq)     train_fast "$@" ;;
    mesh|export-bg)   if from_fast "${@:2}"; then run_fast "$@"; else run_stock "$@"; fi ;;
    export|rosbag)    run_fast "$@" ;;                     # 只有新程序有这两个命令
    --version)        echo "$VERSION（原有命令 $("$STOCK" --version)，加速训练 $("$FAST" --version)）" ;;
    -h|--help|help)   "$STOCK" "$@" || true; echo; fast_help ;;
    *)                run_stock "$@" ;;
esac
