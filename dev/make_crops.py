#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把【一个视频】切成 N 路横向重叠的条带视频(模拟 N 个相邻固定摄像头),测试直播拼接。

横向长卷拼接的本质:N 个摄像头各看同一宽场景的相邻一段,相邻之间留 overlap 重叠。
本脚本沿【宽度】把输入视频均匀切成 N 个等宽窗口(全高),相邻窗口重叠 ≈ overlap,
当成 crop_01..crop_NN.mp4 写到 data/raw —— 直接喂 dev/push_streams_synced.py 推流。
单遍解码、N 个 writer 同步写出。把这些 crop 再拼回去应当恢复原视频,是天然的拼接对照。

输出格式刻意对齐现有素材(mp4v/640x360 那批):同一编码,push 的 -c:v copy 照常工作。

每路默认按裁出的【原生尺寸】输出;加 --cam-size 可把每路统一缩放到指定分辨率,
模拟真实摄像头入程序的分辨率(如矿上 1080p 摄像头入流前缩到 640x360)。

用法:
    python dev/make_crops.py 路径/你的视频.mp4                  # 默认 18 路、25% 重叠 -> data/raw
    python dev/make_crops.py in.mp4 -n 6 --overlap 0.25
    python dev/make_crops.py in.mp4 -n 6 --cam-size 640x360     # 每路缩到 640x360(对齐真实入流)
    python dev/make_crops.py in.mp4 -o data/raw --max-seconds 10  # 只切前 10 秒(快速试跑)
然后:把 configs/realtime.yaml 的 num_cams 改成 N,右击 dev/push_streams_synced.py 推流。
"""

import argparse
import glob
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import cv2


def _resolve(p):
    return p if os.path.isabs(p) else os.path.join(_ROOT, p)


def compute_windows(width, n, overlap):
    """沿宽度切 n 个等宽窗口,相邻重叠 ≈ overlap。返回 (xs, w):每窗左边界 + 统一宽度。

    总宽 = w + (n-1)*step,step = w*(1-overlap)。窗口在 [0,width] 上均匀铺开:
    首窗贴左、末窗贴右(末窗右边界恰好 = width)。w 取偶数(编码器友好)。
    """
    if n < 2:
        raise ValueError("至少 2 路。")
    w = width / (1 + (n - 1) * (1 - overlap))
    w = max(2, int(round(w / 2)) * 2)             # 偶数,且 ≥2
    w = min(w, width)
    step = (width - w) / (n - 1)                   # 均匀分布,末窗恰好贴右
    xs = [int(round(i * step)) for i in range(n)]
    xs[-1] = min(xs[-1], width - w)                # 防末窗越界
    return xs, w


def main():
    ap = argparse.ArgumentParser(description="把一个视频切成 N 路横向重叠条带视频")
    ap.add_argument("video", help="输入视频文件")
    ap.add_argument("-n", "--num", type=int, default=18, help="切几路(默认 18)")
    ap.add_argument("--overlap", type=float, default=0.25,
                    help="相邻重叠比例 0~1(默认 0.25;建议 0.15~0.30)")
    ap.add_argument("-o", "--output", default="data/raw", help="输出目录(默认 data/raw)")
    ap.add_argument("--max-seconds", type=float, default=0.0,
                    help="只切前若干秒(0=整段;用于快速试跑)")
    ap.add_argument("--cam-size", default=None,
                    help="每路输出分辨率 宽x高(如 640x360),模拟真实摄像头入流;默认原生尺寸")
    args = ap.parse_args()

    cam_size = None
    if args.cam_size:
        try:
            _cw, _ch = (int(v) for v in args.cam_size.lower().split("x"))
            cam_size = (_cw, _ch)
        except Exception:
            print("[错误] --cam-size 格式应为 宽x高,如 640x360。")
            sys.exit(1)

    src = _resolve(args.video)
    if not os.path.exists(src):
        print(f"[错误] 找不到视频:{src}")
        sys.exit(1)
    if not (0.0 <= args.overlap < 1.0):
        print("[错误] overlap 需在 [0,1) 之间。")
        sys.exit(1)

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"[错误] 打不开视频(缺解码器?):{src}")
        sys.exit(1)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = int(args.max_seconds * fps) if args.max_seconds > 0 else 0

    xs, w = compute_windows(W, args.num, args.overlap)
    realized = (w - (xs[1] - xs[0])) / w if args.num > 1 else 0.0   # 实际重叠比例

    out_dir = _resolve(args.output)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[切条] 源 {W}x{H} @ {fps:.0f}fps,共 {total} 帧"
          f"{f' (只切前 {limit} 帧)' if limit else ''}")
    out_w, out_h = cam_size if cam_size else (w, H)
    size_note = (f"每路裁 {w}x{H} → 缩放输出 {out_w}x{out_h}" if cam_size
                 else f"每路 {w}x{H}")
    print(f"[切条] {args.num} 路,{size_note},实际重叠 {realized * 100:.0f}% "
          f"(请求 {args.overlap * 100:.0f}%)-> {out_dir}")

    # 提醒:若目录里残留比本次更多的旧 crop(如上次切了 18、这次切 17),
    # 多出来的不会被覆盖。push 只取前 num_cams 路,一般无碍,但路数对不上时要留意。
    old = sorted(glob.glob(os.path.join(out_dir, "crop_*.mp4")))
    if len(old) > args.num:
        print(f"[提醒] 目录已有 {len(old)} 个旧 crop_*.mp4,本次只覆盖前 {args.num} 个;"
              f"多余的请按需手动删。")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")        # 对齐现有素材(FMP4)
    writers = []
    for i in range(args.num):
        p = os.path.join(out_dir, f"crop_{i + 1:02d}.mp4")
        vw = cv2.VideoWriter(p, fourcc, fps, (out_w, out_h))
        if not vw.isOpened():
            print(f"[错误] 无法创建视频(缺编码器?):{p}")
            sys.exit(1)
        writers.append(vw)

    f = 0
    while True:
        if limit and f >= limit:
            break
        ok, frame = cap.read()
        if not ok:
            break
        for x0, vw in zip(xs, writers):
            crop = frame[:, x0:x0 + w]
            if cam_size is not None:
                crop = cv2.resize(crop, (out_w, out_h))
            vw.write(crop)
        f += 1
        if f % 100 == 0:
            print(f"  已切 {f} 帧")
    cap.release()
    for vw in writers:
        vw.release()

    if f == 0:
        print("[错误] 没读到任何帧。")
        sys.exit(1)
    print(f"[完成] {args.num} 路 x {f} 帧 -> {out_dir}/crop_01..crop_{args.num:02d}.mp4")
    print(f"[下一步] configs/realtime.yaml 的 num_cams 设为 {args.num},"
          f"右击 dev/push_streams_synced.py 推流。")


if __name__ == "__main__":
    main()
