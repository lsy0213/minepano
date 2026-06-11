#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从静态图生成模拟的多路摄像头视频流(开发/测试用)。

你手上只有清明上河图静态切片,没有真实摄像头视频。本脚本把每张切片
"动起来",合成多段短视频,模拟 N 路固定摄像头的实时画面,用于验证
实时拼接管线(同步抓帧 / remap+blend / 运动物体过接缝 / 曝光补偿)。

每路视频叠加的效果:
  - 轻微抖动:整体按正弦做亚像素级平移(模拟摄像头微动/画面流动)
  - 移动物体:一个亮色圆横穿画面(模拟走动的人/车,测接缝重影)
  - 亮度偏移:每路固定亮度差(模拟 N 个摄像头曝光不一,测曝光补偿)
  - 可选暗光:整体压暗 + 噪声(模拟矿井暗光弱纹理,加 --dark)

用法:
    python dev/make_fake_streams.py                      # data/samples 全部
    python dev/make_fake_streams.py --seconds 8 --fps 25
    python dev/make_fake_streams.py --dark               # 矿井暗光模拟
    python dev/make_fake_streams.py --max-cams 2 --seconds 1   # 快速试跑
"""

import argparse
import os
import sys

# 让脚本能 import 到 minepano 包(batch 的上一级)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

import cv2
import numpy as np

from dev.lib.loader import load_images


def _resolve(path):
    return path if os.path.isabs(path) else os.path.join(_PROJECT_ROOT, path)


def render_frame(base, f, n_frames, idx, n_cams, dark, rng, jitter=True,
                 draw_object=True):
    """把一张静态图渲染成第 f 帧(加抖动/移动物体/亮度偏移/暗光)。

    jitter=False:不加整体平移抖动 —— 背景不再上下/左右飘(模拟真正固定的摄像头)。
    draw_object=False:不画那个上下正弦+横穿的黄点物体 —— 画面里就没有会动的
        东西了(配合 --no-jitter,拼出的长卷应当完全静止,只剩画作本身)。
    """
    H, W = base.shape[:2]
    t = f / max(n_frames - 1, 1)

    # 1. 轻微抖动:亚像素平移,BORDER_REFLECT 避免黑边(jitter=False 则跳过)
    if jitter:
        dx = 3.0 * np.sin(2 * np.pi * f / 37.0)
        dy = 2.0 * np.cos(2 * np.pi * f / 53.0)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        frame = cv2.warpAffine(base, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    else:
        frame = base.copy()

    # 2. 每路固定亮度偏移(模拟曝光不一):中间亮、两端暗
    beta = float((idx - (n_cams - 1) / 2.0) * 6.0)
    frame = cv2.convertScaleAbs(frame, alpha=1.0, beta=beta)

    # 3. 暗光模式:压暗 + 高斯噪声(模拟矿井)
    if dark:
        frame = cv2.convertScaleAbs(frame, alpha=0.35, beta=-10)
        noise = rng.normal(0, 8, frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 4. 移动物体:亮色圆从左到右横穿(测运动物体过接缝);draw_object=False 不画
    if draw_object:
        cx = int((0.08 + 0.84 * t) * W)
        cy = int(H * 0.62 + 12 * np.sin(2 * np.pi * f / 25.0))
        r = max(12, H // 40)
        cv2.circle(frame, (cx, cy), r, (0, 255, 255), -1)    # 实心亮黄
        cv2.circle(frame, (cx, cy), r, (0, 0, 255), 2)       # 红描边更显眼

    return frame


def main():
    ap = argparse.ArgumentParser(description="生成模拟多路摄像头视频流")
    ap.add_argument("-i", "--input", default="data/samples", help="静态图文件夹")
    ap.add_argument("-o", "--output", default="data/fake_streams", help="视频输出夹")
    ap.add_argument("--seconds", type=float, default=6.0, help="每段视频时长(秒)")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--dark", action="store_true", help="暗光+噪声(模拟矿井)")
    ap.add_argument("--no-jitter", action="store_true",
                    help="不加整体抖动(画面不再上下/左右飘;模拟真正固定的摄像头)")
    ap.add_argument("--no-object", action="store_true",
                    help="不画移动黄点物体(配合 --no-jitter,画面完全静止只剩画作)")
    ap.add_argument("--max-cams", type=int, default=0, help="只生成前 N 路(0=全部)")
    args = ap.parse_args()

    in_dir = _resolve(args.input)
    out_dir = _resolve(args.output)
    os.makedirs(out_dir, exist_ok=True)

    images = load_images(in_dir, verbose=False)
    if not images:
        print(f"[错误] {in_dir} 里没有图片。")
        sys.exit(1)
    if args.max_cams > 0:
        images = images[:args.max_cams]

    n_cams = len(images)
    n_frames = int(args.seconds * args.fps)
    rng = np.random.default_rng(0)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    print(f"[生成] {n_cams} 路 x {n_frames} 帧 @ {args.fps}fps"
          f"{' (暗光模式)' if args.dark else ''} -> {out_dir}")
    for idx, base in enumerate(images):
        H, W = base.shape[:2]
        path = os.path.join(out_dir, f"cam{idx + 1:02d}.mp4")
        vw = cv2.VideoWriter(path, fourcc, args.fps, (W, H))
        if not vw.isOpened():
            print(f"[错误] 无法创建视频(缺编码器?):{path}")
            sys.exit(1)
        for f in range(n_frames):
            vw.write(render_frame(base, f, n_frames, idx, n_cams, args.dark, rng,
                                  jitter=not args.no_jitter,
                                  draw_object=not args.no_object))
        vw.release()
        print(f"  cam{idx + 1:02d}.mp4 ({W}x{H}, {n_frames}帧)")

    print(f"[完成] 已生成 {n_cams} 段模拟视频到 {out_dir}")


if __name__ == "__main__":
    main()
