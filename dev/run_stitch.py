#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""命令行入口:读图 -> 诊断 -> 拼接 -> 裁边 -> 保存。

默认从 dev/static.yaml 读取所有参数,所以平时一条命令即可运行:
    python dev/run_stitch.py

需要临时换输入/输出或参数时,用命令行盖掉配置文件即可:
    python dev/run_stitch.py -i some/other/dir -o out.jpg
    python dev/run_stitch.py --detector sift --skip-diagnose
    python dev/run_stitch.py --config some/mine.yaml
"""

import argparse
import os
import sys
from datetime import datetime

# 项目根目录(batch 的上一级)。让脚本能 import 到 minepano 包。
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

import cv2

from dev.lib.loader import load_images
from minepano.matchers import ClassicMatcher
from dev.lib.diagnose import diagnose, print_report
from dev.lib.stitcher import stitch, crop_black_border
from dev.lib.config import load_config

# 默认配置文件路径(相对项目根目录)
_DEFAULT_CONFIG = os.path.join(_PROJECT_ROOT, "dev", "static.yaml")


def _resolve(path):
    """相对路径一律相对项目根解析。

    这样无论从 PyCharm 直接运行(工作目录可能不是项目根)、还是从
    任意目录用命令行运行,data/samples、outputs 等路径都能正确找到。
    """
    return path if os.path.isabs(path) else os.path.join(_PROJECT_ROOT, path)


def _add_timestamp(path):
    """在文件名扩展名前插入时间戳:result.jpg -> result_20260604_143000.jpg"""
    root, ext = os.path.splitext(path)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{root}_{ts}{ext}"


def main():
    ap = argparse.ArgumentParser(description="水平长卷全景拼接")
    # 注意:命令行默认值全设为 None,以便区分"用户没给"和"用户给了值"。
    #       没给的就回退到配置文件的值。
    ap.add_argument("--config", default=_DEFAULT_CONFIG, help="配置文件路径")
    ap.add_argument("-i", "--input", default=None, help="输入图片文件夹")
    ap.add_argument("-o", "--output", default=None, help="输出文件路径")
    ap.add_argument("--detector", default=None, choices=["orb", "sift"])
    ap.add_argument("--group-size", type=int, default=None)
    ap.add_argument("--conf", type=float, default=None,
                    help="拼接置信度阈值,越低越能保住首尾图(默认0.5)")
    ap.add_argument("--no-crop", action="store_true", help="不裁黑边")
    ap.add_argument("--skip-diagnose", action="store_true", help="跳过重叠诊断")
    ap.add_argument("--no-timestamp", action="store_true",
                    help="输出文件名不加时间戳(固定覆盖)")
    args = ap.parse_args()

    cfg = load_config(_resolve(args.config))

    # 命令行优先,否则用配置文件的值。路径统一相对项目根解析。
    input_dir = _resolve(args.input or cfg["input"]["dir"])
    detector = args.detector or cfg["input"]["detector"]
    group_size = args.group_size if args.group_size is not None \
        else cfg["stitch"]["group_size"]
    conf = args.conf if args.conf is not None else cfg["stitch"]["conf"]
    do_crop = cfg["stitch"]["crop_black_border"] and not args.no_crop
    do_diagnose = cfg["diagnose"]["enabled"] and not args.skip_diagnose
    min_matches = cfg["diagnose"]["min_matches"]

    output = _resolve(args.output or cfg["output"]["path"])
    if cfg["output"]["timestamp"] and not args.no_timestamp:
        output = _add_timestamp(output)

    cfg_path = _resolve(args.config)
    print(f"[配置] {cfg_path if os.path.exists(cfg_path) else '内置默认'}")
    print(f"[读取] 从 {input_dir}")
    images = load_images(input_dir)
    if len(images) < 2:
        print(f"[错误] 在该文件夹只找到 {len(images)} 张图,至少需要 2 张。")
        if not os.path.isdir(input_dir):
            print(f"       文件夹不存在:{input_dir}")
        else:
            print(f"       请确认里面放了 01.png~18.png 之类的图片:{input_dir}")
        sys.exit(1)
    print(f"[读取] 共 {len(images)} 张\n")

    if do_diagnose:
        matcher = ClassicMatcher(detector=detector)
        reports = diagnose(images, matcher, min_matches=min_matches)
        print_report(reports)

    print("[拼接] 开始...")
    pano, mode = stitch(images, group_size=group_size, conf=conf)
    if pano is None:
        print("[错误] 拼接失败,无输出。")
        sys.exit(1)
    print(f"[拼接] 完成(模式:{mode})")

    if do_crop:
        pano = crop_black_border(pano)

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    cv2.imwrite(output, pano)
    print(f"[完成] 已保存 {output} "
          f"({pano.shape[1]}x{pano.shape[0]})")


if __name__ == "__main__":
    main()
