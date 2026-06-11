"""图片读取 —— 按文件名自然排序加载。

文件名顺序 = 拼接顺序。请命名为 01.jpg, 02.jpg, ... 18.jpg(从左到右)。
"""

import glob
import os
import re
import cv2


def _natural_key(s):
    return [int(t) if t.isdigit() else t.lower()
            for t in re.split(r"(\d+)", s)]


def load_images(input_dir, verbose=True):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG")
    paths = []
    for e in exts:
        paths.extend(glob.glob(os.path.join(input_dir, e)))
    paths = sorted(set(paths),
                   key=lambda p: _natural_key(os.path.basename(p)))

    images = []
    for p in paths:
        img = cv2.imread(p)
        if img is not None:
            images.append(img)
            if verbose:
                print(f"  载入 {os.path.basename(p)} "
                      f"({img.shape[1]}x{img.shape[0]})")
    return images
