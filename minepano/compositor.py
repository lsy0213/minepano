"""在线合成 —— 用离线标定结果,把每帧多路画面实时拼成全景。

每帧只做两件廉价的事:按预存 remap 表 warp 各路 + 按预存(已归一化)权重
加权累加。没有特征检测/匹配/光束法平差,也不再做每帧除法,所以能实时。
这是与 static/stitcher.py(每次从零完整拼接,秒级)的本质区别。

前提:标定时已对权重做预归一化(各路覆盖同一像素的权重和为 1),所以
这里直接加权累加即可,无需再除以权重和。
"""

import cv2
import numpy as np


def composite(frames, calib, acc=None):
    """把多路帧合成一张全景。

    Args:
        frames: list,每路一帧(BGR)。顺序和尺寸必须与标定时一致,
                因为 remap 表是按那时的图像尺寸预计算的。
        calib:  load_calibration / estimate_calibration 返回的标定结果。
        acc:    可选的 float32 累加缓冲,尺寸须为【完整】画布
                (full_canvas_size 的 h, w, 3)。传入可复用,避免每帧重新分配
                大数组(实时循环里强烈建议预分配一次反复传入)。
    Returns:
        全景图 (BGR, uint8),已裁到 calib["crop"] 的无黑边内接矩形。
    """
    # 累加缓冲按【完整】画布分配(各路 roi 是完整画布坐标);输出再裁到 crop。
    full = calib.get("full_canvas_size", calib["canvas_size"])
    fw, fh = int(full[0]), int(full[1])
    cams = calib["cams"]
    if len(frames) != len(cams):
        raise ValueError(f"帧数({len(frames)})与标定路数({len(cams)})不符。")

    if acc is None:
        acc = np.zeros((fh, fw, 3), np.float32)
    else:
        acc.fill(0.0)

    for frame, c in zip(frames, cams):
        bx, by, bw, bh = (int(v) for v in c["roi"])
        warped = cv2.remap(frame, c["map_x"], c["map_y"],
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        acc[by:by + bh, bx:bx + bw] += warped * c["weight"][..., None]

    out = np.clip(acc, 0, 255).astype(np.uint8)
    crop = calib.get("crop")
    if crop is not None:
        x0, y0, x1, y1 = (int(v) for v in crop)
        out = out[y0:y1, x0:x1]
    return out
