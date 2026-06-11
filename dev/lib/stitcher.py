"""核心拼接逻辑 —— 平直长卷拼接 + 分组降级。

用 SCANS 模式(平面投影)做平直长卷,避免球面投影把长条拼弯。
图片多时一次性拼接易失败/畸变,自动降级为"分组拼接再合并"。
"""

import cv2
import numpy as np


def make_stitcher(conf: float = 0.5):
    """创建平面投影拼接器(SCANS 模式)。

    conf: panoConfidenceThresh。OpenCV 默认 1.0 太严,会把置信度
    略低的首尾图当成"接不上的孤立图"悄悄丢弃(status 仍返回 OK)。
    降到 0.5 可保住两端的图。
    """
    try:
        st = cv2.Stitcher_create(cv2.Stitcher_SCANS)
    except AttributeError:
        return cv2.createStitcher(False)
    st.setPanoConfidenceThresh(conf)
    return st


def stitch(images, group_size: int = 4, conf: float = 0.5):
    """先尝试整体拼接,失败(或丢图)则分组拼接。

    注意:OpenCV 即使丢弃了部分图也会返回 OK,因此必须额外用
    component() 校验"是否所有图都用上了",否则会得到缺首尾的残卷。
    """
    stitcher = make_stitcher(conf)
    status, pano = stitcher.stitch(images)
    if status == cv2.Stitcher_OK:
        used = sorted(int(i) for i in stitcher.component())
        if len(used) == len(images):
            return pano, "whole"
        dropped = [i + 1 for i in range(len(images)) if i not in set(used)]
        print(f"[警告] 整体拼接丢弃了图 {dropped},改用分组拼接")
    pano = _stitch_in_groups(images, group_size, conf)
    return pano, "grouped"


def _stitch_in_groups(images, group_size, conf: float = 0.5):
    stitcher = make_stitcher(conf)
    sub_panos = []
    i = 0
    while i < len(images):
        group = images[i:i + group_size]
        status, sp = stitcher.stitch(group)
        if status == cv2.Stitcher_OK:
            sub_panos.append(sp)
        else:
            sub_panos.extend(group)  # 失败的组拆开,留待排查
        i += max(group_size - 1, 1)  # 组间重叠 1 张

    if len(sub_panos) == 1:
        return sub_panos[0]
    status, final = stitcher.stitch(sub_panos)
    if status == cv2.Stitcher_OK:
        return final
    return _concat_horizontal(sub_panos)  # 兜底:直接并排


def _concat_horizontal(images):
    """兜底:高度对齐后横向并排(不做对齐,仅供查看)。"""
    h = min(im.shape[0] for im in images)
    resized = [cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
               for im in images]
    return cv2.hconcat(resized)


def crop_black_border(pano):
    """裁成无黑边的内接矩形。

    warp 后两端图会因累积旋转轻微倾斜,使全景四角/两端出现黑三角,
    底部也常有一条黑边。这里从外接矩形出发,反复把"黑像素最多的那条边"
    向内收一格,直到四条边都不含黑像素 —— 得到完全无黑边的矩形。

    它会智能地优先收窄(裁掉两端各十几列黑角),而不是傻裁掉整个顶部。
    代价:会损失上下边缘和两端各一小条真实内容(几十像素)。
    """
    gray = cv2.cvtColor(pano, cv2.COLOR_BGR2GRAY)
    mask = gray > 1
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return pano
    top, bottom = int(ys.min()), int(ys.max())
    left, right = int(xs.min()), int(xs.max())

    # 最多收缩 H+W 次(每次收一格),防死循环
    for _ in range(pano.shape[0] + pano.shape[1]):
        if top >= bottom or left >= right:
            break
        # 四条边的"非黑覆盖率":越低说明这条边黑像素越多
        cov = {
            "top":    mask[top, left:right + 1].mean(),
            "bottom": mask[bottom, left:right + 1].mean(),
            "left":   mask[top:bottom + 1, left].mean(),
            "right":  mask[top:bottom + 1, right].mean(),
        }
        worst = min(cov, key=cov.get)
        if cov[worst] >= 1.0 - 1e-9:   # 四条边都无黑,完成
            break
        if worst == "top":
            top += 1
        elif worst == "bottom":
            bottom -= 1
        elif worst == "left":
            left += 1
        else:
            right -= 1

    return pano[top:bottom + 1, left:right + 1]
