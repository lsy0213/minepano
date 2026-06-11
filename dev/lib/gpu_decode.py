"""GPU 视频解码 —— 用 NVDEC(PyNvVideoCodec)把多路视频解码成 GPU 张量。

实现"全 GPU 管线"的解码端:帧从 NVDEC 硬件引擎解出后直接驻留显存(NV12
格式),在 GPU 上转成 BGR,接 grid_sample 合成,全程不经过 CPU —— 一举
绕开两堵墙:CPU↔GPU 传输(省 18 路上传)和 Python GIL(解码在 GPU 引擎,
不占解释器)。这是冲 30fps 的关键。

NVDEC 输出 NV12(YUV420 半平面),布局为:前 H 行是 Y 平面,后 H/2 行是
交错的 UV;需色彩转换成 BGR 给合成用。
"""

import os

import torch

# PyNvVideoCodec 的 _PyNvVideoCodec.pyd 依赖 CUDA runtime DLL(cudart 等),
# 这些 DLL 由 torch 自带但不在默认搜索路径,需先把 torch/lib 加进去,
# 否则导入报 'DLL load failed while importing _PyNvVideoCodec'。
os.add_dll_directory(os.path.join(os.path.dirname(torch.__file__), "lib"))
import PyNvVideoCodec as nvc   # noqa: E402


def nv12_to_bgr(nv12):
    """NV12 GPU 张量 [H*3//2, W] -> BGR float [3,H,W](仍在 GPU)。

    用 BT.601 【limited-range / TV range】系数做 YUV->RGB —— H.264/H.265 摄像头
    输出的就是 limited range(Y∈[16,235]、UV∈[16,240])。实测与 cv2 软解的平均
    像素差仅 ~0.8(用 full-range 公式会差 ~16,黑场偏灰、整体偏色)。
    """
    total_h, W = nv12.shape
    H = total_h * 2 // 3
    y = nv12[:H, :].float()
    uv = nv12[H:total_h, :].reshape(H // 2, W // 2, 2).float()
    u = uv[..., 0].repeat_interleave(2, 0).repeat_interleave(2, 1) - 128.0
    v = uv[..., 1].repeat_interleave(2, 0).repeat_interleave(2, 1) - 128.0
    yl = 1.164 * (y - 16.0)                           # limited-range 亮度归一
    r = yl + 1.596 * v
    g = yl - 0.391 * u - 0.813 * v
    b = yl + 2.018 * u
    return torch.stack([b, g, r], 0).clamp(0, 255)   # [3,H,W] BGR


class MultiGpuDecoder:
    """多路 NVDEC 解码器,每次 read() 返回一组 GPU 上的 BGR 帧。

    对外接口与 dev.lib.video.MultiVideoSource 对齐(read/release/len),
    run_offline 里两者按 gpu_decode 开关替换 —— "可插拔"思路。
    """

    def __init__(self, paths, gpu_id=0):
        self.paths = list(paths)
        self.decoders = [nvc.SimpleDecoder(p, gpu_id=gpu_id) for p in self.paths]
        self.frame_count = min(len(d) for d in self.decoders)
        self.fps = 25.0   # SimpleDecoder 不直接给 fps,实时输出用标定/默认值
        self.idx = 0

    def read(self):
        """读一组同步帧。返回 (ok, [BGR float [3,H,W] on GPU, ...])。"""
        if self.idx >= self.frame_count:
            return False, None
        frames = []
        for d in self.decoders:
            nv12 = torch.from_dlpack(d[self.idx])
            frames.append(nv12_to_bgr(nv12))
        self.idx += 1
        return True, frames

    def release(self):
        self.decoders = []

    def __len__(self):
        return len(self.decoders)
