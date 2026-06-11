"""GPU 在线合成 —— 用 torch grid_sample 在显存里做 remap + 加权累加。

与 CPU 版 compositor.py 算法完全一致(预归一化权重 -> 加权累加),
只是把"warp + 乘加"搬到 GPU。实测 18 路纯计算 ~61 FPS(CPU 是 2 FPS)。

设计成有状态的类:把 grid(由 remap 表归一化而来)和权重一次性常驻显存,
每帧只上传源帧(uint8,比 float32 省 4 倍带宽)+ grid_sample + 乘加 + 下载。

注意:grid_sample 的归一化坐标依赖源图尺寸,故标定文件需含 src_shape。
实时帧尺寸若与标定源尺寸不符(如编码导致 ±1 像素),会自动 resize 对齐。
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GpuCompositor:
    def __init__(self, calib, device="cuda"):
        self.device = torch.device(device)
        # acc 按【完整】画布(roi 坐标系);输出再裁到 crop。
        full = calib.get("full_canvas_size", calib["canvas_size"])
        self.cw = int(full[0])
        self.ch = int(full[1])
        crop = calib.get("crop")
        self.crop = (tuple(int(v) for v in crop) if crop is not None
                     else (0, 0, self.cw, self.ch))
        self.cams = []
        for c in calib["cams"]:
            bx, by, bw, bh = (int(v) for v in c["roi"])
            sh, sw = (int(v) for v in c["src_shape"])
            # cv2.remap 的 map 是源像素坐标;grid_sample(align_corners=True)
            # 需要归一化到 [-1,1]:gx = 2*x/(W-1)-1
            gx = 2.0 * c["map_x"] / (sw - 1) - 1.0
            gy = 2.0 * c["map_y"] / (sh - 1) - 1.0
            grid = np.stack([gx, gy], axis=-1)[None]          # [1,bh,bw,2]
            self.cams.append({
                "roi": (bx, by, bw, bh),
                "src_shape": (sh, sw),
                "grid": torch.from_numpy(grid).to(self.device),
                "weight": torch.from_numpy(c["weight"]).to(self.device)[None],
            })
        self.acc = torch.zeros((3, self.ch, self.cw),
                               dtype=torch.float32, device=self.device)

    def __call__(self, frames):
        """合成一帧,返回全景 (BGR uint8 numpy)。

        frames 每路可为:
          - BGR numpy (H,W,3):CPU 解码,会 uint8 上传到 GPU(半 GPU 管线)
          - GPU 张量 [3,H,W] float(BGR):NVDEC 解码,直接用(全 GPU 管线)
        """
        if len(frames) != len(self.cams):
            raise ValueError(f"帧数({len(frames)})与标定路数({len(self.cams)})不符。")
        self.acc.zero_()
        for f, c in zip(frames, self.cams):
            sh, sw = c["src_shape"]
            if isinstance(f, torch.Tensor):
                # 已是 GPU 上的 BGR float [3,H,W](全 GPU 管线,无需上传)
                src = f.unsqueeze(0)
                if src.shape[2] != sh or src.shape[3] != sw:
                    src = F.interpolate(src, size=(sh, sw), mode="bilinear",
                                        align_corners=False)
            else:
                if f.shape[0] != sh or f.shape[1] != sw:
                    f = cv2.resize(f, (sw, sh))
                # uint8 上传(省带宽),GPU 上转 float
                src = torch.from_numpy(f).to(self.device).permute(2, 0, 1)[None].float()
            warped = F.grid_sample(src, c["grid"], mode="bilinear",
                                   align_corners=True, padding_mode="zeros")
            bx, by, bw, bh = c["roi"]
            self.acc[:, by:by + bh, bx:bx + bw] += warped[0] * c["weight"]
        x0, y0, x1, y1 = self.crop
        out = self.acc[:, y0:y1, x0:x1].clamp(0, 255).byte()
        return out.permute(1, 2, 0).cpu().numpy()
