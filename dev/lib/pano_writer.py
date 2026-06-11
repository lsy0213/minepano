"""离线全景写出 —— 把全景帧用 ffmpeg 编码成 H.264 mp4(单文件或横向分段)。

只用于离线(dev/run_offline.py)。直播推流是 minepano/io/writer.py 的 StreamPusher。
两者共用 ffmpeg 小工具(_find_ffmpeg/_even/_PLAY_WIDTH),从那里 import 复用。

超宽落地策略:18 路全景宽达 ~1.9 万像素,超过解码器上限。
  - 单文件(默认 split=1):缩放到可播宽度内,看整体效果(直接能播)。
  - 分段(split=0 自动 / N):横向切多段,各段全分辨率,归档/细看。
"""

import math
import os
import subprocess

import cv2

from minepano.io.writer import _find_ffmpeg, _even, _PLAY_WIDTH

_SEG_MAX_WIDTH = 7680    # 分段时单段最大宽度(H.264 level6,现代 Windows 可解)


class _Segment:
    """单段的 ffmpeg 编码管道(原始 BGR 帧 -> H.264 mp4)。

    encoder: "libx264"(CPU 软编,默认) 或 "h264_nvenc"(GPU 硬编,省 CPU)。
    """

    def __init__(self, path, w, h, fps, ffmpeg, encoder="libx264"):
        self.w, self.h = _even(w), _even(h)
        if encoder == "h264_nvenc":
            venc = ["-c:v", "h264_nvenc", "-preset", "p4", "-pix_fmt", "yuv420p"]
        else:
            venc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                    "-pix_fmt", "yuv420p"]
        cmd = ([ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{self.w}x{self.h}", "-r", f"{fps}", "-i", "-", "-an"]
               + venc + [path])
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.path = path

    def write(self, view):
        # 裁到偶数尺寸,保证字节数与 ffmpeg 输入尺寸一致
        f = view[:self.h, :self.w]
        if not f.flags["C_CONTIGUOUS"]:
            f = f.copy()
        self.proc.stdin.write(f.tobytes())

    def release(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.wait()


class PanoramaWriter:
    def __init__(self, path, canvas_size, fps, split=1, encoder="libx264",
                 max_seg_width=_SEG_MAX_WIDTH, play_width=_PLAY_WIDTH,
                 ffmpeg=None):
        ffmpeg = _find_ffmpeg(ffmpeg)
        cw, ch = int(canvas_size[0]), int(canvas_size[1])
        self._fps = float(fps)
        self.encoder = encoder
        self.single = (split == 1)
        self.segs = []
        self.ranges = []
        self.scale = 1.0
        self.out_paths = []
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        if self.single:
            out_w, out_h = cw, ch
            if cw > play_width:
                self.scale = play_width / cw
                out_w, out_h = int(cw * self.scale), int(ch * self.scale)
            self.out_size = (_even(out_w), _even(out_h))
            self.segs.append(_Segment(path, out_w, out_h, fps, ffmpeg, encoder))
            self.ranges.append((0, cw))
            self.out_paths.append(path)
        else:
            need = math.ceil(cw / max_seg_width)
            n_seg = need if split <= 0 else max(split, need)
            base, ext = os.path.splitext(path)
            step = math.ceil(cw / n_seg)
            for i in range(n_seg):
                x0, x1 = i * step, min((i + 1) * step, cw)
                if x0 >= x1:
                    break
                p = f"{base}_part{i + 1}{ext}"
                self.segs.append(_Segment(p, x1 - x0, ch, fps, ffmpeg, encoder))
                self.ranges.append((x0, x1))
                self.out_paths.append(p)

    def write(self, pano):
        if self.single:
            frame = pano if self.scale == 1.0 else cv2.resize(pano, self.out_size)
            self.segs[0].write(frame)
        else:
            for seg, (x0, x1) in zip(self.segs, self.ranges):
                seg.write(pano[:, x0:x1])

    def release(self):
        for s in self.segs:
            s.release()

    def describe(self):
        if self.single:
            note = "" if self.scale == 1.0 else f"(缩放 x{self.scale:.3f})"
            return f"单文件 H.264 {self.out_size[0]}x{self.out_size[1]} {note}"
        return (f"H.264 分 {len(self.segs)} 段(全分辨率): "
                + ", ".join(os.path.basename(p) for p in self.out_paths))
