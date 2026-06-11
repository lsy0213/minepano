"""RTSP 多路拉流源 —— 接真实/模拟 IP 摄像头。

架构:生产者-消费者。
  - 后台抓帧线程:单线程顺序持续 read 各路 cv2.VideoCapture,始终保留"最新帧"。
    单线程顺序读 -> 不会触发 OpenCV 多路并发的 async_lock 崩溃。
  - 上层(run_service)按帧率节奏取最新帧 -> 帧永远新鲜,不会积压后被突发读完

为什么不用 ffmpeg 子进程灌 raw1 帧:Windows 管道传 raw1 帧仅 ~14MB/s,扛不住
多路 720p。cv2 内部解码,帧在内存,不过管道。
"""

import os
import shutil
import subprocess
import threading
import time

# 强制 TCP(稳)+ 单线程解码(threads;1,避免帧级多线程的 async_lock 崩溃)。
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                      "rtsp_transport;tcp|threads;1")

import cv2

_FFDIR = r"E:/Develop_Tools/ffmpeg-8.1/ffmpeg-8.1-essentials_build/bin"
_FFPROBE = os.path.join(_FFDIR, "ffprobe.exe") if os.path.exists(
    os.path.join(_FFDIR, "ffprobe.exe")) else shutil.which("ffprobe")


class StreamNotReady(IOError):
    """流在 ZLM 列表里有、但实际读不到数据(多半没推流源)。供上层捕获后等待重试。"""


def probe(url, timeout=10):
    """用 ffprobe 探测 RTSP 流的宽、高、帧率。返回 (w, h, fps)。

    读不到时抛 StreamNotReady(而不是裸 TimeoutExpired),带可操作提示:
    多半是"还没启动推流",请先跑 push_streams_synced.py 再跑 run_realtime。
    """
    try:
        out = subprocess.run(
            [_FFPROBE, "-v", "error", "-rtsp_transport", "tcp",
             "-select_streams", "v:0",
             "-show_entries", "stream=width,height,r_frame_rate",
             "-of", "csv=p=0", url],
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise StreamNotReady(
            f"探测流超时({timeout}s):{url}\n"
            f"      该流没有数据(多半没推流源)。请先启动推流"
            f"(scripts/push_streams_synced.py)再跑 run_realtime。")
    if not out.stdout.strip():
        raise StreamNotReady(f"流无视频信息:{url}(可能没推流源/不是视频流)")
    parts = out.stdout.strip().split(",")
    w, h = int(parts[0]), int(parts[1])
    try:
        num, den = parts[2].split("/")
        fps = float(num) / float(den) if float(den) else 25.0
    except Exception:
        fps = 25.0
    return w, h, fps


def probe_size(url, timeout=10):
    w, h, _ = probe(url, timeout)
    return w, h


class RtspSource:
    def __init__(self, urls, warmup=10.0, pull_mode="single"):
        self.urls = list(urls)
        self.caps = []
        fpss = []
        for u in self.urls:
            _, _, fps = probe(u)
            cap = cv2.VideoCapture(u, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                raise IOError(f"无法打开 RTSP:{u}")
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            self.caps.append(cap)
            fpss.append(fps)
        self.fps = min(fpss) if fpss else 25.0

        # 后台抓帧线程:持续读各路,始终保留"最新帧"。
        #   single     —— 单线程顺序读所有路(默认,绕开旧 OpenCV 多路并发解码的 async_lock 崩溃)
        #   per_stream —— 每路一个线程各自读(更跟手、一路卡住不拖累其他,消除单线程拉流的丢帧抖动;
        #                 新版 OpenCV 通常可用,但需自测稳定)
        self._latest = [None] * len(self.caps)
        self._lock = threading.Lock()
        self._stop = False
        if pull_mode == "per_stream":
            self._threads = [threading.Thread(target=self._drain_one, args=(i,),
                                              daemon=True) for i in range(len(self.caps))]
        else:
            self._threads = [threading.Thread(target=self._drain, daemon=True)]
        for t in self._threads:
            t.start()

        t0 = time.time()                          # 等所有路首帧
        while time.time() - t0 < warmup:
            with self._lock:
                if all(f is not None for f in self._latest):
                    break
            time.sleep(0.05)

    def _drain(self):
        while not self._stop:
            for i, cap in enumerate(self.caps):
                ok, f = cap.read()
                if ok:
                    with self._lock:
                        self._latest[i] = f

    def _drain_one(self, i):
        """per_stream 模式:单路独立抓帧线程,各路互不阻塞 -> 每路最新帧按各自帧率刷新。"""
        cap = self.caps[i]
        while not self._stop:
            ok, f = cap.read()
            if ok:
                with self._lock:
                    self._latest[i] = f
            else:
                time.sleep(0.01)

    def read(self):
        """取各路当前最新帧(不阻塞)。任一路尚无帧返回 (False, None)。"""
        with self._lock:
            frames = list(self._latest)
        if any(f is None for f in frames):
            return False, None
        return True, frames

    def release(self):
        self._stop = True
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=2)
        for cap in self.caps:
            cap.release()

    def __len__(self):
        return len(self.caps)
