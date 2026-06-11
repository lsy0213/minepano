"""多路视频源 —— 把 N 路视频封装成"每次取一组同步帧"。

开发期读本地视频文件;未来换成 RTSP 拉流(矿井 IP 摄像头)时,只要让
新类同样实现 read() 返回各路当前帧,上层 run_realtime 不用改 —— 这就是
和合成后端(CPU/GPU)一样的"可插拔"思路:换数据来源,不动处理逻辑。

默认多线程并行解码:OpenCV 的 cap.read() 在 C 层会释放 GIL,所以多个
线程读不同 VideoCapture 能真正并行。18 路解码耗时从"逐路求和"降到
"取最大单路",这是当前 CPU 解码瓶颈最直接的解法(无需额外依赖)。

注意:本地文件按帧索引天然同步(各路同 fps、逐帧对齐)。真实 RTSP 各路
到达时间不一,届时需在新类里按时间戳对齐,但对外接口 read() 保持不变。
"""

from concurrent.futures import ThreadPoolExecutor

import cv2


class MultiVideoSource:
    def __init__(self, paths, threaded=True):
        self.paths = list(paths)
        self.caps = [cv2.VideoCapture(p) for p in self.paths]
        for p, cap in zip(self.paths, self.caps):
            if not cap.isOpened():
                raise IOError(f"无法打开视频:{p}")
        self.fps = min((c.get(cv2.CAP_PROP_FPS) or 25.0) for c in self.caps)
        self.frame_count = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT))
                               for c in self.caps)
        self.executor = ThreadPoolExecutor(max_workers=len(self.caps)) \
            if threaded and len(self.caps) > 1 else None

    def read(self):
        """读一组同步帧。任一路结束返回 (False, None)。"""
        if self.executor is not None:
            results = list(self.executor.map(lambda c: c.read(), self.caps))
        else:
            results = [c.read() for c in self.caps]
        frames = []
        for ok, f in results:
            if not ok:
                return False, None
            frames.append(f)
        return True, frames

    def release(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True)
        for c in self.caps:
            c.release()

    def __len__(self):
        return len(self.caps)
