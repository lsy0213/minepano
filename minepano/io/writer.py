"""直播推流写出 —— 把全景帧实时推到 RTSP/RTMP(StreamPusher),供 VLC 拉看。

用独立 ffmpeg 编码 H.264:H.264 是 Windows 11 原生支持的格式,产出到处能播。
内部用一条 fps 时钟线程喂帧,把推流节奏与上层合成解耦 -> VLC 不快放。

离线写文件(分段/单文件 mp4)是 dev/lib/pano_writer.py 的 PanoramaWriter;
它复用本模块的 _find_ffmpeg/_even/_PLAY_WIDTH。
"""

import os
import shutil
import subprocess
import threading
import time

import cv2

_PLAY_WIDTH = 3840       # 缩放目标宽度(4K 内,广泛可播)


def _find_ffmpeg(ffmpeg=None):
    exe = ffmpeg or shutil.which("ffmpeg")
    if not exe:
        raise IOError("未找到 ffmpeg。请确认它在 PATH 中,或传入 ffmpeg 路径。")
    return exe


def _even(v):
    """H.264 + yuv420p 要求宽高为偶数。"""
    return int(v) - (int(v) % 2)


class StreamPusher:
    """把全景帧实时推流到 RTSP/RTMP 服务器(供 VLC 等拉看)。

    接口同 PanoramaWriter(write/release/describe/out_paths),run_realtime 里可
    互换。超宽全景会缩放到可播宽度(VLC/解码器宽度有限)再推;用低延迟编码参数。

    url 形如:
      rtsp://127.0.0.1:554/live/pano    (推 RTSP)
      rtmp://127.0.0.1:1935/live/pano   (推 RTMP)
    """

    def __init__(self, url, canvas_size, fps, encoder="libx264",
                 play_width=_PLAY_WIDTH, ffmpeg=None):
        ffmpeg = _find_ffmpeg(ffmpeg)
        cw, ch = int(canvas_size[0]), int(canvas_size[1])
        self._fps = float(fps)
        self.url = url
        self.out_paths = [url]

        out_w, out_h = cw, ch
        self.scale = 1.0
        if cw > play_width:
            self.scale = play_width / cw
            out_w, out_h = int(cw * self.scale), int(ch * self.scale)
        self.out_size = (_even(out_w), _even(out_h))

        # 质量参数:超宽画面要给够码率,否则糊。preset 平衡(非最快),低延迟。
        # 画质参数:cq/crf 是主要旋钮(越低越好,直接决定 I 帧量化=渐变带多少)。
        # 全景多为大片平滑渐变(雾/天/水墨),低码率会显出"条带"(banding);
        # 故 cq 调低 + 码率上限调高。帧本身不大(超宽缩到≤4K),码率充裕不增延迟。
        if encoder == "h264_nvenc":
            # 注意:H.264 NVENC 最大宽度 4096,超宽全景(>4096)用不了,会报
            # "No capable devices found"。这种情况请改 hevc_nvenc(上限 8192)。
            venc = ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll",
                    "-rc", "vbr", "-cq", "16", "-b:v", "20M", "-maxrate", "30M",
                    "-pix_fmt", "yuv420p"]
        elif encoder == "hevc_nvenc":
            # H.265 NVENC 最大宽度 8192,能编超宽全景(GPU 硬编);VLC 可播 H.265。
            venc = ["-c:v", "hevc_nvenc", "-preset", "p4", "-tune", "ll",
                    "-rc", "vbr", "-cq", "18", "-b:v", "20M", "-maxrate", "30M",
                    "-pix_fmt", "yuv420p"]
        else:
            venc = ["-c:v", "libx264", "-preset", "veryfast",
                    "-tune", "zerolatency", "-crf", "17", "-pix_fmt", "yuv420p"]
        # rtsp 走 tcp,rtmp 用 flv 封装
        fmt = (["-f", "rtsp", "-rtsp_transport", "tcp"]
               if url.startswith("rtsp") else ["-f", "flv"])
        # 实时推流的三个关键参数(保证 VLC 端按真实速度播放,不忽快忽慢):
        #   ① 输入声明 -r fps、不加 -re:每帧 PTS = 帧序/fps。出帧节奏由本类的
        #      内部 fps 时钟线程(_writer_loop)严格控制——每 1/fps 往 stdin 写一帧
        #      "最新帧",与上层合成快慢/突发解耦。这样无论
        #      上层多快,推给 ZLM 的永远是实时 fps,VLC 不快放。(早先既无 -re 又无
        #      内部时钟,完全靠上层喂帧节奏,任何突发都透传给 VLC -> 快放,即此修复。)
        #   ② 挂一条静音音轨(anullsrc):给 RTSP 封装一个稳定的时钟参考。纯视频流
        #      容易在时间戳上出问题,有音轨当"节拍器"播放速度才稳。
        #   ③ GOP = fps(每秒一个关键帧):VLC 秒开,服务器端缓存小、客户端一连上
        #      不会突发一大段。
        g = str(int(max(fps, 1)))
        cmd = ([ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{self.out_size[0]}x{self.out_size[1]}",
                "-r", f"{fps:.3f}", "-i", "-",
                "-f", "lavfi", "-i",
                "anullsrc=channel_layout=stereo:sample_rate=44100"]
               + venc + ["-g", g, "-keyint_min", g,
                         # 对齐验证过的推流参数:muxer 不缓冲、逐包立即发出
                         # (减少服务器端攒一批再发造成客户端突发);音轨给足参数
                         "-fflags", "nobuffer", "-flush_packets", "1",
                         "-c:a", "aac", "-ar", "44100", "-b:a", "128k",
                         "-shortest"]
               + fmt + [url])
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

        # 内部 fps 时钟:write() 只存"最新帧",由本线程按精确 1/fps 写进 stdin,
        # 把输出节奏与上层合成解耦 -> 不快放。
        self._latest = None
        self._lock = threading.Lock()
        self._stop = False
        self._thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._thread.start()

    def write(self, pano):
        """上层每帧调用:只把最新帧(已缩放/裁到偶数尺寸的连续字节)存起来,真正写出由时钟线程做。"""
        ow, oh = self.out_size
        if self.scale != 1.0:
            frame = cv2.resize(pano, self.out_size)
        else:
            # canvas 为奇数尺寸时 out_size 向下取偶(H.264 要求偶数),这里把帧也裁到
            # 偶数,否则每帧字节数比 ffmpeg 的 -s 多/少一行 -> 帧边界错位 -> 画面竖直滚动循环。
            frame = pano[:oh, :ow]
        if not frame.flags["C_CONTIGUOUS"]:
            frame = frame.copy()
        data = frame.tobytes()
        with self._lock:
            self._latest = data

    def _writer_loop(self):
        interval = 1.0 / max(self._fps, 1.0)
        next_t = time.perf_counter()
        while not self._stop:
            with self._lock:
                data = self._latest
            if data is not None:
                try:
                    self.proc.stdin.write(data)
                except (BrokenPipeError, OSError):
                    break
            # 累加式节流(不漂移):落后则重置基准,避免突发补帧
            next_t += interval
            dt = next_t - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
            else:
                next_t = time.perf_counter()

    def release(self):
        self._stop = True
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.wait()

    def describe(self):
        note = "" if self.scale == 1.0 else f"(缩放 x{self.scale:.3f})"
        return f"推流 {self.out_size[0]}x{self.out_size[1]} {note} -> {self.url}"
