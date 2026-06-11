#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把本地视频【单进程同步】循环推流到 RTSP(模拟同步多摄像头),用于测试直播链路。

用【一个 ffmpeg 进程】带 N 个输入 + N 个 `-c:v copy` 输出,所有路共用同一个 -re
实时时钟 -> 严格齐步走、不漂移;copy 不重编码 -> CPU 几乎零负担(17 路也不卡)。
适合"同一段视频切出来的 N 个 crop"这种测试素材。生产时由真实 IP 摄像头推流,无需本脚本。

★ 读 configs/realtime.yaml:num_cams、push.video_dir、服务器都从配置取。
用法:python dev/push_streams_synced.py      # 右击运行
按 Ctrl+C 停止。

注意:用 copy 直接搬运源编码。若源不是 H.264 小 GOP,客户端首连可能略有
突发;一般测试无妨。要绝对干净可先把源转成 H.264 小 GOP 再推。
"""

import glob
import os
import re
import shutil
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FFMPEG = (r"E:/Develop_Tools/ffmpeg-8.1/ffmpeg-8.1-essentials_build/bin/ffmpeg.exe"
           if os.path.exists(r"E:/Develop_Tools/ffmpeg-8.1/ffmpeg-8.1-essentials_build/bin/ffmpeg.exe")
           else shutil.which("ffmpeg"))


def _natural(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _load_cfg():
    try:
        import yaml
        with open(os.path.join(_ROOT, "configs/realtime.yaml"), encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as e:
        print(f"[警告] 读配置失败({e}),用内置默认值。")
        return {}


def main():
    cfg = _load_cfg()
    srv = cfg.get("server", {})
    server = f"{srv.get('host', '127.0.0.1')}:{srv.get('rtsp_port', 554)}"
    app = srv.get("app", "live")
    in_dir = cfg.get("push", {}).get("video_dir", "data/streams_720")
    num = int(cfg.get("num_cams", 0))

    if not _FFMPEG:
        print("[错误] 找不到 ffmpeg。")
        sys.exit(1)

    in_dir = in_dir if os.path.isabs(in_dir) else os.path.join(_ROOT, in_dir)
    vids = sorted(glob.glob(os.path.join(in_dir, "*.mp4")),
                  key=lambda p: _natural(os.path.basename(p)))
    if num > 0:
        vids = vids[:num]
    if not vids:
        print(f"[错误] {in_dir} 没有视频。")
        sys.exit(1)

    print(f"[同步推流] {len(vids)} 路(单进程 / 同一时钟 / copy 不重编码)"
          f" -> rtsp://{server}/{app}/camXX")

    cmd = [_FFMPEG, "-loglevel", "error"]
    for v in vids:                                   # N 个输入,各自 -re 循环
        cmd += ["-re", "-stream_loop", "-1", "-i", v]
    for i in range(len(vids)):                        # N 个 copy 输出
        url = f"rtsp://{server}/{app}/cam{i + 1:02d}"
        cmd += ["-map", f"{i}:v", "-c:v", "copy",
                "-f", "rtsp", "-rtsp_transport", "tcp", url]
        print(f"  cam{i + 1:02d} <- {os.path.basename(vids[i])}")

    proc = subprocess.Popen(cmd)
    print("\n[同步推流] 已启动(单进程)。按 Ctrl+C 停止。")
    try:
        proc.wait()
    except KeyboardInterrupt:
        print("\n[同步推流] 停止中...")
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        print("[同步推流] 已停止。")


if __name__ == "__main__":
    main()
