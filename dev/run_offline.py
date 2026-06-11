#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地视频文件离线合成 —— 读多路视频文件,按标定每帧合成全景,写成 H.264 mp4。

与直播服务(scripts/run_realtime.py)分开:这条是"离线、出文件"那条线 —— 不拉流、
不推流、不发现流,只把 input 目录里的多路视频跑成一个全景 mp4,跑完即退并打印帧率统计。
配置驱动(读 dev/offline.yaml),无命令行参数,右击即可运行:

    python dev/run_offline.py

合成不做任何特征匹配,只用预存标定每帧 remap+blend,因此能高速运行。
标定文件按 dev/offline.yaml 的 num_cams 自动挑(规则同 run_realtime);
找不到就先跑一次直播服务,它会自动标定并存到 calib/,这里再自动复用。
"""

import glob
import os
import queue
import sys
import threading
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

import numpy as np

from dev.lib.loader import _natural_key
from minepano.calibrate import load_calibration
from minepano.compositor import composite
from dev.lib.pano_writer import PanoramaWriter


def _resolve(p):
    return p if os.path.isabs(p) else os.path.join(_PROJECT_ROOT, p)


def list_videos(in_dir):
    exts = ("*.mp4", "*.avi", "*.mkv", "*.mov")
    paths = []
    for e in exts:
        paths.extend(glob.glob(os.path.join(in_dir, e)))
    return sorted(set(paths), key=lambda p: _natural_key(os.path.basename(p)))


def _find_calib(calib_dir, n_cams, profile=""):
    """按路数自动从 calib_dir 挑标定文件;profile 非空时优先文件名含该串的
    (区分 720p / 全分辨率)。找不到返回 None。"""
    cands = []
    for p in sorted(glob.glob(os.path.join(calib_dir, "*.npz"))):
        try:
            if int(np.load(p)["num_cams"][0]) == n_cams:
                cands.append(p)
        except Exception:
            continue
    if not cands:
        return None
    if profile:
        pref = [p for p in cands if profile in os.path.basename(p)]
        if pref:
            return pref[0]
    return cands[0]


_SENTINEL = object()


def _run_pipeline(source, writer, compose_one, limit):
    """流水线并行:读线程 ‖ 主线程合成 ‖ 写线程,端到端 ≈ 最慢段。

    GPU 合成留在主线程(CUDA 上下文安全);读/写各一个线程,用有界队列
    衔接,避免某段快了把内存堆爆。返回 (帧数, 合成段累计耗时)。
    """
    frame_q = queue.Queue(maxsize=4)
    pano_q = queue.Queue(maxsize=4) if writer is not None else None

    def reader():
        cnt = 0
        while limit == 0 or cnt < limit:
            ok, frames = source.read()
            if not ok:
                break
            frame_q.put(frames)
            cnt += 1
        frame_q.put(_SENTINEL)

    def writer_loop():
        while True:
            item = pano_q.get()
            if item is _SENTINEL:
                break
            writer.write(item)

    rt = threading.Thread(target=reader, daemon=True)
    rt.start()
    wt = threading.Thread(target=writer_loop, daemon=True) if pano_q else None
    if wt:
        wt.start()

    n = 0
    t_comp = 0.0
    while True:
        frames = frame_q.get()
        if frames is _SENTINEL:
            break
        t0 = time.perf_counter()
        pano = compose_one(frames)
        t_comp += time.perf_counter() - t0
        if pano_q is not None:
            pano_q.put(pano)
        n += 1
        if n % 25 == 0:
            print(f"  已处理 {n} 帧")

    if pano_q is not None:
        pano_q.put(_SENTINEL)
        wt.join()
    rt.join()
    return n, max(t_comp, 1e-9)


def _run_serial(source, writer, compose_one, limit):
    """串行:读->合成->写 顺序执行(用于诊断各段耗时)。"""
    n = 0
    t_comp = 0.0
    while True:
        if limit and n >= limit:
            break
        ok, frames = source.read()
        if not ok:
            break
        t0 = time.perf_counter()
        pano = compose_one(frames)
        t_comp += time.perf_counter() - t0
        if writer is not None:
            writer.write(pano)
        n += 1
        if n % 25 == 0:
            print(f"  已处理 {n} 帧")
    return n, max(t_comp, 1e-9)


def main():
    import yaml
    cfg_file = _resolve("dev/offline.yaml")
    if not os.path.exists(cfg_file):
        print(f"[错误] 找不到配置 {cfg_file}")
        sys.exit(1)
    with open(cfg_file, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    n_cams = int(cfg.get("num_cams", 4))
    in_dir = _resolve(cfg.get("input", "data/raw1"))
    out_path = _resolve(cfg.get("output", "outputs/pano.mp4"))
    comp = cfg.get("compose", {}) or {}
    use_gpu = bool(comp.get("gpu", True))
    gpu_decode = bool(comp.get("gpu_decode", False))
    encoder = comp.get("encoder", "libx264")
    split = int(comp.get("split", 1))
    limit = int(cfg.get("max_frames", 0))
    use_pipeline = bool(cfg.get("pipeline", True))
    if gpu_decode:                          # 全 GPU 解码必然走 GPU 合成
        use_gpu = True

    # 标定:显式 calib 优先;否则按 num_cams 自动挑(离线不自动标定)
    if cfg.get("calib"):
        calib_path = _resolve(cfg["calib"])
        if not os.path.exists(calib_path):
            print(f"[错误] 标定文件不存在:{calib_path}")
            sys.exit(1)
    else:
        calib_dir = _resolve(cfg.get("calib_dir", "calib"))
        profile = cfg.get("calib_profile", "") or ""
        calib_path = _find_calib(calib_dir, n_cams, profile)
        if calib_path is None:
            print(f"[错误] 在 {calib_dir} 找不到 {n_cams} 路的标定 .npz。\n"
                  f"       先跑一次直播服务(run_realtime.py 会自动标定并存到 calib/),"
                  f"这里再自动复用。")
            sys.exit(1)
    calib = load_calibration(calib_path)
    if len(calib["cams"]) != n_cams:
        print(f"[错误] 标定 {os.path.basename(calib_path)} 是 {len(calib['cams'])} 路,"
              f"与 num_cams={n_cams} 不符。")
        sys.exit(1)
    cw, ch = int(calib["canvas_size"][0]), int(calib["canvas_size"][1])

    # 输入视频(按文件名顺序取前 num_cams 路)
    videos = list_videos(in_dir)
    if len(videos) < n_cams:
        print(f"[错误] 视频不足:{in_dir} 只有 {len(videos)} 个,需 {n_cams} 个。")
        sys.exit(1)
    videos = videos[:n_cams]

    backend = "全GPU(NVDEC解码+GPU合成)" if gpu_decode \
        else ("GPU合成" if use_gpu else "CPU")
    print(f"[离线] {n_cams} 路 -> 全景 {cw}x{ch}  (后端: {backend})  标定: "
          f"{os.path.basename(calib_path)}")
    for p in videos:
        print(f"       {os.path.basename(p)}")

    # 合成后端
    gpu_comp = None
    if use_gpu:
        from minepano.compositor_gpu import GpuCompositor
        gpu_comp = GpuCompositor(calib)

    # 解码后端
    if gpu_decode:
        from dev.lib.gpu_decode import MultiGpuDecoder
        source = MultiGpuDecoder(videos)
    else:
        from dev.lib.video import MultiVideoSource
        source = MultiVideoSource(videos)
    fps = source.fps

    # 写出
    try:
        writer = PanoramaWriter(out_path, (cw, ch), fps,
                                split=split, encoder=encoder)
    except IOError as e:
        print(f"[错误] {e}\n       超宽全景试试 split: 2(分段全分辨率)。")
        sys.exit(1)
    print(f"[输出] {writer.describe()}")

    # 预分配累加缓冲(CPU 后端用,按完整画布),循环里复用,避免每帧重新分配
    fw, fh = (int(v) for v in calib.get("full_canvas_size", calib["canvas_size"]))
    acc_buf = np.zeros((fh, fw, 3), np.float32)

    def compose_one(frames):
        return gpu_comp(frames) if gpu_comp is not None \
            else composite(frames, calib, acc=acc_buf)

    # 写文件不限速(PanoramaWriter 按 -r fps 编码,时长本就正确)。
    # 全 GPU 解码也走流水线:解码(NVDEC)/合成(CUDA核心)/编码分属不同引擎,可重叠。
    t_start = time.perf_counter()
    if use_pipeline:
        n, t_comp = _run_pipeline(source, writer, compose_one, limit)
        mode = "流水线并行"
    else:
        n, t_comp = _run_serial(source, writer, compose_one, limit)
        mode = "串行"
    total = time.perf_counter() - t_start

    source.release()
    writer.release()

    if n == 0:
        print("[错误] 没有读到任何帧。")
        sys.exit(1)

    print("\n" + "=" * 52)
    print(f"模式: {mode}   处理 {n} 帧,总耗时 {total:.2f}s")
    print(f"  合成段: {1000 * t_comp / n:6.1f} ms/帧  -> {n / t_comp:5.1f} FPS")
    print(f"  端到端: {1000 * total / n:6.1f} ms/帧  -> {n / total:5.1f} FPS (吞吐)")
    print("=" * 52)
    names = ", ".join(os.path.basename(p) for p in writer.out_paths)
    print(f"[完成] 已写出: {names}")


if __name__ == "__main__":
    main()
