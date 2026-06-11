"""
实时拼接服务(直播):按配置文件里的摄像头地址拉流 -> 每帧 remap+blend 合成全景
-> 推流(供 VLC 拉看);流断自动重连,可长期常驻。

这是实时拼接的"在线"环节:不做任何特征匹配,只用预存标定每帧合成,因此能高速运行。
配置驱动(读 configs/realtime.yaml):摄像头地址写在 cameras 列表里,程序按列表顺序拉流
(不再自动发现 ZLM 上的流)。找不到匹配标定时会【自动标定】(从各路实时流录一段缓冲再标)。

  ① (真实场景)各摄像头各自提供 RTSP 流;在 realtime.yaml 的 cameras 里逐行写它们的地址。
     (测试场景)先用 dev/push_streams_synced.py 把本地视频当摄像头推到 ZLM,
                cameras 里填这些流地址(如 rtsp://127.0.0.1:8554/live/cam01)。
  ② 本服务:python scripts/run_realtime.py
  ③ VLC 打开推流地址(output.url,或 server + output.stream_name 拼出的地址)

离线把本地视频文件跑成 mp4(不需服务器):见 dev/run_offline.py。
"""

import glob
import os
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _PROJECT_ROOT)

import cv2
import numpy as np

from minepano.calibrate import load_calibration
from minepano.compositor import composite


def _label_cameras(pano, calib, names=None):
    """在全景上标注每路画面归属(画在合成结果上,坐标系=裁剪后画布)。

    每路在画布上的 roi 中心处标一个名字(camera_names 或 CAM 1..N),
    一眼看出全景的哪一段来自哪台摄像头。实时每帧调用,开销可忽略。
    """
    pano = np.ascontiguousarray(pano)         # GPU 路径返回的数组可能非连续,cv2 需连续可写
    h, w = pano.shape[:2]
    crop = calib.get("crop")
    x0, y0 = (int(crop[0]), int(crop[1])) if crop is not None else (0, 0)
    for i, c in enumerate(calib["cams"]):
        bx, by, bw, bh = (int(v) for v in c["roi"])
        cx = bx + bw // 2 - x0                # 该路区域中心(裁剪后坐标)
        if cx < 0 or cx >= w:
            continue
        name = names[i] if names and i < len(names) else f"CAM {i + 1}"
        (tw, th), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        tx = int(min(max(cx - tw // 2, 2), max(w - tw - 2, 2)))
        ty = 10 + th
        # cv2.rectangle(pano, (tx - 4, ty - th - 6), (tx + tw + 4, ty + 6), (0, 0, 0), -1)
        # 添加黑色阴影（偏移1像素）
        # cv2.putText(pano, name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
        #             (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(pano, name, (tx - 1, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 2, cv2.LINE_AA)
        # 白色文字
        cv2.putText(pano, name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)

    return pano


# 相对路径转绝对路径
def _resolve(p):
    return p if os.path.isabs(p) else os.path.join(_PROJECT_ROOT, p)


# 按路数自动从 calib_dir 挑标定文件;profile 非空时优先文件名含该串
def _find_calib(calib_dir, n_cams, profile=""):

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


def _calibrate_and_save(cfg, n_cams, calib_dir, profile, images, src_desc=""):
    """用给定的 n_cams 张图(每路一张)标定并存盘,返回标定文件路径。
    参数 detector/model/exposure/seam 全读 calibrate.*。"""
    from minepano.matchers import ClassicMatcher
    from minepano.calibrate import estimate_calibration, save_calibration

    cc = cfg.get("calibrate", {}) or {}
    # 特征检测器
    detector = cc.get("detector", "orb")
    # 变换模型
    model = cc.get("model", "affine")
    # 曝光补偿
    exposure = cc.get("exposure", True)
    # 接缝优化
    seam = cc.get("seam", False)
    print(f"[标定] {n_cams} 路({src_desc}detector={detector} model={model} "
          f"exposure={exposure} seam={seam})...")
    matcher = ClassicMatcher(detector=detector)
    calib = estimate_calibration(images, matcher, model=model,
                                 exposure=exposure, seam=seam)
    out = _calib_out(cfg, n_cams, calib_dir, profile)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    save_calibration(calib, out)
    cw, ch = int(calib["canvas_size"][0]), int(calib["canvas_size"][1])
    print(f"[标定] 已存盘:{out}(全景 {cw}x{ch})")
    return out


def _calib_out(cfg, n_cams, calib_dir, profile):
    """标定输出路径:显式 calib 优先,否则 calib_dir/calib_{profile}_{n}.npz。"""
    if cfg.get("calib"):
        return _resolve(cfg["calib"])
    name = f"calib_{profile}_{n_cams}" if profile else f"calib_{n_cams}"
    return os.path.join(calib_dir, name + ".npz")


# 在 seconds 秒里,从视频源每路录 n_samples 帧存到内存,供标定用
def _buffer_frames(source, n_cams, n_samples, seconds):
    #  采样间隔
    sample_interval = max(seconds / max(n_samples, 1), 0.03)
    buffers = [[] for _ in range(n_cams)]
    for _ in range(n_samples):
        ok, frames = source.read()
        if ok and frames is not None and len(frames) == n_cams:
            for i, f in enumerate(frames):
                buffers[i].append(np.asarray(f).copy())
        time.sleep(sample_interval)
    if any(len(b) == 0 for b in buffers):
        return None
    print(f"[标定] 已录制 {len(buffers[0])} 帧/路缓冲。")
    return buffers


def run_service(config_path="configs/realtime.yaml"):
    """配置驱动的常驻服务:按 cameras 地址拉流 -> 合成 -> 推流;流断自动重连。"""
    import yaml
    try:
        sys.stdout.reconfigure(line_buffering=True)   # 日志实时刷出(后台/重定向也可见)
    except Exception:
        pass
    cfg_file = _resolve(config_path)
    if not os.path.exists(cfg_file):
        print(f"[错误] 找不到配置 {cfg_file}")
        sys.exit(1)
    with open(cfg_file, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    srv = cfg.get("server", {}) or {}
    host = srv.get("host", "127.0.0.1")
    rtsp_port = srv.get("rtsp_port", 8554)
    app = srv.get("app", "live")

    # 摄像头来源:从配置文件 cameras 列表逐行读各路地址,按顺序拉流(无 ZLM 自动发现)。
    cameras = [str(u) for u in (cfg.get("cameras") or [])]
    if not cameras:
        print("[错误] 配置里 cameras 为空。请在 configs/realtime.yaml 的 cameras 下"
              "逐行写每路摄像头地址(rtsp://...)。")
        sys.exit(1)
    camera_names = [str(s) for s in (cfg.get("camera_names") or [])]
    pull_mode = cfg.get("pull_mode", "single")
    reconnect = int(cfg.get("reconnect_seconds", 3))   # 流未就绪/断开后的重试间隔
    n_cams = len(cameras)                              # 路数 = 摄像头地址条数
    print(f"[来源] {n_cams} 路摄像头(pull_mode={pull_mode}):")
    for i, u in enumerate(cameras):
        print(f"       {i + 1}. {u}")
    calib_dir = _resolve(cfg.get("calib_dir", "calib"))
    profile = cfg.get("calib_profile", "") or ""
    # 标定:显式 calib 优先;否则按 num_cams 自动挑。找不到(或 calibrate.force)
    # 就【自动标定】—— 直接右击 run_realtime 即可,无需先单独标定。
    if cfg.get("calib"):
        calib_path = _resolve(cfg["calib"])
        if not os.path.exists(calib_path):
            calib_path = None
    else:
        calib_path = _find_calib(calib_dir, n_cams, profile)
    cc = cfg.get("calibrate", {}) or {}
    force = cc.get("force", False)
    auto = cc.get("auto", True)
    # 没有现成标定,或要求强制重标 → 进入标定流程。
    if calib_path is None or force:
        if not auto:
            if calib_path is None:
                print(f"[错误] 找不到 {n_cams} 路标定,且 calibrate.auto=false。"
                      f"请先标定或开 calibrate.auto。")
                sys.exit(1)
        else:
            # 自动标定:从各路实时流录一段缓冲,再标定(真摄像头 / 测试推流通用)
            from minepano.io.rtsp import RtspSource
            _method = cc.get("method", "temporal")
            _secs = float(cc.get("buffer_seconds", 20))
            _ns = int(cc.get("buffer_samples", 40))
            print(f"[标定] 需标定:从实时流录 {_secs:.0f}s 缓冲({_ns} 帧/路,"
                  f"method={_method}) ...")
            _tmp = RtspSource(list(cameras), pull_mode=pull_mode)
            _buf = _buffer_frames(_tmp, n_cams, _ns, _secs)
            _tmp.release()
            if not _buf:
                print("[错误] 录制缓冲失败,无法标定。")
                sys.exit(1)
            if _method == "temporal":
                # 逐对在缓冲里挑最佳时刻(SIFT+CLAHE)—— 内容随时间出现/弱纹理也能标
                from minepano.matchers import ClassicMatcher
                from minepano.calibrate import (
                    estimate_calibration_temporal, save_calibration)
                _m = ClassicMatcher(cc.get("detector", "sift"),
                                    clahe=cc.get("clahe", True))
                _cal = estimate_calibration_temporal(
                    _buf, _m, model=cc.get("model", "affine"),
                    exposure=cc.get("exposure", True), seam=cc.get("seam", False))
                calib_path = _calib_out(cfg, n_cams, calib_dir, profile)
                os.makedirs(os.path.dirname(calib_path) or ".", exist_ok=True)
                save_calibration(_cal, calib_path)
                print(f"[标定] 已存盘:{calib_path}(全景 "
                      f"{int(_cal['canvas_size'][0])}x{int(_cal['canvas_size'][1])})")
            else:
                # median:各路取缓冲中值(适合内容常驻的普通摄像头,更快)
                _imgs = [np.median(np.stack(b), axis=0).astype(np.uint8) for b in _buf]
                calib_path = _calibrate_and_save(cfg, n_cams, calib_dir, profile,
                                                 _imgs, src_desc="直播流中值,")
    calib = load_calibration(calib_path)
    if len(calib["cams"]) != n_cams:
        print(f"[错误] 标定 {os.path.basename(calib_path)} 是 {len(calib['cams'])} 路,"
              f"与 cameras 的 {n_cams} 路不符。")
        sys.exit(1)
    cw, ch = int(calib["canvas_size"][0]), int(calib["canvas_size"][1])
    use_gpu = cfg["compose"]["gpu"]
    encoder = cfg["compose"]["encoder"]
    do_push = cfg["output"]["push"]
    # 推流地址:显式 url 优先(真实场景指定);留空则用 server + stream_name 拼。
    push_url = (cfg["output"].get("url")
                or f"rtsp://{host}:{rtsp_port}/{app}/{cfg['output']['stream_name']}")
    label_cams = bool(cfg["output"].get("label_cams", False))

    print("=" * 56)
    print("minepano 实时拼接服务(配置驱动)")
    print(f"  服务器 : {host}  RTSP:{rtsp_port}")
    print(f"  路数   : {n_cams}  标定: {os.path.basename(calib_path)}  全景 {cw}x{ch}")
    print(f"  合成   : {'GPU' if use_gpu else 'CPU'} | 编码 {encoder}")
    print(f"  推流   : {push_url if do_push else '(关闭)'}")
    print("=" * 56)

    from minepano.io.rtsp import RtspSource
    gpu_comp = None
    if use_gpu:
        from minepano.compositor_gpu import GpuCompositor
        gpu_comp = GpuCompositor(calib)
    # CPU 累加缓冲按【完整】画布(cw/ch 是裁剪后尺寸,只给 writer/显示用)。
    fw, fh = (int(v) for v in calib.get("full_canvas_size", calib["canvas_size"]))
    acc_buf = None if use_gpu else np.zeros((fh, fw, 3), np.float32)

    from minepano.io.rtsp import StreamNotReady
    while True:                                   # 外层:持续服务,断流自动重连
        print(f"[处理] 拉流 {n_cams} 路 -> 合成{' -> 推流' if do_push else ''} ...")
        # 摄像头可能尚未就绪。读不到就等一会儿重试,而不是崩溃 —— 这样可以先开
        # run_realtime、后开摄像头/推流,它会自己等到就绪。
        try:
            source = RtspSource(list(cameras), pull_mode=pull_mode)
        except StreamNotReady as e:
            print(f"[等待] {e}\n[等待] {reconnect}s 后重试(等流就绪)...")
            time.sleep(reconnect)
            continue
        writer = None
        if do_push:
            max_width = int(cfg["output"].get("max_width", 3840))
            from minepano.io.writer import StreamPusher
            writer = StreamPusher(push_url, (cw, ch), source.fps,
                                  encoder=encoder, play_width=max_width)
            print(f"[处理] {writer.describe()},VLC 打开: {push_url}")

        # 消费端严格按帧率节奏取"最新帧":抓帧线程持续保鲜,这里每 1/fps 取一帧
        # 最新的合成推流 -> 内容严格实时
        interval = 1.0 / max(source.fps, 1.0)
        n = 0
        t0 = last_log = time.perf_counter()
        try:
            while True:
                loop_start = time.perf_counter()
                ok, frames = source.read()
                if not ok:
                    print("[警告] 拉不到帧,可能流中断。")
                    break
                pano = gpu_comp(frames) if gpu_comp \
                    else composite(frames, calib, acc=acc_buf)
                if label_cams:
                    pano = _label_cameras(pano, calib, camera_names)
                if writer is not None:
                    writer.write(pano)
                n += 1
                now = time.perf_counter()
                if now - last_log >= 5.0:
                    print(f"  [运行] 已处理 {n} 帧 | {n / (now - t0):.1f} FPS "
                          f"| 运行 {now - t0:.0f}s")
                    last_log = now
                # 按帧率节奏:补足到 1/fps
                sleep_t = interval - (time.perf_counter() - loop_start)
                if sleep_t > 0:
                    time.sleep(sleep_t)
        except KeyboardInterrupt:
            print("\n[停止] 收到 Ctrl+C,退出服务。")
            return                                # finally 负责释放
        finally:
            source.release()
            if writer is not None:
                writer.release()
        print(f"[处理] 本段结束(共 {n} 帧),{reconnect}s 后重连...\n")
        time.sleep(reconnect)


if __name__ == "__main__":
    run_service()
