"""临时实验:曝光补偿 开 vs 关(都 translation+羽化)。看 ±35% 增益是帮忙还是添乱。
读 data/raw1,不碰服务/标定文件。跑完可删。"""
import sys, os, glob, re, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2, numpy as np
from minepano.matchers import ClassicMatcher
from minepano.calibrate import estimate_calibration_temporal, _pick_richest
from minepano.compositor import composite

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N = 17
# 顺带:当前(刚重标的)calib_17.npz 的增益
cur = np.load(os.path.join(ROOT, "calib/calib_17.npz"))
print("当前直播 calib gains: 标准差 %.4f, 范围 %.3f~%.3f"
      % (cur["gains"].std(), cur["gains"].min(), cur["gains"].max()))

def nat(s): return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]
files = sorted(glob.glob(os.path.join(ROOT, "data/raw1", "*.mp4")),
               key=lambda p: nat(os.path.basename(p)))[:N]
caps = [cv2.VideoCapture(f) for f in files]
m = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) or 1 for c in caps)
idxs = np.linspace(0, max(m - 1, 0), 18).astype(int)
bufs = [[] for _ in files]
for idx in idxs:
    for i, c in enumerate(caps):
        c.set(cv2.CAP_PROP_POS_FRAMES, int(idx)); ok, fr = c.read()
        if ok: bufs[i].append(fr)
for c in caps: c.release()
rep = [_pick_richest(b) for b in bufs]
print("缓冲就绪,每路 %d 帧" % len(bufs[0]))

for expo in [True, False]:
    mt = ClassicMatcher("sift", clahe=True)
    cal = estimate_calibration_temporal(bufs, mt, model="translation",
                                        exposure=expo, seam=False)
    pano = composite(rep, cal)
    tag = "on" if expo else "off"
    cv2.imwrite(os.path.join(ROOT, "outputs", "_expo_%s.jpg" % tag), pano)
    print("exposure=%-5s gains.std=%.4f -> outputs/_expo_%s.jpg"
          % (expo, cal["gains"].std(), tag))
print("对比 outputs/_expo_on.jpg 与 _expo_off.jpg")
