# minepano

矿井多摄像头**水平长卷**全景拼接 —— 把多路摄像头画面首尾相接,拼成类似清明上河图的长卷。
只做水平(首尾)拼接,不做上下拼接。

项目有两条主线:

- **静态批量拼接**:把若干静态图一次性拼成一张长卷(阶段1验证用)。
- **实时多路拼接**:固定摄像头**标定一次**,之后**每帧只做 remap+blend**,实时输出视频流。
  支持 CPU / GPU / 全 GPU(NVDEC 解码 + GPU 合成 + NVENC 编码)三种后端。

---

## 核心思想:标定与合成分离

实时的命脉。摄像头固定 ⟹ 各路画面几何关系不变 ⟹ 变换矩阵只需算一次:

| | 做什么 | 频率 | 快慢 |
|---|---|---|---|
| **标定** | 算变换链 → 生成每路 remap 表 + 羽化权重 | **一次** | 慢(秒级) |
| **合成** | 按标定结果,每帧 warp + 融合出全景 | **每帧** | 快(毫秒级) |

> 标定 = 写菜谱(一次);合成 = 按菜谱炒菜(每帧)。摄像头一旦移动,标定失效需重标。

---

## 演进路径

| 阶段 | 场景 | 匹配器 | 摄像头 |
|------|------|--------|--------|
| **阶段1** | 清明上河图截图,跑通流程 | 经典 ORB/SIFT (`ClassicMatcher`) | — |
| **阶段2** | 矿井真实素材,暗光弱纹理 | 经典 ORB/SIFT + CLAHE 对比度增强 | 固定→离线标定复用;可移动→重标定 |

---

## 安装

分三层,按需安装:

```bash
# 第1层:基础(静态拼接 + CPU 实时)—— 必装
pip install -r requirements.txt
#   注意:必须用 opencv-contrib-python,普通版缺拼接细节模块

# 第2层:GPU 实时(可选,需 NVIDIA 显卡)
#   - PyTorch(CUDA 版,自带 runtime,只要驱动够新即可,系统 CUDA 版本无需匹配):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
#   - 全 GPU 管线的 NVDEC 硬解:
pip install PyNvVideoCodec
#   - 视频编码需要系统装有 ffmpeg(命令行可用,支持 libx264 / h264_nvenc)

# 第3层:阶段2 深度匹配(矿井真实素材时再装)
pip install kornia        # LoFTR 走这个最省事
# pip install git+https://github.com/cvg/LightGlue.git
```

---

## 用法

### A. 静态批量拼接

把图命名为 `01.png ~ NN.png`(从左到右,相邻保留 15–30% 重叠)放进 `data/samples/`:

```bash
python dev/run_stitch.py                 # 读 dev/static.yaml,输出带时间戳
python dev/run_stitch.py -i 别的目录 -o out.jpg --detector sift
```

流程:读图 → 重叠诊断 → SCANS 拼接(失败自动分组降级) → 裁黑边 → 保存。
诊断会逐对报告相邻图匹配点数,某对"重叠不足"说明那两张没有公共区域。

### B. 实时直播拼接(配置驱动,推荐)

摄像头地址写在 `configs/realtime.yaml` 的 `cameras` 列表里,程序按列表顺序逐路拉流、合成、
推流(不查 ZLM、无自动发现)。拼好的全景会标注每路画面归属(`CAM 1..N` 或自定义名)。

**真实摄像头**:把 `cameras` 换成各摄像头的 RTSP/RTMP 地址,然后:

```bash
python scripts/run_realtime.py           # 读 configs/realtime.yaml,按 cameras 拉流合成
# VLC 观看 output.url(留空则 rtsp://<host>:<rtsp_port>/<app>/<stream_name>)
#    (延迟敏感:VLC 偏好 → 输入/编解码器 → 网络缓存调到 ~200ms)
```

**用本地视频模拟摄像头测试**(暂无真摄像头时):

```bash
# ① 启动流媒体服务器(ZLMediaKit 的 MediaServer.exe)
# ② 把一个视频切成 N 路横向重叠条带,再当摄像头推到 ZLM(cam01..camNN)
python dev/make_crops.py data/all.mp4 -n 6     # 切 6 路 → data/raw2
python dev/push_streams_synced.py              # 读 realtime.yaml:num_cams / push.video_dir
# ③ cameras 里填这些流地址(rtsp://127.0.0.1:8554/live/cam01 ..),再跑 run_realtime.py
```

> 找不到匹配标定时会自动从各路实时流录一段缓冲标定;改了摄像头位置想重标,把
> `realtime.yaml` 的 `calibrate.force` 设 true 即可。

`configs/realtime.yaml` 常用项(详见文件内注释):

| 配置项 | 作用 |
|------|------|
| `cameras` | ★ 各路摄像头地址(逐行 RTSP/RTMP);实时路数 = 列表条数 |
| `camera_names` | (可选)各路名字,标注在全景上;留空则 `CAM 1..N` |
| `pull_mode` | `single`(单线程顺序,最稳) / `per_stream`(每路一线程,更跟手) |
| `compose.gpu` | GPU(grid_sample)合成 / CPU |
| `compose.encoder` | `libx264`(CPU软编) / `h264_nvenc`(GPU硬编) |
| `output.url` | 推流地址(留空则用 `server` + `stream_name` 拼) |
| `output.label_cams` | 在全景上标注每路画面归属 |
| `output.max_width` | 推流宽度上限(超宽全景缩到 4K 内) |
| `calibrate.*` | 自动标定参数(方法 / 检测器 / 模型…) |
| `num_cams` | 仅 `dev/push_streams_synced.py` 测试推流用(推几路) |

> 标定全自动(找不到就从各路实时流录缓冲标,`calibrate.force=true` 可强制重标)。
> 造测试数据:`dev/make_crops.py`(把一个视频切成 N 路横向重叠条带)、
> `dev/make_fake_streams.py`(从静态图生成模拟多路视频)。
>
> RTSP 拉流用 OpenCV `VideoCapture` 后台抓帧(始终保鲜"最新帧")。默认 `single`
> 单线程顺序抓帧,绕开 OpenCV FFmpeg 后端多路并发解码的 `async_lock` 崩溃;
> `per_stream` 每路独立线程,消除单线程拉多路造成的丢帧抖动(需自测稳定)。

### C. 离线:本地视频文件 → 全景 mp4(不需服务器)

不拉流、不推流,把本地多路视频跑成一个全景 mp4,跑完打印帧率。配置驱动,右击即可:

```bash
python dev/run_offline.py               # 读 dev/offline.yaml
```

`dev/offline.yaml` 常用项:

| 配置项 | 作用 |
|------|------|
| `num_cams` / `input` / `output` | 路数 / 视频文件夹 / 输出 mp4 路径 |
| `compose.gpu` | GPU 合成 / CPU |
| `compose.gpu_decode` | 全 GPU:NVDEC 硬解到显存(隐含 gpu) |
| `compose.encoder` | `libx264` / `h264_nvenc` |
| `compose.split` | `1`=单文件(缩4K) / `0`=分段全分辨率 / `N`=切N段 |
| `max_frames` | 限帧(0=全部;>0 用于快速试跑 / 测帧率) |

输出为 **H.264**(Windows 11 原生可播)。超宽全景(18 路约 1.9 万像素)超过编码器上限时,
默认缩放到 4K 内单文件;`split: 0` 则横向切多段保留全分辨率。

> 标定不存在时:run_offline **不自动标定** —— 先跑一次直播服务,它会自动标定并存到 `calib/`,
> run_offline 再按 `num_cams` 自动找到复用。

---

## 性能参考(RTX 3050 Laptop 4GB,全 GPU 管线)

| 路数 | 分辨率 | 端到端 FPS | 实时 |
|---|---|---|---|
| 4 | 720p | 39.8 | ✓✓ 流畅 |
| 6 | 720p | 28.7 | ✓ 接近 |
| 6 | 1080p | 23.6 | 接近 |
| 18 | 720p | 10.3 | ✗ |
| 18 | 1080p | 8.8 | ✗ |

**结论**:实时甜点 ~4-6 路,受**单 NVDEC 解码引擎**限制(路数是主因,分辨率次要)。
18 路 30fps 需要多 NVDEC 引擎的 GPU 或多机分摊 —— **代码不用改,换硬件即达标**。

---

## 目录结构

> **本项目以「直播视频拼接」为主线**:`minepano/`(引擎)+ `scripts/run_realtime.py`(入口)
> + `configs/realtime.yaml`(配置)就是生产所需的全部。**所有开发期/非直播的东西
> (离线视频拼接、图片拼接、摄像头模拟、造测试数据)统一收在 `dev/` 一个目录里**,
> 其中 `dev/lib/` 放非直播的引擎代码,与直播引擎 `minepano/` 彻底分开。

```
minepano/                       # ★ 直播引擎(纯,只含直播用到的)
├── compositor.py               # 在线合成:CPU 版(每帧 remap+blend,离线也复用)
├── compositor_gpu.py           # 在线合成:GPU 版(grid_sample)
├── calibrate.py                # 离线标定:变换链→remap表+权重→存盘(直播自动标定/离线复用)
├── matchers.py                 # 特征匹配器:ClassicMatcher(ORB/SIFT,标定时用)
└── io/                         # 直播流 I/O
    ├── rtsp.py                 #   多路 RTSP 拉流(后台抓帧;single/per_stream 线程模式)
    └── writer.py               #   StreamPusher:全景实时推流(ffmpeg → RTSP/RTMP)
scripts/
└── run_realtime.py             # ★ 直播服务(唯一生产入口;按 realtime.yaml 的 cameras 拉流)
configs/
└── realtime.yaml               # ★ 直播服务配置(摄像头地址写 cameras 列表)
dev/                            # ☆ 开发期/非直播:全在这一个目录
├── run_offline.py              #   离线:本地视频文件 → 全景 mp4(读 offline.yaml)
├── run_stitch.py               #   图片批量拼接(读 static.yaml)
├── make_crops.py               #   把一个视频切成 N 路横向重叠条带(造测试数据)
├── make_fake_streams.py        #   从静态图生成模拟多路视频(造测试数据)
├── push_streams_synced.py      #   把本地视频当摄像头推到 ZLM(测试直播链路)
├── offline.yaml · static.yaml  #   离线/图片拼接配置
└── lib/                        #   非直播引擎代码
    ├── loader.py               #     自然排序读图(图片拼接/造数据/视频排序)
    ├── video.py                #     多路视频文件源(CPU 解码)
    ├── gpu_decode.py           #     多路 NVDEC 硬解到 GPU(全 GPU 管线)
    ├── pano_writer.py          #     离线写文件(单文件/分段 mp4)
    ├── stitcher.py             #     图片拼接(SCANS+分组降级+裁边)
    ├── diagnose.py             #     图片拼接重叠诊断
    └── config.py               #     图片拼接的 YAML 配置加载
├── calib/                      # 标定文件 *.npz(不入库)
├── data/                       # 数据(不入库)
│   ├── raw/                    #   摄像头视频源(dev/push_streams_synced 推它)
│   ├── samples/ samples_720/   #   图片拼接输入(run_stitch)
│   ├── streams_720/            #   720p 模拟流
│   └── fake_streams/           #   make_fake_streams 生成的模拟视频
├── outputs/                    # 结果(不入库)
├── requirements.txt
└── README.md
```

---

## 设计要点

- **平面投影长卷**:标定与拼接都用相似变换 / `SCANS` 模式(平面/仿射)而非 `PANORAMA`
  (球面),保证长条平直不弯 —— 这正是"清明上河图式"长卷需要的。
- **预归一化权重**:标定时把各路融合权重预先除以总权重(使和为1),在线合成只需
  加权累加,省掉每帧除法 —— 数学等价,但 CPU 提速数倍,也是 GPU 版的算法基础。
- **可插拔分层**:解码源(`MultiVideoSource`/`MultiGpuDecoder`)、
  合成后端(CPU/GPU)、写出(文件/未来推流)都对上层透明,换实现不动主逻辑。
- **全 GPU 管线**:NVDEC 解码、grid_sample 合成、NVENC 编码分属三套独立 GPU 引擎,
  数据全程驻留显存,绕开 CPU↔GPU 传输与 Python GIL。

---

## 路线图

- [x] 静态拼接 + 标定/合成分离 + CPU/GPU/全GPU 实时管线
- [x] 接入 RTSP 拉流 + 推全景流回 ZLMediaKit(VLC 实时观看)
- [ ] 矿井暗光预处理(CLAHE 直方图均衡)
- [ ] 直播 GPU 解码(当前 RTSP 走 OpenCV/FFmpeg **CPU** 解码;合成/编码已 GPU)。实测结论:
      ① PyNvVideoCodec 自带 `CreateDemuxer` 开 `rtsp://` 会**段错误崩溃**(只支持文件),
      需外挂 PyAV/ffmpeg 解复用抽包再喂 NVDEC;② cv2 硬解(`CAP_PROP_HW_ACCELERATION`)
      会把帧下载回内存,1080p 反而更慢(99 vs CPU 141 帧/秒);③ 纯 NVDEC 留显存可达
      214 帧/秒,但**单 NVDEC 引擎**封顶 → 18 路到不了实时;④ 多线程 CPU 解码可吃多核
      但次线性、且笔记本散热受限。**18 路实时是硬件问题**(多 NVDEC 引擎 GPU / 多机分摊)。
- [ ] 可移动摄像头:画面突变/接缝误差触发的**事件驱动重标定** + 平滑过渡
- [ ] 曝光补偿,进一步消除路间亮度跳变
