"""配置加载 —— 读取 YAML,命令行参数可覆盖(静态拼接 run_stitch 用)。

最终取值优先级:命令行参数 > 配置文件 > 内置兜底(下面的 DEFAULTS)。
这样平时改路径/参数只需编辑 dev/static.yaml,不用动代码;
偶尔想临时换输入,再用命令行参数盖掉即可。
"""

import os
import yaml

# 内置兜底默认值:配置文件不存在或缺字段时用这套
DEFAULTS = {
    "input": {
        "dir": "data/samples",   # 输入图片文件夹
        "detector": "orb",       # orb 或 sift
    },
    "diagnose": {
        "enabled": True,
        "min_matches": 15,       # 相邻图匹配点低于此值判为"重叠不足"
    },
    "stitch": {
        "projection": "scans",   # scans=平直长卷 / panorama=球面(会弯)
        "group_size": 4,         # 整体拼接失败时,分组拼接每组张数
        "crop_black_border": True,
        "conf": 0.5,             # 拼接置信度阈值,默认1.0太严会丢首尾图
    },
    "output": {
        "path": "outputs/result.jpg",
        "timestamp": True,       # 输出文件名自动加时间戳,避免覆盖上次结果
    },
}


def _deep_merge(base, override):
    """递归合并:override 里有的字段覆盖 base,其余保留 base。"""
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path=None):
    """加载配置。path 指向 yaml;不存在则只用内置默认值。"""
    cfg = DEFAULTS
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        cfg = _deep_merge(DEFAULTS, user)
    return cfg
