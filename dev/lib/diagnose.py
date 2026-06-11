"""重叠诊断 —— 拼接前先验证相邻图是否有足够重叠。

清明上河图测试最常见的失败:把长卷切成了无重叠片段。
本模块逐对检测相邻图的匹配点数量,提前定位问题,
避免盲目调试。
"""

from dataclasses import dataclass
from typing import List
import numpy as np

from minepano.matchers import ClassicMatcher


@dataclass
class PairReport:
    index_left: int
    index_right: int
    num_matches: int
    ok: bool


def diagnose(images: List[np.ndarray], matcher: ClassicMatcher,
             min_matches: int = 15) -> List[PairReport]:
    """逐对诊断相邻图重叠,返回每对的报告。"""
    reports = []
    for i in range(len(images) - 1):
        pts1, pts2 = matcher.match(images[i], images[i + 1])
        n = len(pts1)
        reports.append(PairReport(i, i + 1, n, n >= min_matches))
    return reports


def print_report(reports: List[PairReport]) -> bool:
    """打印诊断表,返回是否全部通过。"""
    print("=" * 56)
    print("重叠诊断 —— 相邻图匹配点数量")
    print("=" * 56)
    all_ok = True
    for r in reports:
        flag = "OK" if r.ok else ">>> 重叠不足!"
        if not r.ok:
            all_ok = False
        print(f"  图{r.index_left + 1:>2} <-> 图{r.index_right + 1:>2} : "
              f"{r.num_matches:>4} 个匹配   {flag}")
    print("=" * 56)
    if all_ok:
        print("结论:相邻图重叠充分,可以拼接。\n")
    else:
        print("结论:存在重叠不足的相邻对。")
        print("建议:重新截图,相邻片段保留 15-30% 重叠区。\n")
    return all_ok
