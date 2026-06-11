"""特征匹配器 ClassicMatcher(ORB/SIFT)—— 从相邻两图找公共特征点,供标定估变换。

只在【标定】时用:对相邻两路画面提取特征点并做 knn + Lowe ratio 匹配,
输出两组一一对应的匹配点坐标 (pts1, pts2),供 calibrate 估计相邻变换矩阵。
"""

import cv2
import numpy as np


class ClassicMatcher:
    """经典特征匹配器:基于 ORB 或 SIFT 提取特征点并 knn+ratio 匹配。

    纹理丰富的场景(如清明上河图)表现良好;暗光、弱纹理岩壁场景可能失败
    (可在构造时开 clahe 增强对比度)。
    """

    def __init__(self, detector: str = "orb", n_features: int = 4000,
                 ratio: float = 0.75, clahe: bool = False):
        """
        Args:
            detector: "orb" 或 "sift"
            n_features: 最多提取的特征点数
            ratio: Lowe's ratio test 阈值,越小匹配越严格
            clahe: 匹配前做 CLAHE 局部对比度增强 —— 暗光/弱纹理/低对比度
                   (如水墨画、矿井岩壁)下能从近乎无特征的画面里提出特征。
        """
        self.ratio = ratio
        self.clahe = cv2.createCLAHE(2.0, (8, 8)) if clahe else None
        detector = detector.lower()
        if detector == "sift":
            self.detector = cv2.SIFT_create(nfeatures=n_features)
            self.norm = cv2.NORM_L2
        elif detector == "orb":
            self.detector = cv2.ORB_create(nfeatures=n_features)
            self.norm = cv2.NORM_HAMMING
        else:
            raise ValueError(f"未知 detector: {detector},请用 'orb' 或 'sift'")

        # knnMatch + ratio test 比 crossCheck 更稳
        self.bf = cv2.BFMatcher(self.norm)

    def detect_compute(self, img):
        """算一张图的特征(灰度 + 可选 CLAHE)。返回 (keypoints, descriptors)。
        供跨时刻搜索时按帧缓存特征,避免重复计算。"""
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self.clahe is not None:
            g = self.clahe.apply(g)
        return self.detector.detectAndCompute(g, None)

    def match_features(self, k1, d1, k2, d2):
        """对两组已算好的特征做 knn+ratio 匹配,返回 (pts1, pts2)。"""
        if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
            return np.empty((0, 2)), np.empty((0, 2))
        knn = self.bf.knnMatch(d1, d2, k=2)
        good = [pair[0] for pair in knn
                if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance]
        if not good:
            return np.empty((0, 2)), np.empty((0, 2))
        pts1 = np.float32([k1[m.queryIdx].pt for m in good])
        pts2 = np.float32([k2[m.trainIdx].pt for m in good])
        return pts1, pts2

    def match(self, img1, img2):
        """对相邻两图提特征并匹配,返回 (pts1, pts2):两组 (N,2) 一一对应的
        匹配点坐标(像素);失败返回空数组。img1/img2 均为 BGR 图。"""
        k1, d1 = self.detect_compute(img1)
        k2, d2 = self.detect_compute(img2)
        return self.match_features(k1, d1, k2, d2)
