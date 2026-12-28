"""颜料：固定的吸收向量表，不做连续调色。"""

import csv

import cv2
import numpy as np

from .paths import LIBRARY

LW = np.array([0.299, 0.587, 0.114], np.float32)
PAPER = np.array([249, 249, 246], np.float32)
with (LIBRARY / "颜料表.csv").open(encoding="utf-8") as _g:
    PG = np.array(
        [[float(r["吸收R"]), float(r["吸收G"]), float(r["吸收B"])] for r in csv.DictReader(_g)], np.float32
    )


def EK(g):
    """水痕强弱：浅颜料的边更淡"""
    return float(np.clip(0.16 + PG[g].mean() * 2.2, 0.18, 1))


def near_pig(d):
    """选颜料：色相优先，其次浓度"""
    e = PG - np.clip(d, 0, None)
    l = e @ LW
    return int(np.argmin(l * l + 9 * ((e - l[:, None]) ** 2).sum(1)))


def deeper(c, k):
    """同一颜料叠到第 k 层的颜色：每层明度降 10；低彩度色彩度色相不变，暖粉色变暗时加彩并偏红"""
    q = cv2.cvtColor(np.float32([[c / 255.0]]), cv2.COLOR_RGB2LAB)[0, 0]
    ch = np.hypot(q[1], q[2])
    pink = ch > 8 and q[1] > 0.75 * q[2] and q[0] > 60
    q = q.copy()
    q[0] = max(q[0] - (10 if q[0] > 45 else 6) * k, 4)
    q[1:] *= 1 + 0.3 * k if pink else 1
    if pink:
        q[1] *= 1.08
    return np.clip(cv2.cvtColor(np.float32([[q]]), cv2.COLOR_LAB2RGB)[0, 0], 0.01, 1) * 255
