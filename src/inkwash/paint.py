"""粗线稿 + 平涂分区 + 阴影分级 -> 放置清单。"""

import cv2
import numpy as np

from .imaging import imread
from .native import C
from .pigments import PAPER, deeper, near_pig
from .strokes import hatch, ink_fit, ink_rule
from .washes import cover


def paint(line, flat, shade, hatch_deg=62, seed=0, log=print, literal=False):
    """line:0-1 线稿密度; flat:RGB 平涂图(纸色处不涂); shade:0/1/2/3 阴影级; 返回 墨线清单, 色块清单"""
    C.seed(seed)
    H, W = line.shape
    ink = list(map(list, ink_fit(line, log=log)[0])) if literal else ink_rule(line, seed, log)
    deep = cv2.erode(np.uint8(shade >= 3), np.ones((5, 5)))
    nl, lb = cv2.connectedComponents(deep)
    for i in range(1, nl):
        ink += hatch(np.uint8(lb == i), hatch_deg, gap=6, w=1.5, z=0, seed=i)
    wash = []
    lay = 0
    f8 = np.uint8(flat)
    key = f8.reshape(-1, 3).astype(np.int64) @ np.array([65536, 256, 1])
    for k in np.unique(key):
        c = np.array([k >> 16, k >> 8 & 255, k & 255], np.float32)
        if np.abs(c - PAPER).max() < 5:
            continue
        Z = np.uint8(key.reshape(H, W) == k)
        prev = PAPER
        for t in range(4):
            R = np.uint8((Z > 0) & (shade >= t))
            if R.sum() < 30:
                continue
            cc = deeper(c, t) if t else c
            dA = -np.log(np.clip(cc, 3, 255) / np.clip(prev, 3, 255))
            prev = cc
            soft = np.zeros((H, W), np.uint8)
            p = cover(R, soft, minnew=7, lam=6.0)
            wash.append(np.column_stack([p, np.full(len(p), near_pig(dA)), np.full(len(p), lay)]))
            lay += 1
    return np.array(ink, np.int32), np.concatenate(wash).astype(np.int32)


def load_inputs(line, flat, shade):
    """读三张输入图，返回 线稿密度, 平涂 RGB, 阴影级"""
    l = imread(line)
    l = l if l.ndim == 2 else cv2.cvtColor(l[..., :3], cv2.COLOR_BGR2GRAY)
    b = imread(flat)[..., 2::-1]
    s = imread(shade)
    s = s if s.ndim == 2 else s[..., 0]
    if not l.shape == b.shape[:2] == s.shape:
        raise ValueError(f"三张输入图尺寸不一致：{l.shape} {b.shape[:2]} {s.shape}")
    return (
        np.clip((235 - l.astype(np.float32)) / 200, 0, 1),
        b,
        np.uint8(np.round((255 - s.astype(np.float32)) / 60)),
    )
