"""图像读写与模糊。读写走字节流，路径里可以有中文。"""

from pathlib import Path

import cv2
import numpy as np


def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def imread(p):
    a = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError(f"无法读取图像：{p}")
    return a


def imwrite(p, a):
    cv2.imencode(Path(p).suffix, a)[1].tofile(p)
