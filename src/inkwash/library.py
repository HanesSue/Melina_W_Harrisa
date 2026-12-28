"""实例库：图集与索引读入内存。导入本模块即载入全库，首次约十几秒，之后读缓存。"""

import collections
import csv
import hashlib

import numpy as np

from .imaging import imread
from .paths import CACHE, LIBRARY


def _stamp(src, folder):
    """索引内容加图集文件的大小与时间，任何一项变动都会重新读取"""
    h = hashlib.sha256(src.read_bytes())
    for p in sorted(folder.glob("*.png")):
        st = p.stat()
        h.update(f"{p.name}{st.st_size}{st.st_mtime_ns}".encode())
    return h.hexdigest()[:12]


def load(csvname, folder, npz, wash):
    """图集+索引 -> 内存；首次读取后缓存"""
    src = LIBRARY / csvname
    p = CACHE / f"{npz}-{_stamp(src, LIBRARY / folder)}.npz"
    if p.exists():
        z = np.load(p)
        return z["d"], z["t"], z["off"], z["meta"]
    R = list(csv.DictReader(src.read_text(encoding="utf-8").splitlines()))
    NM = {"A": "起重收尖", "B": "两头尖", "C": "均匀", "D": "飞白"}
    pages = {}
    D = []
    T = []
    M = []
    off = [0]
    for r in R:
        n = f"{r['边缘']}_{r['形状']}" if wash else f"{r['收笔']}_{NM[r['收笔']]}_粗{r['粗细']}"
        k = f"{n}_{int(r['图集页']):02d}.png"
        if k not in pages:
            pages[k] = imread(LIBRARY / folder / k)
        x, y = int(r["x"]), int(r["y"])
        w, h = (int(r["宽px"]), int(r["高px"])) if wash else (int(r["宽"]), int(r["高"]))
        c = pages[k][y : y + h, x : x + w]
        D.append(c[..., 3].ravel())
        if wash:
            T.append(c[..., 0].ravel())
            M.append(
                [
                    {"硬边": 0, "晕边": 1, "回渗": 2}[r["边缘"]],
                    {"带": 0, "尖带": 1, "楔": 2, "团": 3}[r["形状"]],
                    float(r["宽"]),
                    float(r["长"]),
                    float(r["方向"]),
                    float(r["弯曲"]),
                    w,
                    h,
                    int(r["锚点x"]),
                    int(r["锚点y"]),
                ]
            )
        else:
            M.append(
                [
                    ord(r["收笔"]),
                    float(r["粗细"]),
                    float(r["长度"]),
                    float(r["方向"]),
                    float(r["弓高"]),
                    w,
                    h,
                    int(r["锚点x"]),
                    int(r["锚点y"]),
                ]
            )
        off.append(off[-1] + w * h)
    o = (
        np.concatenate(D),
        (np.concatenate(T) if T else np.zeros(1, np.uint8)),
        np.array(off, np.int64),
        np.array(M, np.float32),
    )
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(p, d=o[0], t=o[1], off=o[2], meta=o[3])
    return o


# 墨线：meta 列为 收笔,粗细,长度,方向,弓高,宽,高,锚点x,锚点y
ID, _, IO, IM = load("墨线索引.csv", "墨线图集", "ink", False)
# 色块：meta 列为 边缘,形状,宽,长,方向,弯曲,宽px,高px,锚点x,锚点y
WA, WT, WO, WM = load("色块索引.csv", "色块图集", "wash", True)
LUT = collections.defaultdict(list)
for i, m in enumerate(IM):
    LUT[(chr(int(m[0])), round(float(m[1]), 1), int(m[2]))].append(i)
LUT = {k: (np.array(v), IM[v, 3], IM[v, 4]) for k, v in LUT.items()}
INK = np.array([1.0, 0.72, 0.5, 0.32], np.float32)  # 墨的四档浓度：浓墨、次浓、淡墨、极淡
Ls = [256, 128, 64, 32, 16, 8]
WS = [1.5, 2.2, 3.2, 4.6, 6.5]


def look(p, w, L, th, bow, k=3):
    if (p, w, L) not in LUT:
        return []
    v, a, b = LUT[p, w, L]
    per = 360.0 if p in "AD" else 180.0
    if per == 180:
        fl = int(np.floor(th / 180.0)) % 2
        th = th % 180.0
        bow = -bow if fl else bow
    da = np.abs((a - th + per / 2) % per - per / 2)
    bb = b
    if per == 180:
        wrap = np.abs(a - th) > 90
        bb = np.where(wrap, -b, b)
    e = da / 180 * np.pi * L * 0.5 + np.abs(bb - bow)
    return v[np.argsort(e)[:k]]
