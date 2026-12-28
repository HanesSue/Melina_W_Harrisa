"""技法实例库生成器：母样 -> 穷举实例。拼接时只允许平移，因此方向、长度、弯曲、粗细都在这里展开。
尺度：画幅宽 2312 像素。"""

import csv

import cv2
import numpy as np
from PIL import Image

from ..imaging import blur as G
from ..paths import LIBRARY


# ---------------- 墨线母样：拉直、归一 ----------------
def masters():
    a = np.array(Image.open(LIBRARY / "母样/墨线.jpeg").convert("RGB")).astype(np.float32)
    L = a @ np.array([0.299, 0.587, 0.114], np.float32)
    bg = G(cv2.dilate(L, np.ones((151, 151))), 60)
    d = np.clip((bg - L - 10) / (bg - 34), 0, 1)
    R = [
        (108, 117),
        (230, 247),
        (348, 379),
        (477, 508),
        (601, 647),
        (727, 775),
        (858, 903),
        (977, 1050),
        (1101, 1185),
        (1246, 1315),
        (1372, 1481),
        (1525, 1640),
    ]
    M = []
    for y0, y1 in R:
        pad = int((y1 - y0) * 0.35) + 6
        s = d[y0 - pad : y1 + pad]
        x = np.where((s > 0.4).any(0))[0]
        s = s[:, x.min() : x.max() + 1]
        w = np.maximum(s, 1e-4)
        yc = G(((w * np.arange(s.shape[0])[:, None]).sum(0) / w.sum(0)).astype(np.float32)[None], 40)[0]
        hw = np.percentile((s > 0.5).sum(0), 99) / 2
        n = 96
        v = np.linspace(-1.25, 1.25, n)
        mx, my = np.meshgrid(
            np.linspace(0, s.shape[1] - 1, 2048).astype(np.float32), v.astype(np.float32) * hw
        )
        my += np.interp(np.linspace(0, s.shape[1] - 1, 2048), np.arange(s.shape[1]), yc)
        s = np.clip((s - 0.16) / (np.percentile(s[s > 0.5], 70) * 0.97 - 0.16), 0, 1)
        M.append(cv2.remap(s, mx, my.astype(np.float32), cv2.INTER_LINEAR, borderValue=0))
    return M


PROF = {
    "A": ("起重收尖", [3, 5, 7, 10]),
    "B": ("两头尖", [2, 4, 8]),
    "C": ("均匀", [9, 0]),
    "D": ("飞白", [6, 11]),
}
WID = [1.5, 2.2, 3.2, 4.6, 6.5]
#  长度: (方向数, 弯曲级数, 最大弓高/长度)
LEN = {
    8: (16, 3, 0.22),
    16: (24, 5, 0.22),
    32: (36, 5, 0.22),
    64: (48, 7, 0.22),
    128: (90, 9, 0.18),
    256: (96, 7, 0.10),
}
ALLOW = {
    "A": ([1.5, 2.2, 3.2, 4.6, 6.5], [8, 16, 32, 64, 128, 256], 1),
    "B": ([1.5, 2.2, 3.2, 4.6, 6.5], [8, 16, 32, 64, 128, 256], 2),
    "C": ([1.5, 2.2, 3.2], [16, 32, 64, 128, 256], 2),
    "D": ([3.2, 4.6, 6.5], [64, 128], 1),
}
SS = 3


def arc(L, s, th):
    """返回采样坐标 t∈[0,1]、u(像素) 以及裁片中心"""
    c, sn = np.cos(th), np.sin(th)
    ex = abs(c) * L / 2 + abs(sn) * abs(s) + 7
    ey = abs(sn) * L / 2 + abs(c) * abs(s) + 7
    w, h = int(np.ceil(ex)) * 2, int(np.ceil(ey)) * 2
    y, x = np.mgrid[0 : h * SS, 0 : w * SS].astype(np.float32)
    x = (x + 0.5) / SS - w / 2
    y = (y + 0.5) / SS - h / 2
    p = x * c + y * sn
    q = -x * sn + y * c
    if abs(s) < 0.3:
        return p / L + 0.5, q, w, h
    g = np.sign(s)
    R = (L * L / 4 + s * s) / (2 * abs(s))
    cq = s - R * g
    r = np.hypot(p, q - cq)
    phi = np.arctan2(p, (q - cq) * g)
    return phi * R / (2 * R * np.arcsin(min(L / 2 / R, 1))) + 0.5, (r - R) * g, w, h


class Atlas:
    def __init__(s, name, rgba):
        s.name, s.rgba, s.P, s.k = name, rgba, 4096, 0
        s.new()

    def new(s):
        s.im = np.zeros((s.P, s.P), np.uint8)
        s.x = s.y = 2
        s.rh = 0

    def add(s, a):
        h, w = a.shape
        if s.x + w + 2 > s.P:
            s.x = 2
            s.y += s.rh + 2
            s.rh = 0
        if s.y + h + 2 > s.P:
            s.flush()
            s.k += 1
            s.new()
        s.im[s.y : s.y + h, s.x : s.x + w] = a
        r = (s.k, s.x, s.y)
        s.x += w + 2
        s.rh = max(s.rh, h)
        return r

    def flush(s):
        H = min(s.y + s.rh + 2, s.P)
        a = s.im[:H]
        o = np.empty((H, s.P, 4), np.uint8)
        o[..., :3] = s.rgba
        o[..., 3] = a
        cv2.imwrite(f"{s.name}_{s.k + 1:02d}.png", o[..., [2, 1, 0, 3]], [cv2.IMWRITE_PNG_COMPRESSION, 4])


def build(out=LIBRARY):
    (out / "墨线图集").mkdir(parents=True, exist_ok=True)
    rows = []
    n = 0
    strip = {}
    M = masters()
    rng = np.random.default_rng(7)
    for p, (_nm, ms) in PROF.items():
        for wi, w in enumerate(WID):
            for L in LEN:
                strip[p, w, L] = G(
                    cv2.resize(
                        M[ms[wi % len(ms)]],
                        (max(int(L * SS), 24), max(int(w * 1.25 * SS) * 1 + 3, 6)),
                        interpolation=cv2.INTER_AREA,
                    ),
                    0.35,
                )
    for p, (ws, Ls, sym) in ALLOW.items():
        for w in ws:
            at = Atlas(f"{out}/墨线图集/{p}_{PROF[p][0]}_粗{w}", (10, 9, 5))
            for L in Ls:
                nd, nc, sm = LEN[L]
                st = strip[p, w, L]
                sh, sw = st.shape
                for di in range(nd // sym):
                    th = 2 * np.pi * di / nd
                    for ci in range(nc):
                        s = 0.0 if nc == 1 else (ci - (nc - 1) / 2) / ((nc - 1) / 2) * sm * L
                        t, u, cw, ch = arc(L, s, th)
                        ph = rng.uniform(0, 6.28, 3)
                        u = u + 0.22 * np.sin(t * L / 9 + ph[0]) + 0.18 * np.sin(t * L / 23 + ph[1])
                        a = cv2.remap(
                            st,
                            (t * sw - 0.5).astype(np.float32),
                            ((u / (w / 2) / 1.25 + 1) / 2 * sh - 0.5).astype(np.float32),
                            cv2.INTER_LINEAR,
                            borderValue=0,
                        )
                        a[(t < 0) | (t > 1)] = 0
                        a = np.uint8(
                            np.clip(
                                cv2.resize(a, (cw, ch), interpolation=cv2.INTER_AREA) * 255 * 1.05, 0, 255
                            )
                        )
                        ys, xs = np.where(a > 6)
                        if len(ys) == 0:
                            continue
                        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                        a = a[y0:y1, x0:x1]
                        k, ax, ay = at.add(a)
                        rows.append(
                            (
                                n,
                                p,
                                w,
                                L,
                                round(np.degrees(th), 2),
                                round(s, 2),
                                k + 1,
                                ax,
                                ay,
                                x1 - x0,
                                y1 - y0,
                                cw // 2 - x0,
                                ch // 2 - y0,
                            )
                        )
                        n += 1
            at.flush()
            print(p, w, n, flush=True)
    with (out / "墨线索引.csv").open("w", newline="", encoding="utf-8") as f:
        c = csv.writer(f)
        c.writerow(
            ["编号", "收笔", "粗细", "长度", "方向", "弓高", "图集页", "x", "y", "宽", "高", "锚点x", "锚点y"]
        )
        c.writerows(rows)
