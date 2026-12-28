"""上色形状实例：带状、团块、尖楔 × 尺寸 × 长宽比 × 方向 × 弯曲 × 边缘方式。
每个实例两通道：灰度=颜料浓淡(128=平均)，透明度=湿润范围。颜色另由颜料表给出。"""

import csv

import cv2
import numpy as np
from PIL import Image

from ..imaging import blur as G
from ..paths import LIBRARY


def textures():
    """平涂与回渗的浓淡纹理，各备几种缩放"""
    a = np.array(Image.open(LIBRARY / "母样/水彩.jpeg").convert("RGB")).astype(np.float32)
    L = a @ np.array([0.299, 0.587, 0.114], np.float32)
    D = -np.log(np.clip(L / 247, 0.05, 1))
    fl = D[190:1560, 170:1020]
    wt = D[190:1560, 1290:2130]
    fl = fl / fl.mean()
    fl = (
        1 + (G(fl, 40) - 1) * 0.9 + (G(fl, 3) - G(fl, 40)) * 1.0 + (fl - G(fl, 3)) * 0.55
    )  # 大起伏、小斑、颗粒
    wt = wt / wt.mean()
    return {
        "平涂": [cv2.resize(fl, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for s in (0.45, 0.65, 0.9)],
        "回渗": [
            cv2.resize(wt, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for s in (0.2, 0.32, 0.5, 0.8)
        ],
    }


def tex(TX, rng, kind, w, h):
    T = TX[kind]
    if kind == "平涂":
        c = [t for t in T if t.shape[0] > h + 4 and t.shape[1] > w + 4]
        t = c[rng.integers(len(c))]
    else:
        c = [t for t in T if t.shape[0] > h + 4 and t.shape[1] > w + 4]
        t = c[0]
    y = rng.integers(t.shape[0] - h)
    x = rng.integers(t.shape[1] - w)
    p = t[y : y + h, x : x + w]
    if rng.random() < 0.5:
        p = p[:, ::-1]
    if rng.random() < 0.5:
        p = p[::-1]
    return p


SS = 3


def shape(rng, form, W, Ln, th, bow):
    s = bow * Ln
    c, sn = np.cos(th), np.sin(th)
    r = max(abs(c), abs(sn)) * 0 + np.hypot(Ln / 2, W / 2 + abs(s)) + 4
    w = h = int(np.ceil(r)) * 2
    y, x = np.mgrid[0 : h * SS, 0 : w * SS].astype(np.float32)
    x = (x + 0.5) / SS - w / 2
    y = (y + 0.5) / SS - h / 2
    p = x * c + y * sn
    q = -x * sn + y * c
    q = q - s * (1 - np.clip(2 * p / Ln, -1.2, 1.2) ** 2) + s * 0.5
    t = 2 * p / Ln
    if form == "带":
        n = 5.0
        f = np.abs(t) ** n + np.abs(2 * q / W) ** 2.6
    elif form == "团":
        f = np.abs(t) ** 2.3 + np.abs(2 * q / W) ** 2.3
    elif form == "尖带":
        hw = np.sqrt(np.clip(1 - np.abs(t) ** 1.7, 0, 1)) * np.clip(1 - np.abs(t), 0, 1) ** 0.35
        f = np.where(np.abs(t) < 1, (2 * np.abs(q) / W / np.maximum(hw, 1e-3)), 9) ** 2
    elif form == "楔":
        hw = np.clip((t + 1) / 2, 0, 1)
        f = np.where((t > -1) & (t < 1), (2 * np.abs(q) / W / np.maximum(hw, 1e-3)), 9) ** 2
        f = np.maximum(f, np.clip(t, 0, 2) ** 8)
    an = np.arctan2(2 * q / W, t)
    k = rng.uniform(0, 6.28, 4)
    wob = 1 + min(0.05, 0.8 / W) * (
        np.sin(3 * an + k[0]) + 0.7 * np.sin(5 * an + k[1]) + 0.5 * np.sin(9 * an + k[2])
    )
    m = np.uint8(f < wob * wob)
    return cv2.resize(m * 255, (w, h), interpolation=cv2.INTER_AREA)


SPEC = []
for W in (5, 8, 12, 18, 28, 44, 68, 104):
    nd = 12 if W < 10 else 18
    for R in (2, 3.5, 6):
        if W * R > 420:
            continue
        for b in (-0.16, 0, 0.16) if R == 2 else (-0.2, -0.1, 0, 0.1, 0.2):
            for form in ("带", "尖带"):
                SPEC += [(form, W, W * R, np.pi * d / nd, b) for d in range(nd)]
    for d in range(24):
        for R in (1.0, 1.8, 3.0):
            SPEC.append(("楔", W, W * R, 2 * np.pi * d / 24, 0))
for W in (4, 6, 9, 13, 19, 28, 40, 58, 84, 120, 170):
    for R in (1.0, 1.35):
        for d in range(4 if R == 1 else 8):
            SPEC.append(("团", W, W * R, np.pi * d / 8 + 0.1, 0))


def build(out=LIBRARY):
    (out / "色块图集").mkdir(parents=True, exist_ok=True)
    TX = textures()
    rng = np.random.default_rng(3)
    rows = []
    n = 0
    for mode in ("硬边", "晕边", "回渗"):
        P = 4096
        for form in ("带", "尖带", "楔", "团"):
            k = 0
            im = np.zeros((P, P, 2), np.uint8)
            x = y = 2
            rh = 0

            def flush():
                H = min(y + rh + 2, P)
                cv2.imwrite(
                    f"{out}/色块图集/{mode}_{form}_{k + 1:02d}.png",
                    np.dstack([im[:H, :, 0]] * 3 + [im[:H, :, 1]]),
                    [cv2.IMWRITE_PNG_COMPRESSION, 4],
                )

            for f, W, Ln, th, b in SPEC:
                if f != form or (mode != "硬边" and W < 12) or (mode == "回渗" and form in ("楔", "尖带")):
                    continue
                m = shape(rng, f, W, Ln, th, b)
                if mode == "晕边":
                    r = W * 0.17
                    m = cv2.erode(m, cv2.getStructuringElement(2, (int(r) * 2 + 1,) * 2))
                    m = np.uint8(np.clip(G(m.astype(np.float32), r * 0.95), 0, 255))
                ys, xs = np.where(m > 6)
                if len(ys) == 0:
                    continue
                y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
                c = m.shape[0] // 2
                m = m[y0:y1, x0:x1]
                h, w = m.shape
                t = np.uint8(np.clip(tex(TX, rng, "回渗" if mode == "回渗" else "平涂", w, h) * 128, 0, 255))
                if x + w + 2 > P:
                    x = 2
                    y += rh + 2
                    rh = 0
                if y + h + 2 > P:
                    flush()
                    k += 1
                    im = np.zeros((P, P, 2), np.uint8)
                    x = y = 2
                    rh = 0
                im[y : y + h, x : x + w] = np.dstack([t, m])
                rows.append(
                    (
                        n,
                        mode,
                        form,
                        W,
                        round(Ln, 1),
                        round(np.degrees(th), 1),
                        b,
                        k + 1,
                        x,
                        y,
                        w,
                        h,
                        c - x0,
                        c - y0,
                    )
                )
                n += 1
                x += w + 2
                rh = max(rh, h)
            flush()
            print(mode, form, n, flush=True)
    with (out / "色块索引.csv").open("w", newline="", encoding="utf-8") as f:
        c = csv.writer(f)
        c.writerow(
            [
                "编号",
                "边缘",
                "形状",
                "宽",
                "长",
                "方向",
                "弯曲",
                "图集页",
                "x",
                "y",
                "宽px",
                "高px",
                "锚点x",
                "锚点y",
            ]
        )
        c.writerows(rows)
