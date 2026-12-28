"""只凭放置清单重画。唯一的几何操作是整数平移。"""

import csv
from pathlib import Path

import numpy as np

from .imaging import blur as G
from .library import ID, IM, INK, IO
from .native import C, P, f
from .pigments import EK, PG
from .washes import layer


def render(ink, wash, H, W, seed=0, only=None):
    """ink:(n,3) 实例,x,y ；wash:(n,5) 实例,x,y,颜料,层"""
    rng = np.random.default_rng(seed)
    A = np.zeros((H, W, 3), np.float32)
    if only == "A" or (only != "ink" and len(wash)):
        for l in np.unique(wash[:, 4]):
            p = wash[wash[:, 4] == l]
            A += layer(p[:, :3], H, W, EK(p[0, 3]))[..., None] * PG[p[0, 3]]
    if only == "A":
        return A
    S = np.zeros((H, W), np.float32)
    if only != "wash":
        for i, x, y, z in ink:
            w, h, ax, ay = IM[i, 5:9].astype(int)
            C.place(P(S), H, W, P(ID[IO[i] : IO[i + 1]]), int(h), int(w), int(x - ax), int(y - ay), f(INK[z]))
    n = rng.standard_normal((H, W)).astype(np.float32)
    g = G(n, 2.2)
    g /= g.std()
    g2 = G(n, 60)
    g2 /= g2.std()
    pap = np.array([249, 249, 246], np.float32) * (1 + (g * 0.0025 + g2 * 0.0015)[..., None])
    a = np.minimum(1 - np.exp(-S), 0.985)[..., None]
    I = pap * np.exp(-A * (1 + 0.03 * g[..., None]))
    return np.uint8(np.clip(I * (1 - a) + np.array([12, 10, 7]) * a + 0.5, 0, 255))


def save_list(path, ink, wash, H, W):
    """放置清单：除实例编号和整数坐标外没有别的变换参数"""
    with Path(path).open("w", newline="", encoding="utf-8") as g:
        c = csv.writer(g)
        c.writerow(["画幅", W, H, "", ""])
        c.writerow(["类别", "实例编号", "x", "y", "墨浓度档/颜料编号", "层"])
        c.writerows([["墨线", *r, ""] for r in ink])
        c.writerows([["色块", *r] for r in wash])


def load_list(path):
    with Path(path).open(encoding="utf-8") as g:
        r = list(csv.reader(g))
    W, H = int(r[0][1]), int(r[0][2])
    ink = [list(map(int, x[1:5])) for x in r[2:] if x[0] == "墨线"]
    wash = [list(map(int, x[1:6])) for x in r[2:] if x[0] == "色块"]
    return np.array(ink, np.int32).reshape(-1, 4), np.array(wash, np.int32).reshape(-1, 5), H, W
