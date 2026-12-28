"""上色：用色块实例铺满一个区域，再把同层实例融成一层。"""

import cv2
import numpy as np

from .imaging import blur as G
from .library import WA, WM, WO, WT
from .native import C, P, f

sx = []
sy = []
so = [0]
sw = []
FE = [None] * len(WM)
order_w = np.argsort(WM[:, 2], kind="stable")
for i in range(len(WM)):
    w, h, ax, ay = WM[i, 6:10].astype(int)
    m = WA[WO[i] : WO[i + 1]].reshape(h, w)
    st = max(1, int(np.sqrt((m > 100).sum() / 260)))
    yy, xx = np.where(m[::st, ::st] > 100)
    sx.append(xx * st - ax)
    sy.append(yy * st - ay)
    so.append(so[-1] + len(xx))
    sw.append(st * st)
sx = np.concatenate(sx).astype(np.int16)
sy = np.concatenate(sy).astype(np.int16)
so = np.array(so, np.int64)
sw = np.array(sw, np.float32)
wdt = WM[:, 2].astype(np.float32).copy()
mode = WM[:, 0].astype(np.uint8)
# cover 需要按宽升序的索引
perm = order_w.astype(np.int64)
_sx = np.concatenate([sx[so[i] : so[i + 1]] for i in perm])
_sy = np.concatenate([sy[so[i] : so[i + 1]] for i in perm])
_so = np.concatenate([[0], np.cumsum([so[i + 1] - so[i] for i in perm])]).astype(np.int64)
_sw = sw[perm]
_wd = wdt[perm]
_md = mode[perm]


def feather(i):
    if FE[i] is None:
        w, h = WM[i, 6:8].astype(int)
        m = WA[WO[i] : WO[i + 1]].reshape(h, w)
        FE[i] = np.minimum(
            cv2.distanceTransform(np.uint8(np.pad(m, 1) > 60), cv2.DIST_L2, 3)[1:-1, 1:-1]
            / (WM[i, 2] * 0.35),
            1,
        ).astype(np.float32)
    return FE[i]


def cover(R, soft, tol=1.0, ntry=160, minnew=7.0, lam=4.0):
    H, W = R.shape
    RT = np.uint8(cv2.dilate(R, cv2.getStructuringElement(2, (3, 3)))) if tol else R
    DT = cv2.distanceTransform(np.pad(R, 1), cv2.DIST_L2, 5)[1:-1, 1:-1].astype(np.float32)
    near = cv2.dilate(
        np.uint8(cv2.distanceTransform(np.uint8(R == 0), cv2.DIST_L2, 5) < 11) & soft, np.ones((1, 1))
    )
    RT = np.ascontiguousarray(RT | near)
    N0 = np.uint8((R > 0) & ~((soft > 0) & (DT < 7)))
    U = N0.copy()
    out = np.zeros((60000, 3), np.int32)
    tot = []
    for r in range(2):
        k = np.flatnonzero(U.ravel())
        if len(k) == 0:
            break
        if r == 0:
            k = k[(k % W % 2 == 0) & (k // W % 2 == 0)]
        k = k[np.argsort(-DT.ravel()[k] + np.random.default_rng(1).random(len(k)) * 0.4)].astype(np.int32)
        n = C.cover(
            P(R),
            P(RT),
            P(U),
            P(DT),
            P(soft),
            H,
            W,
            P(k),
            len(k),
            P(_sx),
            P(_sy),
            P(_so),
            P(_sw),
            P(_wd),
            P(_md),
            len(perm),
            ntry,
            f(minnew),
            f(lam),
            P(out),
            59990,
        )
        p = out[:n].copy()
        p[:, 0] = perm[p[:, 0]]
        tot.append(p)
        if r == 0:  # 补漏：重新标出未覆盖处
            M = np.zeros((H, W), np.uint8)
            for i, x, y in p:
                w, h, ax, ay = WM[i, 6:10].astype(int)
                a = WA[WO[i] : WO[i + 1]].reshape(h, w)
                x -= ax
                y -= ay
                X0, Y0, X1, Y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
                if X1 > X0 and Y1 > Y0:
                    np.maximum(M[Y0:Y1, X0:X1], a[Y0 - y : Y1 - y, X0 - x : X1 - x], out=M[Y0:Y1, X0:X1])
            U = np.uint8((N0 > 0) & (M < 90))
            U = cv2.morphologyEx(U, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return np.concatenate(tot) if tot else np.zeros((0, 3), np.int32)


def layer(pl, H, W, ek=1.0):
    """同层实例湿时相融，水痕只留在合并后的外缘"""
    M = np.zeros((H, W), np.float32)
    T = M.copy()
    Q = M.copy()
    if len(pl) == 0:
        return M
    for i, x, y in pl:
        w, h, ax, ay = WM[i, 6:10].astype(int)
        s = slice(WO[i], WO[i + 1])
        C.merge(
            P(M),
            P(T),
            P(Q),
            H,
            W,
            P(WT[s]),
            P(WA[s]),
            P(np.ascontiguousarray(feather(i))),
            int(h),
            int(w),
            int(x - ax),
            int(y - ay),
        )
    M = np.maximum(M, cv2.morphologyEx(M, cv2.MORPH_CLOSE, cv2.getStructuringElement(2, (5, 5))))
    t = np.where(Q > 0, T / np.maximum(Q, 1e-6), 1)
    t = np.where(Q > 0.02, t, 1)
    dt = cv2.distanceTransform(np.uint8(np.pad(M, 1) > 0.5), cv2.DIST_L2, 5)[1:-1, 1:-1]
    gx = cv2.Sobel(M, 5, 1, 0) / 8
    gy = cv2.Sobel(M, 5, 0, 1) / 8
    hard = np.clip(cv2.dilate(np.hypot(gx, gy), np.ones((5, 5))) / 0.28 - 0.35, 0, 1)
    hard = G(hard, 1.5)
    return (
        M
        * (1 + 0.75 * (t - 1))
        * (1 + hard * ek * (0.42 * np.exp(-((dt / 1.7) ** 2)) - 0.06 * np.exp(-(((dt - 6) / 3) ** 2))))
    )
