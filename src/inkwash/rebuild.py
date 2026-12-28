"""用实例库重建一张现有的图，检验库的表达能力。线稿与色调都取自原图。"""

import time

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt as edt

from .imaging import blur as G
from .native import C
from .pigments import LW, PG, near_pig
from .render import render
from .strokes import ink_fit
from .washes import cover


def rebuild(rgb, K=36, log=print):
    """rgb: 原图; K: 色区数。返回 墨线清单, 色块清单, 线稿密度"""
    C.seed(0)
    a = rgb.astype(np.float32)
    H, W = a.shape[:2]
    L = a @ np.array([0.299, 0.587, 0.114], np.float32)
    Ls_ = G(L, 0.5)
    cl = cv2.morphologyEx(Ls_, cv2.MORPH_CLOSE, cv2.getStructuringElement(2, (13, 13)))
    cl = G(cl, 2)
    d = (
        np.clip(((cl - L) / np.maximum(cl - 12, 20) - 0.10) / 0.8, 0, 1)
        * np.clip((215 - Ls_) / 50, 0, 1)
        * np.clip((cl - 22) / 25, 0, 1)
    )  # 比周围暗的细结构
    T = d
    t0 = time.time()
    ink, _ = ink_fit(T, log=log)
    log(len(ink), time.time() - t0)
    # 色调：去墨
    mk = cv2.dilate(np.float32(T > 0.12), np.ones((3, 3)))
    w = 1 - mk
    num = a * w[..., None]
    den = w.copy()
    col = a.copy()
    done = w.copy()
    for s in (2, 4, 8, 16):
        n = G(num, s)
        q = G(den, s)
        v = n / np.maximum(q, 1e-6)[..., None]
        u = (done < 0.5) & (q > 0.08)
        col[u] = v[u]
        done[u] = 1
    col = cv2.medianBlur(np.uint8(np.clip(col, 0, 255)), 5)
    col = cv2.bilateralFilter(col, 9, 14, 5)
    col = cv2.medianBlur(col, 7).astype(np.float32)
    A = np.clip(-np.log(np.clip(col, 3, 255) / np.array([249, 249, 246], np.float32)), 0, None)
    lab = cv2.cvtColor(np.uint8(col), cv2.COLOR_RGB2LAB).astype(np.float32)
    ft = np.dstack([lab[..., 0] * 0.4, (lab[..., 1] - 128) * 2.2, (lab[..., 2] - 128) * 1.8])
    cv2.setRNGSeed(4)
    sm = ft[::4, ::4].reshape(-1, 3)
    _, _, ce = cv2.kmeans(sm, K, None, (3, 60, 0.1), 2, cv2.KMEANS_PP_CENTERS)
    z = np.argmin(((ft[:, :, None] - ce) ** 2).sum(-1), 2).astype(np.uint8)
    z = cv2.medianBlur(z, 9)
    Aw = np.dstack([G(A[..., i], 1.0) for i in range(3)])

    def clean(z, r=4):  # 物体交界处的窄条混色并入邻区
        o = np.full(z.shape, 255, np.uint8)
        e = cv2.getStructuringElement(2, (2 * r + 1,) * 2)
        for j in range(K):
            q = cv2.morphologyEx(np.uint8(z == j), cv2.MORPH_OPEN, e)
            o[q > 0] = j

        ix = edt(o == 255, return_distances=False, return_indices=True)
        return o[ix[0], ix[1]]

    z = clean(z)
    wash = []
    lay = 0

    def zones(A, mask, K, base, frac):
        """按色相分区，每区由浅到深逐层加深；base: 首层是否铺满整区"""
        nonlocal lay
        AL = A @ LW
        if base:
            zz = z
            ks = np.argsort(-ce[:, 0])
        else:
            v = A[mask > 0]
            s = v[:: max(1, len(v) // 60000)]
            n = s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-3)
            _, _, c2 = cv2.kmeans(
                np.float32(np.hstack([n * 0.6, s])), K, None, (3, 60, 0.1), 2, cv2.KMEANS_PP_CENTERS
            )
            zz = np.full(AL.shape, 255, np.uint8)
            nn = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-3)
            zz[mask > 0] = np.argmin(((np.hstack([nn * 0.6, v])[:, None] - c2) ** 2).sum(-1), 1)
            zz = cv2.medianBlur(zz, 5)
            ks = range(K)
        gr = np.hypot(cv2.Sobel(G(AL, 2), 5, 1, 0), cv2.Sobel(G(AL, 2), 5, 0, 1)) / 8
        gr = G(gr, 2)
        for j in ks:
            Z = np.uint8(zz == j)
            if Z.sum() < 40:
                continue
            v = AL[Z > 0]
            lo, hi = np.percentile(v, [15, 97])
            step = max(0.075 if base else 0.06, (hi - lo) / frac, 0.12 * lo)
            lv = [0] + [lo + step * (k + 0.5) for k in range(int((hi - lo) / step + 0.5))]
            pr = np.zeros(3, np.float32)
            for k, th in enumerate(lv):
                R = np.uint8((Z > 0) & ((AL >= th) | (k == 0)))
                if k and base == 9:
                    R = cv2.morphologyEx(R, cv2.MORPH_OPEN, cv2.getStructuringElement(2, (3, 3)))
                up = lv[k + 1] if k + 1 < len(lv) else 99
                band = (R > 0) & (AL < up)
                if band.sum() < 30:
                    continue
                dA = np.clip(np.median(A[band], 0) * (1 if k else 0.93) - pr, 0, None)
                if dA @ LW < 0.015:
                    continue
                g = near_pig(dA)
                pr = pr + PG[g]
                p = cover(R, np.uint8(gr < (0.017 if k else 0.012)), minnew=7 if base else 9)
                if len(p):
                    wash.append(np.column_stack([p, np.full(len(p), g), np.full(len(p), lay)]))
                    lay += 1

    zones(Aw, None, K, True, 4.0)
    for _rp in range(2):
        cur = np.dstack([G(c, 1.2) for c in cv2.split(render([], np.concatenate(wash), H, W, only="A"))])
        rs = np.clip(Aw - cur, 0, None)
        mk2 = np.uint8((rs @ LW > 0.045) | (rs.max(2) > 0.09))
        mk2 = cv2.morphologyEx(mk2, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        log("罩染补色", mk2.mean())
        zones(rs, mk2, 8, False, 3.0)
    tot = sum(map(len, wash))
    wash = np.concatenate(wash)
    log("层", lay, "色块", tot, time.time() - t0)
    return ink, wash.astype(np.int32), T
