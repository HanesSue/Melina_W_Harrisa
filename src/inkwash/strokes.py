"""墨线：线稿 -> 骨架 -> 弧段 -> 实例。"""

import ctypes as ct

import cv2
import numpy as np
from skimage.morphology import skeletonize

from .imaging import blur as G
from .library import ID, IM, INK, IO, WS, Ls, look
from .native import C, P, f


def trace(sk):
    """骨架 -> 折线。每条从端点或岔口出发，尽量直行"""
    H, W = sk.shape
    s = np.pad(sk.astype(np.uint8), 1)
    nb = cv2.filter2D(s, -1, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.uint8), borderType=0) * s
    left = s.copy()
    out = []
    D = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    st = np.argwhere(nb == 1)
    st = list(map(tuple, st)) + list(map(tuple, np.argwhere(nb > 2))) + list(map(tuple, np.argwhere(nb == 2)))
    for y, x in st:
        while left[y, x]:
            pa = [(y, x)]
            cy, cx = y, x
            d = None
            while True:
                left[cy, cx] = 0
                op = [(dy, dx) for dy, dx in D if left[cy + dy, cx + dx]]
                if not op:
                    break
                if len(pa) > 4:
                    d = (cy - pa[-5][0], cx - pa[-5][1])
                    op.sort(key=lambda o: -(o[0] * d[0] + o[1] * d[1]) / np.hypot(*o))
                if d and len(pa) > 6 and (op[0][0] * d[0] + op[0][1] * d[1]) < 0:
                    break
                cy += op[0][0]
                cx += op[0][1]
                pa.append((cy, cx))
            if len(pa) > 2:
                out.append(np.array(pa, np.float32)[:, ::-1] - 1)
            break
    return out


def fit_path(q, wd, minlen=4):
    """把折线切成弧段：能用多长的笔就用多长"""
    n = len(q)
    k = np.ones(5) / 5
    if n > 9:
        q = np.stack([np.convolve(np.pad(q[:, i], 2, "edge"), k, "valid") for i in (0, 1)], 1)
    s = 0
    R = []
    while s < n - 1:
        dist = np.hypot(*(q[s:] - q[s]).T)
        ok = None
        for L in Ls:
            w = np.where(dist >= L * 0.93)[0]
            if len(w) == 0:
                continue
            e = s + w[0]
            c = q[e] - q[s]
            l = np.hypot(*c)
            u = c / l
            r = q[s : e + 1] - q[s]
            t = r @ u
            v = r @ np.array([-u[1], u[0]])
            bow = v[np.argmin(abs(t - l / 2))]
            dev = np.abs(v - bow * (1 - np.clip(2 * t / l - 1, -1, 1) ** 2)).max()
            mb = {8: 0.22, 16: 0.22, 32: 0.22, 64: 0.22, 128: 0.18, 256: 0.10}[L]
            if (dev <= 1 + 0.02 * L and abs(bow) <= mb * L * 1.1 and t.max() < l * 1.05) or L == 8:
                ok = (L, s, e, bow)
                break
        if ok is None:
            if n - 1 - s < minlen and s > 0:
                break
            e = n - 1
            s0 = max(0, e - 9)
            c = q[e] - q[s0]
            ok = (8, s0, e, 0.0) if np.hypot(*c) > 2 else None
            if ok is None:
                break
        L, a, e, bow = ok
        c = q[e] - q[a]
        m = (q[a] + q[e]) / 2
        R.append(
            (
                L,
                m,
                np.degrees(np.arctan2(c[1], c[0])),
                bow,
                float(np.median(wd[a : e + 1])),
                a == 0,
                e >= n - 3,
                float(np.median(wd[a : a + 4])),
                float(np.median(wd[max(e - 3, 0) : e + 1])),
            )
        )
        s = max(e - int(L * (0.24 if L > 16 else 0.3)), s + 1) if e < n - 1 else n
    return R


def ink_fit(T, over=1.0, passes=5, log=print):
    H, W = T.shape
    T = np.ascontiguousarray(T.astype(np.float32))
    S = np.zeros((H, W), np.float32)
    pl = []
    o = (ct.c_int * 4)()

    def add(i, x, y, z):
        w, h, ax, ay = IM[i, 5:9].astype(int)
        C.place(P(S), H, W, P(ID[IO[i] : IO[i + 1]]), int(h), int(w), int(x - ax), int(y - ay), f(INK[z]))

    def best(cand, x, y, r, st, zz):
        zz = [z for z in (zz - 1, zz, zz + 1) if 0 <= z < 4]
        qa = INK[zz].copy()
        cand = np.ascontiguousarray(np.array(cand, np.int32))
        e = C.best(
            P(S),
            P(T),
            H,
            W,
            P(ID),
            P(IO),
            P(IM),
            IM.shape[1],
            P(cand),
            len(cand),
            int(round(x)),
            int(round(y)),
            r,
            st,
            f(over),
            P(qa),
            len(zz),
            o,
        )
        return e, o[0], o[1], o[2], zz[o[3]]

    for ps in range(passes):
        Rm = np.clip(T - (1 - np.exp(-S)), 0, 1) if ps else T
        Rm = G(Rm, 0.6 if ps == 0 else 0.35)
        bw = Rm > (0.2 if ps == 0 else 0.17)
        nl, lb, stt, _ = cv2.connectedComponentsWithStats(np.uint8(bw), connectivity=8)
        bw = (stt[:, 4] >= (5 if ps else 7))[lb] & bw
        dt = cv2.distanceTransform(np.uint8(bw), cv2.DIST_L2, 5)
        Mx = cv2.dilate(T, np.ones((3, 3)))
        paths = trace(skeletonize(bw))
        paths.sort(key=lambda p: -len(p))
        k0 = len(pl)
        for q in paths:
            iq = q.astype(int)
            pk = Mx[iq[:, 1], iq[:, 0]]
            wd = np.maximum((2 * dt[iq[:, 1], iq[:, 0]] - 1.0), 1.2)
            for L, m, th, bow, w, _fa, _fb, _wa, _wb in fit_path(q, wd):
                w = min(w, 6.5)
                wi = int(np.argmin(np.abs(np.array(WS) - w)))
                cs = []
                for wj in {wi, max(wi - 1, 0), min(wi + 1, 4)}:
                    for p in "ABCD":
                        cs += list(look(p, WS[wj], L, th, bow))
                        if p in "AD":
                            cs += list(look(p, WS[wj], L, th + 180, -bow))
                j = np.argmin(np.hypot(*(q - m).T))
                zz = int(np.argmin(abs(INK - np.median(pk[max(j - L // 3, 0) : j + L // 3 + 1]))))
                e, i, x, y, zq = best(cs, m[0], m[1], 2, 1, zz)
                if e < -(1.2 if ps else 0.8):
                    add(i, x, y, zq)
                    pl.append([i, x, y, zq])
        log(f"墨线 第{ps + 1}遍 +{len(pl) - k0} 笔")
    return np.array(pl, np.int32), S


def ink_rule(line, seed=0, log=print):
    """粗线稿只当中心线：粗的画成外轮廓(两三笔错开叠出)，细的画成内线(起重收尖，一笔到底)"""
    rng = np.random.default_rng(seed)
    bw = G(np.float32(line), 0.8) > 0.35
    dt = cv2.distanceTransform(np.uint8(bw), cv2.DIST_L2, 5)
    out = []
    for q in sorted(trace(skeletonize(bw)), key=lambda p: -len(p)):
        if len(q) < 7:
            continue
        iq = q.astype(int)
        wd = 2 * dt[iq[:, 1], iq[:, 0]] - 1
        outer = np.median(wd) > 3.6
        closed = np.hypot(*(q[0] - q[-1])) < 6
        segs = fit_path(q, wd)
        n = len(segs)
        for j, (L, m, th, bow, *_) in enumerate(segs):

            def put(p, w, L, th, bow, d=0, along=0, z=0):
                c = look(p, w, L, th, bow, 1)
                if len(c) == 0:
                    return
                r = np.radians(th)
                out.append(
                    [
                        int(c[0]),
                        int(round(m[0] - np.sin(r) * d + np.cos(r) * along)),
                        int(round(m[1] + np.cos(r) * d + np.sin(r) * along)),
                        z,
                    ]
                )

            if L <= 8 and n > 1:
                put("C", 1.5, 16, th, bow, z=0) if j not in (0, n - 1) else put("B", 2.2, 8, th, bow)
                continue
            if outer:
                w = [2.2, 3.2, 3.2, 4.6][rng.integers(4)]
                put("C", 2.2, L, th, bow)
                put("B", w, L, th, bow, rng.uniform(-0.9, 0.9), rng.uniform(-0.08, 0.08) * L)
                if L >= 32:
                    fl = rng.random() < 0.5
                    put(
                        "A",
                        2.2,
                        L,
                        th + (180 if fl else 0),
                        -bow if fl else bow,
                        rng.choice([-1, 1]) * rng.uniform(1.2, 2.4),
                        rng.uniform(-0.12, 0.12) * L,
                        int(rng.integers(0, 2)),
                    )
                if L >= 128 and rng.random() < 0.45:
                    put(
                        "A",
                        1.5,
                        L,
                        th,
                        bow,
                        rng.choice([-1, 1]) * rng.uniform(2.5, 4.5),
                        rng.uniform(-0.1, 0.2) * L,
                        1,
                    )
            else:
                if n == 1:
                    put("A", 3.2, L, th, bow)
                elif j == 0:
                    put("A" if not closed else "C", 3.2 if not closed else 2.2, L, th, bow)
                    put("C", 1.5, L, th, bow) if n > 1 else None
                elif j == n - 1:
                    put("A" if not closed else "C", 2.2, L, th, bow)
                else:
                    put("C", 2.2, L, th, bow)
    log(f"墨线 {len(out)} 笔")
    return out


def hatch(mask, deg, gap=6, w=1.5, L=64, z=1, seed=0):
    """排线组：同一方向的几种长短笔，按固定间距平移铺开"""
    rng = np.random.default_rng(seed)
    u = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    v = np.array([-u[1], u[0]])
    H, W = mask.shape
    out = []
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return out
    c = np.array([xs.mean(), ys.mean()])
    sp = int(max(np.ptp(xs), np.ptp(ys)) / 1.2) + L
    for _i, q in enumerate(np.arange(-sp, sp, gap)):
        t = np.arange(-sp, sp)
        p = np.int32(np.round(c + v * (q + rng.uniform(-0.7, 0.7)) + u * t[:, None]))
        ok = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < W) & (p[:, 1] < H)
        on = np.zeros(len(t), bool)
        on[ok] = mask[p[ok, 1], p[ok, 0]] > 0
        d = np.flatnonzero(np.diff(np.pad(on.astype(int), 1)))
        for a, b in zip(d[::2], d[1::2], strict=True):
            n = b - a
            if n < 9:
                continue
            for l in (128, 64, 32, 16, 8):
                if l <= n * 1.12:
                    break
            k = 1 if n < l * 1.35 else int(np.ceil(n / (l * 0.85)))
            for j in range(k):
                m = a + l / 2 + (n - l) * (j / (k - 1) if k > 1 else 0.0) + rng.uniform(-2, 2)
                x, y = np.round(p[int(np.clip(m, 0, len(t) - 1))])
                out.append([int(look("A", w, l, deg, 0, 1)[0]), int(x), int(y), z])
    return out
