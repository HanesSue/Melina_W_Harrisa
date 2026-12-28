#include <math.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned char u8;
static unsigned long long S = 88172645463325252ULL;
static inline unsigned r32()
{
    S ^= S << 13;
    S ^= S >> 7;
    S ^= S << 17;
    return S >> 11;
}
void seed(long s) { S = 88172645463325252ULL ^ (s * 2654435761ULL); }
/* 墨线：S 为累计光学密度；place 加减一笔；cost 比较加上该笔后的误差变化 */
static float LT[256];
static int li = 0;
static void ini()
{
    if (!li)
    {
        for (int i = 0; i < 256; i++)
            LT[i] = -logf(1 - i / 255.f * .985f);
        li = 1;
    }
}
void place(float *C, int H, int W, const u8 *a, int h, int w, int x, int y, float sg)
{
    ini();
    float q = fabsf(sg);
    for (int j = 0; j < h; j++)
    {
        int Y = y + j;
        if (Y < 0 || Y >= H)
            continue;
        for (int i = 0; i < w; i++)
        {
            int X = x + i;
            if (X < 0 || X >= W || !a[j * w + i])
                continue;
            C[(long)Y * W + X] += (sg < 0 ? -1 : 1) * (q > .99f ? LT[a[j * w + i]] : -logf(1 - q * a[j * w + i] / 255.f));
        }
    }
}
float cost(const float *C, const float *T, int H, int W, const u8 *a, int h, int w, int x, int y, float over, float q)
{
    ini();
    float e = 0;
    for (int j = 0; j < h; j++)
    {
        int Y = y + j;
        if (Y < 0 || Y >= H)
            continue;
        for (int i = 0; i < w; i++)
        {
            int X = x + i;
            u8 v = a[j * w + i];
            if (X < 0 || X >= W || v < 4)
                continue;
            long k = (long)Y * W + X;
            float c0 = 1 - expf(-C[k]), c1 = 1 - (1 - c0) * (1 - q * v / 255.f * .985f), t = T[k];
            float d0 = c0 - t, d1 = c1 - t;
            e += d1 * d1 * (d1 > 0 ? over : 1) - d0 * d0 * (d0 > 0 ? over : 1);
        }
    }
    return e;
}
/* 从候选里挑误差下降最多的 (实例, 平移) */
float best(const float *C, const float *T, int H, int W, const u8 *D, const long *off, const float *mt, int nm, const int *cand, int nc, int cx, int cy, int r, int st, float over, const float *Q, int nq, int *out)
{
    float b = 1e9;
    for (int z = 0; z < nq; z++)
        for (int c = 0; c < nc; c++)
        {
            const float *m = mt + (long)cand[c] * nm;
            int w = m[5], h = m[6], ax = m[7], ay = m[8];
            for (int dy = -r; dy <= r; dy += st)
                for (int dx = -r; dx <= r; dx += st)
                {
                    float e = cost(C, T, H, W, D + off[cand[c]], h, w, cx + dx - ax, cy + dy - ay, over, Q[z]);
                    if (e < b)
                    {
                        b = e;
                        out[0] = cand[c];
                        out[1] = cx + dx;
                        out[2] = cy + dy;
                        out[3] = z;
                    }
                }
        }
    return b;
}
/* 色块覆盖：区域 R(1=要涂) RT(1=允许)；order 为按深度排序的像素；输出放置清单 */
int cover(const u8 *R, const u8 *RT, u8 *U, const float *DT, const u8 *soft, int H, int W, const int *order, int no, const short *sx, const short *sy, const long *so, const float *sw, const float *wd, const u8 *mode, int ns, int ntry, float minnew, float lam, int *out, int maxo)
{
    int n = 0;
    int *idx[3];
    int cn[3] = {0, 0, 0};
    for (int m = 0; m < 3; m++)
        idx[m] = malloc(sizeof(int) * ns);
    for (int i = 0; i < ns; i++)
        idx[mode[i]][cn[mode[i]]++] = i; /* 各组内按宽升序传入 */
    for (int o = 0; o < no && n < maxo; o++)
    {
        int k = order[o];
        if (!U[k])
            continue;
        int y = k / W, x = k % W;
        float d = DT[k];
        int md = soft[k] && d > 6 ? 1 : (d > 14 && r32() % 9 == 0 ? 2 : 0);
        float lo = fmaxf(4, d * 1.1f), hi = fminf(172, d * 2.1f + 3 + (d < 8 ? 14 : 6));
        int a = 0, b = cn[md];
        {
            int l = 0, r = cn[md];
            while (l < r)
            {
                int m = (l + r) / 2;
                if (wd[idx[md][m]] < lo)
                    l = m + 1;
                else
                    r = m;
            }
            a = l;
            l = a;
            r = cn[md];
            while (l < r)
            {
                int m = (l + r) / 2;
                if (wd[idx[md][m]] <= hi)
                    l = m + 1;
                else
                    r = m;
            }
            b = l;
        }
        if (b - a < 4)
        {
            a = a - 20 < 0 ? 0 : a - 20;
            b = a + 40 > cn[md] ? cn[md] : a + 40;
        }
        float bs = 0;
        int bi = -1, bx = 0, by = 0;
        for (int t = 0; t < ntry; t++)
        {
            int i = idx[md][a + r32() % (b - a)];
            int cx = x, cy = y;
            if (t & 3)
            {
                float rr = wd[i] * .5f;
                cx += (int)((r32() % 2001 / 1000.f - 1) * rr);
                cy += (int)((r32() % 2001 / 1000.f - 1) * rr);
            }
            float nw = 0, ot = 0;
            for (long p = so[i]; p < so[i + 1]; p++)
            {
                int X = cx + sx[p], Y = cy + sy[p];
                if (X < 0 || Y < 0 || X >= W || Y >= H)
                    continue;
                long q = (long)Y * W + X;
                if (U[q])
                    nw++;
                if (!RT[q])
                    ot++;
            }
            float s = ot * sw[i] > 9 + .006f * (so[i + 1] - so[i]) * sw[i] ? 0 : (nw - lam * ot) * sw[i];
            if (s > bs)
            {
                bs = s;
                bi = i;
                bx = cx;
                by = cy;
            }
        }
        if (bi < 0 || bs < minnew)
        {
            U[k] = 0;
            continue;
        }
        out[n * 3] = bi;
        out[n * 3 + 1] = bx;
        out[n * 3 + 2] = by;
        n++;
        out[n * 3] = -1;
        /* 标记已覆盖：用采样点邻域 */
        int st = (int)ceilf(sqrtf(sw[bi]));
        for (long p = so[bi]; p < so[bi + 1]; p++)
            for (int v = 0; v < st; v++)
                for (int u = 0; u < st; u++)
                {
                    int X = bx + sx[p] + u, Y = by + sy[p] + v;
                    if (X >= 0 && Y >= 0 && X < W && Y < H)
                        U[(long)Y * W + X] = 0;
                }
    }
    for (int m = 0; m < 3; m++)
        free(idx[m]);
    return n;
}
/* 同一层内合并：湿润范围取最大，浓淡按各自边缘渐隐加权 */
void merge(float *M, float *TX, float *WS, int H, int W, const u8 *t, const u8 *m, const float *fe, int h, int w, int x, int y)
{
    for (int j = 0; j < h; j++)
    {
        int Y = y + j;
        if (Y < 0 || Y >= H)
            continue;
        for (int i = 0; i < w; i++)
        {
            int X = x + i;
            if (X < 0 || X >= W)
                continue;
            int s = j * w + i;
            if (!m[s])
                continue;
            long k = (long)Y * W + X;
            float a = m[s] / 255.f;
            if (a > M[k])
                M[k] = a;
            float g = a * fe[s] + 1e-3f;
            TX[k] += g * t[s] / 128.f;
            WS[k] += g;
        }
    }
}
