/* FB-RR research inference (portable C99). See fbrr_infer.h. Research prototype - NOT a medical device. */
#include "fbrr_infer.h"
#include <math.h>
#include <string.h>

/* ----------------------------------------------------------------------------- CNN member */
static float buf_a[16 * FBRR_WIN], buf_b[32 * (FBRR_WIN / 2)], pool[64 * 27];

static void conv1d_relu(const float *x, int cin, int len, const float *w, const float *b, int cout, int k, float *y) {
    int pad = k / 2;
    for (int o = 0; o < cout; o++)
        for (int t = 0; t < len; t++) {
            float acc = b[o];
            for (int c = 0; c < cin; c++) {
                const float *wr = w + (o * cin + c) * k;
                const float *xr = x + c * len;
                for (int q = 0; q < k; q++) {
                    int u = t + q - pad;
                    if (u >= 0 && u < len) acc += wr[q] * xr[u];
                }
            }
            y[o * len + t] = acc > 0.f ? acc : 0.f;
        }
}

static void maxpool2(const float *x, int c, int len, float *y) {
    int out = len / 2;
    for (int i = 0; i < c; i++)
        for (int t = 0; t < out; t++) {
            float a = x[i * len + 2 * t], b = x[i * len + 2 * t + 1];
            y[i * out + t] = a > b ? a : b;
        }
}

static void softmax5(const float *z, float *p) {
    float m = z[0], s = 0.f;
    for (int i = 1; i < 5; i++) if (z[i] > m) m = z[i];
    for (int i = 0; i < 5; i++) { p[i] = expf(z[i] - m); s += p[i]; }
    for (int i = 0; i < 5; i++) p[i] /= s;
}

void fbrr_cnn_forward(const fbrr_cnn *m, const float beat[FBRR_WIN], const float side_raw[FBRR_T2_SIDE], float prob[5]) {
    static float c1[16 * FBRR_WIN], head[64 * 8 + FBRR_T2_SIDE], hid[64];
    conv1d_relu(beat, 1, FBRR_WIN, m->c0w, m->c0b, 16, 7, c1);           /* 16 x 216 */
    maxpool2(c1, 16, FBRR_WIN, buf_a);                                    /* 16 x 108 */
    conv1d_relu(buf_a, 16, 108, m->c1w, m->c1b, 32, 5, c1);               /* 32 x 108 */
    maxpool2(c1, 32, 108, buf_b);                                         /* 32 x 54  */
    conv1d_relu(buf_b, 32, 54, m->c2w, m->c2b, 64, 5, c1);                /* 64 x 54  */
    maxpool2(c1, 64, 54, pool);                                           /* 64 x 27  */
    for (int c = 0; c < 64; c++)                                          /* adaptive average pool 27 -> 8 */
        for (int i = 0; i < 8; i++) {
            int s = (i * 27) / 8, e = ((i + 1) * 27 + 7) / 8;
            float acc = 0.f;
            for (int t = s; t < e; t++) acc += pool[c * 27 + t];
            head[c * 8 + i] = acc / (float)(e - s);
        }
    for (int j = 0; j < FBRR_T2_SIDE; j++) head[512 + j] = (side_raw[j] - m->mean[j]) / m->std[j];
    for (int o = 0; o < 64; o++) {
        float acc = m->l1b[o];
        for (int j = 0; j < 512 + FBRR_T2_SIDE; j++) acc += m->l1w[o * (512 + FBRR_T2_SIDE) + j] * head[j];
        hid[o] = acc > 0.f ? acc : 0.f;
    }
    float z[5];
    for (int o = 0; o < 5; o++) {
        float acc = m->l2b[o];
        for (int j = 0; j < 64; j++) acc += m->l2w[o * 64 + j] * hid[j];
        z[o] = acc;
    }
    softmax5(z, prob);
}

/* ----------------------------------------------------------------------------- RR-only member */
void fbrr_mlp_forward(const fbrr_mlp *m, const float feat_raw[FBRR_RR_SIDE], float prob[5]) {
    float x[FBRR_RR_SIDE], hid[64], z[5];
    for (int j = 0; j < FBRR_RR_SIDE; j++) x[j] = ((isnan(feat_raw[j]) ? 0.f : feat_raw[j]) - m->mean[j]) / m->std[j];
    for (int o = 0; o < 64; o++) {
        float acc = m->l1b[o];
        for (int j = 0; j < FBRR_RR_SIDE; j++) acc += m->l1w[o * FBRR_RR_SIDE + j] * x[j];
        hid[o] = acc > 0.f ? acc : 0.f;
    }
    for (int o = 0; o < 5; o++) {
        float acc = m->l2b[o];
        for (int j = 0; j < 64; j++) acc += m->l2w[o * 64 + j] * hid[j];
        z[o] = acc;
    }
    softmax5(z, prob);
}

/* ----------------------------------------------------------------------------- causal RR features */
void fbrr_rr_reset(fbrr_rr_state *st) { st->n = 0; }

static double median(double *v, int n) {             /* insertion sort, n <= 33 */
    for (int i = 1; i < n; i++) { double x = v[i]; int j = i - 1; while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; j--; } v[j + 1] = x; }
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/* pre-RR of beat j (absolute index), seconds; requires 1 <= j < n and both beats still in the ring */
static double rr_of(const fbrr_rr_state *st, long j) {
    return (double)(st->s[j % FBRR_RR_HIST] - st->s[(j - 1) % FBRR_RR_HIST]) / FBRR_FS;
}

int fbrr_rr_push(fbrr_rr_state *st, int64_t sample, float out[FBRR_RR_SIDE]) {
    long i = st->n;
    st->s[i % FBRR_RR_HIST] = sample;
    st->n++;
    const double eps = 1e-6;
    /* timing_v1: pre_rr, local_rr (mean of up to 10 most recent pre-RR incl. current), avg_rr (pre-RR of beats in
       the preceding 300 s), pre/local, pre/avg */
    if (i == 0) {
        for (int k = 0; k < 5; k++) out[k] = NAN;
    } else {
        double pre = rr_of(st, i), sl = 0, sa = 0;
        int nl = 0, na = 0;
        for (long j = i; j >= 1 && j > i - 10; j--) { sl += rr_of(st, j); nl++; }
        for (long j = i; j >= 1 && j > i - FBRR_RR_HIST + 1; j--) {
            if (st->s[j % FBRR_RR_HIST] < sample - (int64_t)(300 * FBRR_FS)) break;
            sa += rr_of(st, j); na++;
        }
        double local = sl / nl, avg = sa / na;
        out[0] = (float)pre; out[1] = (float)local; out[2] = (float)avg;
        out[3] = (float)(pre / (local + eps)); out[4] = (float)(pre / (avg + eps));
    }
    /* rr_v2 (Phase 4): baseline = median of the previous (up to 32) intervals, excluding the current one */
    double prev[33], tmp[33], base, mad;
    int np = 0;
    for (long j = (i - 32 > 1 ? i - 32 : 1); j < i; j++) prev[np++] = rr_of(st, j);
    int ready = np >= 4;
    if (ready) { memcpy(tmp, prev, np * sizeof(double)); base = median(tmp, np); }
    else if (i >= 1) {
        int na2 = 0; for (long j = 1; j <= i; j++) tmp[na2++] = rr_of(st, j);
        base = median(tmp, na2);
    } else base = 0.8;
    if (np) { for (int k = 0; k < np; k++) tmp[k] = fabs(prev[k] - base); mad = median(tmp, np); } else mad = 0.0;
    if (mad < 0.02) mad = 0.02;
    double cur = i >= 1 ? rr_of(st, i) : base;
    double p1 = i >= 2 ? rr_of(st, i - 1) : base, p2 = i >= 3 ? rr_of(st, i - 2) : base;
    double irr = 0.0;
    long r0 = i - 16 > 1 ? i - 16 : 1;
    if (i - r0 + 1 >= 3) {
        int nd = 0; for (long j = r0 + 1; j <= i; j++) tmp[nd++] = fabs(rr_of(st, j) - rr_of(st, j - 1));
        irr = median(tmp, nd) / base;
    }
    int run = 0;
    for (long j = i - 1; j >= 1 && run < 5 && rr_of(st, j) / base < 0.85; j--) run++;
    double zz = (cur - base) / (1.4826 * mad);
    if (zz > 10) zz = 10; if (zz < -10) zz = -10;
    out[5] = (float)(cur / base); out[6] = (float)(p1 / base); out[7] = (float)(p2 / base); out[8] = (float)(cur / p1);
    out[9] = (float)zz; out[10] = (float)irr; out[11] = (float)base; out[12] = (float)run; out[13] = (float)ready;
    return i >= 1;
}
