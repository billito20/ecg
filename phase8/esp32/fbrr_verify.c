#define _CRT_SECURE_NO_WARNINGS
/* PC verification of fbrr_infer.c against PyTorch / Python outputs (vectors written by scripts/phase8_export.py). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "fbrr_infer.h"
#include "fbrr_weights.h"

#define CNN(s) {t2_s##s##_c0_w, t2_s##s##_c0_b, t2_s##s##_c1_w, t2_s##s##_c1_b, t2_s##s##_c2_w, t2_s##s##_c2_b, \
                t2_s##s##_l1_w, t2_s##s##_l1_b, t2_s##s##_l2_w, t2_s##s##_l2_b, t2_s##s##_side_mean, t2_s##s##_side_std}
#define MLP(s) {rr_s##s##_l1_w, rr_s##s##_l1_b, rr_s##s##_l2_w, rr_s##s##_l2_b, rr_s##s##_side_mean, rr_s##s##_side_std}

static int argmax5(const float *p) { int k = 0; for (int i = 1; i < 5; i++) if (p[i] > p[k]) k = i; return k; }

int main(void) {
    const fbrr_cnn cnn[3] = {CNN(42), CNN(1), CNN(2)};
    const fbrr_mlp mlp[3] = {MLP(42), MLP(1), MLP(2)};
    int n, ns, fail = 0;
    FILE *f = fopen("vectors_t2.bin", "rb");
    if (!f || fread(&n, 4, 1, f) != 1 || fread(&ns, 4, 1, f) != 1) { printf("cannot read vectors_t2.bin\n"); return 2; }
    float *beat = malloc(sizeof(float) * n * FBRR_WIN), *side = malloc(sizeof(float) * n * FBRR_T2_SIDE), *ref = malloc(sizeof(float) * n * 5);
    for (int s = 0; s < ns; s++) {
        fread(beat, sizeof(float), (size_t)n * FBRR_WIN, f); fread(side, sizeof(float), (size_t)n * FBRR_T2_SIDE, f); fread(ref, sizeof(float), (size_t)n * 5, f);
        double maxd = 0; int agree = 0;
        for (int i = 0; i < n; i++) {
            float p[5];
            fbrr_cnn_forward(&cnn[s], beat + i * FBRR_WIN, side + i * FBRR_T2_SIDE, p);
            for (int k = 0; k < 5; k++) { double d = fabs(p[k] - ref[i * 5 + k]); if (d > maxd) maxd = d; }
            agree += argmax5(p) == argmax5(ref + i * 5);
        }
        printf("P6-T2 member %d: %d beats, max|dp| %.3g, argmax agreement %.4f\n", s, n, maxd, (double)agree / n);
        fail |= (agree != n) || maxd > 1e-4;
    }
    fclose(f);
    f = fopen("vectors_rr.bin", "rb");
    if (!f || fread(&n, 4, 1, f) != 1 || fread(&ns, 4, 1, f) != 1) { printf("cannot read vectors_rr.bin\n"); return 2; }
    int64_t *smp = malloc(sizeof(int64_t) * n);
    float *feat = malloc(sizeof(float) * n * FBRR_RR_SIDE), *mine = malloc(sizeof(float) * n * FBRR_RR_SIDE);
    free(ref);
    ref = malloc(sizeof(float) * n * 5);
    fread(smp, sizeof(int64_t), n, f); fread(feat, sizeof(float), (size_t)n * FBRR_RR_SIDE, f);
    static fbrr_rr_state st;
    fbrr_rr_reset(&st);
    double maxf = 0;
    for (int i = 0; i < n; i++) {
        fbrr_rr_push(&st, smp[i], mine + i * FBRR_RR_SIDE);
        for (int k = 0; k < FBRR_RR_SIDE; k++) {
            float a = mine[i * FBRR_RR_SIDE + k], b = feat[i * FBRR_RR_SIDE + k];
            if (isnan(a)) a = -1.f;
            double d = fabs(a - b) / (fabs(b) > 1 ? fabs(b) : 1.0);
            if (d > maxf) maxf = d;
        }
    }
    printf("RR features (record 209, %d beats): max relative |d| %.3g\n", n, maxf);
    fail |= maxf > 1e-4;
    for (int s = 0; s < ns; s++) {
        fread(ref, sizeof(float), (size_t)n * 5, f);
        double maxd = 0; int agree = 0;
        for (int i = 0; i < n; i++) {
            float p[5];
            fbrr_mlp_forward(&mlp[s], mine + i * FBRR_RR_SIDE, p);
            for (int k = 0; k < 5; k++) { double d = fabs(p[k] - ref[i * 5 + k]); if (d > maxd) maxd = d; }
            agree += argmax5(p) == argmax5(ref + i * 5);
        }
        printf("RR-only member %d: max|dp| %.3g, argmax agreement %.4f\n", s, maxd, (double)agree / n);
        fail |= (agree != n) || maxd > 1e-4;
    }
    printf(fail ? "VERIFICATION FAILED\n" : "VERIFICATION PASSED\n");
    return fail;
}
