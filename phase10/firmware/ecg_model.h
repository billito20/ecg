#ifndef ECG_MODEL_H
#define ECG_MODEL_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { ECG_BEAT_MODEL, ECG_RHYTHM_MODEL } EcgModel;

/* Space for the two pooled convolution blocks at their largest supported size. */
typedef struct {
    float first[12 * 125];
    float second[20 * 62];
} EcgModelWork;

size_t ecg_model_workspace_size(void);

/* Host or device. Inputs have the Phase 10 layout and side features before standardization. */
bool ecg_model_scores(EcgModel task, EcgModelWork *work, const float *series, const float *side, float scores[3]);
float ecg_model_pvc_threshold(void);
bool ecg_model_self_test(EcgModelWork *work);

#ifdef __cplusplus
}
#endif

#endif
