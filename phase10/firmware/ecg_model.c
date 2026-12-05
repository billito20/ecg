#include "ecg_model.h"

#include <math.h>

typedef struct {
    unsigned channels, length, side;
    const float *conv1, *bias1, *conv2, *bias2;
    const float *linear1, *linear_bias1, *linear2, *linear_bias2;
    const float *mean, *scale, *zero_scores;
} Model;

#include "ecg_cnn_weights.h"

static float convolve(const float *input, unsigned channels, unsigned length, int position,
                      const float *weights, unsigned kernel, float bias)
{
    const int pad = (int)kernel / 2;
    for (unsigned c = 0; c < channels; ++c) {
        for (unsigned k = 0; k < kernel; ++k) {
            int index = position + (int)k - pad;
            if (index >= 0 && index < (int)length) {
                bias += input[c * length + (unsigned)index] * weights[c * kernel + k];
            }
        }
    }
    return bias;
}

static void conv_pool(const float *input, unsigned channels, unsigned length, float *output,
                      unsigned filters, unsigned kernel, const float *weights, const float *bias)
{
    unsigned pooled = length / 2;
    for (unsigned f = 0; f < filters; ++f) {
        const float *filter = weights + f * channels * kernel;
        for (unsigned t = 0; t < pooled; ++t) {
            float a = convolve(input, channels, length, (int)(2 * t), filter, kernel, bias[f]);
            float b = convolve(input, channels, length, (int)(2 * t + 1), filter, kernel, bias[f]);
            output[f * pooled + t] = fmaxf(0, fmaxf(a, b));
        }
    }
}

static void dense(const float *input, unsigned in, float *output, unsigned out,
                  const float *weights, const float *bias)
{
    for (unsigned i = 0; i < out; ++i) {
        float value = bias[i];
        for (unsigned j = 0; j < in; ++j) {
            value += input[j] * weights[i * in + j];
        }
        output[i] = value;
    }
}

size_t ecg_model_workspace_size(void)
{
    return sizeof(EcgModelWork);
}

bool ecg_model_scores(EcgModel task, EcgModelWork *work, const float *series, const float *side, float scores[3])
{
    if (task != ECG_BEAT_MODEL && task != ECG_RHYTHM_MODEL) {
        return false;
    }
    const Model *model = &models[task];
    unsigned length = model->length;
    conv_pool(series, model->channels, length, work->first, 12, 7, model->conv1, model->bias1);
    conv_pool(work->first, 12, length / 2, work->second, 20, 5, model->conv2, model->bias2);
    length /= 4;
    float features[20 * 5 + 15], hidden[24];
    for (unsigned channel = 0; channel < 20; ++channel) {
        for (unsigned block = 0; block < 5; ++block) {
            unsigned start = block * length / 5;
            unsigned end = ((block + 1) * length + 4) / 5;
            float sum = 0;
            for (unsigned j = start; j < end; ++j) {
                sum += work->second[channel * length + j];
            }
            features[channel * 5 + block] = sum / (float)(end - start);
        }
    }
    for (unsigned j = 0; j < model->side; ++j) {
        features[100 + j] = (side[j] - model->mean[j]) / model->scale[j];
    }
    dense(features, 100 + model->side, hidden, 24, model->linear1, model->linear_bias1);
    for (unsigned j = 0; j < 24; ++j) {
        hidden[j] = fmaxf(0, hidden[j]);
    }
    dense(hidden, 24, scores, 3, model->linear2, model->linear_bias2);
    float max_score = fmaxf(scores[0], fmaxf(scores[1], scores[2]));
    float total = 0;
    for (unsigned j = 0; j < 3; ++j) {
        scores[j] = expf(scores[j] - max_score);
        total += scores[j];
    }
    for (unsigned j = 0; j < 3; ++j) {
        scores[j] /= total;
    }
    return true;
}

float ecg_model_pvc_threshold(void)
{
    return pvc_threshold;
}

bool ecg_model_self_test(EcgModelWork *work)
{
    const float series[2 * 250] = {0}, side[15] = {0};
    float scores[3];
    for (unsigned task = 0; task < 2; ++task) {
        ecg_model_scores((EcgModel)task, work, series, side, scores);
        for (unsigned c = 0; c < 3; ++c) {
            if (!(fabsf(scores[c] - models[task].zero_scores[c]) < 1e-5f)) {
                return false;
            }
        }
    }
    return true;
}
