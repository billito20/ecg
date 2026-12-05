#include <Arduino.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>

#include "ecg_frontend.h"
#include "ecg_model.h"

// Classic ESP32 Dev Module pin assignments. Measure the gain on the actual AD8232 board.
constexpr int ECG_PIN = 36;
constexpr int LEAD_OFF_PLUS_PIN = 32;
constexpr int LEAD_OFF_MINUS_PIN = 33;
constexpr float AD8232_GAIN = 1100.0f;
constexpr unsigned MAINS_HZ = 50;

struct Frame {
    uint32_t sequence;
    float mv;
    uint8_t lead_off;
    uint8_t peak_count;
    EcgPeak peaks[2];
};

static EcgFrontend frontend;
static QueueHandle_t frames;
static esp_timer_handle_t timer;
static int64_t next_tick;
static uint32_t sequence, detector_origin;
static unsigned fraction;
static float baseline_mv = 1650.0f;

static void advance_tick()
{
    next_tick += 2777;
    fraction += 7;
    if (fraction >= 9) {
        ++next_tick;
        fraction -= 9;
    }
}

static bool test_model()
{
    // Static storage avoids placing the convolution workspace on the Arduino task stack.
    static EcgModelWork work;
    return ecg_model_self_test(&work);
}

static void sample(void *)
{
    const int64_t now = esp_timer_get_time();
    if (now >= next_tick + 2778) {
        do {
            ++sequence;
            advance_tick();
        } while (now >= next_tick + 2778);
        detector_origin = sequence;
        ecg_init(&frontend, MAINS_HZ);
    }
    const bool lead_off = digitalRead(LEAD_OFF_PLUS_PIN) || digitalRead(LEAD_OFF_MINUS_PIN);
    const float adc_mv = static_cast<float>(analogReadMilliVolts(ECG_PIN));
    if (!lead_off) {
        baseline_mv += 0.0005f * (adc_mv - baseline_mv);
    }
    Frame frame{};
    frame.sequence = sequence++;
    frame.mv = (adc_mv - baseline_mv) / AD8232_GAIN;
    frame.lead_off = lead_off;
    float filtered;
    uint8_t unreliable;
    frame.peak_count = ecg_step(&frontend, frame.mv, frame.lead_off, &filtered,
                                &unreliable, frame.peaks);
    for (unsigned i = 0; i < frame.peak_count; ++i) {
        frame.peaks[i].sample += detector_origin;
        frame.peaks[i].decision += detector_origin;
    }
    xQueueSend(frames, &frame, 0);

    advance_tick();
    const int64_t wait = next_tick - esp_timer_get_time();
    esp_timer_start_once(timer, wait > 0 ? wait : 1);
}

void setup()
{
    Serial.begin(921600);
    Serial.println(test_model() ? "# CNN self-test passed" : "# CNN self-test failed");
    pinMode(LEAD_OFF_PLUS_PIN, INPUT);
    pinMode(LEAD_OFF_MINUS_PIN, INPUT);
    analogReadResolution(12);
    analogSetPinAttenuation(ECG_PIN, ADC_11db);
    ecg_init(&frontend, MAINS_HZ);
    frames = xQueueCreate(256, sizeof(Frame));
    esp_timer_create_args_t settings{};
    settings.callback = sample;
    settings.dispatch_method = ESP_TIMER_TASK;
    settings.name = "ecg";
    if (!frames || esp_timer_create(&settings, &timer) != ESP_OK) {
        Serial.println("# acquisition initialization failed");
        return;
    }
    next_tick = esp_timer_get_time();
    advance_tick();
    if (esp_timer_start_once(timer, 2778) != ESP_OK) {
        Serial.println("# acquisition timer failed");
        return;
    }
    Serial.println("# ECG v1 @ 360 Hz: sequence,ecg_mv,lead_off");
}

void loop()
{
    Frame frame{};
    if (frames && xQueueReceive(frames, &frame, pdMS_TO_TICKS(25)) == pdTRUE) {
        Serial.printf("%lu,%.6f,%u\n", static_cast<unsigned long>(frame.sequence), frame.mv,
                      static_cast<unsigned>(frame.lead_off));
        for (unsigned i = 0; i < frame.peak_count; ++i) {
            Serial.printf("# rpeak,%lld,%lld\n", static_cast<long long>(frame.peaks[i].sample),
                          static_cast<long long>(frame.peaks[i].decision));
        }
    } else {
        delay(1);
    }
}
