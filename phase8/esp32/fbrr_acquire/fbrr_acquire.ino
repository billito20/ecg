/*
 * FB-RR ECG acquisition firmware example for ESP32 + AD8232 (Arduino core for ESP32, 3.x).
 * RESEARCH PROTOTYPE - NOT A MEDICAL DEVICE. Not compiled or tested on hardware in this project (no ESP32 core
 * installed, no board attached); treat it as a starting point and verify every number on the bench.
 *
 * What it does
 *   - samples the AD8232 OUTPUT at 360 Hz (the model's training rate) with a drift-free microsecond scheduler
 *     (period alternates 2778/2777 us so that 9 samples take exactly 25 ms);
 *   - reads calibrated ADC millivolts (analogReadMilliVolts uses the eFuse calibration);
 *   - converts to input-referred ECG millivolts with a bench-measured gain (AD8232_GAIN below);
 *   - reads the AD8232 lead-off comparators (LO+ / LO-) and flags every sample while an electrode is off;
 *   - buffers samples in a ring buffer filled by a dedicated task and drained by loop();
 *   - streams "seq,ecg_mV,lead_off\n" lines at 921600 baud to the PC, where scripts/phase8_replay.py --serial runs
 *     QRS detection, signal-quality checks and FB-RR classification (ESP32-to-computer inference).
 *
 * Why not JSON at 115200 baud (HARDWARE.md)? 360 lines/s x ~110 bytes = ~40 kB/s, but 115200 baud carries only
 * ~11.5 kB/s. Compact CSV at 921600 baud needs ~8 kB/s of a ~92 kB/s link.
 *
 * Wiring (adjust to your board): AD8232 OUTPUT -> GPIO36 (ADC1_CH0, usable with Wi-Fi on), LO+ -> GPIO32,
 * LO- -> GPIO33, 3V3 and GND. Electrode placement for an MLII-like lead: RA below the right clavicle, LA (positive)
 * low on the left rib cage/abdomen, RL (reference) low on the right abdomen. The normal QRS must point UP; if it points
 * down the leads are swapped (the model's polarity is NOT auto-corrected - see phase7/reports/PHASE7_FINAL_MODEL.md).
 */
#include <Arduino.h>

#define PIN_ECG 36
#define PIN_LO_PLUS 32
#define PIN_LO_MINUS 33
#define FS_HZ 360
#define AD8232_GAIN 1100.0f   /* total board gain (input mV -> output mV). MEASURE IT on the bench; 1100 is only a
                                 typical breakout value. A 2x gain error measurably harms the model. */
#define RING 1024             /* ~2.8 s of samples */

typedef struct { uint32_t seq; float mv; uint8_t lead_off; } sample_t;
static sample_t ring[RING];
static volatile uint32_t head = 0, tail = 0, dropped = 0;

static void sampler_task(void *arg) {
  (void)arg;
  uint32_t n = 0;
  int64_t next = esp_timer_get_time();
  float baseline = 1650.0f;                       /* AD8232 output sits near mid-supply; tracked, not assumed */
  for (;;) {
    next += (n % 9 < 7) ? 2778 : 2777;             /* exact 360 Hz on average */
    while (esp_timer_get_time() < next) { /* busy-wait: highest timing precision for this demo */ }
    uint8_t lo = digitalRead(PIN_LO_PLUS) || digitalRead(PIN_LO_MINUS);
    float out_mv = (float)analogReadMilliVolts(PIN_ECG);
    baseline += (out_mv - baseline) * 0.0005f;      /* very slow DC tracker; the PC applies the causal 0.5-40 Hz filter */
    sample_t s = { n++, (out_mv - baseline) / AD8232_GAIN, lo };
    uint32_t h = head, nh = (h + 1) % RING;
    if (nh == tail) { dropped++; continue; }       /* never block the sampler; report drops */
    ring[h] = s;
    head = nh;
  }
}

void setup() {
  Serial.begin(921600);
  pinMode(PIN_LO_PLUS, INPUT);
  pinMode(PIN_LO_MINUS, INPUT);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_ECG, ADC_11db);
  Serial.println("# fbrr_acquire v1: seq,ecg_mV,lead_off @360Hz (research prototype, not a medical device)");
  xTaskCreatePinnedToCore(sampler_task, "sampler", 4096, NULL, configMAX_PRIORITIES - 1, NULL, 0);
}

void loop() {
  static uint32_t last_drop_report = 0;
  while (tail != head) {
    sample_t s = ring[tail];
    tail = (tail + 1) % RING;
    Serial.printf("%lu,%.4f,%u\n", (unsigned long)s.seq, s.mv, s.lead_off);
  }
  if (dropped != last_drop_report) {               /* gaps must reset the PC pipeline (filter, detector, template) */
    Serial.printf("# dropped %lu\n", (unsigned long)dropped);
    last_drop_report = dropped;
  }
  delay(1);
}
