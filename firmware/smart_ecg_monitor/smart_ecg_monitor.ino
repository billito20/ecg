// Smart ECG Monitoring & Arrhythmia Detection - ESP32 / ESP32-S3 acquisition firmware
// AD8232 ECG module + piezo buzzer (no display: heart rate goes to serial, alarms to the buzzer)
// Builds for either board; the pins are chosen automatically from the build target:
//
//                     ESP32 DevKitC ("ESP32 Dev Module")   ESP32-S3 N16R8 / N8R8 ("ESP32S3 Dev Module")
//   AD8232 OUTPUT     GPIO34 (ADC1)                        GPIO4  (ADC1_CH3)   orange wire
//   AD8232 LO+        GPIO32                               GPIO6               black wire
//   AD8232 LO-        GPIO33                               GPIO5               red wire
//   Buzzer + (via R)  GPIO18                               GPIO46              green wire
//   AD8232 3.3V -> 3V3 (blue);  all GND -> GND rail;  TP4056 OUT+ -> 5V rail -> 5Vin
//
// The ESP32-S3 pins match the team's breadboard build (ESP32-S3-N16R8 board, photos of 22 Dec 2026).
// ESP32-S3 notes: GPIO35/36/37 are used by the octal PSRAM and GPIO26-32 by flash/PSRAM, so they are not
// used; 19/20 (USB), 43/44 (UART0) and 48 (RGB LED) are avoided. GPIO46 is a strapping pin: it is fine
// for the buzzer because the buzzer + resistor to GND keeps it LOW at reset, which is its default. Never
// add a pull-up to GPIO46. Only ADC1 pins (GPIO1-10) are used for the ECG so it still works with Wi-Fi/BLE on.
// Arduino IDE settings for N16R8: Board "ESP32S3 Dev Module", Flash Size 16MB, PSRAM "OPI PSRAM"
// (N8R8: Flash Size 8MB, PSRAM "OPI PSRAM").
// Connect the USB port labelled UART/COM for the 921600-baud stream (or enable "USB CDC On Boot"
// and use the native USB port, where the baud setting is ignored).
//
// What it does
//   * Samples the ECG at exactly 360 Hz (hardware esp_timer), the rate the ML model was trained on.
//   * Converts ADC readings to input-referred millivolts (see CALIBRATION below).
//   * Streams one JSON object per sample over USB serial, following the contract in HARDWARE.md:
//       {"timestamp_s":0.002778,"sample_value":0.132,"sampling_rate_hz":360,"signal_type":"ECG","units":"mV","lead":"MLII"}
//     Validate the stream on the PC with:  python -m ecg.serial_adapter --port COM3 --baud 921600
//   * Sounds the buzzer on abnormal heart rate (outside 50-120 BPM) and when the electrodes come off.
//   * Stops streaming while the electrodes are off, so the PC side sees a gap and resets its state
//     instead of classifying garbage.
//
// Sampling and beat detection run in their own FreeRTOS task on a hardware timer, so nothing in loop()
// (serial printing, buzzer) can delay a sample or make the BPM counter miss a beat.
//
// No extra libraries needed. Board: "ESP32 Dev Module" or "ESP32S3 Dev Module".

#include "esp_timer.h"

// ------------------------------- build options -------------------------------
// 1 = generate a synthetic ECG in software instead of reading the AD8232 (used to test the firmware in the
//     Cirkit Designer simulator, which has no AD8232 model). MUST be 0 on the real hardware.
#define SIMULATE_ECG 0

// 1 = JSON-lines stream for the Python pipeline (HARDWARE.md contract).
// 0 = human-readable "ECG:x,BPM:y" lines for the Arduino Serial Plotter (10 Hz) plus status messages.
#define SERIAL_JSON 1

#define SERIAL_BAUD 921600   // 360 JSON lines/s (~36 kB/s) does not fit in 115200 baud

// 0 = passive buzzer (needs a tone; most 2-pin piezo discs), 1 = active buzzer (beeps by itself on DC;
// usually has a sticker on top and a longer + leg). If yours only clicks, flip this.
#define BUZZER_ACTIVE 0

// ------------------------------- pins -------------------------------
#if defined(CONFIG_IDF_TARGET_ESP32S3)
  #define BOARD_NAME  "ESP32-S3"
  #define ECG_PIN     4      // ADC1_CH3
  #define LO_PLUS     6      // AD8232 LO+ (black wire on the team build)
  #define LO_MINUS    5      // AD8232 LO- (red wire)
  #define BUZZER_PIN  46     // through the series resistor; strapping pin, see notes above
#elif defined(CONFIG_IDF_TARGET_ESP32)
  #define BOARD_NAME  "ESP32"
  #define ECG_PIN     34     // ADC1_CH6, input only
  #define LO_PLUS     32
  #define LO_MINUS    33
  #define BUZZER_PIN  18
#else
  #error "Unsupported board: build for ESP32 Dev Module or ESP32S3 Dev Module"
#endif

// ------------------------------- CALIBRATION -------------------------------
// input_mV = (pin_mV - AD8232_REF_MV) / AD8232_GAIN * 1000
// SparkFun AD8232 board: instrumentation amp gain 100 x output stage gain 11 = 1100 V/V, reference = VCC/2.
// Measure both on your own board (HARDWARE.md, "Signal chain required before live inference").
const float AD8232_GAIN   = 1100.0f;
const float AD8232_REF_MV = 1650.0f;

// ------------------------------- timing / alarms -------------------------------
const int      FS_HZ           = 360;                  // must match ECG model (ecg/core.py CFG['fs'])
const uint64_t SAMPLE_PERIOD_US = 1000000ULL / FS_HZ;  // 2777 us
const int      BPM_LOW  = 50;
const int      BPM_HIGH = 120;
const float    R_THRESHOLD_MV  = 0.5f;                 // R-peak must rise this far above the baseline
const int      REFRACTORY_MS   = 300;                  // max 200 BPM

// ------------------------------- shared state -------------------------------
volatile int      bpm = 0;
volatile bool     leadsOff = false;
volatile bool     beatFlag = false;
volatile float    lastMv = 0;
TaskHandle_t      samplerHandle = NULL;

#if SIMULATE_ECG
// Synthetic ECG in input-referred mV (P, QRS, T), returned as the voltage the AD8232 would put on the pin.
// 75 BPM for 12 s, then 140 BPM (exercises the alarm), repeating.
float syntheticPinMv(uint32_t ms) {
  uint32_t period = ((ms / 12000) % 2 == 1) ? 430 : 800;
  float t = (float)(ms % period) / period;
  float mv = 0;
  mv += 0.10f * expf(-powf((t - 0.15f) / 0.035f, 2));   // P
  mv -= 0.10f * expf(-powf((t - 0.27f) / 0.010f, 2));   // Q
  mv += 1.00f * expf(-powf((t - 0.30f) / 0.012f, 2));   // R
  mv -= 0.20f * expf(-powf((t - 0.33f) / 0.012f, 2));   // S
  mv += 0.25f * expf(-powf((t - 0.55f) / 0.060f, 2));   // T
  return AD8232_REF_MV + mv * AD8232_GAIN / 1000.0f;
}
#endif

// esp_timer fires every 2777 us and wakes the sampler task.
void IRAM_ATTR onSampleTimer(void *arg) {
  if (samplerHandle) xTaskNotifyGive(samplerHandle);
}

void samplerTask(void *param) {
  float baseline = 0;
  bool  above = false;
  int64_t  lastBeatUs = -1;
  int64_t  t0 = esp_timer_get_time();
  char     line[160];

  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    int64_t nowUs = esp_timer_get_time();

#if SIMULATE_ECG
    bool off = false;
    float pinMv = syntheticPinMv((uint32_t)((nowUs - t0) / 1000));
#else
    bool off = (digitalRead(LO_PLUS) == HIGH) || (digitalRead(LO_MINUS) == HIGH);
    float pinMv = off ? AD8232_REF_MV : (float)analogReadMilliVolts(ECG_PIN);
#endif
    float mv = (pinMv - AD8232_REF_MV) / AD8232_GAIN * 1000.0f;   // input-referred mV

    if (!off) {
      baseline = baseline * 0.995f + mv * 0.005f;
      float thr = baseline + R_THRESHOLD_MV;
      int64_t sinceBeatMs = (lastBeatUs < 0) ? 100000 : (nowUs - lastBeatUs) / 1000;
      if (!above && mv > thr && sinceBeatMs > REFRACTORY_MS) {
        above = true;
        if (lastBeatUs >= 0) {
          int newBpm = (int)(60000 / sinceBeatMs);
          bpm = (bpm == 0) ? newBpm : (bpm * 3 + newBpm) / 4;
        }
        lastBeatUs = nowUs;
        beatFlag = true;
      } else if (mv < thr - 0.15f) {
        above = false;
      }
      if (lastBeatUs >= 0 && sinceBeatMs > 3000) bpm = 0;

#if SERIAL_JSON
      // One packet per sample. Timestamp = acquisition time since session start.
      int n = snprintf(line, sizeof(line),
        "{\"timestamp_s\":%.6f,\"sample_value\":%.4f,\"sampling_rate_hz\":%d,"
        "\"signal_type\":\"ECG\",\"units\":\"mV\",\"lead\":\"MLII\"}\n",
        (double)(nowUs - t0) / 1e6, (double)mv, FS_HZ);
      Serial.write((const uint8_t *)line, n);
#endif
    } else {
      bpm = 0;       // leads off: send nothing, the PC sees a gap and resets
      above = false;
    }
    leadsOff = off;
    lastMv = mv;
  }
}

// ------------------------------- buzzer -------------------------------
unsigned long beepOffAt = 0;
void beep(unsigned int freq, unsigned long ms) {
#if BUZZER_ACTIVE
  (void)freq;
  digitalWrite(BUZZER_PIN, HIGH);
  beepOffAt = millis() + ms;
#else
  tone(BUZZER_PIN, freq, ms);
#endif
}
void serviceBuzzer() {
#if BUZZER_ACTIVE
  if (beepOffAt && (long)(millis() - beepOffAt) >= 0) { digitalWrite(BUZZER_PIN, LOW); beepOffAt = 0; }
#endif
}

void statusMsg(const char *msg) {
#if !SERIAL_JSON
  Serial.println(msg);   // in JSON mode only packets go on the wire, so the PC parser never sees text
#endif
}

void setup() {
  Serial.setTxBufferSize(4096);
  Serial.begin(SERIAL_BAUD);
  pinMode(LO_PLUS, INPUT);
  pinMode(LO_MINUS, INPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);
  analogReadResolution(12);
  analogSetPinAttenuation(ECG_PIN, ADC_11db);   // 0 - ~3.1 V input range

  beep(2000, 150);   // buzzer self-test
  delay(200);
  serviceBuzzer();
  statusMsg("OK (" BOARD_NAME "): buzzer test done, ECG monitor running");
#if SIMULATE_ECG
  statusMsg("NOTE: SIMULATE_ECG=1, synthetic ECG (set to 0 for the real AD8232)");
#endif
  delay(800);

  xTaskCreatePinnedToCore(samplerTask, "ecgSampler", 4096, NULL, 5, &samplerHandle, 0);
  esp_timer_create_args_t args = {};
  args.callback = &onSampleTimer;
  args.name = "ecg360";
  esp_timer_handle_t timer;
  esp_timer_create(&args, &timer);
  esp_timer_start_periodic(timer, SAMPLE_PERIOD_US);
}

unsigned long lastWarn = 0, lastPrint = 0;

void loop() {
  unsigned long now = millis();
  bool off = leadsOff;
  int  b   = bpm;

  if (beatFlag) {
    beatFlag = false;
    if (b > 0 && (b < BPM_LOW || b > BPM_HIGH)) {
      beep(2500, 80);
#if !SERIAL_JSON
      Serial.print("ALARM: abnormal heart rate "); Serial.print(b); Serial.println(" BPM, buzzer on");
#endif
    }
  }
  if (off && now - lastWarn > 1000) { beep(1000, 60); lastWarn = now; }
  serviceBuzzer();

#if !SERIAL_JSON
  if (now - lastPrint >= 100) {   // 10 Hz for the Arduino Serial Plotter
    lastPrint = now;
    Serial.print("ECG:"); Serial.print(lastMv, 3);
    Serial.print(",BPM:"); Serial.println(b);
  }
#endif
  delay(1);
}
