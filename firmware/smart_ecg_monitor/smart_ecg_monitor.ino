// Smart ECG Monitoring & Arrhythmia Detection - ESP32 / ESP32-S3 acquisition firmware
// AD8232 ECG module + piezo buzzer + optional 128x64 I2C OLED (SSD1306)
// Builds for either board; the pins are chosen automatically from the build target:
//
//                     ESP32 DevKitC ("ESP32 Dev Module")   ESP32-S3 N16R8 / N8R8 ("ESP32S3 Dev Module")
//   AD8232 OUTPUT     GPIO34 (ADC1)                        GPIO4  (ADC1_CH3)   orange wire
//   AD8232 LO+        GPIO32                               GPIO6               black wire
//   AD8232 LO-        GPIO33                               GPIO5               red wire
//   Buzzer + (via R)  GPIO18                               GPIO46              green wire
//   OLED SDA          GPIO21                               GPIO8    (optional, not fitted yet)
//   OLED SCK/SCL      GPIO22                               GPIO9    (optional, not fitted yet)
//   AD8232 3.3V, OLED VDD -> 3V3 (blue);  all GND -> GND rail;  TP4056 OUT+ -> 5V rail -> 5Vin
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
//   * Draws a scrolling ECG trace + BPM on the OLED, alarms on the buzzer.
//   * Stops streaming while the electrodes are off, so the PC side sees a gap and resets its state
//     instead of classifying garbage.
//
// Sampling and beat detection run in their own FreeRTOS task, so the slow OLED refresh (~25 ms over I2C)
// can never delay a sample or make the BPM counter miss a beat.
//
// The OLED is optional: if none is found at 0x3C the monitor runs without it (serial + buzzer only).
//
// Libraries: Adafruit SSD1306, Adafruit GFX Library (Arduino Library Manager). Board: "ESP32 Dev Module" or "ESP32S3 Dev Module".

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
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
  #define SDA_PIN     8
  #define SCL_PIN     9
#elif defined(CONFIG_IDF_TARGET_ESP32)
  #define BOARD_NAME  "ESP32"
  #define ECG_PIN     34     // ADC1_CH6, input only
  #define LO_PLUS     32
  #define LO_MINUS    33
  #define BUZZER_PIN  18
  #define SDA_PIN     21
  #define SCL_PIN     22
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
const int      PLOT_EVERY      = 3;                    // 120 px/s scroll on the OLED
const int      BPM_LOW  = 50;
const int      BPM_HIGH = 120;
const float    R_THRESHOLD_MV  = 0.5f;                 // R-peak must rise this far above the baseline
const int      REFRACTORY_MS   = 300;                  // max 200 BPM

#define SCREEN_W  128
#define SCREEN_H  64
#define OLED_ADDR 0x3C
Adafruit_SSD1306 display(SCREEN_W, SCREEN_H, &Wire, -1);
const int GRAPH_TOP = 12;
const int GRAPH_H   = SCREEN_H - GRAPH_TOP;
const float PLOT_MIN_MV = -1.0f, PLOT_MAX_MV = 2.0f;

// ------------------------------- shared state -------------------------------
const int BUF_SIZE = 256;
volatile float    plotBuf[BUF_SIZE];
volatile uint16_t bufHead = 0;
uint16_t          bufTail = 0;
volatile int      bpm = 0;
volatile bool     leadsOff = false;
volatile bool     beatFlag = false;
volatile float    lastMv = 0;
bool              hasOled = false;
portMUX_TYPE      dataMux = portMUX_INITIALIZER_UNLOCKED;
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
  uint8_t  decim = 0;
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

    if (++decim >= PLOT_EVERY) {
      decim = 0;
      portENTER_CRITICAL(&dataMux);
      plotBuf[bufHead] = off ? 0.0f : mv;
      bufHead = (bufHead + 1) % BUF_SIZE;
      portEXIT_CRITICAL(&dataMux);
    }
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

// ------------------------------- display -------------------------------
int xPos = 0;
int lastY = GRAPH_TOP + GRAPH_H / 2;

int toScreenY(float mv) {
  float f = (mv - PLOT_MIN_MV) / (PLOT_MAX_MV - PLOT_MIN_MV);
  int y = GRAPH_TOP + GRAPH_H - 1 - (int)(f * (GRAPH_H - 1));
  return constrain(y, GRAPH_TOP, SCREEN_H - 1);
}

void plotPoint(float mv) {
  int y = toScreenY(mv);
  display.drawFastVLine(xPos, GRAPH_TOP, GRAPH_H, SSD1306_BLACK);
  if (xPos + 1 < SCREEN_W) display.drawFastVLine(xPos + 1, GRAPH_TOP, GRAPH_H, SSD1306_BLACK);
  if (xPos > 0) display.drawLine(xPos - 1, lastY, xPos, y, SSD1306_WHITE);
  else          display.drawPixel(xPos, y, SSD1306_WHITE);
  lastY = y;
  xPos = (xPos + 1) % SCREEN_W;
}

void drawHeader(bool off, int b) {
  display.fillRect(0, 0, SCREEN_W, GRAPH_TOP - 1, SSD1306_BLACK);
  display.setCursor(0, 0);
  if (off) {
    display.print("LEADS OFF - check");
  } else {
    display.print("BPM:");
    if (b > 0) display.print(b); else display.print("--");
    if (b > 0 && (b < BPM_LOW || b > BPM_HIGH)) {
      display.setCursor(80, 0);
      display.print("ALERT!");
    }
  }
  display.drawFastHLine(0, GRAPH_TOP - 1, SCREEN_W, SSD1306_WHITE);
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

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);
  Wire.beginTransmission(OLED_ADDR);                 // probe first, so a missing OLED is not an error
  hasOled = (Wire.endTransmission() == 0) && display.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
  if (hasOled) {
    display.clearDisplay();
    display.setTextColor(SSD1306_WHITE);
    display.setTextSize(1);
    display.setCursor(10, 20);
    display.println("Smart ECG Monitor");
    display.setCursor(30, 36);
    display.println("Starting...");
    display.display();
  }

  beep(2000, 150);   // buzzer self-test
  delay(200);
  serviceBuzzer();
  if (hasOled) statusMsg("OK (" BOARD_NAME "): OLED found, buzzer test done, ECG monitor running");
  else         statusMsg("OK (" BOARD_NAME "): no OLED (optional), buzzer test done, ECG monitor running");
#if SIMULATE_ECG
  statusMsg("NOTE: SIMULATE_ECG=1, synthetic ECG (set to 0 for the real AD8232)");
#endif
  delay(800);
  if (hasOled) display.clearDisplay();

  xTaskCreatePinnedToCore(samplerTask, "ecgSampler", 4096, NULL, 5, &samplerHandle, 0);
  esp_timer_create_args_t args = {};
  args.callback = &onSampleTimer;
  args.name = "ecg360";
  esp_timer_handle_t timer;
  esp_timer_create(&args, &timer);
  esp_timer_start_periodic(timer, SAMPLE_PERIOD_US);
}

unsigned long lastDraw = 0, lastWarn = 0, lastPrint = 0;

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

  if (now - lastDraw >= 40) {   // ~25 fps
    lastDraw = now;
    while (true) {
      float mv;
      portENTER_CRITICAL(&dataMux);
      bool empty = (bufTail == bufHead);
      if (!empty) { mv = plotBuf[bufTail]; bufTail = (bufTail + 1) % BUF_SIZE; }
      portEXIT_CRITICAL(&dataMux);
      if (empty) break;
      if (hasOled) plotPoint(mv);     // the buffer is drained either way
    }
    if (hasOled) {
      drawHeader(off, b);
      display.display();
    }

#if !SERIAL_JSON
    if (now - lastPrint >= 100) {
      lastPrint = now;
      Serial.print("ECG:"); Serial.print(lastMv, 3);
      Serial.print(",BPM:"); Serial.println(b);
    }
#endif
  }
}
