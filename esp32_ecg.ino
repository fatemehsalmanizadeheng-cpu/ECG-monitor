/*
  ESP32 WROOM + AD8232  ->  ECG acquisition (raw, calibrated millivolts at the ADC pin)

  Wiring (3.3 V logic):
    AD8232 OUTPUT -> GPIO34  (ADC1 channel, input only)  <- use ADC1 only, ADC2 is unreliable
    AD8232 LO+    -> GPIO32
    AD8232 LO-    -> GPIO33
    AD8232 3.3V   -> 3V3,  GND -> GND,  SDN -> 3V3 (or leave open)

  Output, one line per sample at FS Hz:   n,mv,lo
    n  = sample counter (lets the PC detect dropped samples)
    mv = ADC pin voltage in millivolts (eFuse-calibrated, 4x oversampled)
    lo = 1 if either electrode is off, else 0

  All filtering, amplification and analysis are done on the PC (ecg_live.py).
  Nothing is filtered or scaled here, so the raw signal stays honest.
*/

#define ECG_PIN   34
#define LO_PLUS   32
#define LO_MINUS  33

const uint32_t FS         = 250;     // samples per second (must match FS in ecg_live.py)
const uint8_t  OVERSAMPLE = 4;       // average 4 conversions per sample -> less ADC noise
const uint32_t BAUD       = 115200;  // must match BAUD in ecg_live.py

uint32_t nextTick = 0;
uint32_t sampleNo = 0;

void setup() {
  Serial.begin(BAUD);
  analogReadResolution(12);
  analogSetPinAttenuation(ECG_PIN, ADC_11db);   // 0 - ~3.1 V range
  pinMode(LO_PLUS, INPUT);
  pinMode(LO_MINUS, INPUT);
  nextTick = micros();
}

void loop() {
  uint32_t now = micros();
  if ((int32_t)(now - nextTick) < 0) return;

  nextTick += 1000000UL / FS;
  if ((int32_t)(now - nextTick) > 20000) nextTick = now;   // resync if we fell behind

  float acc = 0;
  for (uint8_t i = 0; i < OVERSAMPLE; i++) acc += analogReadMilliVolts(ECG_PIN);
  float mv = acc / OVERSAMPLE;

  uint8_t lo = (digitalRead(LO_PLUS) || digitalRead(LO_MINUS)) ? 1 : 0;
  Serial.printf("%lu,%.1f,%u\n", (unsigned long)sampleNo++, mv, lo);
}
