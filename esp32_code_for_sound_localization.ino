#include <Arduino.h>
#include <ESP_I2S.h>

I2SClass I2S;

constexpr int SAMPLE_RATE = 16000;
constexpr int PAIRS_PER_BLOCK = 256;           // stereo pairs per frame; must equal PAIRS_PER_FRAME in Python
constexpr int SAMPLES_PER_BLOCK = PAIRS_PER_BLOCK * 2;
constexpr int SHIFT = 16;                      // 16 = safest; try 14 for more gain (clamped, but may clip when loud)

// Sync header so the PC can always find the start of a frame.
const uint8_t HEADER[4] = {0xA5, 0x5A, 0xA5, 0x5A};

int32_t raw[SAMPLES_PER_BLOCK];                // interleaved: L, R, L, R, ...
uint8_t frame[4 + SAMPLES_PER_BLOCK * 2];      // header + interleaved int16 (little-endian)

void setup() {
  Serial.begin(921600);

  // BCLK, WS, DOUT (unused), DIN, MCLK (unused)
  // Both mics share these three lines. Must match your wiring.
  I2S.setPins(4, 5, -1, 6, -1);

  if (!I2S.begin(
        I2S_MODE_STD,
        SAMPLE_RATE,
        I2S_DATA_BIT_WIDTH_32BIT,
        I2S_SLOT_MODE_STEREO
      )) {
    while (true) {
      delay(1000);
    }
  }

  delay(1000);
  memcpy(frame, HEADER, 4);
}

void loop() {
  size_t bytesRead = I2S.readBytes((char *)raw, sizeof(raw));

  // Only send complete blocks; a short block would break the frame size.
  if (bytesRead != sizeof(raw)) {
    return;
  }

  int16_t *out = (int16_t *)(frame + 4);
  for (int i = 0; i < SAMPLES_PER_BLOCK; i++) {
    int32_t s = raw[i] >> SHIFT;
    if (s > 32767) s = 32767;
    if (s < -32768) s = -32768;
    out[i] = (int16_t)s;
  }

  // One write per frame: header + payload. No text output on Serial!
  Serial.write(frame, sizeof(frame));
}
