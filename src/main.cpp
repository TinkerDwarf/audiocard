#include <Arduino.h>
#include <ESP_I2S.h>
#include <EspUsbDevice.h>
#include <ESP32-SpeexDSP.h>
#include <math.h>
#include <string.h>

// ============================================================
// PINOUT — DO NOT CHANGE
// ============================================================

// PCM5102A — I2S TX
static constexpr int PIN_MCLK_TX  = 8;
static constexpr int PIN_DAC_BCK  = 9;
static constexpr int PIN_DAC_LRCK = 11;
static constexpr int PIN_DAC_DOUT = 10;

// PCM1808 — I2S RX
static constexpr int PIN_MCLK_RX  = 7;
static constexpr int PIN_ADC_BCK  = 4;
static constexpr int PIN_ADC_LRCK = 6;
static constexpr int PIN_ADC_DIN  = 5;

// Controls
static constexpr int POT_SPK_PIN = 1;
static constexpr int POT_MIC_PIN = 2;
static constexpr int BUTTON_PIN  = 3;   // INPUT_PULLUP
static constexpr int LED_PIN     = 12;

// ============================================================
// AUDIO CONFIGURATION
// ============================================================

static constexpr uint32_t SAMPLE_RATE = 48000;

// SpeexDSP expects fixed-size frames. 480 samples = 10 ms at 48 kHz.
static constexpr size_t DSP_FRAME_SAMPLES = 480;

// USB / DAC task works in 1 ms chunks (48 stereo frames).
static constexpr size_t TX_BLOCK_FRAMES = 48;
static constexpr size_t TX_BLOCK_SAMPLES = TX_BLOCK_FRAMES * 2;

// Reference ring buffer must be a power of two.
static constexpr uint32_t AEC_REF_RING_SAMPLES = 8192;
static constexpr uint32_t AEC_REF_RING_MASK = AEC_REF_RING_SAMPLES - 1;

// ============================================================
// PROCESSING OPTIONS — tune these if needed
// ============================================================

static constexpr bool ENABLE_AEC = false;   // Enable after basic audio is verified
static constexpr bool ENABLE_NS  = false;
static constexpr bool ENABLE_VAD = false;
static constexpr bool ENABLE_GATE = false;

static constexpr float MIC_MAX_GAIN = 3.0f;

static constexpr float HPF_CUTOFF_HZ = 90.0f;

// Echo reference delay. This is a starting value, not a universal constant.
// Adjust to the measured USB/DMA/acoustic path if AEC is enabled.
static constexpr uint32_t AEC_DELAY_MS = 20;
static constexpr int AEC_FILTER_LENGTH = 2048;

// Gate thresholds are RMS dBFS. Hysteresis prevents chatter.
static constexpr float GATE_OPEN_DBFS  = -48.0f;
static constexpr float GATE_CLOSE_DBFS = -55.0f;
static constexpr uint32_t GATE_HOLD_MS = 180;
static constexpr float GATE_ATTACK_MS  = 8.0f;
static constexpr float GATE_RELEASE_MS = 120.0f;

// Speex noise suppression level. Typical useful range: -15 to -30 dB.
static constexpr int NS_LEVEL_DB = -10;

// ============================================================
// OBJECTS
// ============================================================

I2SClass i2sTx;
I2SClass i2sRx;

EspUsbDevice usbDevice;
EspUsbAudioFunction usbAudio(usbDevice);
EspUsbAudioPlaybackStream &usbPlayback = usbAudio.addPlaybackStream();
EspUsbAudioCaptureStream  &usbCapture  = usbAudio.addCaptureStream();

ESP32SpeexDSP dsp;

static bool aecReady = false;
static bool nsReady  = false;
static bool vadReady = false;

// ============================================================
// SHARED CONTROL STATE
// ============================================================

static volatile float targetSpeakerGain = 1.0f;
static volatile float targetMicGain = 1.0f;
static volatile bool micMuted = false;
static volatile bool gateIsOpen = false;
static volatile float lastMicRmsDbfs = -120.0f;

// ============================================================
// AEC REFERENCE RING
// Written only by TX task, read only by RX task.
// ============================================================

static int16_t aecReferenceRing[AEC_REF_RING_SAMPLES];
static volatile uint32_t aecReferenceWriteCount = 0;
static volatile uint32_t aecReferenceValidSamples = 0;

// ============================================================
// HELPERS
// ============================================================

static inline int16_t clamp16(int32_t value) {
  if (value > 32767) return 32767;
  if (value < -32768) return -32768;
  return (int16_t)value;
}

static float readSpeakerGain() {
  const int raw = analogRead(POT_SPK_PIN);
  return (float)raw / 4095.0f;
}

// 0 -> 0, midpoint -> 1x, maximum -> MIC_MAX_GAIN.
static float readMicGain() {
  const int raw = analogRead(POT_MIC_PIN);

  if (raw <= 2048) {
    return (float)raw / 2048.0f;
  }

  const float t = (float)(raw - 2048) / (4095.0f - 2048.0f);
  return 1.0f + t * (MIC_MAX_GAIN - 1.0f);
}

static inline float smoothCoefficient(float milliseconds) {
  const float seconds = milliseconds * 0.001f;
  return 1.0f - expf(-((float)DSP_FRAME_SAMPLES / SAMPLE_RATE) / seconds);
}

static inline int16_t softLimit(float value) {
  const float knee = 28000.0f;
  const float ceiling = 32760.0f;

  if (value > knee) {
    const float over = value - knee;
    value = knee + (ceiling - knee) * (1.0f - expf(-over / (ceiling - knee)));
  } else if (value < -knee) {
    const float over = -knee - value;
    value = -(knee + (ceiling - knee) * (1.0f - expf(-over / (ceiling - knee))));
  }

  if (value > 32767.0f) value = 32767.0f;
  if (value < -32768.0f) value = -32768.0f;
  return (int16_t)lrintf(value);
}

static float calculateRmsDbfs(const int16_t *samples, size_t count) {
  double sum = 0.0;

  for (size_t i = 0; i < count; ++i) {
    const double v = (double)samples[i] / 32768.0;
    sum += v * v;
  }

  const double rms = sqrt(sum / (double)count);
  if (rms < 1.0e-7) return -140.0f;
  return (float)(20.0 * log10(rms));
}

// Store the mono equivalent of the samples actually sent toward the DAC.
// The reference is taken after speaker volume is applied.
static void pushAecReference(const int16_t *stereo, size_t frames) {
  uint32_t writeCount = __atomic_load_n(&aecReferenceWriteCount, __ATOMIC_RELAXED);

  for (size_t i = 0; i < frames; ++i) {
    const int32_t l = stereo[i * 2];
    const int32_t r = stereo[i * 2 + 1];
    aecReferenceRing[(writeCount + (uint32_t)i) & AEC_REF_RING_MASK] =
        clamp16((l + r) / 2);
  }

  writeCount += (uint32_t)frames;
  __atomic_store_n(&aecReferenceWriteCount, writeCount, __ATOMIC_RELEASE);

  uint32_t valid = __atomic_load_n(&aecReferenceValidSamples, __ATOMIC_RELAXED);
  valid += (uint32_t)frames;
  if (valid > AEC_REF_RING_SAMPLES) valid = AEC_REF_RING_SAMPLES;
  __atomic_store_n(&aecReferenceValidSamples, valid, __ATOMIC_RELEASE);
}

static void readAecReference(int16_t *dst, size_t frames) {
  const uint32_t valid =
      __atomic_load_n(&aecReferenceValidSamples, __ATOMIC_ACQUIRE);
  const uint32_t writeCount =
      __atomic_load_n(&aecReferenceWriteCount, __ATOMIC_ACQUIRE);

  const uint32_t delaySamples = (SAMPLE_RATE * AEC_DELAY_MS) / 1000;
  const uint32_t required = delaySamples + (uint32_t)frames;

  if (valid < required) {
    memset(dst, 0, frames * sizeof(int16_t));
    return;
  }

  const uint32_t start = writeCount - required;
  for (size_t i = 0; i < frames; ++i) {
    dst[i] = aecReferenceRing[(start + (uint32_t)i) & AEC_REF_RING_MASK];
  }
}

// ============================================================
// TASK: USB PLAYBACK -> PCM5102A
// Runs on core 1.
// ============================================================

static void speakerTask(void *parameter) {
  (void)parameter;

  // Local single-task FIFO: USB packets are not assumed to be 10 ms long.
  static int16_t usbTemp[256];       // 512 bytes
  static int16_t playbackFifo[4096]; // interleaved L/R samples
  static uint32_t fifoRead = 0;
  static uint32_t fifoWrite = 0;
  static uint32_t fifoCount = 0;

  static int16_t txBlock[TX_BLOCK_SAMPLES];

  float currentGain = 1.0f;
  TickType_t lastWake = xTaskGetTickCount();

  for (;;) {
    // Drain available USB data into a local FIFO.
    int availableBytes = usbPlayback.available();

    while (availableBytes >= 4) {
      size_t requestBytes = (size_t)availableBytes;
      if (requestBytes > sizeof(usbTemp)) requestBytes = sizeof(usbTemp);
      requestBytes &= ~((size_t)3); // complete 16-bit stereo frames only

      if (requestBytes == 0) break;

      const size_t received = usbPlayback.read(usbTemp, requestBytes);
      const size_t receivedSamples = (received / 2) & ~((size_t)1);

      for (size_t i = 0; i < receivedSamples; ++i) {
        // Drop oldest samples if the FIFO is full; this bounds latency.
        if (fifoCount >= 4096) {
          fifoRead = (fifoRead + 1) & 4095;
          --fifoCount;
        }

        playbackFifo[fifoWrite] = usbTemp[i];
        fifoWrite = (fifoWrite + 1) & 4095;
        ++fifoCount;
      }

      if (received == 0) break;
      availableBytes = usbPlayback.available();
    }

    // Produce a constant-size 1 ms block for I2S.
    for (size_t i = 0; i < TX_BLOCK_SAMPLES; ++i) {
      if (fifoCount > 0) {
        txBlock[i] = playbackFifo[fifoRead];
        fifoRead = (fifoRead + 1) & 4095;
        --fifoCount;
      } else {
        txBlock[i] = 0;
      }
    }

    const float gainTarget = targetSpeakerGain;
    const float gainStep = (gainTarget - currentGain) / (float)TX_BLOCK_SAMPLES;

    for (size_t i = 0; i < TX_BLOCK_SAMPLES; ++i) {
      currentGain += gainStep;
      txBlock[i] = softLimit((float)txBlock[i] * currentGain);
    }

    const size_t bytesWritten =
        i2sTx.write((const uint8_t *)txBlock, sizeof(txBlock));

    // I2S write normally accepts the complete block. If it reports a short
    // write, the remaining reference is represented as silence.
    if (bytesWritten >= sizeof(txBlock)) {
      pushAecReference(txBlock, TX_BLOCK_FRAMES);
    } else {
      static int16_t refBlock[TX_BLOCK_SAMPLES];
      const size_t acceptedSamples = (bytesWritten / 2) & ~((size_t)1);
      const size_t acceptedFrames = acceptedSamples / 2;

      if (acceptedFrames > 0) {
        pushAecReference(txBlock, acceptedFrames);
      }
      if (acceptedFrames < TX_BLOCK_FRAMES) {
        memset(refBlock, 0, sizeof(refBlock));
        pushAecReference(refBlock, TX_BLOCK_FRAMES - acceptedFrames);
      }
    }

    vTaskDelayUntil(&lastWake, pdMS_TO_TICKS(1));
  }
}

// ============================================================
// TASK: PCM1808 -> DSP -> USB CAPTURE
// Runs on core 1.
// ============================================================

static void microphoneTask(void *parameter) {
  (void)parameter;

  static int32_t rxRaw[DSP_FRAME_SAMPLES * 2];
  static int16_t mic[DSP_FRAME_SAMPLES];
  static int16_t aecReference[DSP_FRAME_SAMPLES];

  // HPF state
  float hpfPreviousInput = 0.0f;
  float hpfPreviousOutput = 0.0f;
  const float hpfAlpha =
      expf(-2.0f * PI * HPF_CUTOFF_HZ / (float)SAMPLE_RATE);

  // Gate state
  float gateGain = 0.0f;
  uint32_t gateHoldFrames = 0;
  const uint32_t holdFrames =
      (GATE_HOLD_MS + 9) / 10; // each DSP frame is 10 ms
  const float attackCoeff = smoothCoefficient(GATE_ATTACK_MS);
  const float releaseCoeff = smoothCoefficient(GATE_RELEASE_MS);

  const size_t requiredBytes =
      DSP_FRAME_SAMPLES * 2 * sizeof(int32_t);

  for (;;) {
    // Read exactly one 10 ms stereo frame from the 32-bit I2S RX stream.
    size_t offset = 0;
    while (offset < requiredBytes) {
      const size_t got = i2sRx.readBytes(
          ((char *)rxRaw) + offset, requiredBytes - offset);

      if (got == 0) {
        vTaskDelay(1);
        continue;
      }

      offset += got;
    }

    // Extract the right channel exactly as specified for this board.
    for (size_t i = 0; i < DSP_FRAME_SAMPLES; ++i) {
      mic[i] = (int16_t)(rxRaw[i * 2 + 1] >> 16);
    }

    // AEC uses the delayed signal sent to the DAC as its reference.
    if (aecReady) {
      readAecReference(aecReference, DSP_FRAME_SAMPLES);
      dsp.processAEC(mic, aecReference, mic);
    }

    // 90 Hz high-pass filter to reduce handling/plosive/low-frequency rumble.
    for (size_t i = 0; i < DSP_FRAME_SAMPLES; ++i) {
      const float input = (float)mic[i];
      const float output =
          hpfAlpha * (hpfPreviousOutput + input - hpfPreviousInput);

      hpfPreviousInput = input;
      hpfPreviousOutput = output;
      mic[i] = clamp16((int32_t)lrintf(output));
    }

    // Real SpeexDSP processing, in-place, once per 480-sample frame.
    if (nsReady || vadReady) {
      dsp.preprocessMicAudio(mic);
    }

    const float rmsDbfs = calculateRmsDbfs(mic, DSP_FRAME_SAMPLES);
    lastMicRmsDbfs = rmsDbfs;

    const bool vadSpeech = vadReady ? dsp.isMicVoiceDetected() : false;

    // Gate with hysteresis, VAD assistance, hold and smooth attack/release.
    if (ENABLE_GATE) {
      bool openRequest = false;

      if (rmsDbfs >= GATE_OPEN_DBFS) {
        // VAD is used as an additional confidence signal, not as an
        // absolute veto: loud speech/transients can still open the gate.
        openRequest = (!vadReady || vadSpeech || rmsDbfs >= -30.0f);
      }

      if (gateGain > 0.02f) {
        if (rmsDbfs >= GATE_CLOSE_DBFS || vadSpeech) {
          gateHoldFrames = holdFrames;
          openRequest = true;
        } else if (gateHoldFrames > 0) {
          --gateHoldFrames;
          openRequest = true;
        } else {
          openRequest = false;
        }
      }

      const float target = openRequest ? 1.0f : 0.0f;
      const float coeff = (target > gateGain) ? attackCoeff : releaseCoeff;
      gateGain += (target - gateGain) * coeff;

      if (gateGain < 0.001f) gateGain = 0.0f;
      if (gateGain > 0.999f) gateGain = 1.0f;

      gateIsOpen = gateGain > 0.5f;
    } else {
      gateGain = 1.0f;
      gateIsOpen = true;
    }

    const float micGainTarget = targetMicGain;
    const bool muted = micMuted;

    for (size_t i = 0; i < DSP_FRAME_SAMPLES; ++i) {
      if (muted) {
        mic[i] = 0;
      } else {
        const float processed =
            (float)mic[i] * micGainTarget * gateGain;
        mic[i] = softLimit(processed);
      }
    }

    // USB capture is mono, 16-bit, 48 kHz.
    usbCapture.write(mic, DSP_FRAME_SAMPLES * sizeof(int16_t));
  }
}

// ============================================================
// TASK: POTS, BUTTON, LED AND TELEMETRY
// Runs on core 0.
// ============================================================

static void controlTask(void *parameter) {
  (void)parameter;

  bool stableButtonState = HIGH;
  bool lastReading = HIGH;
  uint32_t lastDebounceTime = 0;
  uint32_t lastTelemetryTime = 0;

  for (;;) {
    targetSpeakerGain = readSpeakerGain();
    targetMicGain = readMicGain();

    const bool reading = digitalRead(BUTTON_PIN);

    if (reading != lastReading) {
      lastDebounceTime = millis();
      lastReading = reading;
    }

    if ((millis() - lastDebounceTime) >= 30 &&
        reading != stableButtonState) {
      stableButtonState = reading;

      if (stableButtonState == LOW) {
        micMuted = !micMuted;
        digitalWrite(LED_PIN, micMuted ? HIGH : LOW);
      }
    }

    if (millis() - lastTelemetryTime >= 500) {
      lastTelemetryTime = millis();

      const EspUsbAudioStreamStats playStats = usbPlayback.stats();
      const EspUsbAudioStreamStats capStats = usbCapture.stats();

      Serial.printf(
          "SPK=%.2f MIC=%.2f MUTE=%u GATE=%u RMS=%.1f dBFS "
          "USB_PLAY_OVR=%lu USB_CAP_OVR=%lu USB_CAP_UND=%lu\n",
          (double)targetSpeakerGain,
          (double)targetMicGain,
          micMuted ? 1U : 0U,
          gateIsOpen ? 1U : 0U,
          (double)lastMicRmsDbfs,
          (unsigned long)playStats.overrunCount,
          (unsigned long)capStats.overrunCount,
          (unsigned long)capStats.underrunCount);
    }

    vTaskDelay(pdMS_TO_TICKS(5));
  }
}

// ============================================================
// SETUP
// ============================================================

void setup() {
  Serial.begin(115200);
  delay(300);

  Serial.println();
  Serial.println("ESP32-S3 USB Audio starting...");

  analogReadResolution(12);
  analogSetPinAttenuation(POT_SPK_PIN, ADC_11db);
  analogSetPinAttenuation(POT_MIC_PIN, ADC_11db);

  pinMode(BUTTON_PIN, INPUT_PULLUP);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  // PCM5102A — 16-bit stereo TX
  i2sTx.setPins(
      PIN_DAC_BCK,
      PIN_DAC_LRCK,
      PIN_DAC_DOUT,
      -1,
      PIN_MCLK_TX);

  if (!i2sTx.begin(
          I2S_MODE_STD,
          SAMPLE_RATE,
          I2S_DATA_BIT_WIDTH_16BIT,
          I2S_SLOT_MODE_STEREO)) {
    Serial.println("FATAL: I2S TX initialization failed");
    while (true) delay(1000);
  }

  // PCM1808 — 32-bit stereo RX
  i2sRx.setPins(
      PIN_ADC_BCK,
      PIN_ADC_LRCK,
      -1,
      PIN_ADC_DIN,
      PIN_MCLK_RX);

  if (!i2sRx.begin(
          I2S_MODE_STD,
          SAMPLE_RATE,
          I2S_DATA_BIT_WIDTH_32BIT,
          I2S_SLOT_MODE_STEREO)) {
    Serial.println("FATAL: I2S RX initialization failed");
    while (true) delay(1000);
  }

  Serial.println("I2S TX/RX initialized");

  // USB Audio: PC -> ESP32 is stereo playback; ESP32 -> PC is mono capture.
  if (!usbPlayback.addFormat({SAMPLE_RATE, 2, 2, 16})) {
    Serial.println("FATAL: USB playback format rejected");
    while (true) delay(1000);
  }

  if (!usbCapture.addFormat({SAMPLE_RATE, 1, 2, 16})) {
    Serial.println("FATAL: USB capture format rejected");
    while (true) delay(1000);
  }

  EspUsbDeviceConfig usbConfig;
  usbConfig.vid = 0x303A;
  usbConfig.pid = 0x4022;
  usbConfig.manufacturer = "ESP32-S3";
  usbConfig.product = "USB Audio Interface";
  usbConfig.serialNumber = "ESP32S3-AUDIO";

  if (!usbDevice.begin(usbConfig)) {
    Serial.printf("FATAL: USB start failed: %s\n",
                  usbDevice.lastErrorName());
    while (true) delay(1000);
  }

  Serial.println("USB Audio device started");

  // Initialize DSP. AEC and NS use 10 ms / 480-sample frames.
  if (ENABLE_AEC) {
    aecReady = dsp.beginAEC(
        DSP_FRAME_SAMPLES,
        AEC_FILTER_LENGTH,
        SAMPLE_RATE);

    if (aecReady) {
      dsp.enableAEC(true);
      Serial.println("AEC initialized");
    } else {
      Serial.println("WARNING: AEC initialization failed; bypassing AEC");
    }
  }

  if (ENABLE_NS || ENABLE_VAD) {
    nsReady = dsp.beginMicPreprocess(DSP_FRAME_SAMPLES, SAMPLE_RATE);

    if (nsReady) {
      if (ENABLE_NS) {
        dsp.enableMicNoiseSuppression(true);
        dsp.setMicNoiseSuppressionLevel(NS_LEVEL_DB);
      }

      if (ENABLE_VAD) {
        dsp.enableMicVAD(true);
        dsp.setMicVADThreshold(55);
        vadReady = true;
      }

      Serial.println("Speex microphone preprocessing initialized");
    } else {
      Serial.println("WARNING: Speex preprocessing initialization failed");
    }
  }

  // Audio tasks are pinned to core 1. Controls/telemetry stay on core 0.
  BaseType_t txCreated = xTaskCreatePinnedToCore(
      speakerTask,
      "speakerTask",
      8192,
      nullptr,
      20,
      nullptr,
      1);

  BaseType_t rxCreated = xTaskCreatePinnedToCore(
      microphoneTask,
      "microphoneTask",
      12288,
      nullptr,
      21,
      nullptr,
      1);

  BaseType_t controlCreated = xTaskCreatePinnedToCore(
      controlTask,
      "controlTask",
      4096,
      nullptr,
      2,
      nullptr,
      0);

  if (txCreated != pdPASS ||
      rxCreated != pdPASS ||
      controlCreated != pdPASS) {
    Serial.println("FATAL: FreeRTOS task creation failed");
    while (true) delay(1000);
  }

  Serial.println("Audio tasks started");
}

void loop() {
  // All work is performed by FreeRTOS tasks.
  vTaskDelay(pdMS_TO_TICKS(1000));
}