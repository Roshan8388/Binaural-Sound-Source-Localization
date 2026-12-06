# Real-Time 360° Binaural Sound Source Localization (ESP32-S3 + Dual INMP441)

This project beautifully demonstrates how a sound source can be localized using two microphones and reducing front back ambiguity using machine learning. It has a hybrid Digital Signal Processing (DSP) and Machine Learning pipeline for real-time 360° acoustic azimuth estimation using two I2S MEMS microphones and an ESP32-S3 microcontroller.
![Live 360 Sound Localization Dashboard](projectimage.png)

## System Architecture
Standard two-microphone Interaural Time Difference (ITD) systems suffer from front-back ambiguity (the "cone of confusion"). This project resolves full 360° localization in three stages:
1. ***High-Speed I2S Audio Acquisition(`arduino_code_for_sound_localization.ino`):*** 
Streams synchronized 16 kHz, 16-bit stereo PCM audio from two INMP441 microphones (24 cm spacing) over UART at 921,600 baud using 256-sample framed packets.
2. ***Lateral Angle Estimation via GCC-PHAT:***
 Computes Generalized Cross-Correlation with Phase Transform (200–4,000 Hz band-limited, 8x upsampling) to determine precise left/right time-of-arrival lag and lateral angle (±90°).
3. ***Front/Back ambiguity reduction via Spectral ML (`frontback_visual.py`):***
 It uses a physical acoustic baffle and extracts 33 spectral features, including interaural level differences (ILD), across 16 logarithmically spaced frequency bands (100 Hz – 7.9 kHz, 64 ms Hanning windows with 50% overlap). It evaluates `scikit-learn` logistic regression and random forest classifiers using held-out data, then selects the better-performing model. Per-band spectral noise subtraction (+2.5 dB dynamic noise gate) helps predict the front vs. back hemisphere, which is fused with ITD into a 0°–360° azimuth.
![Live 360 Sound Localization Dashboard](demo.png)

## Training Data
The front/back model was trained using 52 stereo WAV recordings in the `dataset/` directory.

### Recording counts

- Speech: 9 front recordings and 9 back recordings
- Music: 8 front recordings and 9 back recordings
- Environmental: 8 front recordings and 9 back recordings

The recordings are 16 kHz, 16-bit, two-channel WAV files. They were recorded in `room139posA` with 24 cm microphone spacing and the acoustic baffle. Speech, music, and environmental sources were played from the front or back of the system.

The dataset also contains two 12-second room-noise recordings. These recordings provide a noise floor for the 2.5 dB activity threshold.

### Training windows

The recordings are divided into 64 ms windows with 50% overlap. From each window, the script extracts 33 features across 16 frequency bands.

After the noise gate removes quiet windows:

- 15,758 usable windows remain
- 7,843 are front
- 7,915 are back

### Accuracy

The saved logistic regression model reached 98.45% balanced accuracy when whole sound types were held out during testing. This means speech, music, and environmental sounds were tested separately while models were trained on the other types.

This result does not include tests from new rooms or positions.


## Repository Structure
* `arduino_code_for_sound_localization.ino` — ESP32-S3 I2S stereo capture and framed serial transmitter.
* `record_audio.py` — Serial stream frame synchronizer and stereo `.wav` capture utility.
* `frontback_visual.py` — CLI dataset recorder, room noise floor calibrator, leakage-safe cross-validation trainer (`tag`/`sound`/`block` holdout modes), and live 360° evaluator. Full trainer + 16 FPS 4-panel `matplotlib` live telemetry dashboard (dual waveforms, 360° polar radar, GCC-PHAT lag curve, and 16-band spectrum).
* `model/frontback_model.joblib` — Serialized `scikit-learn` front/back classifier and calibrated room noise profile.

## Hardware Pinout 
* ***Shared I2S Clock & Data:*** `SCK`, `WS`, and `SD` connected in parallel to both microphones.
* ***Channel Selection:*** Mic 1 (Left) `L/R -> GND` | Mic 2 (Right) `L/R -> 3.3V`.
* ***Microphone Spacing:*** 24 cm baseline with directional acoustic baffle.