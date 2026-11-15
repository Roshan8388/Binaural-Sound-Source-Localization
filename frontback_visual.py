"""
Front/Back Sound Direction Trainer & Live 360° Visual Dashboard
Hardware: ESP32-S3 + 2x INMP441 (one L/R=GND = Mic 1, one L/R=3V3 = Mic 2, shared SCK/WS/SD)
Platform: Windows
Input: framed interleaved stereo 16-bit PCM over USB serial (same ESP32 sketch as before,
       esp32_itd_ild_stream.ino / esp32_dual_mic_stream.ino - no reflashing needed)

What this script does (menu driven):
  1) Record training samples. It asks which sound type (speech / music / environmental /
     noise [no sound source]) and, for directional sounds, which direction (front / back),
     records from the mics and saves a stereo WAV.

  2) Train a front/back classifier from everything in dataset/ and report a held-out accuracy.
     If background noise ("no source") recordings exist in dataset/noise/, it:
       - Estimates the room's per-band noise floor and subtracts it from active recordings
       - Calibrates an automatic noise gate threshold to ignore silent gaps between words/notes
       - Trains a background-noise detector so Live Test knows when no sound source is playing.

  3) Live 360° Visual Dashboard (GUI + terminal):
       - Waveforms from both microphones (Mic 1 Left & Mic 2 Right)
       - 360° Polar Azimuth Radar (0° Front, +90° Left/Mic 1, -90° Right/Mic 2, +/-180° Back)
       - GCC-PHAT Cross-Correlation vs. Sample Lag graph (with peak lag & threshold)
       - 16-Band Frequency Spectrum (Mic 1 vs. Mic 2 dB levels)
       
  4) Live test (terminal text only)
  5) Show a summary of the recorded dataset (including background noise recordings).

Conventions:
  FRONT = the side your bottle cap / acoustic baffle tilts towards.
  Mic 1 should be on your LEFT when you face the front.
  Azimuth: 0 = straight ahead, +90 = toward Mic 1 (left), -90 = toward Mic 2 (right),
           +/-180 = straight behind.

Install once:   pip install numpy pyserial scikit-learn matplotlib
"""

import datetime
import os
import re
import shutil
import sys
import time
import wave
from collections import deque

import numpy as np

try:
    import serial
except ImportError:          # only needed for recording and live test
    serial = None


# CONFIGURATION

PORT = "COM4"          # Change to your ESP32 COM port
BAUD_RATE = 921600     # Must match Serial.begin() in ESP32 code

SAMPLE_RATE = 16000    # Must match the ESP32 I2S sample rate
PAIRS_PER_FRAME = 256  # Must equal PAIRS_PER_BLOCK in the ESP32 code

# If you reverse the "Mic 1" and "Mic 2", set thisTrue. 
SWAP_CHANNELS = False

# Geometry (used only for the ITD angle in live mode)
MIC_SPACING_M = 0.24
SPEED_OF_SOUND = 343.0
ITD_OFFSET_US = 0.0    # calibration: ITD measured with the source straight ahead

# Dataset / model locations
DATASET_DIR = "dataset"
NOISE_DIR = os.path.join(DATASET_DIR, "noise")
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "frontback_model.joblib")

SOUND_TYPES = ["speech", "music", "environmental"]
DIRECTIONS = ["front", "back"]

# Known "no sound source" files that were recorded under environmental/front and back
KNOWN_NO_SOURCE_FILES = [
    os.path.join(DATASET_DIR, "environmental", "front", "room1posA__20261018-115520.wav"),
    os.path.join(DATASET_DIR, "environmental", "back", "room1posA__20261018-115630.wav"),
]

# Tag used when you just press Enter at the tag prompt. Recordings that share a tag are
# treated as ONE position/room setup, so with a single position you never need to type one.
DEFAULT_TAG = "default"

# How training is evaluated. "auto" picks the strongest check the data allows:
#   2+ position tags         -> hold out whole position tags      ("tag")
#   1 tag, 2+ sound types    -> hold out whole sound types        ("sound")
#   1 tag, 1 sound type      -> hold out contiguous time blocks   ("block", weak)
# You can force "tag", "sound" or "block" here instead.
EVAL_MODE = "auto"
EVAL_BLOCKS = 5            # "block" mode: each recording is cut into this many blocks
EVAL_GAP_WINDOWS = 10      # "block" mode: windows dropped next to block edges (~0.3 s)

# Recording
DEFAULT_RECORD_SECONDS = 20
MIN_RECORD_SECONDS = 5
MAX_RECORD_SECONDS = 300
COUNTDOWN_SECONDS = 3
NO_DATA_TIMEOUT_S = 3.0

# Feature extraction
WINDOW_SAMPLES = 1024      # 64 ms analysis window
HOP_SAMPLES = 512          # 50% overlap
N_BANDS = 16
BAND_LOW_HZ = 100.0
BAND_HIGH_HZ = 7900.0
MIN_RMS_DBFS = -70.0       # fallback floor when no noise recordings exist
NOISE_GATE_MARGIN_DB = 2.5 # active windows must exceed background noise RMS by this margin

# ITD estimation (GCC-PHAT) for live mode
ITD_BAND_HZ = (200.0, 4000.0)
ITD_UPSAMPLE = 8
ITD_CONF_MIN = 0.15

# Visual dashboard refresh rate
GUI_FPS = 16               # target plot updates per second

HEADER = bytes([0xA5, 0x5A, 0xA5, 0x5A])
FRAME_BYTES = len(HEADER) + PAIRS_PER_FRAME * 2 * 2   # 2 channels, 2 bytes each

LABEL_BACK = 0
LABEL_FRONT = 1


# ==================
# PRECOMPUTED TABLES
# ==================

_WINDOW = np.hanning(WINDOW_SAMPLES)
_FREQS = np.fft.rfftfreq(WINDOW_SAMPLES, d=1.0 / SAMPLE_RATE)
_EDGES = np.geomspace(BAND_LOW_HZ, BAND_HIGH_HZ, N_BANDS + 1)
_BAND_CENTERS = np.sqrt(_EDGES[:-1] * _EDGES[1:])
_BAND_IDX = [
    np.where((_FREQS >= lo) & (_FREQS < hi))[0]
    for lo, hi in zip(_EDGES[:-1], _EDGES[1:])
]
assert all(len(idx) > 0 for idx in _BAND_IDX), "A frequency band has no FFT bins"

N_FEATURES = 2 * N_BANDS + 1

_ITD_NFFT = 2 * WINDOW_SAMPLES
_ITD_FREQS = np.fft.rfftfreq(_ITD_NFFT, d=1.0 / SAMPLE_RATE)
_ITD_MASK = (_ITD_FREQS >= ITD_BAND_HZ[0]) & (_ITD_FREQS <= ITD_BAND_HZ[1])
_ITD_NBAND = int(np.sum(_ITD_MASK))
_MAX_LAG_SAMPLES = int(np.ceil(MIC_SPACING_M / SPEED_OF_SOUND * SAMPLE_RATE)) + 1
_MAX_LAG_U = _MAX_LAG_SAMPLES * ITD_UPSAMPLE
_LAGS = np.arange(-_MAX_LAG_U, _MAX_LAG_U + 1) / ITD_UPSAMPLE

_EPS = 1e-12


# ============================================================
# SERIAL FRAME READER
# ============================================================

class FrameReader:
    """Parses the framed stereo stream. read() returns an int16 array (n, 2) or None."""

    def __init__(self, ser):
        self.ser = ser
        self.rx = bytearray()

    def clear(self):
        """Throw away anything buffered so recordings start from fresh audio."""
        self.ser.reset_input_buffer()
        self.rx.clear()

    def read(self):
        n = self.ser.in_waiting
        data = self.ser.read(n if n else 1)
        if data:
            self.rx.extend(data)

        rx = self.rx
        chunks = []
        while True:
            i = rx.find(HEADER)
            if i < 0:
                # Keep the last 3 bytes in case a header is split across reads.
                if len(rx) > 3:
                    del rx[:-3]
                break

            if i > 0:
                del rx[:i]          # discard bytes before the header

            # Need a full frame plus the next header to confirm alignment.
            if len(rx) < FRAME_BYTES + len(HEADER):
                break

            if rx[FRAME_BYTES:FRAME_BYTES + len(HEADER)] != HEADER:
                del rx[:1]          # false match inside the payload; resync
                continue

            payload = bytes(rx[len(HEADER):FRAME_BYTES])
            chunks.append(np.frombuffer(payload, dtype="<i2").reshape(-1, 2))
            del rx[:FRAME_BYTES]

        if not chunks:
            return None

        audio = np.concatenate(chunks)
        if SWAP_CHANNELS:
            audio = audio[:, ::-1]
        return np.ascontiguousarray(audio)


_ser = None
_reader = None


def get_reader():
    """Open the serial port once (lazily) and keep it open for the whole session."""
    global _ser, _reader

    if _reader is not None:
        return _reader

    if serial is None:
        print("pyserial is not installed. Run:  pip install pyserial")
        return None

    try:
        print(f"Connecting to ESP32 on {PORT}...")
        _ser = serial.Serial(port=PORT, baudrate=BAUD_RATE, timeout=0.05)
    except serial.SerialException as exc:
        print(f"Could not open {PORT}: {exc}")
        print("Check the COM port and close Arduino Serial Monitor.")
        _ser = None
        return None

    # Opening a serial port may reset the ESP32. Give it time to restart.
    time.sleep(2)
    _ser.reset_input_buffer()
    _reader = FrameReader(_ser)
    print("Connected.")
    return _reader


def close_serial():
    global _ser, _reader
    if _ser is not None and _ser.is_open:
        _ser.close()
    _ser = None
    _reader = None


# ======================
# WAV & DATASET HELPERS
# ======================

def write_wav(path, audio):
    """audio: int16 array (n, 2); column 0 = Mic 1, column 1 = Mic 2."""
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(np.ascontiguousarray(audio).astype("<i2").tobytes())


def read_wav(path):
    """Return (int16 array (n, 2), sample_rate)."""
    with wave.open(path, "rb") as w:
        channels = w.getnchannels()
        width = w.getsampwidth()
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())

    if channels != 2 or width != 2:
        raise ValueError(f"{path}: expected 16-bit stereo, got {channels} ch / {width * 8} bit")

    return np.frombuffer(raw, dtype="<i2").reshape(-1, 2), rate


def wav_duration_seconds(path):
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def class_dir(sound, direction):
    return os.path.join(DATASET_DIR, sound, direction)


def sanitize_tag(text):
    """Keep letters, digits and hyphens only (so '__' never appears in a tag)."""
    tag = re.sub(r"[^A-Za-z0-9-]+", "-", text.strip()).strip("-")
    return tag


def list_wavs(sound, direction):
    folder = class_dir(sound, direction)
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, fn)
        for fn in os.listdir(folder)
        if fn.lower().endswith(".wav")
    )


def list_noise_wavs():
    if not os.path.isdir(NOISE_DIR):
        return []
    return sorted(
        os.path.join(NOISE_DIR, fn)
        for fn in os.listdir(NOISE_DIR)
        if fn.lower().endswith(".wav")
    )


def migrate_known_noise_files():
    """
    Automatically move the known no-source recordings from environmental/front and back
    into dataset/noise/ so they are used as background noise instead of false front/back data.
    """
    for src in KNOWN_NO_SOURCE_FILES:
        if os.path.isfile(src):
            os.makedirs(NOISE_DIR, exist_ok=True)
            dst = os.path.join(NOISE_DIR, os.path.basename(src))
            shutil.move(src, dst)
            print(f"Moved no-source recording: {src} -> {dst}")


def tag_from_path(path):
    return os.path.basename(path).split("__")[0]


def summarize_dataset():
    migrate_known_noise_files()
    print("\nDataset summary (files / seconds):")
    print(f"  {'sound type':<15}{'front':>20}{'back':>20}")
    any_files = False
    for sound in SOUND_TYPES:
        cells = []
        for direction in DIRECTIONS:
            files = list_wavs(sound, direction)
            secs = 0.0
            for f in files:
                try:
                    secs += wav_duration_seconds(f)
                except Exception:
                    pass
            any_files = any_files or bool(files)
            cells.append(f"{len(files)} / {secs:.0f} s")
        print(f"  {sound:<15}{cells[0]:>20}{cells[1]:>20}")

    noise_files = list_noise_wavs()
    noise_secs = 0.0
    for f in noise_files:
        try:
            noise_secs += wav_duration_seconds(f)
        except Exception:
            pass
    any_files = any_files or bool(noise_files)
    print(f"  {'noise (no src)':<15}{f'{len(noise_files)} / {noise_secs:.0f} s':>40}")

    tags = set()
    for sound in SOUND_TYPES:
        for direction in DIRECTIONS:
            for f in list_wavs(sound, direction):
                tags.add(tag_from_path(f))
    print(f"  distinct position tags: {len(tags)}")
    if not any_files:
        print("  (no recordings yet)")


# ===================================
# BACKGROUND NOISE PROFILE & FEATURES
# ===================================

def raw_window_stats(a, b):
    """
    Compute raw RMS dB and per-band FFT energy for a single window (Mic 1 = a, Mic 2 = b).
    """
    rms1 = np.sqrt(np.mean(a ** 2))
    rms2 = np.sqrt(np.mean(b ** 2))
    db1 = 20.0 * np.log10(max(rms1, _EPS))
    db2 = 20.0 * np.log10(max(rms2, _EPS))

    p1 = np.abs(np.fft.rfft(a * _WINDOW)) ** 2
    p2 = np.abs(np.fft.rfft(b * _WINDOW)) ** 2

    e1 = np.array([p1[idx].sum() for idx in _BAND_IDX])
    e2 = np.array([p2[idx].sum() for idx in _BAND_IDX])
    return db1, db2, e1, e2


def build_noise_profile():
    """
    Build a room background noise profile from WAV files in dataset/noise/.
    Returns a dict with:
      - e1_floor, e2_floor: mean per-band noise power for Mic 1 and Mic 2
      - gate_db1, gate_db2: RMS dBFS thresholds above which a sound source is considered active
      - noise_feats: unsubtracted feature matrix of background noise windows (for the noise detector)
    Returns None if no valid noise recordings exist.
    """
    noise_files = list_noise_wavs()
    if not noise_files:
        return None

    db1_list, db2_list = [], []
    e1_list, e2_list = [], []
    raw_feats = []

    print("\nAnalyzing background noise (no-source) recordings...")
    for path in noise_files:
        try:
            audio, rate = read_wav(path)
        except Exception as exc:
            print(f"  skipped noise file {path}: {exc}")
            continue
        if rate != SAMPLE_RATE:
            print(f"  skipped noise file {path}: sample rate {rate} != {SAMPLE_RATE}")
            continue

        x = audio.astype(np.float64) / 32768.0
        n = x.shape[0]
        count = 0
        for start in range(0, n - WINDOW_SAMPLES + 1, HOP_SAMPLES):
            seg = x[start:start + WINDOW_SAMPLES]
            a = seg[:, 0] - seg[:, 0].mean()
            b = seg[:, 1] - seg[:, 1].mean()
            db1, db2, e1, e2 = raw_window_stats(a, b)
            if db1 < MIN_RMS_DBFS or db2 < MIN_RMS_DBFS:
                continue
            db1_list.append(db1)
            db2_list.append(db2)
            e1_list.append(e1)
            e2_list.append(e2)

            ild_bands = 10.0 * np.log10((e1 + _EPS) / (e2 + _EPS))
            total = e1.sum() + e2.sum()
            shape_bands = 10.0 * np.log10((e1 + e2 + _EPS) / (total + _EPS))
            raw_feats.append(np.concatenate([ild_bands, shape_bands, [db1 - db2]]))
            count += 1

        print(f"  noise         --    {os.path.basename(path):<40}{count:>5} windows")

    if not e1_list:
        return None

    e1_floor = np.median(np.vstack(e1_list), axis=0)
    e2_floor = np.median(np.vstack(e2_list), axis=0)
    p90_db1 = float(np.percentile(db1_list, 90))
    p90_db2 = float(np.percentile(db2_list, 90))
    gate_db1 = max(MIN_RMS_DBFS, p90_db1 + NOISE_GATE_MARGIN_DB)
    gate_db2 = max(MIN_RMS_DBFS, p90_db2 + NOISE_GATE_MARGIN_DB)

    print(f"  Room noise 90th percentile: Mic1 {p90_db1:.1f} dBFS, Mic2 {p90_db2:.1f} dBFS")
    print(f"  Active-source gate set to:  Mic1 {gate_db1:.1f} dBFS, Mic2 {gate_db2:.1f} dBFS")

    return {
        "e1_floor": e1_floor,
        "e2_floor": e2_floor,
        "gate_db1": gate_db1,
        "gate_db2": gate_db2,
        "p90_db1": p90_db1,
        "p90_db2": p90_db2,
        "noise_feats": np.vstack(raw_feats),
        "noise_db": np.column_stack([db1_list, db2_list]),
    }


def window_features(a, b, noise_profile=None):
    """
    a, b: float64 arrays of WINDOW_SAMPLES (Mic 1, Mic 2), full scale = 1, DC removed.
    If noise_profile is provided:
      - Windows that do not exceed the room background noise gate are ignored (returns None)
      - Room background noise power is subtracted per frequency band before computing ILD and shape
    Returns a feature vector of length N_FEATURES, or None if too quiet / background noise only.
    """
    db1, db2, e1, e2 = raw_window_stats(a, b)

    if noise_profile is not None:
        if db1 < MIN_RMS_DBFS or db2 < MIN_RMS_DBFS:
            return None
        if db1 < noise_profile["gate_db1"] and db2 < noise_profile["gate_db2"]:
            return None

        e1 = np.maximum(e1 - noise_profile["e1_floor"], 0.1 * e1)
        e2 = np.maximum(e2 - noise_profile["e2_floor"], 0.1 * e2)
        db1_clean = 10.0 * np.log10(max(e1.sum() / WINDOW_SAMPLES, _EPS))
        db2_clean = 10.0 * np.log10(max(e2.sum() / WINDOW_SAMPLES, _EPS))
        ild_broadband = db1_clean - db2_clean
    else:
        if db1 < MIN_RMS_DBFS or db2 < MIN_RMS_DBFS:
            return None
        ild_broadband = db1 - db2

    ild_bands = 10.0 * np.log10((e1 + _EPS) / (e2 + _EPS))
    total = e1.sum() + e2.sum()
    shape_bands = 10.0 * np.log10((e1 + e2 + _EPS) / (total + _EPS))

    return np.concatenate([ild_bands, shape_bands, [ild_broadband]])


def source_activity_features(a, b):
    """
    Features used by the Source-vs-Background-Noise detector (includes absolute band levels).
    """
    db1, db2, e1, e2 = raw_window_stats(a, b)
    if db1 < MIN_RMS_DBFS or db2 < MIN_RMS_DBFS:
        return None
    log_e1 = 10.0 * np.log10(e1 + _EPS)
    log_e2 = 10.0 * np.log10(e2 + _EPS)
    return np.concatenate([log_e1, log_e2, [db1, db2, db1 - db2]])


def features_from_audio_indexed(audio, noise_profile=None):
    """
    audio: int16 array (n, 2).
    Returns (features (m, N_FEATURES) of usable windows,
             original window number of each usable window (m,),
             total number of windows).
    """
    x = audio.astype(np.float64) / 32768.0
    n = x.shape[0]

    feats = []
    idx = []
    total = 0
    for start in range(0, n - WINDOW_SAMPLES + 1, HOP_SAMPLES):
        seg = x[start:start + WINDOW_SAMPLES]
        a = seg[:, 0] - seg[:, 0].mean()
        b = seg[:, 1] - seg[:, 1].mean()
        f = window_features(a, b, noise_profile=noise_profile)
        if f is not None:
            feats.append(f)
            idx.append(total)
        total += 1

    if not feats:
        return np.zeros((0, N_FEATURES)), np.zeros(0, dtype=int), total

    return np.array(feats), np.array(idx, dtype=int), total


def features_from_audio(audio, noise_profile=None):
    """Returns (feature matrix of usable windows, total number of windows)."""
    feats, _idx, total = features_from_audio_indexed(audio, noise_profile=noise_profile)
    return feats, total


# ============================================================
# ITD (GCC-PHAT) FOR LIVE MODE
# ============================================================

def estimate_itd_full(a, b):
    """
    Return (delay in samples, peak coherence, correlation curve r across _LAGS).
    Positive delay = Mic 2 hears it later (sound closer to Mic 1 / Left).
    """
    X1 = np.fft.rfft(a * _WINDOW, _ITD_NFFT)
    X2 = np.fft.rfft(b * _WINDOW, _ITD_NFFT)
    G = X2 * np.conj(X1)
    G = G / np.maximum(np.abs(G), _EPS)
    G = G * _ITD_MASK

    r = np.fft.irfft(G, _ITD_NFFT * ITD_UPSAMPLE) * ITD_UPSAMPLE
    r = np.concatenate((r[-_MAX_LAG_U:], r[:_MAX_LAG_U + 1]))
    r = r * (_ITD_NFFT / (2.0 * max(_ITD_NBAND, 1)))

    p = int(np.argmax(r))
    delta = 0.0
    if 0 < p < len(r) - 1:
        y0, y1, y2 = r[p - 1], r[p], r[p + 1]
        denom = y0 - 2 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom

    tau = float(_LAGS[p] + delta / ITD_UPSAMPLE)
    return tau, float(r[p]), r


def estimate_itd(a, b):
    """Return (delay in samples, peak coherence)."""
    tau, peak, _r = estimate_itd_full(a, b)
    return tau, peak


def azimuth_from(angle_deg, is_front):
    """
    angle_deg: angle from broadside in [-90, 90], positive toward Mic 1.
    Returns azimuth in (-180, 180]: 0 = front, +90 = Mic 1 side, 180 = behind.
    """
    if is_front:
        return angle_deg
    return 180.0 - angle_deg if angle_deg >= 0 else -180.0 - angle_deg


# ============================================================
# INPUT HELPERS
# ============================================================

def ask_choice(prompt, options):
    while True:
        print(prompt)
        for i, opt in enumerate(options, 1):
            print(f"  {i}) {opt}")
        answer = input("> ").strip().lower()
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        if answer in options:
            return answer
        print("Invalid choice, try again.\n")


def ask_yes_no(prompt, default=True):
    suffix = " [Y/n] " if default else " [y/N] "
    while True:
        answer = input(prompt + suffix).strip().lower()
        if answer == "":
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please answer y or n.")


def ask_seconds():
    while True:
        answer = input(
            f"Recording length in seconds [{DEFAULT_RECORD_SECONDS}] "
            f"({MIN_RECORD_SECONDS}-{MAX_RECORD_SECONDS}): "
        ).strip()
        if answer == "":
            return DEFAULT_RECORD_SECONDS
        try:
            value = float(answer)
        except ValueError:
            print("Enter a number.")
            continue
        if MIN_RECORD_SECONDS <= value <= MAX_RECORD_SECONDS:
            return value
        print(f"Choose between {MIN_RECORD_SECONDS} and {MAX_RECORD_SECONDS} seconds.")


# =========
# RECORDING
# ==========

def record_session(reader, seconds):
    """Record `seconds` of stereo audio. Returns int16 array (n, 2) or None."""
    reader.clear()

    chunks = []
    total_pairs = 0
    t0 = time.monotonic()
    last_data = t0
    last_report = t0

    try:
        while True:
            now = time.monotonic()
            if now - t0 >= seconds:
                break

            block = reader.read()
            now = time.monotonic()

            if block is None:
                if now - last_data > NO_DATA_TIMEOUT_S:
                    print("\nNo audio data received. Check wiring, PORT and that the ESP32 "
                          "sketch is running.")
                    return None
                continue

            last_data = now
            chunks.append(block)
            total_pairs += len(block)

            if now - last_report >= 1.0:
                last_report = now
                f = block.astype(np.float32) / 32768.0
                rms = np.sqrt(np.mean((f - f.mean(axis=0)) ** 2, axis=0))
                db = 20 * np.log10(np.maximum(rms, _EPS))
                sys.stdout.write(
                    f"\r  {now - t0:5.1f}/{seconds:.0f} s   "
                    f"Mic1 {db[0]:6.1f} dBFS   Mic2 {db[1]:6.1f} dBFS   "
                )
                sys.stdout.flush()
    except KeyboardInterrupt:
        print("\nStopped early.")

    elapsed = time.monotonic() - t0
    print()

    if not chunks:
        return None

    audio = np.concatenate(chunks)

    rate = total_pairs / elapsed if elapsed > 0 else 0.0
    print(f"  Received {total_pairs} sample pairs in {elapsed:.1f} s (about {rate:.0f}/s).")
    if elapsed >= 2 and rate < 0.95 * SAMPLE_RATE:
        print(f"  WARNING: expected about {SAMPLE_RATE}/s. Samples may be getting dropped "
              "(try the native USB port, or close other programs using the serial port).")

    if np.abs(audio.astype(np.int32)).max() >= 32700:
        print("  WARNING: the signal is clipping. Lower the volume or move the source away.")

    return audio


def record_flow():
    migrate_known_noise_files()
    reader = get_reader()
    if reader is None:
        return

    record_options = SOUND_TYPES + ["noise (no sound source / room background)"]
    choice = ask_choice("\nWhich kind of sound will you record?", record_options)
    is_noise = choice.startswith("noise")

    if is_noise:
        sound = "noise"
        direction = None
    else:
        sound = choice
        direction = ask_choice(
            "\nWhere is the sound source?  (front = the side the cap tilts towards)", DIRECTIONS
        )

    print("\nPosition tag: a label for this room/position setup. Recordings from the SAME setup "
          "share a tag, so use the\nsame tag for your front and back recordings (e.g. "
          "room1posA). If you only have ONE position,\n"
          f"just press Enter (tag '{DEFAULT_TAG}').")
    raw_tag = input(f"Tag (Enter = '{DEFAULT_TAG}'): ")
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = sanitize_tag(raw_tag) or DEFAULT_TAG

    seconds = ask_seconds()

    if is_noise:
        print(f"\nReady: BACKGROUND NOISE (no sound source), {seconds:.0f} s, tag '{tag}'.")
        print("Keep the room in its normal background state (no active speaker).")
    else:
        print(f"\nReady: {sound.upper()} from the {direction.upper()}, {seconds:.0f} s, tag '{tag}'.")
        print("Get the sound source ready and keep it playing for the whole recording.")
    input("Press Enter to start the countdown... ")

    for remaining in range(COUNTDOWN_SECONDS, 0, -1):
        print(f"  Recording in {remaining}...")
        time.sleep(1)
    print("  Recording now.")

    audio = record_session(reader, seconds)
    if audio is None:
        print("Nothing recorded.")
        return

    if len(audio) < SAMPLE_RATE:
        print("Recording shorter than 1 second - discarded.")
        return

    feats, total = features_from_audio(audio, noise_profile=None)
    pct = 100.0 * len(feats) / total if total else 0.0
    print(f"  Usable analysis windows: {len(feats)} of {total} ({pct:.0f}%)")
    if len(feats) == 0:
        print(f"  WARNING: every window was below {MIN_RMS_DBFS:.0f} dBFS on at least one mic.")

    if not ask_yes_no("Save this recording?", default=len(feats) > 0):
        print("Discarded.")
        return

    folder = NOISE_DIR if is_noise else class_dir(sound, direction)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{tag}__{stamp}.wav")
    counter = 1
    while os.path.exists(path):
        path = os.path.join(folder, f"{tag}__{stamp}-{counter}.wav")
        counter += 1

    write_wav(path, audio)
    print(f"Saved: {path}")


# =========
# TRAINING
# ==========

def extract_activity_windows_from_file(path):
    """Extract raw activity features (for Source vs Background Noise detector) from a WAV."""
    try:
        audio, rate = read_wav(path)
    except Exception:
        return np.zeros((0, 2 * N_BANDS + 3))
    if rate != SAMPLE_RATE:
        return np.zeros((0, 2 * N_BANDS + 3))

    x = audio.astype(np.float64) / 32768.0
    n = x.shape[0]
    rows = []
    for start in range(0, n - WINDOW_SAMPLES + 1, HOP_SAMPLES):
        seg = x[start:start + WINDOW_SAMPLES]
        a = seg[:, 0] - seg[:, 0].mean()
        b = seg[:, 1] - seg[:, 1].mean()
        af = source_activity_features(a, b)
        if af is not None:
            rows.append(af)
    if not rows:
        return np.zeros((0, 2 * N_BANDS + 3))
    return np.vstack(rows)


def load_dataset(noise_profile=None):
    """
    Return a dict with one row per usable active window:
      X, y, tags (position tag), types (sound type), blocks (file#block id for the
      time-block check), near_edge (window lies close to a block boundary),
      and active_activity_X (for training the Source-vs-Noise detector).
    Returns None if nothing usable was found.
    """
    xs, ys, tg, ty, bl, ne = [], [], [], [], [], []
    act_xs = []

    for sound in SOUND_TYPES:
        for direction in DIRECTIONS:
            label = LABEL_FRONT if direction == "front" else LABEL_BACK
            for path in list_wavs(sound, direction):
                try:
                    audio, rate = read_wav(path)
                except Exception as exc:
                    print(f"  skipped {path}: {exc}")
                    continue

                if rate != SAMPLE_RATE:
                    print(f"  skipped {path}: sample rate {rate} != {SAMPLE_RATE}")
                    continue

                feats, widx, total = features_from_audio_indexed(audio, noise_profile=noise_profile)
                print(f"  {sound:<14}{direction:<6}{os.path.basename(path):<40}"
                      f"{len(feats):>5} / {total:<5} active windows")
                if len(feats) == 0:
                    continue

                x = audio.astype(np.float64) / 32768.0
                for w_i in widx:
                    start = int(w_i) * HOP_SAMPLES
                    seg = x[start:start + WINDOW_SAMPLES]
                    a = seg[:, 0] - seg[:, 0].mean()
                    b = seg[:, 1] - seg[:, 1].mean()
                    af = source_activity_features(a, b)
                    if af is not None:
                        act_xs.append(af)

                block = np.minimum((widx * EVAL_BLOCKS) // max(total, 1), EVAL_BLOCKS - 1)
                if EVAL_BLOCKS > 1:
                    bounds = np.arange(1, EVAL_BLOCKS) * (total / EVAL_BLOCKS)
                    dist = np.min(np.abs(widx[:, None] - bounds[None, :]), axis=1)
                    near_edge = dist < EVAL_GAP_WINDOWS
                else:
                    near_edge = np.zeros(len(widx), dtype=bool)

                name = os.path.basename(path)
                xs.append(feats)
                ys.append(np.full(len(feats), label, dtype=int))
                tg.extend([tag_from_path(path)] * len(feats))
                ty.extend([sound] * len(feats))
                bl.extend([f"{name}#{int(b)}" for b in block])
                ne.append(near_edge)

    if not xs:
        return None

    return {
        "X": np.vstack(xs),
        "y": np.concatenate(ys),
        "tags": np.array(tg),
        "types": np.array(ty),
        "blocks": np.array(bl),
        "near_edge": np.concatenate(ne),
        "active_activity_X": np.vstack(act_xs) if act_xs else np.zeros((0, 2 * N_BANDS + 3)),
    }


def grouped_oof_predictions(model, X, y, groups, n_splits):
    """Out-of-fold predictions where whole groups are held out. Unevaluated rows stay -1."""
    from sklearn.base import clone
    from sklearn.model_selection import GroupKFold

    pred = np.full(len(y), -1, dtype=int)
    for train_idx, test_idx in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(np.unique(y[train_idx])) < 2:
            continue                      # cannot train on a single class
        fold_model = clone(model).fit(X[train_idx], y[train_idx])
        pred[test_idx] = fold_model.predict(X[test_idx])
    return pred


def choose_evaluation(tags, types):
    """
    Pick the strongest held-out check the recorded data allows.
    Returns (mode, note) where mode is "tag", "sound" or "block".
    """
    n_tags = len(np.unique(tags))
    n_types = len(np.unique(types))

    if n_tags >= 2:
        best = "tag"
    elif n_types >= 2:
        best = "sound"
    else:
        best = "block"

    requested = EVAL_MODE if EVAL_MODE in ("auto", "tag", "sound", "block") else "auto"
    if requested == "auto":
        return best, ""

    order = {"tag": 2, "sound": 1, "block": 0}
    if order[requested] > order[best]:
        return best, (f"EVAL_MODE='{requested}' needs more data than you have "
                      f"({n_tags} tag(s), {n_types} sound type(s)); using '{best}' instead.")
    return requested, ""


def eval_arrays(mode, data):
    """Return (X, y, groups, types) used for evaluation in `mode`."""
    X, y, types = data["X"], data["y"], data["types"]
    if mode == "tag":
        return X, y, data["tags"], types
    if mode == "sound":
        return X, y, types, types
    keep = ~data["near_edge"]
    return X[keep], y[keep], data["blocks"][keep], types[keep]


def evaluate_models(models, mode, data):
    """
    Held-out evaluation of every model in `mode`.
    Returns {model name: dict(score, pred, y, types)} for the models that could be evaluated.
    """
    from sklearn.metrics import balanced_accuracy_score

    Xe, ye, ge, te = eval_arrays(mode, data)
    n_groups = len(np.unique(ge))
    results = {}

    if n_groups < 2 or len(np.unique(ye)) < 2:
        print("  not enough data to run this check")
        return results

    n_splits = min(5, n_groups)
    for name, model in models.items():
        pred = grouped_oof_predictions(model, Xe, ye, ge, n_splits)
        ok = pred >= 0
        if not np.any(ok) or len(np.unique(ye[ok])) < 2:
            print(f"  {name:<20} could not be evaluated (folds lacked front or back data)")
            continue
        score = balanced_accuracy_score(ye[ok], pred[ok])
        print(f"  {name:<20} balanced accuracy {score:.3f}   "
              f"(evaluated {100.0 * np.mean(ok):.0f}% of windows)")
        results[name] = {"score": score, "pred": pred, "y": ye, "types": te}
    return results


MODE_LABELS = {
    "tag": "held-out positions",
    "sound": "held-out sound types, ONE position",
    "block": "time blocks of the same recordings, optimistic",
}


def verdict_text(score, mode):
    if score < 0.60:
        text = ("close to chance. With these recordings the mics show no reliable "
                "front/back cue.")
    elif score < 0.80:
        text = ("a weak cue. Treat predictions as unreliable; more varied recordings or a "
                "bigger baffle may help.")
    else:
        text = "a usable cue in this check."

    if mode == "tag":
        text += " Confirm with new positions or rooms before trusting it."
    elif mode == "sound":
        text += (" This was measured at ONE position: expect lower accuracy in other rooms "
                 "or positions.")
    else:
        text += (" This check is weak and optimistic (same recording session). Record more "
                 "sound types or positions for a real test.")
    return text


def train_model():
    try:
        import joblib
        from sklearn.base import clone
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, confusion_matrix
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("scikit-learn is not installed. Run:  pip install scikit-learn")
        return

    migrate_known_noise_files()
    noise_profile = build_noise_profile()

    print("\nLoading directional recordings and extracting features...")
    data = load_dataset(noise_profile=noise_profile)
    if data is None and noise_profile is not None:
        print("\nNote: With the noise gate active, too few windows remained. "
              "Retrying with spectral noise subtraction only (using default RMS floor)...")
        relaxed_profile = dict(noise_profile)
        relaxed_profile["gate_db1"] = MIN_RMS_DBFS
        relaxed_profile["gate_db2"] = MIN_RMS_DBFS
        noise_profile = relaxed_profile
        data = load_dataset(noise_profile=noise_profile)

    if data is None:
        print("No usable recordings found. Record some data first (menu option 1).")
        return

    X, y = data["X"], data["y"]
    tags, types = data["tags"], data["types"]
    n_front = int(np.sum(y == LABEL_FRONT))
    n_back = int(np.sum(y == LABEL_BACK))
    n_tags = len(np.unique(tags))
    n_types = len(np.unique(types))
    print(f"\nTotal usable active windows: {len(y)}   front: {n_front}   back: {n_back}")
    print(f"Position tags: {n_tags}   sound types: {n_types}")

    if min(n_front, n_back) < 20:
        print("Need at least 20 usable windows for BOTH front and back. Record more data.")
        return

    models = {
        "logistic regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        ),
        "random forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, class_weight="balanced",
            random_state=0, n_jobs=-1,
        ),
    }

    mode, note = choose_evaluation(tags, types)
    if note:
        print(f"\nNote: {note}")

    if mode == "tag":
        print(f"\nHeld-out evaluation: {n_tags} position tags (whole positions are held out).")
    elif mode == "sound":
        print("\nSingle-position evaluation: whole SOUND TYPES are held out. Each sound type "
              "is tested with a model\ntrained only on the other sound types, so this checks "
              "that the cue is not specific to one kind of\nsound. It does NOT test other "
              "rooms or positions.")
    else:
        print("\nSingle-position, single-sound evaluation: each recording is cut into "
              f"{EVAL_BLOCKS} time blocks and whole\nblocks are held out (with a gap at the "
              "edges). This is a WEAK check: the test audio comes from the same\nrecording "
              "session, so the score is optimistic.")

    results = evaluate_models(models, mode, data)

    best_name = "logistic regression"
    best = None
    for name, res in results.items():
        if best is None or res["score"] > best["score"]:
            best_name, best = name, res

    if mode == "sound":
        print("\nSupplementary check (optimistic): time blocks within each recording, "
              "same session as the training audio.")
        evaluate_models(models, "block", data)

    cv_summary = None
    if best is not None:
        ye, pred, te = best["y"], best["pred"], best["types"]
        ok = pred >= 0
        print(f"\nBest model: {best_name}   ({MODE_LABELS[mode]})")
        print(f"  overall accuracy {accuracy_score(ye[ok], pred[ok]):.3f}, "
              f"balanced accuracy {best['score']:.3f}  (chance = 0.500)")

        print("  per sound type (held-out):")
        for sound in SOUND_TYPES:
            m = ok & (te == sound)
            if np.sum(m) == 0:
                print(f"    {sound:<14} no data")
                continue
            print(f"    {sound:<14} accuracy {accuracy_score(ye[m], pred[m]):.3f} "
                  f"({int(np.sum(m))} windows)")

        cm = confusion_matrix(ye[ok], pred[ok], labels=[LABEL_BACK, LABEL_FRONT])
        print("  confusion matrix (rows = truth, cols = predicted):")
        print("                  pred back   pred front")
        print(f"    true back     {cm[0, 0]:>9}   {cm[0, 1]:>10}")
        print(f"    true front    {cm[1, 0]:>9}   {cm[1, 1]:>10}")

        print(f"\n  Verdict: {verdict_text(best['score'], mode)}")
        cv_summary = float(best["score"])
    else:
        print("\nNo held-out accuracy could be computed from this data. The model will still "
              "be trained,\nbut its accuracy is unknown.")

    final = clone(models[best_name]).fit(X, y)

    # Train a Source-vs-Background-Noise detector if no-source recordings exist
    noise_detector = None
    if noise_profile is not None:
        noise_act_list = [
            extract_activity_windows_from_file(p) for p in list_noise_wavs()
        ]
        noise_act_X = (
            np.vstack([a for a in noise_act_list if len(a) > 0])
            if noise_act_list else np.zeros((0, 2 * N_BANDS + 3))
        )
        active_act_X = data["active_activity_X"]
        if len(noise_act_X) >= 10 and len(active_act_X) >= 10:
            X_act = np.vstack([noise_act_X, active_act_X])
            y_act = np.concatenate([
                np.zeros(len(noise_act_X), dtype=int),
                np.ones(len(active_act_X), dtype=int),
            ])
            noise_detector = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=2000, class_weight="balanced"),
            ).fit(X_act, y_act)
            print(f"\nTrained background-noise detector on {len(noise_act_X)} noise windows "
                  f"vs {len(active_act_X)} active-source windows.")

    os.makedirs(MODEL_DIR, exist_ok=True)
    saved_noise_profile = None
    if noise_profile is not None:
        saved_noise_profile = {
            "e1_floor": noise_profile["e1_floor"],
            "e2_floor": noise_profile["e2_floor"],
            "gate_db1": noise_profile["gate_db1"],
            "gate_db2": noise_profile["gate_db2"],
            "p90_db1": noise_profile["p90_db1"],
            "p90_db2": noise_profile["p90_db2"],
        }

    bundle = {
        "model": final,
        "model_name": best_name,
        "noise_profile": saved_noise_profile,
        "noise_detector": noise_detector,
        "cv_balanced_accuracy": cv_summary,
        "cv_mode": mode if cv_summary is not None else None,
        "config": {
            "sample_rate": SAMPLE_RATE,
            "window_samples": WINDOW_SAMPLES,
            "n_bands": N_BANDS,
            "band_low_hz": BAND_LOW_HZ,
            "band_high_hz": BAND_HIGH_HZ,
            "min_rms_dbfs": MIN_RMS_DBFS,
            "n_features": N_FEATURES,
        },
        "labels": {"back": LABEL_BACK, "front": LABEL_FRONT},
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nModel trained on all data and saved to {MODEL_PATH}")



# LIVE TEST (TERMINAL & 360° VISUAL DASHBOARD)


def load_model_bundle():
    try:
        import joblib
    except ImportError:
        print("scikit-learn/joblib is not installed. Run:  pip install scikit-learn")
        return None

    if not os.path.exists(MODEL_PATH):
        print("No trained model found. Train one first (menu option 2).")
        return None

    bundle = joblib.load(MODEL_PATH)
    cfg = bundle["config"]
    expected = {
        "sample_rate": SAMPLE_RATE,
        "window_samples": WINDOW_SAMPLES,
        "n_bands": N_BANDS,
        "band_low_hz": BAND_LOW_HZ,
        "band_high_hz": BAND_HIGH_HZ,
        "min_rms_dbfs": MIN_RMS_DBFS,
        "n_features": N_FEATURES,
    }
    mismatches = [k for k, v in expected.items() if cfg.get(k) != v]
    if mismatches:
        print("The saved model was trained with different feature settings "
              f"({', '.join(mismatches)}). Retrain it (menu option 2).")
        return None

    if list(bundle["model"].classes_) != [LABEL_BACK, LABEL_FRONT]:
        print("The saved model has unexpected classes. Retrain it (menu option 2).")
        return None

    return bundle


def analyze_live_window(buf, model, noise_profile, noise_detector, front_probs, itds):
    """
    Analyze the current WINDOW_SAMPLES stereo buffer `buf` (float64 in [-1, 1]).
    Returns a dict with all waveforms, spectra, correlation curve, and 360° predictions.
    """
    a = buf[:, 0] - buf[:, 0].mean()
    b = buf[:, 1] - buf[:, 1].mean()

    db1, db2, e1, e2 = raw_window_stats(a, b)
    band_db1 = 10.0 * np.log10(e1 / WINDOW_SAMPLES + _EPS)
    band_db2 = 10.0 * np.log10(e2 / WINDOW_SAMPLES + _EPS)

    tau, peak, r_curve = estimate_itd_full(a, b)

    is_background_noise = False
    p_source = None
    if noise_detector is not None:
        af = source_activity_features(a, b)
        if af is None:
            is_background_noise = True
        else:
            p_source = float(noise_detector.predict_proba(af.reshape(1, -1))[0, 1])
            if p_source < 0.45:
                is_background_noise = True

    feats = None if is_background_noise else window_features(a, b, noise_profile=noise_profile)

    if feats is None:
        front_probs.clear()
        itds.clear()
        return {
            "active": False,
            "a": a,
            "b": b,
            "db1": db1,
            "db2": db2,
            "band_db1": band_db1,
            "band_db2": band_db2,
            "r_curve": r_curve,
            "tau": tau,
            "peak": peak,
            "is_front": None,
            "conf": 0.0,
            "itd_us": None,
            "angle": None,
            "azimuth": None,
            "mirror_azimuth": None,
            "p_source": p_source,
            "status_line": "No sound source detected (background noise / quiet)",
        }

    p_front = float(model.predict_proba(feats.reshape(1, -1))[0, 1])
    front_probs.append(p_front)
    p_smooth = float(np.mean(front_probs))
    is_front = p_smooth >= 0.5
    conf = float(p_smooth if is_front else 1.0 - p_smooth)
    conf_txt = f"{100.0 * conf:3.0f}%"

    if peak < ITD_CONF_MIN:
        itds.clear()
        line = (f"{'FRONT' if is_front else 'BACK '} {conf_txt}  |  "
                "angle unclear (weak coherence)")
        return {
            "active": True,
            "a": a,
            "b": b,
            "db1": db1,
            "db2": db2,
            "band_db1": band_db1,
            "band_db2": band_db2,
            "r_curve": r_curve,
            "tau": tau,
            "peak": peak,
            "is_front": is_front,
            "conf": conf,
            "itd_us": None,
            "angle": None,
            "azimuth": 0.0 if is_front else 180.0,
            "mirror_azimuth": 180.0 if is_front else 0.0,
            "p_source": p_source,
            "status_line": line,
        }

    itds.append(tau / SAMPLE_RATE * 1e6 - ITD_OFFSET_US)
    itd_us = float(np.median(itds))
    s = float(np.clip(SPEED_OF_SOUND * itd_us * 1e-6 / MIC_SPACING_M, -1.0, 1.0))
    angle = float(np.degrees(np.arcsin(s)))
    az = float(azimuth_from(angle, is_front))
    mirror_az = float(azimuth_from(angle, not is_front))

    line = (f"{'FRONT' if is_front else 'BACK '} {conf_txt}  |  "
            f"ITD {itd_us:+7.1f} us  |  angle {angle:+6.1f} deg  |  "
            f"azimuth {az:+7.1f} deg")

    return {
        "active": True,
        "a": a,
        "b": b,
        "db1": db1,
        "db2": db2,
        "band_db1": band_db1,
        "band_db2": band_db2,
        "r_curve": r_curve,
        "tau": tau,
        "peak": peak,
        "is_front": is_front,
        "conf": conf,
        "itd_us": itd_us,
        "angle": angle,
        "azimuth": az,
        "mirror_azimuth": mirror_az,
        "p_source": p_source,
        "status_line": line,
    }


def live_visual_dashboard():
    """
    Real-time 4-panel visual dashboard using matplotlib:
      1) Top-Left:     Waveforms from both mics (Mic 1 Left & Mic 2 Right)
      2) Bottom-Left:  GCC-PHAT Cross-Correlation on sample lags (_LAGS)
      3) Top-Right:    360° Polar Azimuth Circle (0° Front, +90° Left/Mic 1, -90° Right/Mic 2, 180° Back)
      4) Bottom-Right: 16-Band Frequency Spectrum (Mic 1 vs. Mic 2 dBFS)
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
    except ImportError:
        print("matplotlib is not installed. Run:  pip install matplotlib")
        print("Falling back to terminal live test...")
        live_test_terminal()
        return

    bundle = load_model_bundle()
    if bundle is None:
        return

    reader = get_reader()
    if reader is None:
        return

    model = bundle["model"]
    noise_profile = bundle.get("noise_profile")
    noise_detector = bundle.get("noise_detector")
    cv = bundle.get("cv_balanced_accuracy")
    cv_mode = bundle.get("cv_mode")
    if cv is None:
        cv_text = "held-out accuracy: n/a"
    else:
        cv_text = f"CV balanced accuracy: {cv:.2f} ({MODE_LABELS.get(cv_mode, 'held-out')})"

    print(f"\nLaunching 360° Visual Dashboard using {bundle['model_name']} ({cv_text}).")
    print("Close the plot window or press Ctrl+C in the terminal to return to the menu.\n")

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(14, 8.5), facecolor="#0F172A")
    try:
        fig.canvas.manager.set_window_title("ESP32 Dual-Mic 360° Sound Direction Dashboard")
    except Exception:
        pass

    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.0],
                  hspace=0.34, wspace=0.25)

    ax_wave = fig.add_subplot(gs[0, 0], facecolor="#1E293B")
    ax_corr = fig.add_subplot(gs[1, 0], facecolor="#1E293B")
    ax_polar = fig.add_subplot(gs[0, 1], projection="polar", facecolor="#1E293B")
    ax_spec = fig.add_subplot(gs[1, 1], facecolor="#1E293B")

    # Banner text at the top of the figure
    banner_txt = fig.suptitle(
        "Waiting for audio stream...",
        fontsize=14, fontweight="bold", color="#F8FAFC", y=0.97
    )

    # 1) Waveforms subplot setup
    t_ms = np.arange(WINDOW_SAMPLES) / float(SAMPLE_RATE) * 1000.0
    line_mic1, = ax_wave.plot(t_ms, np.zeros(WINDOW_SAMPLES), color="#38BDF8", lw=1.2,
                              label="Mic 1 (Left)")
    line_mic2, = ax_wave.plot(t_ms, np.zeros(WINDOW_SAMPLES), color="#FB923C", lw=1.2,
                              alpha=0.85, label="Mic 2 (Right)")
    ax_wave.set_xlim(0.0, t_ms[-1])
    ax_wave.set_ylim(-0.25, 0.25)
    ax_wave.set_title("Microphone Waveforms (64 ms window)", fontsize=11, fontweight="bold",
                      color="#E2E8F0")
    ax_wave.set_xlabel("Time (ms)", fontsize=9, color="#CBD5E1")
    ax_wave.set_ylabel("Amplitude (normalized)", fontsize=9, color="#CBD5E1")
    ax_wave.grid(True, color="#334155", alpha=0.5, linestyle="--")
    ax_wave.legend(loc="upper right", fontsize=8, framealpha=0.4)

    # 2) GCC-PHAT Cross-Correlation vs Sample Lag subplot setup
    line_corr, = ax_corr.plot(_LAGS, np.zeros_like(_LAGS), color="#A78BFA", lw=1.6,
                              label="GCC-PHAT r(lag)")
    ax_corr.axhline(ITD_CONF_MIN, color="#FACC15", linestyle="--", lw=1.0, alpha=0.8,
                    label=f"Min coherence ({ITD_CONF_MIN:.2f})")
    ax_corr.axvline(0.0, color="#64748B", linestyle=":", lw=1.0)
    peak_vline = ax_corr.axvline(0.0, color="#34D399", linestyle="-", lw=1.5, alpha=0.0)
    peak_dot, = ax_corr.plot([0.0], [0.0], "o", color="#34D399", markersize=7, alpha=0.0)
    ax_corr.set_xlim(float(_LAGS[0]), float(_LAGS[-1]))
    ax_corr.set_ylim(-0.25, 1.0)
    ax_corr.set_title("Cross-Correlation (GCC-PHAT) vs. Sample Lag", fontsize=11,
                      fontweight="bold", color="#E2E8F0")
    ax_corr.set_xlabel("Lag (samples)   [+ = Mic 1 (Left) leads,  - = Mic 2 (Right) leads]",
                       fontsize=9, color="#CBD5E1")
    ax_corr.set_ylabel("Correlation / Coherence", fontsize=9, color="#CBD5E1")
    ax_corr.grid(True, color="#334155", alpha=0.5, linestyle="--")
    ax_corr.legend(loc="upper right", fontsize=8, framealpha=0.4)

    # 3) 360° Polar Azimuth Circle setup
    # 0° at top (North = FRONT), counter-clockwise positive so +90° is Left (Mic 1) and -90° is Right (Mic 2)
    ax_polar.set_theta_zero_location("N")
    ax_polar.set_theta_direction(1)
    ax_polar.set_ylim(0.0, 1.05)
    ax_polar.set_yticks([0.5, 1.0])
    ax_polar.set_yticklabels(["50%", "100%"], fontsize=7, color="#94A3B8")
    polar_angles_deg = [0, 45, 90, 135, 180, 225, 270, 315]
    polar_labels = [
        "0° FRONT", "+45°", "+90° LEFT (Mic 1)", "+135°",
        "±180° BACK", "-135°", "-90° RIGHT (Mic 2)", "-45°"
    ]
    ax_polar.set_thetagrids(polar_angles_deg, labels=polar_labels, fontsize=8, color="#E2E8F0")
    ax_polar.grid(True, color="#334155", alpha=0.6, linestyle="--")
    ax_polar.set_title("360° Sound Direction (Azimuth & Confidence)", fontsize=11,
                       fontweight="bold", color="#E2E8F0", pad=16)

    # Shade front hemisphere lightly vs back hemisphere
    theta_front = np.linspace(-np.pi / 2, np.pi / 2, 90)
    ax_polar.fill_between(theta_front, 0, 1.05, color="#10B981", alpha=0.07)
    theta_back = np.linspace(np.pi / 2, 3 * np.pi / 2, 90)
    ax_polar.fill_between(theta_back, 0, 1.05, color="#F43F5E", alpha=0.07)

    # Ghost mirror ray (unchosen front/back ambiguity cone), main direction ray, and trail scatter
    mirror_line, = ax_polar.plot([0, 0], [0, 0], linestyle="--", lw=1.4, color="#94A3B8",
                                 alpha=0.0, label="Mirror ITD angle")
    main_line, = ax_polar.plot([0, 0], [0, 0], lw=3.5, color="#10B981", alpha=0.0)
    main_dot, = ax_polar.plot([0], [0], "o", markersize=12, color="#10B981", alpha=0.0)
    trail_scatter = ax_polar.scatter([], [], s=28, c="#38BDF8", alpha=0.35)

    # 4) 16-Band Frequency Spectrum subplot setup
    band_idx_x = np.arange(N_BANDS)
    bar_width = 0.38
    bars_mic1 = ax_spec.bar(band_idx_x - bar_width / 2, np.full(N_BANDS, -90.0),
                            width=bar_width, color="#38BDF8", alpha=0.85, label="Mic 1 (Left)")
    bars_mic2 = ax_spec.bar(band_idx_x + bar_width / 2, np.full(N_BANDS, -90.0),
                            width=bar_width, color="#FB923C", alpha=0.85, label="Mic 2 (Right)")
    ax_spec.set_xticks(band_idx_x[::2])
    ax_spec.set_xticklabels([f"{int(f)}Hz" if f < 1000 else f"{f/1000:.1f}k"
                             for f in _BAND_CENTERS[::2]], fontsize=8, color="#CBD5E1")
    ax_spec.set_ylim(-90.0, -10.0)
    ax_spec.set_title("16-Band Frequency Spectrum (Mic 1 vs. Mic 2)", fontsize=11,
                      fontweight="bold", color="#E2E8F0")
    ax_spec.set_xlabel("Frequency Band Center", fontsize=9, color="#CBD5E1")
    ax_spec.set_ylabel("Band Level (dBFS)", fontsize=9, color="#CBD5E1")
    ax_spec.grid(True, axis="y", color="#334155", alpha=0.5, linestyle="--")
    ax_spec.legend(loc="upper right", fontsize=8, framealpha=0.4)

    plt.ion()
    plt.show(block=False)
    fig.canvas.draw()
    fig.canvas.flush_events()

    reader.clear()

    buf = np.zeros((WINDOW_SAMPLES, 2), dtype=np.float64)
    front_probs = deque(maxlen=6)
    itds = deque(maxlen=5)
    az_trail = deque(maxlen=12)
    conf_trail = deque(maxlen=12)

    last_draw = 0.0
    draw_interval = 1.0 / float(GUI_FPS)
    last_data = time.monotonic()

    try:
        while plt.fignum_exists(fig.number):
            block = reader.read()
            now = time.monotonic()

            if block is None:
                if now - last_data > NO_DATA_TIMEOUT_S:
                    print("\nNo audio data received. Closing dashboard and returning to menu.")
                    break
                fig.canvas.flush_events()
                continue

            last_data = now
            x = block.astype(np.float64) / 32768.0
            k = min(len(x), WINDOW_SAMPLES)
            buf[:-k] = buf[k:]
            buf[-k:] = x[-k:]

            if now - last_draw < draw_interval:
                continue
            last_draw = now

            info = analyze_live_window(buf, model, noise_profile, noise_detector, front_probs, itds)

            # Print status line in terminal simultaneously
            sys.stdout.write("\r" + info["status_line"].ljust(110))
            sys.stdout.flush()

            # Update 1) Waveforms
            a, b = info["a"], info["b"]
            line_mic1.set_ydata(a)
            line_mic2.set_ydata(b)
            peak_amp = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 0.02)
            y_lim = min(1.0, max(0.05, peak_amp * 1.35))
            ax_wave.set_ylim(-y_lim, y_lim)
            ax_wave.set_title(
                f"Waveforms  |  Mic 1: {info['db1']:5.1f} dBFS   Mic 2: {info['db2']:5.1f} dBFS",
                fontsize=10.5, fontweight="bold", color="#E2E8F0"
            )

            # Update 2) GCC-PHAT Cross-Correlation
            r_curve = info["r_curve"]
            line_corr.set_ydata(r_curve)
            c_min = min(-0.2, float(np.min(r_curve)) * 1.1)
            c_max = max(0.4, float(np.max(r_curve)) * 1.15)
            ax_corr.set_ylim(c_min, min(1.05, c_max))

            if info["active"] and info["peak"] >= ITD_CONF_MIN:
                peak_vline.set_xdata([info["tau"], info["tau"]])
                peak_vline.set_alpha(0.85)
                peak_dot.set_data([info["tau"]], [info["peak"]])
                peak_dot.set_alpha(1.0)
                ax_corr.set_title(
                    f"GCC-PHAT Correlation  |  Lag: {info['tau']:+5.2f} samples "
                    f"({info['itd_us']:+6.1f} us)  |  Peak: {info['peak']:.2f}",
                    fontsize=10.5, fontweight="bold", color="#E2E8F0"
                )
            else:
                peak_vline.set_alpha(0.0)
                peak_dot.set_alpha(0.0)
                ax_corr.set_title(
                    f"GCC-PHAT Correlation  |  Peak: {info['peak']:.2f} (below threshold / quiet)",
                    fontsize=10.5, fontweight="bold", color="#94A3B8"
                )

            # Update 3) 360° Polar Radar
            if info["active"] and info["azimuth"] is not None:
                az_rad = np.radians(info["azimuth"])
                mir_rad = np.radians(info["mirror_azimuth"])
                conf_r = max(0.25, info["conf"])
                color = "#10B981" if info["is_front"] else "#F43F5E"

                main_line.set_data([az_rad, az_rad], [0.0, conf_r])
                main_line.set_color(color)
                main_line.set_alpha(0.95)

                main_dot.set_data([az_rad], [conf_r])
                main_dot.set_color(color)
                main_dot.set_alpha(1.0)

                mirror_line.set_data([mir_rad, mir_rad], [0.0, conf_r * 0.75])
                mirror_line.set_alpha(0.45)

                az_trail.append(az_rad)
                conf_trail.append(conf_r)
                trail_scatter.set_offsets(np.column_stack([az_trail, conf_trail]))

                fb_str = "FRONT" if info["is_front"] else "BACK"
                if info["angle"] is not None:
                    banner_txt.set_text(
                        f"{fb_str} ({100.0 * info['conf']:.0f}% conf)   |   "
                        f"Azimuth: {info['azimuth']:+6.1f}°   |   "
                        f"ITD: {info['itd_us']:+6.1f} µs (Lag {info['tau']:+5.2f} samp)"
                    )
                else:
                    banner_txt.set_text(
                        f"{fb_str} ({100.0 * info['conf']:.0f}% conf)   |   "
                        "Angle unclear (weak correlation peak)"
                    )
                banner_txt.set_color(color)
            else:
                main_line.set_alpha(0.0)
                main_dot.set_alpha(0.0)
                mirror_line.set_alpha(0.0)
                banner_txt.set_text("NO SOUND SOURCE DETECTED (Background Noise / Quiet)")
                banner_txt.set_color("#94A3B8")

            # Update 4) 16-Band Spectrum bars
            for bar1, h1 in zip(bars_mic1, info["band_db1"]):
                bar1.set_height(max(-90.0, float(h1)) - (-90.0))
                bar1.set_y(-90.0)
            for bar2, h2 in zip(bars_mic2, info["band_db2"]):
                bar2.set_height(max(-90.0, float(h2)) - (-90.0))
                bar2.set_y(-90.0)

            fig.canvas.draw_idle()
            fig.canvas.flush_events()
    except KeyboardInterrupt:
        print("\nLive visual dashboard stopped.")
    finally:
        plt.ioff()
        plt.close(fig)


def live_test_terminal():
    bundle = load_model_bundle()
    if bundle is None:
        return

    reader = get_reader()
    if reader is None:
        return

    model = bundle["model"]
    noise_profile = bundle.get("noise_profile")
    noise_detector = bundle.get("noise_detector")
    cv = bundle.get("cv_balanced_accuracy")
    cv_mode = bundle.get("cv_mode")
    if cv is None:
        cv_text = "held-out accuracy: not available"
    else:
        cv_text = f"balanced accuracy {cv:.2f} on {MODE_LABELS.get(cv_mode, 'held-out data')}"
    print(f"\nLive test using {bundle['model_name']} ({cv_text}).")
    if noise_profile is not None:
        print(f"Background noise subtraction & gate active "
              f"(Mic1 > {noise_profile['gate_db1']:.1f} dBFS, "
              f"Mic2 > {noise_profile['gate_db2']:.1f} dBFS).")
    print("Azimuth: 0 = front, +90 = Mic 1 side, -90 = Mic 2 side, +/-180 = behind.")
    print("Press Ctrl+C to return to the menu.\n")

    reader.clear()

    buf = np.zeros((WINDOW_SAMPLES, 2), dtype=np.float64)
    front_probs = deque(maxlen=6)
    itds = deque(maxlen=5)
    last_print = 0.0
    last_data = time.monotonic()

    try:
        while True:
            block = reader.read()
            now = time.monotonic()

            if block is None:
                if now - last_data > NO_DATA_TIMEOUT_S:
                    print("\nNo audio data received. Returning to the menu.")
                    return
                continue

            last_data = now
            x = block.astype(np.float64) / 32768.0
            k = min(len(x), WINDOW_SAMPLES)
            buf[:-k] = buf[k:]
            buf[-k:] = x[-k:]

            if now - last_print < 0.25:
                continue
            last_print = now

            info = analyze_live_window(buf, model, noise_profile, noise_detector, front_probs, itds)
            sys.stdout.write("\r" + info["status_line"].ljust(110))
            sys.stdout.flush()
    except KeyboardInterrupt:
        print("\nLive test stopped.")



# MENU
# =======

def main():
    os.makedirs(DATASET_DIR, exist_ok=True)
    migrate_known_noise_files()

    try:
        while True:
            print("\n==== Front/Back Sound Trainer ====")
            print("  1) Record training samples")
            print("  2) Train model from recorded samples")
            print("  3) Live 360° visual dashboard (waves + polar circle + correlation + spectrum)")
            print("  4) Live test (terminal text only)")
            print("  5) Show dataset summary")
            print("  6) Quit")
            choice = input("> ").strip()

            if choice == "1":
                record_flow()
            elif choice == "2":
                train_model()
            elif choice == "3":
                live_visual_dashboard()
            elif choice == "4":
                live_test_terminal()
            elif choice == "5":
                summarize_dataset()
            elif choice == "6":
                break
            else:
                print("Please choose 1-6.")
    except (KeyboardInterrupt, EOFError):
        print("\nExiting.")
    finally:
        close_serial()
        print("Serial connection closed.")


if __name__ == "__main__":
    main()