"""Lightweight 26-dim acoustic feature extraction for consonant vs. vowel detection."""

from __future__ import annotations

import numpy as np


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 20,
    f_min: float = 60.0,
    f_max: float = 7800.0,
) -> np.ndarray:
    """Create a triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    mel_points = np.linspace(_hz_to_mel(np.array(f_min)), _hz_to_mel(np.array(f_max)), n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    n_freqs = n_fft // 2 + 1
    fbank = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            for k in range(left, min(center, n_freqs)):
                fbank[m - 1, k] = (k - left) / float(center - left)
        if right > center:
            for k in range(center, min(right, n_freqs)):
                fbank[m - 1, k] = (right - k) / float(right - center)
    return fbank


_MEL_FBANK = build_mel_filterbank()
_WINDOW = np.hanning(400).astype(np.float32)
_FREQS = np.fft.rfftfreq(512, d=1.0 / 16000.0).astype(np.float32)


def compute_periodicity(frames: np.ndarray) -> np.ndarray:
    """
    Normalized autocorrelation peak in pitch range 75-400 Hz (lags 40..213 at 16kHz).
    High (~0.65-0.95) for vowels, low (<0.45) for unvoiced consonants & bursts.
    """
    n_frames, win_len = frames.shape
    centered = frames - np.mean(frames, axis=1, keepdims=True)
    energy = np.sum(centered * centered, axis=1) + 1e-8

    # Fast FFT autocorrelation
    fft_len = 1024
    spec = np.fft.rfft(centered, n=fft_len, axis=1)
    acf = np.fft.irfft(spec * np.conj(spec), n=fft_len, axis=1)[:, :win_len]
    # Lags 40..213 correspond to 400Hz..75Hz
    pitch_acf = acf[:, 40:214] / energy[:, None]
    peak = np.max(pitch_acf, axis=1, keepdims=True)
    return np.clip(peak, 0.0, 1.0).astype(np.float32)


def extract_features(pcm: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """
    Extract (T, 26) per-frame features (25ms window, 10ms hop):
      [0:20]  20 log-Mel filterbank energies
      [20]    Zero-crossing rate
      [21]    High-to-low frequency energy ratio (2.8-7.8 kHz vs 80-1 kHz)
      [22]    Spectral flux (plosive bursts & consonant transitions)
      [23]    Normalized log frame energy
      [24]    Pitch periodicity (high for vowels, low for unvoiced consonants)
      [25]    Mid-band vowel-formant ratio (600-2200 Hz vs total energy)
    """
    audio = np.asarray(pcm, dtype=np.float32)
    win_len = 400
    hop_len = 160

    if audio.size < win_len:
        audio = np.pad(audio, (0, win_len - audio.size))

    n_frames = 1 + (audio.size - win_len) // hop_len
    idx = np.arange(win_len)[None, :] + np.arange(n_frames)[:, None] * hop_len
    frames = audio[idx]

    windowed = frames * _WINDOW[None, :]
    spec = np.abs(np.fft.rfft(windowed, n=512, axis=1)).astype(np.float32)
    power = spec * spec

    mel = np.log1p(np.matmul(power, _MEL_FBANK.T) * 100.0)

    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1, keepdims=True).astype(np.float32)

    low_mask = (_FREQS >= 80.0) & (_FREQS <= 1000.0)
    mid_mask = (_FREQS >= 600.0) & (_FREQS <= 2200.0)
    high_mask = (_FREQS >= 2800.0) & (_FREQS <= 7800.0)
    total_e = np.sum(power, axis=1, keepdims=True) + 1e-7
    low_e = np.sum(power[:, low_mask], axis=1, keepdims=True) + 1e-7
    mid_e = np.sum(power[:, mid_mask], axis=1, keepdims=True) + 1e-7
    high_e = np.sum(power[:, high_mask], axis=1, keepdims=True) + 1e-7

    hf_ratio = np.log1p(high_e / low_e).astype(np.float32)
    mid_ratio = (mid_e / total_e).astype(np.float32)

    norm_spec = spec / (np.sum(spec, axis=1, keepdims=True) + 1e-6)
    diff = np.diff(norm_spec, axis=0, prepend=norm_spec[:1])
    flux = np.sqrt(np.sum(np.maximum(diff, 0.0) ** 2, axis=1, keepdims=True)).astype(np.float32)

    energy = np.log1p(np.mean(frames * frames, axis=1, keepdims=True) * 1000.0).astype(np.float32)
    periodicity = compute_periodicity(frames)

    feats = np.concatenate([mel, zcr, hf_ratio, flux * 10.0, energy, periodicity, mid_ratio], axis=1)
    return feats.astype(np.float32)
