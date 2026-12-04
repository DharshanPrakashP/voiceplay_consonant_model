"""Streaming spectral noise suppression for 16 kHz mono float32 PCM."""

from __future__ import annotations

import numpy as np


class StreamingDenoiser:
    """Adaptive Wiener-style spectral subtraction with per-session noise floor."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 160,
        noise_alpha: float = 0.92,
        over_subtraction: float = 1.6,
        spectral_floor: float = 0.08,
    ) -> None:
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.noise_alpha = noise_alpha
        self.over_subtraction = over_subtraction
        self.spectral_floor = spectral_floor
        self.window = np.hanning(n_fft).astype(np.float32)
        self.noise_psd: np.ndarray | None = None
        self.noise_rms: float = 0.008

    def process(self, pcm: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Suppress steady background noise and return (clean_pcm, raw_rms, clean_rms)."""
        audio = np.asarray(pcm, dtype=np.float32)
        if audio.size == 0:
            return audio, 0.0, 0.0

        raw_rms = float(np.sqrt(np.mean(audio * audio) + 1e-12))

        if audio.size < self.n_fft:
            pad = np.zeros(self.n_fft - audio.size, dtype=np.float32)
            padded = np.concatenate([audio, pad])
            frames = padded[None, :]
        else:
            n_frames = 1 + (audio.size - self.n_fft) // self.hop_length
            idx = (
                np.arange(self.n_fft)[None, :]
                + np.arange(n_frames)[:, None] * self.hop_length
            )
            frames = audio[idx]

        windowed = frames * self.window[None, :]
        spec = np.fft.rfft(windowed, n=self.n_fft, axis=1)
        mag = np.abs(spec)
        power = mag * mag

        # Initialize or adaptively update noise PSD from lowest-energy percentile
        frame_energy = np.mean(power, axis=1)
        quiet_mask = frame_energy <= np.percentile(frame_energy, 25)
        quiet_psd = np.mean(power[quiet_mask], axis=0) if np.any(quiet_mask) else power[0]

        if self.noise_psd is None:
            self.noise_psd = quiet_psd.astype(np.float32)
        else:
            # Update faster when energy drops, slower when speech is present
            self.noise_psd = (
                self.noise_alpha * self.noise_psd
                + (1.0 - self.noise_alpha) * np.minimum(quiet_psd, self.noise_psd * 1.5)
            ).astype(np.float32)

        # Wiener-like soft gain preserves transient bursts & high-freq fricatives
        gain = np.maximum(
            1.0 - self.over_subtraction * (self.noise_psd[None, :] / (power + 1e-10)),
            self.spectral_floor,
        )
        clean_spec = spec * gain
        clean_frames = np.fft.irfft(clean_spec, n=self.n_fft, axis=1).astype(np.float32)

        # Overlap-add reconstruction
        out_len = max(audio.size, self.n_fft + (frames.shape[0] - 1) * self.hop_length)
        out = np.zeros(out_len, dtype=np.float32)
        norm = np.zeros(out_len, dtype=np.float32)
        win_sq = self.window * self.window

        for i in range(frames.shape[0]):
            start = i * self.hop_length
            out[start : start + self.n_fft] += clean_frames[i] * self.window
            norm[start : start + self.n_fft] += win_sq

        valid = norm > 1e-6
        out[valid] /= norm[valid]
        clean_pcm = out[: audio.size]
        clean_rms = float(np.sqrt(np.mean(clean_pcm * clean_pcm) + 1e-12))

        # Track adaptive noise floor RMS ONLY during quieter/background frames (never inflate during speech)
        if clean_rms < max(0.015, self.noise_rms * 1.6):
            self.noise_rms = 0.88 * self.noise_rms + 0.12 * clean_rms

        return clean_pcm, raw_rms, clean_rms
