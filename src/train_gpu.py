"""GPU-accelerated training on RTX 4060 for Indian-English consonant/vowel/cough/clap separation."""

from __future__ import annotations

import argparse
import io
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from denoise import StreamingDenoiser
from features import extract_features
from model_gpu import ConsonantBiGRU


CONSONANT_LETTERS = [
    "B", "C", "D", "F", "G", "H", "J", "K", "L", "M",
    "N", "P", "Q", "R", "S", "T", "V", "W", "X", "Y", "Z",
]

CONSONANT_SYLLABLES = [
    "ba", "ca", "da", "fa", "ga", "ha", "ja", "ka", "la", "ma",
    "na", "pa", "ra", "sa", "ta", "va", "za", "sha", "tha", "cha",
    "ab", "ad", "af", "ag", "ak", "al", "am", "an", "ap", "as", "at",
]

SUSTAINED_CONSONANTS = [
    "sss", "fff", "mmm", "nnn", "zzz", "vvv", "shh",
]

PURE_VOWELS = [
    "ah", "ae", "eh", "ee", "oo", "oh", "uh", "ay", "ey", "oy", "eee", "iii", "ooo", "uuu", "ooh",
]


def _load_or_fetch_clips(cache_dir: str) -> dict[str, list[tuple[str, np.ndarray]]]:
    os.makedirs(cache_dir, exist_ok=True)
    from gtts import gTTS
    import librosa

    groups = {
        "letters": CONSONANT_LETTERS,
        "syllables": CONSONANT_SYLLABLES,
        "sustained": SUSTAINED_CONSONANTS,
        "vowels": PURE_VOWELS,
    }
    loaded: dict[str, list[tuple[str, np.ndarray]]] = {k: [] for k in groups}
    for group, items in groups.items():
        for text in items:
            npy_path = os.path.join(cache_dir, f"{group}_{text.lower()}.npy")
            if os.path.exists(npy_path):
                pcm = np.load(npy_path).astype(np.float32)
            else:
                buf = io.BytesIO()
                gTTS(text=text, lang="en", tld="co.in").write_to_fp(buf)
                buf.seek(0)
                y, _ = librosa.load(buf, sr=16000)
                y_trim, _ = librosa.effects.trim(y, top_db=28)
                if y_trim.size < 1600:
                    y_trim = y
                peak = float(np.max(np.abs(y_trim)) + 1e-6)
                pcm = (y_trim / peak * 0.25).astype(np.float32)
                np.save(npy_path, pcm)
            loaded[group].append((text, pcm))
    return loaded


def _add_reverb_and_noise(pcm: np.ndarray, rng: np.random.Generator, add_silence_lead: bool = False) -> np.ndarray:
    sig = pcm.copy()
    if add_silence_lead and sig.size > 800:
        lead = int(rng.integers(300, 1200))
        sig = np.concatenate([np.zeros(lead, dtype=np.float32), sig])[: pcm.size]

    # Simple room reverb tail
    if rng.random() < 0.55:
        delay = int(rng.integers(120, 480))
        decay = float(rng.uniform(0.12, 0.35))
        if sig.size > delay:
            rev = np.zeros_like(sig)
            rev[delay:] = sig[:-delay] * decay
            sig = sig + rev

    gain = float(rng.uniform(0.35, 1.35))
    noise = rng.normal(0, float(rng.uniform(0.0005, 0.01)), sig.size).astype(np.float32)
    clean, _, _ = StreamingDenoiser().process(sig * gain + noise)
    return clean


def _synth_non_speech(rng: np.random.Generator, sr: int = 16000, dur_s: float = 0.2) -> np.ndarray:
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr
    kind = rng.choice(["cough", "cough", "clap", "fan_noise", "silence"])

    if kind == "cough":
        white = rng.normal(0, 1, n).astype(np.float32)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        chest = 1.0 / (1.0 + (freqs / rng.uniform(320, 600)) ** 1.2) + rng.uniform(0.2, 0.5)
        cough = np.fft.irfft(spec * chest, n=n).astype(np.float32)
        env = np.exp(-np.linspace(0, rng.uniform(1.8, 3.5), n, dtype=np.float32))
        sig = (cough * env * rng.uniform(0.18, 0.75) / (np.std(cough) + 1e-6)).astype(np.float32)
    elif kind == "clap":
        sig = np.zeros(n, dtype=np.float32)
        onset = int(rng.uniform(0.1, 0.7) * n)
        decay_len = min(n - onset, int(rng.uniform(0.008, 0.025) * sr))
        env = np.exp(-np.linspace(0, 7.0, decay_len, dtype=np.float32))
        sig[onset : onset + decay_len] = rng.normal(0, 1, decay_len).astype(np.float32) * env * rng.uniform(0.25, 0.85)
    elif kind == "fan_noise":
        white = rng.normal(0, 1, n).astype(np.float32)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, 1.0 / sr) + 10.0
        lp = 1.0 / np.sqrt(freqs / 100.0)
        sig = np.fft.irfft(spec * lp, n=n).astype(np.float32)
        sig *= rng.uniform(0.005, 0.035) / (np.std(sig) + 1e-6)
        sig += rng.uniform(0.004, 0.02) * np.sin(2 * np.pi * rng.choice([50.0, 60.0, 120.0]) * t)
    else:
        sig = rng.normal(0, rng.uniform(0.0005, 0.007), n).astype(np.float32)

    clean, _, _ = StreamingDenoiser().process(sig.astype(np.float32))
    return clean


def build_gpu_dataset(cache_dir: str, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    chunk_len = 3200  # 200ms

    clips = _load_or_fetch_clips(cache_dir)

    # 1. Consonants (letters, syllables, sustained): [consonant, vowel, noise, voice]
    for group, reps in [("letters", 45), ("syllables", 40), ("sustained", 60)]:
        for text, pcm in clips[group]:
            for _ in range(reps):
                if group == "sustained" and pcm.size > chunk_len:
                    start = int(rng.integers(0, pcm.size - chunk_len))
                    seg = pcm[start : start + chunk_len]
                elif (group == "letters" and text in {"F", "L", "M", "N", "R", "S", "X"}) or (
                    group == "syllables" and text.startswith("a")
                ):
                    seg = pcm[max(0, pcm.size - chunk_len) :]
                else:
                    seg = pcm[:chunk_len]
                if seg.size < chunk_len:
                    seg = np.pad(seg, (0, chunk_len - seg.size))

                aug = _add_reverb_and_noise(seg, rng, add_silence_lead=(rng.random() < 0.25))
                feats = extract_features(aug)
                xs.append(feats)

                lbl = np.zeros((feats.shape[0], 4), dtype=np.float32)
                lbl[:, 3] = 1.0  # voice
                if group == "sustained":
                    lbl[:, 0] = 1.0
                else:
                    is_cons = (feats[:, 24] < 0.60) | (feats[:, 21] > 0.35) | (feats[:, 22] > 0.60)
                    if not np.any(is_cons):
                        score = (1.0 - feats[:, 24]) + feats[:, 21] + feats[:, 22]
                        is_cons[np.argsort(score)[-4:]] = True
                    lbl[is_cons, 0] = 1.0
                    lbl[~is_cons, 1] = 1.0
                ys.append(lbl)

    # 2. Pure vowels (including silence->vowel onsets + reverb): [0, 1, 0, 1]
    for _, pcm in clips["vowels"]:
        for i in range(180):
            if pcm.size > chunk_len:
                start = int(rng.integers(0, pcm.size - chunk_len))
                seg = pcm[start : start + chunk_len]
            else:
                seg = np.pad(pcm, (0, chunk_len - pcm.size))
            # 35% include silence->vowel attack so model learns vowel onsets are NOT consonants!
            aug = _add_reverb_and_noise(seg, rng, add_silence_lead=(i % 3 == 0))
            feats = extract_features(aug)
            xs.append(feats)
            ys.append(np.tile(np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32), (feats.shape[0], 1)))

    # 3. Synthetic vowels with reverb/jitter
    for _ in range(1200):
        t = np.arange(chunk_len, dtype=np.float32) / 16000.0
        f0 = rng.uniform(95, 310)
        sig = np.zeros(chunk_len, dtype=np.float32)
        for k in range(1, int(rng.integers(3, 9))):
            sig += (1.0 / (k * 1.25)) * np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 0.5))
        sig *= rng.uniform(0.05, 0.25) / (np.std(sig) + 1e-6)
        aug = _add_reverb_and_noise(sig.astype(np.float32), rng, add_silence_lead=(rng.random() < 0.3))
        feats = extract_features(aug)
        xs.append(feats)
        ys.append(np.tile(np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32), (feats.shape[0], 1)))

    # 4. Non-speech: coughs, claps, fan noise, silence: [0, 0, 1, 0]
    for _ in range(3000):
        sig = _synth_non_speech(rng)
        feats = extract_features(sig)
        xs.append(feats)
        ys.append(np.tile(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), (feats.shape[0], 1)))

    return np.stack(xs), np.stack(ys)


def train_gpu(out_ts_path: str, cache_dir: str, epochs: int = 35, batch_size: int = 128) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training ConsonantBiGRU on device: {device}")

    x_np, y_np = build_gpu_dataset(cache_dir)
    print(f"Dataset shape: X={x_np.shape}, Y={y_np.shape}")

    ds = TensorDataset(torch.from_numpy(x_np), torch.from_numpy(y_np))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"))

    model = ConsonantBiGRU().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
        sched.step()
        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch}/{epochs} - loss: {total_loss / len(dl):.4f}")

    model.eval().cpu()
    os.makedirs(os.path.dirname(out_ts_path) or ".", exist_ok=True)
    torch.save(model.state_dict(), out_ts_path)
    print(f"Saved model state_dict to {out_ts_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="models/consonant_state.pt")
    parser.add_argument("--cache-dir", default="data/en_in_cache")
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()
    train_gpu(args.out, args.cache_dir, epochs=args.epochs)
