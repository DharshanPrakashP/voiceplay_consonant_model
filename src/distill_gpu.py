"""Teacher-Student Distillation on RTX 4060:
Uses mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme (real L2-ARCTIC phoneme teacher)
to label real human speech (LibriSpeech dev-clean) + Indian-English (en-IN) + coughs/claps/noise,
and trains ConsonantBiGRU for ~8ms CPU inference on AWS SageMaker Serverless.
"""

from __future__ import annotations

import argparse
import os
import numpy as np
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCTC, AutoProcessor

from denoise import StreamingDenoiser
from features import extract_features
from model_gpu import ConsonantBiGRU

TEACHER_ID = "mrrubino/wav2vec2-large-xlsr-53-l2-arctic-phoneme"

CONSONANT_TOKENS = {
    "b", "d", "f", "h", "j", "k", "l", "m", "n", "p", "s", "t", "v", "w", "z",
    "ð", "ŋ", "ɡ", "ɹ", "ʃ", "ʒ", "θ",
}
VOWEL_TOKENS = {
    "a", "e", "i", "o", "u", "æ", "ɑ", "ɔ", "ɚ", "ɛ", "ɪ", "ʊ", "ʌ",
}


def _build_token_masks(vocab: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    cons_ids = [idx for tok, idx in vocab.items() if tok in CONSONANT_TOKENS]
    vow_ids = [idx for tok, idx in vocab.items() if tok in VOWEL_TOKENS]
    return np.array(cons_ids, dtype=np.int64), np.array(vow_ids, dtype=np.int64)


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


def distill(
    out_state_path: str = "models/consonant_state.pt",
    data_dir: str = "data/librispeech",
    max_utterances: int = 1200,
    epochs: int = 45,
    batch_size: int = 128,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Distilling on device: {device}")

    os.makedirs(data_dir, exist_ok=True)
    ds_libri = torchaudio.datasets.LIBRISPEECH(root=data_dir, url="dev-clean", download=True)
    print(f"LibriSpeech dev-clean loaded: {len(ds_libri)} utterances (using {max_utterances})")

    proc = AutoProcessor.from_pretrained(TEACHER_ID)
    teacher = AutoModelForCTC.from_pretrained(TEACHER_ID).to(device).eval()
    cons_ids, vow_ids = _build_token_masks(proc.tokenizer.get_vocab())
    cons_t = torch.tensor(cons_ids, device=device)
    vow_t = torch.tensor(vow_ids, device=device)

    rng = np.random.default_rng(42)
    xs, ys = [], []
    chunk_len = 3200  # 200 ms -> 18 feature frames (10ms hop)

    # 1. Label real human speech chunks using L2-ARCTIC Wav2Vec2 phoneme teacher
    for i in range(min(max_utterances, len(ds_libri))):
        waveform, sr, *_ = ds_libri[i]
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)
        pcm = waveform.squeeze(0).numpy().astype(np.float32)
        if pcm.size < chunk_len:
            continue

        # Normalize utterance
        pcm = pcm / (np.max(np.abs(pcm)) + 1e-6) * float(rng.uniform(0.15, 0.45))

        with torch.no_grad():
            inp = proc(pcm, sampling_rate=16000, return_tensors="pt").input_values.to(device)
            probs = torch.softmax(teacher(inp).logits[0], dim=-1)  # (T_w2v, V), 20ms per frame
            pc_seq = probs[:, cons_t].sum(dim=-1)[None, None, :]
            pv_seq = probs[:, vow_t].sum(dim=-1)[None, None, :]
            # CTC emits sharp 20ms spikes surrounded by [PAD]; max-pool over +-40ms (5 frames) to cover phone span
            p_cons_w2v = torch.nn.functional.max_pool1d(pc_seq, kernel_size=5, stride=1, padding=2)[0, 0].cpu().numpy()
            p_vow_w2v = torch.nn.functional.max_pool1d(pv_seq, kernel_size=5, stride=1, padding=2)[0, 0].cpu().numpy()

        # Sample up to 8 200ms chunks per utterance (including onset/consonant-rich/vowel-rich chunks)
        n_w2v = p_cons_w2v.size
        max_start = pcm.size - chunk_len
        for _ in range(8):
            s = int(rng.integers(0, max_start + 1))
            seg = pcm[s : s + chunk_len]
            if float(np.sqrt(np.mean(seg * seg))) < 0.012:
                continue

            # Add light room noise & denoise just like live streaming
            noisy = seg + rng.normal(0, float(rng.uniform(0.0005, 0.006)), seg.size).astype(np.float32)
            clean, _, _ = StreamingDenoiser().process(noisy)
            feats = extract_features(clean)  # (18, 26)

            # Align 10ms feature frames (18) to 20ms Wav2Vec2 frames
            t_frames = feats.shape[0]
            lbl = np.zeros((t_frames, 4), dtype=np.float32)
            for f_idx in range(t_frames):
                sample_pos = s + f_idx * 160 + 200
                w_idx = min(n_w2v - 1, max(0, int(round(sample_pos / 320.0))))
                pc = float(p_cons_w2v[w_idx])
                pv = float(p_vow_w2v[w_idx])
                lbl[f_idx, 0] = min(1.0, pc * 1.2)
                lbl[f_idx, 1] = min(1.0, pv * 1.2)
                lbl[f_idx, 2] = max(0.0, 1.0 - min(1.0, pc + pv)) * 0.3
                lbl[f_idx, 3] = min(1.0, pc + pv + 0.35)

            xs.append(feats)
            ys.append(lbl)

    # Free teacher VRAM before student training
    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Add cached Indian-English consonant letters/syllables/sustained + pure vowels
    cache_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "en_in_cache")
    if os.path.exists(cache_dir):
        for fname in os.listdir(cache_dir):
            if not fname.endswith(".npy"):
                continue
            c_pcm = np.load(os.path.join(cache_dir, fname)).astype(np.float32)
            if fname.startswith("vowels_"):
                for _ in range(90):
                    s = int(rng.integers(0, max(1, c_pcm.size - chunk_len)))
                    seg = c_pcm[s : s + chunk_len]
                    if seg.size < chunk_len:
                        seg = np.pad(seg, (0, chunk_len - seg.size))
                    clean, _, _ = StreamingDenoiser().process(seg * float(rng.uniform(0.4, 1.2)))
                    feats = extract_features(clean)
                    xs.append(feats)
                    ys.append(np.tile(np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32), (feats.shape[0], 1)))
            elif fname.startswith(("letters_", "syllables_", "sustained_")):
                for _ in range(25):
                    if fname.startswith("sustained_") and c_pcm.size > chunk_len:
                        s = int(rng.integers(0, c_pcm.size - chunk_len))
                        seg = c_pcm[s : s + chunk_len]
                    elif any(fname.endswith(f"_{x}.npy") for x in ("f", "l", "m", "n", "r", "s", "x")) or fname.startswith("syllables_a"):
                        seg = c_pcm[max(0, c_pcm.size - chunk_len) :]
                    else:
                        seg = c_pcm[:chunk_len]
                    if seg.size < chunk_len:
                        seg = np.pad(seg, (0, chunk_len - seg.size))
                    clean, _, _ = StreamingDenoiser().process(seg * float(rng.uniform(0.5, 1.2)))
                    feats = extract_features(clean)
                    xs.append(feats)
                    lbl = np.zeros((feats.shape[0], 4), dtype=np.float32)
                    lbl[:, 3] = 1.0
                    if fname.startswith("sustained_"):
                        lbl[:, 0] = 1.0
                    else:
                        is_cons = (feats[:, 24] < 0.60) | (feats[:, 21] > 0.35) | (feats[:, 22] > 0.60)
                        if not np.any(is_cons):
                            score = (1.0 - feats[:, 24]) + feats[:, 21] + feats[:, 22]
                            is_cons[np.argsort(score)[-4:]] = True
                        lbl[is_cons, 0] = 1.0
                        lbl[~is_cons, 1] = 1.0
                    ys.append(lbl)

    # 3. Add coughs, claps, fan noise, silence
    for _ in range(2500):
        clean = _synth_non_speech(rng)
        feats = extract_features(clean)
        xs.append(feats)
        ys.append(np.tile(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), (feats.shape[0], 1)))

    x_np = np.stack(xs)
    y_np = np.stack(ys)
    print(f"Distilled dataset shape: X={x_np.shape}, Y={y_np.shape}")

    ds = TensorDataset(torch.from_numpy(x_np), torch.from_numpy(y_np))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"))

    student = ConsonantBiGRU().to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(1, epochs + 1):
        student.train()
        total_loss = 0.0
        for xb, yb in dl:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            loss = loss_fn(student(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
        sched.step()
        if epoch % 5 == 0 or epoch == epochs:
            print(f"Epoch {epoch}/{epochs} - loss: {total_loss / len(dl):.4f}")

    student.eval().cpu()
    os.makedirs(os.path.dirname(out_state_path) or ".", exist_ok=True)
    torch.save(student.state_dict(), out_state_path)
    print(f"Saved distilled ConsonantBiGRU to {out_state_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="models/consonant_state.pt")
    parser.add_argument("--max-utterances", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()
    distill(out_state_path=args.out, max_utterances=args.max_utterances, epochs=args.epochs)
