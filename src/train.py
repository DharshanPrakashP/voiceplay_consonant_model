"""Train TalkSplash consonant detector on Indian-English (en-IN) speech + acoustic priors."""

from __future__ import annotations

import argparse
import io
import os
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from denoise import StreamingDenoiser
from features import extract_features


CONSONANT_LETTERS = [
    "B", "C", "D", "F", "G", "H", "J", "K", "L", "M",
    "N", "P", "Q", "R", "S", "T", "V", "W", "X", "Y", "Z",
]

CONSONANT_SYLLABLES = [
    "ba", "ca", "da", "fa", "ga", "ha", "ja", "ka", "la", "ma",
    "na", "pa", "ra", "sa", "ta", "va", "za", "sha", "tha", "cha",
]

SUSTAINED_CONSONANTS = [
    "sss", "fff", "mmm", "nnn", "zzz", "vvv", "shh",
]

PURE_VOWELS = [
    "ah", "ae", "eh", "ee", "oo", "oh", "eee", "iii", "ooo", "uuu", "ooh",
]


def _load_or_fetch_en_in_clips(cache_dir: str) -> dict[str, list[tuple[str, np.ndarray]]]:
    """Generate and cache 16kHz Indian-English (en-IN) audio clips via gTTS."""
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
                # Normalize peak to ~0.25
                peak = float(np.max(np.abs(y_trim)) + 1e-6)
                pcm = (y_trim / peak * 0.25).astype(np.float32)
                np.save(npy_path, pcm)
            loaded[group].append((text, pcm))
    return loaded


def _synth_consonant_chunk(rng: np.random.Generator, sr: int = 16000, dur_s: float = 0.2) -> np.ndarray:
    """Synthesize consonant acoustics including Indian-English unaspirated/retroflex stops & fricatives."""
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr
    kind = rng.choice(["fricative", "plosive", "nasal", "voiced_fricative"])

    if kind == "fricative":
        white = rng.normal(0, 1, n).astype(np.float32)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        cutoff = rng.uniform(2000, 4800)
        hp = np.clip((freqs - cutoff) / 800.0, 0.05, 1.0)
        sig = np.fft.irfft(spec * hp, n=n).astype(np.float32)
        sig *= rng.uniform(0.04, 0.22) / (np.std(sig) + 1e-6)
    elif kind == "plosive":
        sig = np.zeros(n, dtype=np.float32)
        onset = int(rng.uniform(0.1, 0.6) * n)
        # Include short-VOT unaspirated Indian-English stops (10-35ms)
        burst_len = int(rng.uniform(0.010, 0.040) * sr)
        end = min(n, onset + burst_len)
        env = np.exp(-np.linspace(0, 4.5, end - onset, dtype=np.float32))
        burst = rng.normal(0, 1, end - onset).astype(np.float32) * env
        sig[onset:end] = burst * rng.uniform(0.06, 0.32)
    elif kind == "nasal":
        f0 = rng.uniform(110, 270)
        sig = (
            0.7 * np.sin(2 * np.pi * f0 * t)
            + 0.25 * np.sin(2 * np.pi * 2 * f0 * t)
            + 0.08 * rng.normal(0, 0.2, n)
        ).astype(np.float32)
        mod = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(6, 14) * t)
        sig *= mod * rng.uniform(0.04, 0.18)
    else:
        f0 = rng.uniform(120, 260)
        voiced = 0.4 * np.sin(2 * np.pi * f0 * t)
        noise = rng.normal(0, 1, n).astype(np.float32)
        spec = np.fft.rfft(noise)
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        hp = np.clip((freqs - 2400.0) / 800.0, 0.05, 1.0)
        fric = np.fft.irfft(spec * hp, n=n).astype(np.float32)
        fric *= 0.12 / (np.std(fric) + 1e-6)
        sig = (voiced * 0.08 + fric).astype(np.float32)

    sig += rng.normal(0, rng.uniform(0.001, 0.01), n).astype(np.float32)
    return sig.astype(np.float32)


def _synth_non_consonant_chunk(
    rng: np.random.Generator, sr: int = 16000, dur_s: float = 0.2
) -> tuple[np.ndarray, float]:
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr
    kind = rng.choice(["vowel", "vowel", "silence", "fan_noise", "clap", "cough"])

    if kind == "cough":
        # Cough: heavy low-freq chest thump (80-400Hz) + broadband turbulent burst (100-200ms)
        white = rng.normal(0, 1, n).astype(np.float32)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        chest_shape = 1.0 / (1.0 + (freqs / 450.0) ** 1.2) + 0.35
        cough = np.fft.irfft(spec * chest_shape, n=n).astype(np.float32)
        env = np.exp(-np.linspace(0, 2.5, n, dtype=np.float32))
        sig = (cough * env * rng.uniform(0.25, 0.7) / (np.std(cough) + 1e-6)).astype(np.float32)
        clean, _, _ = StreamingDenoiser().process(sig)
        return clean, 0.0

    if kind == "clap":
        # Percussive hand clap / desk knock: ultra-sharp broadband impulse (<15ms decay)
        sig = np.zeros(n, dtype=np.float32)
        onset = int(rng.uniform(0.15, 0.7) * n)
        decay_len = min(n - onset, int(rng.uniform(0.008, 0.025) * sr))
        env = np.exp(-np.linspace(0, 7.0, decay_len, dtype=np.float32))
        sig[onset : onset + decay_len] = rng.normal(0, 1, decay_len).astype(np.float32) * env * rng.uniform(0.3, 0.85)
        sig += rng.normal(0, 0.002, n).astype(np.float32)
        clean, _, _ = StreamingDenoiser().process(sig)
        return clean, 0.0

    if kind == "vowel":
        f0 = rng.uniform(100, 300)
        n_harm = int(rng.integers(2, 8))
        sig = np.zeros(n, dtype=np.float32)
        for k in range(1, n_harm + 1):
            sig += (1.0 / (k * 1.3)) * np.sin(2 * np.pi * k * f0 * t)
        sig *= rng.uniform(0.05, 0.25) / (np.std(sig) + 1e-6)
        sig += rng.normal(0, 0.002, n).astype(np.float32)
        return sig.astype(np.float32), 1.0

    if kind == "fan_noise":
        white = rng.normal(0, 1, n).astype(np.float32)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, 1.0 / sr) + 10.0
        lp = 1.0 / np.sqrt(freqs / 100.0)
        sig = np.fft.irfft(spec * lp, n=n).astype(np.float32)
        sig *= rng.uniform(0.005, 0.03) / (np.std(sig) + 1e-6)
        hum = rng.uniform(0.005, 0.02) * np.sin(2 * np.pi * rng.choice([50.0, 60.0, 100.0, 120.0]) * t)
        sig = (sig + hum).astype(np.float32)
        clean, _, _ = StreamingDenoiser().process(sig)
        return clean, 0.0

    sig = rng.normal(0, rng.uniform(0.0005, 0.006), n).astype(np.float32)
    clean, _, _ = StreamingDenoiser().process(sig)
    return clean, 0.0


def _augment_chunk(pcm: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    gain = rng.uniform(0.4, 1.3)
    noise_level = rng.uniform(0.0005, 0.012)
    out = pcm * gain + rng.normal(0, noise_level, pcm.size).astype(np.float32)
    denoiser = StreamingDenoiser()
    clean, _, _ = denoiser.process(out)
    return clean


def build_dataset(cache_dir: str, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    chunk_len = 3200  # 200ms at 16kHz

    clips = _load_or_fetch_en_in_clips(cache_dir)

    # 1. Real Indian-English consonant letters & CV syllables
    # Label ONLY acoustically consonant-like frames so trailing vowel frames are NOT mislabeled!
    for group, reps in [("letters", 22), ("syllables", 22), ("sustained", 35)]:
        for text, pcm in clips[group]:
            for _ in range(reps):
                if group == "sustained" and pcm.size > chunk_len:
                    start = int(rng.integers(0, pcm.size - chunk_len))
                    seg = pcm[start : start + chunk_len]
                else:
                    if group == "letters" and text in {"F", "L", "M", "N", "R", "S", "X"} and pcm.size > chunk_len:
                        start = max(0, pcm.size - chunk_len)
                        seg = pcm[start : start + chunk_len]
                    else:
                        seg = pcm[:chunk_len]
                if seg.size < chunk_len:
                    seg = np.pad(seg, (0, chunk_len - seg.size))
                aug = _augment_chunk(seg, rng)
                feats = extract_features(aug)
                xs.append(feats)
                if group == "sustained":
                    ys.append(np.tile(np.array([1.0, 1.0], dtype=np.float32), (feats.shape[0], 1)))
                else:
                    lbl = np.zeros((feats.shape[0], 2), dtype=np.float32)
                    lbl[:, 1] = 1.0
                    is_cons_frame = (feats[:, 24] < 0.62) | (feats[:, 21] > 0.35) | (feats[:, 22] > 0.60)
                    if not np.any(is_cons_frame):
                        score = (1.0 - feats[:, 24]) + feats[:, 21] + feats[:, 22]
                        is_cons_frame[np.argsort(score)[-4:]] = True
                    lbl[is_cons_frame, 0] = 1.0
                    ys.append(lbl)

    # 2. Real Indian-English pure vowels (voice=1, consonant=0)
    for _, pcm in clips["vowels"]:
        for _ in range(200):
            if pcm.size > chunk_len + 1600:
                start = int(rng.integers(1200, pcm.size - chunk_len))
                seg = pcm[start : start + chunk_len]
            elif pcm.size > chunk_len:
                start = int(rng.integers(0, pcm.size - chunk_len))
                seg = pcm[start : start + chunk_len]
            else:
                seg = np.pad(pcm, (0, chunk_len - pcm.size))
            aug = _augment_chunk(seg, rng)
            feats = extract_features(aug)
            xs.append(feats)
            ys.append(np.tile(np.array([0.0, 1.0], dtype=np.float32), (feats.shape[0], 1)))

    # 3. Synthetic Indian-English priors + background noise/silence
    for i in range(1600):
        if i % 2 == 0:
            pcm = _synth_consonant_chunk(rng)
            target = [1.0, 1.0]
        else:
            pcm, is_voice = _synth_non_consonant_chunk(rng)
            target = [0.0, is_voice]
        feats = extract_features(pcm)
        xs.append(feats)
        ys.append(np.tile(np.array(target, dtype=np.float32), (feats.shape[0], 1)))

    return np.stack(xs), np.stack(ys)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _export_conv_mlp_onnx(
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    out_path: str,
) -> None:
    w1_conv = w1.reshape(3, 26, 48).transpose(2, 1, 0).astype(np.float32)
    w2_conv = w2.T[:, :, None].astype(np.float32)

    initializers = [
        numpy_helper.from_array(w1_conv, name="w1"),
        numpy_helper.from_array(b1.astype(np.float32), name="b1"),
        numpy_helper.from_array(w2_conv, name="w2"),
        numpy_helper.from_array(b2.astype(np.float32), name="b2"),
    ]
    nodes = [
        helper.make_node("Transpose", inputs=["features"], outputs=["x_nct"], perm=[0, 2, 1]),
        helper.make_node("Conv", inputs=["x_nct", "w1", "b1"], outputs=["h1"], kernel_shape=[3], pads=[1, 1]),
        helper.make_node("Relu", inputs=["h1"], outputs=["h1_act"]),
        helper.make_node("Conv", inputs=["h1_act", "w2", "b2"], outputs=["logits_nct"], kernel_shape=[1]),
        helper.make_node("Transpose", inputs=["logits_nct"], outputs=["logits"], perm=[0, 2, 1]),
    ]
    graph = helper.make_graph(
        nodes=nodes,
        name="TalkSplashConsonantNet",
        inputs=[helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", "time", 26])],
        outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", "time", 2])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, out_path)


def train_and_export(out_path: str, weights_path: str, cache_dir: str, epochs: int = 75) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    x_seq, y_seq = build_dataset(cache_dir)
    print(f"Dataset built: {x_seq.shape[0]} sequences ({x_seq.shape[1]} frames each)")

    n_seq, t_len, f_dim = x_seq.shape
    padded = np.pad(x_seq, ((0, 0), (1, 1), (0, 0)), mode="constant")
    x_ctx = np.concatenate(
        [padded[:, 0:t_len, :], padded[:, 1 : t_len + 1, :], padded[:, 2 : t_len + 2, :]],
        axis=2,
    ).reshape(-1, f_dim * 3)
    y_flat = y_seq.reshape(-1, 2)

    rng = np.random.default_rng(42)
    hidden = 48
    w1 = rng.normal(0, np.sqrt(2.0 / (f_dim * 3)), (f_dim * 3, hidden)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = rng.normal(0, np.sqrt(2.0 / hidden), (hidden, 2)).astype(np.float32)
    b2 = np.zeros(2, dtype=np.float32)

    params = [w1, b1, w2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    lr = 2.5e-3
    batch_size = 512
    step = 0

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(x_ctx.shape[0])
        total_loss = 0.0
        batches = 0
        for i in range(0, x_ctx.shape[0], batch_size):
            idx = perm[i : i + batch_size]
            xb = x_ctx[idx]
            yb = y_flat[idx]

            z1 = xb @ w1 + b1
            a1 = np.maximum(z1, 0.0)
            logits = a1 @ w2 + b2
            probs = _sigmoid(logits)

            eps = 1e-6
            loss = -np.mean(yb * np.log(probs + eps) + (1.0 - yb) * np.log(1.0 - probs + eps))
            total_loss += float(loss)
            batches += 1

            dlogits = (probs - yb) / xb.shape[0]
            gw2 = a1.T @ dlogits + 1e-4 * w2
            gb2 = np.sum(dlogits, axis=0)
            da1 = dlogits @ w2.T
            dz1 = da1 * (z1 > 0.0)
            gw1 = xb.T @ dz1 + 1e-4 * w1
            gb1 = np.sum(dz1, axis=0)

            step += 1
            for k, (p, g) in enumerate(zip(params, [gw1, gb1, gw2, gb2])):
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * (g * g)
                m_hat = m[k] / (1.0 - 0.9**step)
                v_hat = v[k] / (1.0 - 0.999**step)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        if epoch % 15 == 0 or epoch == epochs:
            print(f"Epoch {epoch}/{epochs} - bce_loss: {total_loss / batches:.4f}")

    _export_conv_mlp_onnx(w1, b1, w2, b2, out_path)
    np.savez(weights_path, w1=w1, b1=b1, w2=w2, b2=b2)
    print(f"Exported ONNX to {out_path} and NumPy weights to {weights_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--out", default="models/consonant_model.onnx")
    parser.add_argument("--weights", default="models/consonant_weights.npz")
    parser.add_argument("--cache-dir", default="data/en_in_cache")
    parser.add_argument("--epochs", type=int, default=75)
    args = parser.parse_args()
    train_and_export(args.out, args.weights, args.cache_dir, epochs=args.epochs)
