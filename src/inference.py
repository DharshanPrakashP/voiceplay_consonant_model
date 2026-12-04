"""Inference engine & SageMaker handler using quantized L2-ARCTIC Wav2Vec2 phoneme model."""

from __future__ import annotations

import base64
import json
import math
import os
import time
import numpy as np
import torch

from denoise import StreamingDenoiser

CONSONANT_TOKENS = {
    "b", "d", "f", "h", "j", "k", "l", "m", "n", "p", "s", "t", "v", "w", "z",
    "ð", "ŋ", "ɡ", "ɹ", "ʃ", "ʒ", "θ",
}
VOWEL_TOKENS = {
    "a", "e", "i", "o", "u", "æ", "ɑ", "ɔ", "ɚ", "ɛ", "ɪ", "ʊ", "ʌ",
}


class ConsonantDetector:
    """L2-ARCTIC Wav2Vec2 phoneme CTC detector with spectral denoising."""

    def __init__(self, model_dir: str | None = None) -> None:
        base_dir = model_dir or os.path.join(os.path.dirname(__file__), "..", "models")
        pt_path = os.getenv("W2V_PHONEME_PATH", os.path.join(base_dir, "w2v_phoneme_qint8.pt"))
        vocab_path = os.getenv("W2V_VOCAB_PATH", os.path.join(base_dir, "w2v_vocab.json"))

        if not os.path.exists(pt_path) or not os.path.exists(vocab_path):
            raise FileNotFoundError(f"Missing Wav2Vec2 model/vocab in {base_dir}")

        torch.set_num_threads(4)
        self.model = torch.jit.load(pt_path, map_location="cpu")
        self.model.eval()

        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)

        self.id_to_tok = {v: k for k, v in vocab.items()}
        self.cons_ids = [idx for tok, idx in vocab.items() if tok in CONSONANT_TOKENS]
        self.vow_ids = [idx for tok, idx in vocab.items() if tok in VOWEL_TOKENS]
        self._denoisers: dict[str, StreamingDenoiser] = {}

    def _get_denoiser(self, session_id: str) -> StreamingDenoiser:
        if session_id not in self._denoisers:
            if len(self._denoisers) > 256:
                self._denoisers.clear()
            self._denoisers[session_id] = StreamingDenoiser()
        return self._denoisers[session_id]

    def predict(
        self,
        pcm_f32_base64: str,
        threshold: float = 0.5,
        session_id: str = "default",
        detection_type: str = "letters",
    ) -> dict:
        t0 = time.perf_counter()
        if not pcm_f32_base64:
            return {
                "is_consonant": False,
                "consonant_probability": 0.0,
                "voice_detected": False,
                "filtered_rms": 0.0,
                "raw_rms": 0.0,
                "noise_reduction_db": 0.0,
                "phonemes": "",
                "latency_ms": 0.0,
            }

        raw_bytes = base64.b64decode(pcm_f32_base64)
        pcm = np.frombuffer(raw_bytes, dtype=np.float32).copy()

        denoiser = self._get_denoiser(session_id)
        clean_pcm, raw_rms, clean_rms = denoiser.process(pcm)

        min_speech_rms = max(0.012, denoiser.noise_rms * 1.85)
        if clean_rms < min_speech_rms:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            noise_db = round(20.0 * math.log10((raw_rms + 1e-6) / (clean_rms + 1e-6)), 2)
            return {
                "is_consonant": False,
                "consonant_probability": 0.0,
                "voice_detected": False,
                "filtered_rms": round(clean_rms, 5),
                "raw_rms": round(raw_rms, 5),
                "noise_reduction_db": max(0.0, noise_db),
                "phonemes": "",
                "latency_ms": latency_ms,
            }

        # Wav2Vec2 expects raw (un-denoised) zero-mean unit-variance audio so soft plosives (/k/, /t/) are preserved
        mean = float(np.mean(pcm))
        std = float(np.std(pcm) + 1e-7)
        norm_pcm = ((pcm - mean) / std).astype(np.float32)
        # Apply 3ms edge fade before 25ms padding so chunk slicing never creates a fake /d/ or /t/ click
        fade = min(48, norm_pcm.size // 4)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            norm_pcm[:fade] *= ramp
            norm_pcm[-fade:] *= ramp[::-1]
        norm_pcm = np.pad(norm_pcm, (400, 400))
        if norm_pcm.size < 2400:
            norm_pcm = np.pad(norm_pcm, (0, 2400 - norm_pcm.size))

        with torch.no_grad():
            x = torch.from_numpy(norm_pcm[None, :])
            logits = self.model(x)[0]  # (T_w2v, V)
            probs = torch.softmax(logits, dim=-1).numpy()

        top_ids = np.argmax(probs, axis=-1)
        # CTC collapse (ignore [PAD]=33 / repeated tokens)
        decoded_tokens = []
        prev = -1
        for tid in top_ids:
            if tid != prev:
                tok = self.id_to_tok.get(int(tid), "")
                if tok and tok not in {"[PAD]", "[UNK]", "<s>", "</s>", " "}:
                    decoded_tokens.append(tok)
            prev = int(tid)

        cons_toks = [t for t in decoded_tokens if t in CONSONANT_TOKENS]
        vow_toks = [t for t in decoded_tokens if t in VOWEL_TOKENS]

        # Frame-level consonant & vowel probabilities
        p_cons_frames = np.sum(probs[:, self.cons_ids], axis=1)
        p_vow_frames = np.sum(probs[:, self.vow_ids], axis=1)

        max_cons = float(np.max(p_cons_frames))
        max_vow = float(np.max(p_vow_frames))
        mean_vow = float(np.mean(p_vow_frames))

        # Guard against single-frame quantization glottal 'ɡ' artifact on pure vowels
        if len(cons_toks) == 1 and cons_toks[0] == "ɡ" and len(vow_toks) >= 1 and max_cons < 0.88:
            cons_toks = []

        # Guard against the /j/ ("y") glide in the vowel letter "U" ("yoo" -> ju/jʊ) and breathy "h" vowel onsets
        phoneme_str = "".join(decoded_tokens)
        if phoneme_str in {"ju", "jʊ", "jw", "hu", "hʊ", "hi", "he"}:
            cons_toks = []

        if detection_type == "sounds":
            # Pure consonant sounds: require clear consonant phoneme and not vowel-dominated
            has_cons = len(cons_toks) > 0 and max_cons >= 0.72 and not (len(vow_toks) >= 2 and mean_vow > 0.35)
        else:
            # Consonant letters / syllables (e.g. "bee", "ja", "ta", "ka")
            has_cons = len(cons_toks) > 0 and max_cons >= 0.75

        consonant_prob = max_cons if has_cons else min(max_cons * 0.25, 0.20)
        voice_detected = bool(len(decoded_tokens) > 0 or max_vow > 0.35 or max_cons > 0.35)

        noise_db = round(20.0 * math.log10((raw_rms + 1e-6) / (clean_rms + 1e-6)), 2)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "is_consonant": bool(consonant_prob >= threshold and voice_detected),
            "consonant_probability": round(consonant_prob, 4),
            "voice_detected": voice_detected,
            "filtered_rms": round(clean_rms, 5),
            "raw_rms": round(raw_rms, 5),
            "noise_reduction_db": max(0.0, noise_db),
            "phonemes": "".join(decoded_tokens),
            "latency_ms": latency_ms,
        }


# --- AWS SageMaker PyTorch Inference Container Entrypoints ---

def model_fn(model_dir: str) -> ConsonantDetector:
    return ConsonantDetector(model_dir=model_dir)


def input_fn(request_body: str | bytes, request_content_type: str = "application/json") -> dict:
    if isinstance(request_body, bytes):
        request_body = request_body.decode("utf-8")
    return json.loads(request_body)


def predict_fn(input_data: dict, model: ConsonantDetector) -> dict:
    if input_data.get("warmup"):
        return {"status": "ready", "model": "talksplash-w2v-phoneme"}
    return model.predict(
        pcm_f32_base64=input_data.get("pcm_f32_base64", ""),
        threshold=float(input_data.get("threshold", 0.5)),
        session_id=str(input_data.get("session_id", "default")),
        detection_type=str(input_data.get("detection_type", "letters")),
    )


def output_fn(prediction: dict, accept: str = "application/json") -> str:
    return json.dumps(prediction)
