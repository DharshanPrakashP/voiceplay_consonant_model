"""Inference engine & SageMaker PyTorch-container handler for ConsonantBiGRU (TorchScript)."""

from __future__ import annotations

import base64
import json
import math
import os
import time
import numpy as np

try:
    import torch
except ImportError:
    torch = None

from denoise import StreamingDenoiser
from features import extract_features
from model_gpu import ConsonantBiGRU


class ConsonantDetector:
    """4-class ConsonantBiGRU detector with per-session spectral denoising."""

    def __init__(self, model_dir: str | None = None) -> None:
        base_dir = model_dir or os.path.join(os.path.dirname(__file__), "..", "models")
        state_path = os.getenv("CONSONANT_STATE_PATH", os.path.join(base_dir, "consonant_state.pt"))
        if not os.path.exists(state_path):
            raise FileNotFoundError(f"Model weights not found at {state_path}")
        if torch is None:
            raise RuntimeError("PyTorch is required to load consonant_state.pt")

        torch.set_num_threads(2)
        self.model = ConsonantBiGRU()
        self.model.load_state_dict(torch.load(state_path, map_location="cpu"))
        self.model.eval()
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
                "latency_ms": 0.0,
            }

        raw_bytes = base64.b64decode(pcm_f32_base64)
        pcm = np.frombuffer(raw_bytes, dtype=np.float32).copy()

        denoiser = self._get_denoiser(session_id)
        clean_pcm, raw_rms, clean_rms = denoiser.process(pcm)

        # Adaptive SNR noise gate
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
                "latency_ms": latency_ms,
            }

        feats = extract_features(clean_pcm)  # (T, 26)
        with torch.no_grad():
            x = torch.from_numpy(feats[None, :, :])
            probs = torch.sigmoid(self.model(x))[0].numpy()  # (T, 4): [cons, vowel, noise/cough/clap, voice]

        p_cons = probs[:, 0]
        p_vowel = probs[:, 1]
        p_noise = probs[:, 2]
        p_voice = probs[:, 3]

        # Penalize frames that look like cough/clap/noise or pure vowel
        vowel_weight = 0.75 if detection_type == "sounds" else 0.55
        frame_score = p_cons * (1.0 - 0.90 * p_noise) * (1.0 - vowel_weight * p_vowel)

        k = max(1, int(math.ceil(frame_score.size * (0.35 if detection_type == "sounds" else 0.30))))
        consonant_prob = float(np.mean(np.sort(frame_score)[-k:]))

        # Extra acoustic + model guard for bright vowels like "eh" / "ae" / "ah"
        mean_vowel = float(np.mean(p_vowel))
        mean_cons = float(np.mean(p_cons))
        mean_per = float(np.mean(feats[:, 24]))
        mean_hf = float(np.mean(feats[:, 21]))
        mean_mid = float(np.mean(feats[:, 25]))
        if detection_type == "sounds":
            if mean_vowel > 0.55 and mean_vowel > mean_cons:
                consonant_prob *= 0.25
            elif mean_per > 0.48 and mean_hf < 0.42 and mean_mid > 0.18 and mean_vowel > 0.30:
                consonant_prob *= 0.30
        else:
            # In "letters" mode, allow CV letters ("bee", "dee") that have a real consonant onset,
            # but reject pure vowels ("eh", "ae", "ah") with no consonant spike
            if mean_vowel > 0.75 and float(np.max(p_cons)) < 0.65:
                consonant_prob *= 0.25

        mean_noise = float(np.mean(p_noise))
        mean_voice = float(np.mean(p_voice))
        voice_detected = bool(mean_voice >= 0.45 and mean_noise < 0.65)

        noise_db = round(20.0 * math.log10((raw_rms + 1e-6) / (clean_rms + 1e-6)), 2)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "is_consonant": bool(consonant_prob >= threshold and voice_detected),
            "consonant_probability": round(consonant_prob, 4),
            "voice_detected": voice_detected,
            "filtered_rms": round(clean_rms, 5),
            "raw_rms": round(raw_rms, 5),
            "noise_reduction_db": max(0.0, noise_db),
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
        return {"status": "ready", "model": "talksplash-consonant-bigru"}
    return model.predict(
        pcm_f32_base64=input_data.get("pcm_f32_base64", ""),
        threshold=float(input_data.get("threshold", 0.5)),
        session_id=str(input_data.get("session_id", "default")),
        detection_type=str(input_data.get("detection_type", "letters")),
    )


def output_fn(prediction: dict, accept: str = "application/json") -> str:
    return json.dumps(prediction)
