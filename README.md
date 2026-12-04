# TalkSplash Consonant Detector (SageMaker Serverless)

Dedicated lightweight streaming audio model for **Talk Splash** that detects voiced and unvoiced consonants in real time while suppressing background noise and ignoring vowels/non-consonant sounds.

## Project Structure

- `src/denoise.py` — Streaming spectral noise-floor estimation & soft Wiener suppression
- `src/features.py` — 24-dim acoustic feature extractor (log-mel bands, spectral flux, ZCR, HF ratio, voicing proxy)
- `src/model.py` — Lightweight 1D-CNN + GRU (`ConsonantNet`)
- `src/train.py` — Training script (supports real labeled audio or `--bootstrap` acoustic-prior pretraining) + ONNX export
- `src/inference.py` — Core ONNX/NumPy streaming inference handler
- `src/serve.py` — SageMaker HTTP server (`GET /ping`, `POST /invocations` on port `8080`)
- `Dockerfile` — Slim Python 3.11 CPU container for SageMaker Serverless Inference
- `deploy_sagemaker.py` — Helper script to build/push ECR image and create/update the SageMaker Serverless endpoint

## Local Quickstart

```bash
pip install -r requirements.txt
python src/train.py --bootstrap --out models/consonant_model.onnx
python test_local.py
```

## SageMaker `/invocations` Contract

**Request (`application/json`):**
```json
{
  "pcm_f32_base64": "<base64 float32 16kHz mono PCM>",
  "threshold": 0.5,
  "session_id": "optional-session-id"
}
```

**Response (`application/json`):**
```json
{
  "is_consonant": true,
  "consonant_probability": 0.86,
  "voice_detected": true,
  "filtered_rms": 0.0412,
  "raw_rms": 0.0684,
  "noise_reduction_db": 4.4,
  "latency_ms": 3.8
}
```
