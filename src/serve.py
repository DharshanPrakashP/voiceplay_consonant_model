"""SageMaker Serverless HTTP inference server (port 8080)."""

from __future__ import annotations

import os
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn

from inference import ConsonantDetector

app = FastAPI(title="TalkSplash Consonant Detector")
detector = ConsonantDetector()


@app.get("/ping")
def ping():
    return JSONResponse({"status": "ok"}, status_code=200)


@app.post("/invocations")
async def invocations(request: Request):
    body = await request.json()
    if body.get("warmup"):
        return JSONResponse({"status": "ready", "model": "talksplash-consonant"}, status_code=200)

    result = detector.predict(
        pcm_f32_base64=body.get("pcm_f32_base64", ""),
        threshold=float(body.get("threshold", 0.5)),
        session_id=str(body.get("session_id", "default")),
    )
    return JSONResponse(result, status_code=200)


if __name__ == "__main__":
    port = int(os.getenv("SAGEMAKER_BIND_TO_PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
