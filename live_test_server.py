"""Local test server: serves test_live.html and proxies live audio chunks to AWS SageMaker."""

from __future__ import annotations

import json
import os
import boto3
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
import uvicorn

REGION = os.getenv("AWS_REGION", "ap-south-1")
ENDPOINT_NAME = os.getenv("SAGEMAKER_TALKSPLASH_ENDPOINT", "talksplash-consonant-serverless")

app = FastAPI(title="TalkSplash Live SageMaker Tester")
sm_runtime = boto3.client("sagemaker-runtime", region_name=REGION)


@app.get("/")
def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "test_live.html"))


@app.get("/api/health")
def health():
    try:
        resp = sm_runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Body=json.dumps({"warmup": True}),
        )
        data = json.loads(resp["Body"].read().decode("utf-8"))
        return {"status": "ready", "endpoint": ENDPOINT_NAME, "detail": data}
    except Exception as e:
        err = str(e)
        if "ModelNotReadyException" in err or "ThrottlingException" in err:
            return {"status": "warming_up", "endpoint": ENDPOINT_NAME}
        return JSONResponse({"status": "error", "error": err}, status_code=500)


@app.post("/api/stream")
async def stream(request: Request):
    body = await request.json()
    try:
        resp = sm_runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Body=json.dumps(
                {
                    "pcm_f32_base64": body.get("pcm_f32_base64", ""),
                    "threshold": float(body.get("threshold", 0.5)),
                    "session_id": str(body.get("session_id", "live-test")),
                    "detection_type": str(body.get("detection_type", "letters")),
                }
            ),
        )
        return JSONResponse(json.loads(resp["Body"].read().decode("utf-8")))
    except Exception as e:
        err = str(e)
        if "ModelNotReadyException" in err or "ThrottlingException" in err:
            return {
                "is_consonant": False,
                "consonant_probability": 0.0,
                "voice_detected": False,
                "filtered_rms": 0.0,
                "raw_rms": 0.0,
                "noise_reduction_db": 0.0,
                "warming_up": True,
            }
        return JSONResponse({"error": err}, status_code=500)


if __name__ == "__main__":
    print(f"Open http://127.0.0.1:8090 in your browser (Endpoint: {ENDPOINT_NAME} in {REGION})")
    uvicorn.run(app, host="127.0.0.1", port=8090, log_level="warning")
