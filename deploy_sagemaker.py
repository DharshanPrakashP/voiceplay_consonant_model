"""Package model.tar.gz, upload to S3, and deploy TalkSplash Consonant Detector to SageMaker Serverless."""

from __future__ import annotations

import argparse
import os
import tarfile
import time
import boto3


DEFAULT_IMAGE = "763104351884.dkr.ecr.ap-south-1.amazonaws.com/pytorch-inference:1.13.1-cpu-py39"
DEFAULT_ROLE = "arn:aws:iam::040091855367:role/SageMakerExecutionRole"
DEFAULT_BUCKET = "aimodel-040091855367"
DEFAULT_S3_KEY = "talksplash-consonant-model/model.tar.gz"


def build_model_tar(out_tar: str = "model.tar.gz") -> str:
    root = os.path.dirname(os.path.abspath(__file__))
    pt_path = os.path.join(root, "models", "w2v_phoneme_qint8.pt")
    vocab_path = os.path.join(root, "models", "w2v_vocab.json")
    if not os.path.exists(pt_path) or not os.path.exists(vocab_path):
        raise FileNotFoundError("Missing w2v_phoneme_qint8.pt or w2v_vocab.json. Run src/export_wav2vec2.py first.")

    tar_path = os.path.join(root, out_tar)
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(pt_path, arcname="w2v_phoneme_qint8.pt")
        tar.add(vocab_path, arcname="w2v_vocab.json")
        for fname in ("inference.py", "denoise.py"):
            tar.add(os.path.join(root, "src", fname), arcname=f"code/{fname}")
    print(f"Packaged {tar_path}")
    return tar_path


def deploy(
    region: str = "ap-south-1",
    role_arn: str = DEFAULT_ROLE,
    bucket: str = DEFAULT_BUCKET,
    s3_key: str = DEFAULT_S3_KEY,
    endpoint_name: str = "talksplash-consonant-serverless",
    memory_mb: int = 3072,
    max_concurrency: int = 5,
    wait: bool = True,
) -> None:
    tar_path = build_model_tar()
    s3_uri = f"s3://{bucket}/{s3_key}"

    s3 = boto3.client("s3", region_name=region)
    print(f"Uploading {tar_path} -> {s3_uri} ...")
    s3.upload_file(tar_path, bucket, s3_key)

    sm = boto3.client("sagemaker", region_name=region)
    ts = int(time.time())
    model_name = f"{endpoint_name}-m-{ts}"
    config_name = f"{endpoint_name}-c-{ts}"

    sm.create_model(
        ModelName=model_name,
        PrimaryContainer={
            "Image": DEFAULT_IMAGE,
            "Mode": "SingleModel",
            "ModelDataUrl": s3_uri,
            "Environment": {
                "SAGEMAKER_PROGRAM": "inference.py",
                "SAGEMAKER_SUBMIT_DIRECTORY": s3_uri,
                "SAGEMAKER_REGION": region,
                "SAGEMAKER_CONTAINER_LOG_LEVEL": "20",
            },
        },
        ExecutionRoleArn=role_arn,
    )

    sm.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "ServerlessConfig": {
                    "MemorySizeInMB": memory_mb,
                    "MaxConcurrency": max_concurrency,
                },
            }
        ],
    )

    try:
        desc = sm.describe_endpoint(EndpointName=endpoint_name)
        if desc["EndpointStatus"] in ("Creating", "Updating"):
            print(f"Waiting for in-progress {desc['EndpointStatus']} on {endpoint_name}...")
            sm.get_waiter("endpoint_in_service").wait(EndpointName=endpoint_name)
        sm.update_endpoint(EndpointName=endpoint_name, EndpointConfigName=config_name)
        print(f"Updating SageMaker Serverless endpoint: {endpoint_name}")
    except sm.exceptions.ClientError:
        sm.create_endpoint(EndpointName=endpoint_name, EndpointConfigName=config_name)
        print(f"Creating SageMaker Serverless endpoint: {endpoint_name}")

    if wait:
        print("Waiting for endpoint to become InService...")
        waiter = sm.get_waiter("endpoint_in_service")
        waiter.wait(EndpointName=endpoint_name)
        print(f"Endpoint {endpoint_name} is InService!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default="ap-south-1")
    parser.add_argument("--role-arn", default=DEFAULT_ROLE)
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--s3-key", default=DEFAULT_S3_KEY)
    parser.add_argument("--endpoint-name", default="talksplash-consonant-serverless")
    parser.add_argument("--no-wait", action="store_true")
    args = parser.parse_args()
    deploy(
        region=args.region,
        role_arn=args.role_arn,
        bucket=args.bucket,
        s3_key=args.s3_key,
        endpoint_name=args.endpoint_name,
        wait=not args.no_wait,
    )
