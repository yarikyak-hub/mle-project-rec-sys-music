"""Download the three artifacts required by the recommendation service."""
import os
from pathlib import Path

import boto3
from boto3.s3.transfer import TransferConfig
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent


def main():
    load_dotenv(ROOT / ".env")
    required = ["S3_ENDPOINT_URL", "S3_REGION_NAME", "S3_BUCKET_NAME",
                "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"]
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise ValueError("Missing environment variables: " + ", ".join(missing))
    client = boto3.client(
        "s3", endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.environ["S3_REGION_NAME"],
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"]
    )
    config = TransferConfig(max_concurrency=1, use_threads=False)
    directory = ROOT / "artifacts"
    directory.mkdir(exist_ok=True)
    for filename in ["recommendations.parquet", "similar.parquet", "top_popular.parquet"]:
        key = "recsys/recommendations/" + filename
        destination = directory / filename
        size = client.head_object(Bucket=os.environ["S3_BUCKET_NAME"], Key=key)["ContentLength"]
        if destination.exists() and destination.stat().st_size == size:
            print(f"Already present (same size): {filename}")
            continue
        temporary = destination.with_suffix(".parquet.part")
        print(f"Downloading: {filename}", flush=True)
        client.download_file(os.environ["S3_BUCKET_NAME"], key, str(temporary), Config=config)
        if temporary.stat().st_size != size:
            raise IOError(f"Size mismatch: {filename}")
        temporary.replace(destination)
        print(f"Saved: {filename}")


if __name__ == "__main__":
    main()
