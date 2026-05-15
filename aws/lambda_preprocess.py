"""
AWS Lambda: preprocess DICOM uploads from S3.

Trigger: S3 ObjectCreated on raw DICOM prefix.
Action: Convert to PNG and write to processed prefix.

IAM policy (attach to Lambda execution role):
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject"],
      "Resource": "arn:aws:s3:::YOUR_BUCKET/raw/*"
    },
    {
      "Effect": "Allow",
      "Action": ["s3:PutObject"],
      "Resource": "arn:aws:s3:::YOUR_BUCKET/processed/*"
    },
    {
      "Effect": "Allow",
      "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
      "Resource": "*"
    }
  ]
}
"""

from __future__ import annotations

import io
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)

s3 = boto3.client("s3")
PROCESSED_PREFIX = os.getenv("PROCESSED_PREFIX", "processed/")


def _dicom_to_png_bytes(dicom_bytes: bytes) -> bytes:
    """Convert DICOM bytes to PNG using project preprocessing logic."""
    import sys

    sys.path.insert(0, "/var/task/backend")
    from preprocessing.dicom_loader import preprocess_dicom_to_array
    from PIL import Image
    import numpy as np

    with tempfile.NamedTemporaryFile(suffix=".dcm", delete=False) as tmp:
        tmp.write(dicom_bytes)
        tmp_path = tmp.name

    try:
        arr = preprocess_dicom_to_array(tmp_path, target_size=(224, 224))
        rgb = (np.stack([arr, arr, arr], axis=-1) * 255).astype(np.uint8)
        img = Image.fromarray(rgb)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """
    S3 event handler: load DICOM, convert to PNG, save processed image.

    Environment:
        PROCESSED_PREFIX — output key prefix (default ``processed/``)
    """
    processed_keys = []
    for record in event.get("Records", []):
        bucket = record["s3"]["bucket"]["name"]
        key = record["s3"]["object"]["key"]
        if not key.lower().endswith((".dcm", ".dicom")):
            logger.info("Skipping non-DICOM key: %s", key)
            continue

        logger.info("Processing s3://%s/%s", bucket, key)
        obj = s3.get_object(Bucket=bucket, Key=key)
        dicom_bytes = obj["Body"].read()
        png_bytes = _dicom_to_png_bytes(dicom_bytes)

        out_key = PROCESSED_PREFIX + Path(key).stem + ".png"
        s3.put_object(Bucket=bucket, Key=out_key, Body=png_bytes, ContentType="image/png")
        processed_keys.append(out_key)
        logger.info("Wrote s3://%s/%s", bucket, out_key)

    return {"statusCode": 200, "processed": processed_keys}
