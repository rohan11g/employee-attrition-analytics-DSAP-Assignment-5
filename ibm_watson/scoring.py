"""Call a deployed WML online endpoint with plain REST (IAM token + HTTP POST) - no SDK needed.

STATUS: not executed by the author (no IBM credentials). Env: IBM_CLOUD_API_KEY, WML_URL, WML_DEPLOYMENT_ID.
"""
from __future__ import annotations

import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ibm_watson import watson_config as wc


def get_iam_token() -> str:
    r = requests.post(wc.IAM_URL, timeout=30,
                      headers={"Content-Type": "application/x-www-form-urlencoded"},
                      data={"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": wc.require("IBM_CLOUD_API_KEY")})
    r.raise_for_status()
    return r.json()["access_token"]


def score(records: list[dict]) -> dict:
    """POST {WML_URL}/ml/v4/deployments/{id}/predictions?version=2021-05-01  (200 OK / 400 / 401 / 500)."""
    from src.predict import AttritionPredictor
    frame = AttritionPredictor().build_frame(records)
    body = {"input_data": [{"fields": list(frame.columns), "values": frame.values.tolist()}]}
    url = f"{wc.WML_URL}/ml/v4/deployments/{wc.require('WML_DEPLOYMENT_ID')}/predictions?version=2021-05-01"
    r = requests.post(url, json=body, timeout=30,
                      headers={"Authorization": f"Bearer {get_iam_token()}", "Content-Type": "application/json"})
    if r.status_code == 401:
        raise PermissionError("401 Unauthorized - check the API key / IAM token")
    r.raise_for_status()
    return r.json()


if __name__ == "__main__":
    from ibm_watson.deployment import SAMPLE
    print(score(SAMPLE))
