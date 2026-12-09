import os
import sys
from pathlib import Path

import numpy as np
import pytest

LAB10 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB10 / "src"))

from app.config import load_config, resolve


@pytest.fixture(scope="session")
def fixture_data():
    data = np.load(resolve(load_config()["regression"]["fixture"]))
    return data["images"], data["labels"]


@pytest.fixture(scope="session")
def normalized_images(fixture_data):
    from app.preprocessing import normalize_raw
    return normalize_raw(fixture_data[0])


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient
    from app.main import app

    log_dir = tmp_path_factory.mktemp("logs")
    old = {k: os.environ.get(k) for k in ("REQUEST_LOG", "ALERT_LOG")}
    os.environ["REQUEST_LOG"] = str(log_dir / "requests.jsonl")
    os.environ["ALERT_LOG"] = str(log_dir / "alerts.jsonl")
    try:
        with TestClient(app) as c:
            c.log_dir = log_dir
            yield c
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
