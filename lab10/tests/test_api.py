import json

import numpy as np

from app.model import Predictor
from app.preprocessing import CLASSES


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "1.0.0"


def test_predict_valid_image(client, normalized_images):
    r = client.post("/predict", json={"image": normalized_images[0].tolist()})
    assert r.status_code == 200
    body = r.json()
    probs = np.array(body["probabilities"])
    assert probs.shape == (10,)
    assert np.isclose(probs.sum(), 1.0, atol=1e-4)
    assert (probs >= 0).all()
    assert body["predicted_class"] == int(probs.argmax())
    assert body["label"] == CLASSES[body["predicted_class"]]
    assert np.isclose(body["confidence"], probs.max(), atol=1e-6)


def test_predict_matches_direct_model(client, normalized_images):
    x = normalized_images[:5]
    direct = client.app.state.predictor.predict_proba(x[:, None])
    for i in range(5):
        body = client.post("/predict", json={"image": x[i].tolist()}).json()
        assert np.allclose(body["probabilities"], direct[i], atol=1e-5)


def test_model_loaded_once(client, normalized_images):
    predictor = client.app.state.predictor
    before = Predictor.load_count
    for i in range(3):
        client.post("/predict", json={"image": normalized_images[i].tolist()})
    assert client.app.state.predictor is predictor
    assert Predictor.load_count == before
    assert client.get("/health").json()["load_count"] == before


def test_wrong_shape_returns_400(client):
    r = client.post("/predict", json={"image": [[0.0] * 28] * 27})
    assert r.status_code == 400
    assert r.json()["error"] == "invalid_input"
    assert "shape" in r.json()["message"]


def test_raw_pixels_return_400(client):
    r = client.post("/predict", json={"image": [[255.0] * 28] * 28})
    assert r.status_code == 400
    assert "normalized" in r.json()["message"]


def test_ragged_rows_return_400(client):
    image = [[0.0] * 28 for _ in range(27)] + [[0.0] * 3]
    r = client.post("/predict", json={"image": image})
    assert r.status_code == 400


def test_missing_field_returns_400(client):
    r = client.post("/predict", json={"pixels": []})
    assert r.status_code == 400
    assert r.json()["error"] == "invalid_request"
    assert "image" in r.json()["message"]


def test_non_numeric_returns_400(client):
    r = client.post("/predict", json={"image": [["a"] * 28] * 28})
    assert r.status_code == 400
    assert r.json()["error"] == "invalid_request"


def test_invalid_json_returns_400(client):
    r = client.post("/predict", content=b"not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400


def test_requests_are_logged(client, normalized_images):
    client.post("/predict", json={"image": normalized_images[7].tolist()})
    path = client.log_dir / "requests.jsonl"
    lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = [r for r in lines if r["status"] == 200]
    assert ok
    last = ok[-1]
    for key in ("time", "input_hash", "prediction", "confidence", "latency_ms"):
        assert key in last
    assert any(r["status"] == 400 for r in lines)


def test_drift_endpoint_alerts_on_shift(client, normalized_images):
    from app.preprocessing import VALID_MAX, VALID_MIN
    for i in range(200):
        client.post("/predict", json={"image": normalized_images[i].tolist()})
    normal = client.get("/monitoring/drift", params={"window": 200, "tag": "normal"}).json()
    assert normal["status"] == "ok"
    assert normal["alert"] is False

    shifted = np.clip(normalized_images[:200] + 0.5, VALID_MIN, VALID_MAX)
    for i in range(200):
        client.post("/predict", json={"image": shifted[i].tolist()})
    result = client.get("/monitoring/drift", params={"window": 200, "tag": "shifted"}).json()
    assert result["alert"] is True
    alerts = (client.log_dir / "alerts.jsonl").read_text(encoding="utf-8")
    assert "shifted" in alerts
